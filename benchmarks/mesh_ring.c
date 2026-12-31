/* Host-only timing and byte check of DirectMesh's collectives on real Sparks. No GPU.
 *
 *   mesh_ring NODES_JSON RANK HEAD_ADDRESS PORT time [ROUNDS [BYTES ...]]
 *   mesh_ring NODES_JSON RANK HEAD_ADDRESS PORT check [CALLS]
 *   mesh_ring NODES_JSON RANK HEAD_ADDRESS PORT die VICTIM [TIMEOUT_MS]
 *
 * Start it on every rank. Rank 0 listens on PORT; the others reach it at HEAD_ADDRESS.
 *
 * time:  every size, ROUNDS times over. A collective starts when a small exchange has
 *        brought the ranks together; its time is that of the slowest rank.
 * check: random sizes, segments and pauses. Every byte that arrives is compared, and so
 *        are the bytes between the parts, which must stay as they are.
 * die:   VICTIM exits in the middle of a run of all-gathers. The others print how long
 *        their last collective took to fail.
 *
 * The collectives go through the worker thread, as DirectMesh runs them.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/tcp.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "sparknet_config.h"
#include "sparknet_roce_mesh.h"

#define MAX_WORLD SPARKNET_ROCE_MESH_MAX_WORLD
#define DATA_BYTES (256ull << 20)
#define GAP 64u

static int world, rank, peer_socket[MAX_WORLD];
static roce_mesh_t *mesh;
static uint8_t *slab;
static size_t ctrl_off;

static void die(const char *what) {
    fprintf(stderr, "rank %d: %s: %s\n", rank, what, mesh ? roce_mesh_error(mesh) : strerror(errno));
    exit(1);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}

static void move_all(int fd, void *data, size_t bytes, int out) {
    for (size_t at = 0; at < bytes;) {
        ssize_t n = out ? send(fd, (char *)data + at, bytes - at, MSG_NOSIGNAL)
                        : recv(fd, (char *)data + at, bytes - at, 0);
        if (n <= 0) die("TCP");
        at += (size_t)n;
    }
}

/* Every rank's bytes to every rank, through rank 0. Only between measurements. */
static void share(const void *mine, void *all, size_t bytes) {
    if (rank == 0) {
        memcpy(all, mine, bytes);
        for (int p = 1; p < world; p++) move_all(peer_socket[p], (char *)all + (size_t)p * bytes, bytes, 0);
        for (int p = 1; p < world; p++) move_all(peer_socket[p], all, (size_t)world * bytes, 1);
    } else {
        move_all(peer_socket[0], (void *)(uintptr_t)mine, bytes, 1);
        move_all(peer_socket[0], all, (size_t)world * bytes, 0);
    }
}

static void meet(const char *head, int port) {
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
    int one = 1;
    if (rank == 0) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        a.sin_addr.s_addr = htonl(INADDR_ANY);
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (fd < 0 || bind(fd, (struct sockaddr *)&a, sizeof(a)) != 0 || listen(fd, MAX_WORLD) != 0) die("listen");
        for (int k = 1; k < world; k++) {
            int s = accept(fd, NULL, NULL), p = 0;
            if (s < 0) die("accept");
            move_all(s, &p, sizeof(p), 0);
            if (p < 1 || p >= world || peer_socket[p]) die("a rank called twice");
            peer_socket[p] = s;
        }
        close(fd);
        return;
    }
    if (inet_pton(AF_INET, head, &a.sin_addr) != 1) die("HEAD_ADDRESS");
    for (int k = 0; k < 300; k++) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) die("socket");
        if (connect(s, (struct sockaddr *)&a, sizeof(a)) == 0) {
            setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            move_all(s, &rank, sizeof(rank), 1);
            peer_socket[0] = s;
            return;
        }
        close(s);
        usleep(100000);
    }
    die("connect");
}

/* One collective through the worker: ring its doorbell as the GPU would, wait for done. */
static int run(int kind, const roce_mesh_seg_t *segs, int n) {
    uint32_t slot;
    uint64_t seq;
    if (roce_mesh_worker_enqueue(mesh, kind, segs, n, &slot, &seq) != 0) return -1;
    atomic_store_explicit((_Atomic uint64_t *)(slab + roce_mesh_worker_doorbell_off(ctrl_off, slot)), seq,
                          memory_order_release);
    _Atomic uint64_t *done = (_Atomic uint64_t *)(slab + roce_mesh_worker_done_off(ctrl_off, slot));
    while ((int64_t)(atomic_load_explicit(done, memory_order_acquire) - seq) < 0) {
        if (roce_mesh_failed(mesh)) return -1; /* a worker that cannot even start says nothing else */
    }
    return roce_mesh_failed(mesh) ? -1 : 0;
}

static int come_together(void) {
    roce_mesh_seg_t s = {DATA_BYTES, DATA_BYTES + 4096u, 8u, 64u};
    return run(ROCE_MESH_OP_ALLTOALL, &s, 1);
}

static int by_size(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static void time_sizes(int rounds, int given, char **bytes) {
    enum { SIZES = 16, MOST = 1000 };
    size_t sizes[SIZES] = {1u << 10, 4u << 10, 16u << 10, 64u << 10, 256u << 10,
                           1u << 20, 4u << 20, 12u << 20, 24u << 20};
    int n_sizes = 9;
    size_t largest = (DATA_BYTES / 2u) / (size_t)world; /* every rank's part fits behind the sent ones */
    if (largest > (24u << 20)) largest = 24u << 20;
    while (n_sizes > 1 && sizes[n_sizes - 1] > largest) n_sizes--;
    if (given > SIZES) given = SIZES;
    if (given > 0) n_sizes = given;
    for (int i = 0; i < given; i++) {
        sizes[i] = (size_t)strtoull(bytes[i], NULL, 0);
        if (sizes[i] < 64u || sizes[i] > largest) {
            fprintf(stderr, "BYTES must be 64 to %zu with %d ranks\n", largest, world);
            exit(2);
        }
    }
    static const char *const name[] = {"", "exchange", "all-gather"};
    static float took[MOST], all[MAX_WORLD * MOST], slowest[2][SIZES][16 * MOST];
    int count[2][SIZES] = {{0}};
    if (rounds > 16) rounds = 16;
    for (int round = 0; round < rounds; round++) {
        for (int i = 0; i < n_sizes; i++) {
            for (int kind = ROCE_MESH_OP_ALLTOALL; kind <= ROCE_MESH_OP_ALLGATHER_RING; kind++) {
                double guess = 20.0 + (double)sizes[i] * 2.0 / 24e3; /* us */
                int times = (int)(1e5 / guess);
                if (times > MOST) times = MOST;
                /* As in a layer of a prompt: most bytes in one segment, few in the other. */
                size_t small = kind == ROCE_MESH_OP_ALLGATHER_RING ? sizes[i] / 32u : 0u;
                roce_mesh_seg_t segs[2] = {{0, 0, sizes[i], sizes[i]},
                                           {128ull << 20, 128ull << 20, small, small}};
                if (kind == ROCE_MESH_OP_ALLTOALL) segs[0].recv_off = 128ull << 20;
                for (int k = 0; k < times; k++) {
                    if (come_together() != 0) die("barrier");
                    double begin = now_us();
                    if (run(kind, segs, small ? 2 : 1) != 0) die(name[kind]);
                    took[k] = (float)(now_us() - begin);
                }
                share(took, all, sizeof(float) * (size_t)times);
                for (int k = 0; k < times; k++) {
                    float most = 0;
                    for (int p = 0; p < world; p++) {
                        if (all[p * times + k] > most) most = all[p * times + k];
                    }
                    slowest[kind - 1][i][count[kind - 1][i]++] = most;
                }
            }
        }
    }
    if (rank != 0) return;
    printf("%-10s %10s %6s %9s %9s %9s\n", "kind", "bytes/rank", "calls", "p10_us", "median_us", "p90_us");
    for (int kind = 1; kind <= 2; kind++) {
        for (int i = 0; i < n_sizes; i++) {
            int n = count[kind - 1][i];
            float *v = slowest[kind - 1][i];
            qsort(v, (size_t)n, sizeof(*v), by_size);
            printf("%-10s %10zu %6d %9.1f %9.1f %9.1f\n", name[kind], sizes[i], n, v[n / 10], v[n / 2], v[n * 9 / 10]);
        }
    }
}

static uint32_t mixed(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = (a * 2654435761u ^ b) * 2246822519u ^ c;
    h ^= h >> 15;
    h *= 3266489917u;
    return h ^ h >> 13;
}

static uint32_t seed = 77; /* the same on every rank */
static uint32_t rnd(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    return seed ^= seed << 5;
}

/* The bytes of `source`'s part for `dest` (an all-gather has one part for all). */
static uint8_t expected(int source, int dest, int call, size_t i) {
    return (uint8_t)mixed((uint32_t)(source * 16 + dest), (uint32_t)call, (uint32_t)i);
}

static long check(int calls) {
    const uint8_t untouched = 0xA5;
    long wrong = 0;
    for (int call = 0; call < calls; call++) {
        int kind = rnd() % 4 == 0 ? ROCE_MESH_OP_ALLTOALL : ROCE_MESH_OP_ALLGATHER_RING;
        int n = kind == ROCE_MESH_OP_ALLTOALL ? 1 : 1 + (int)(rnd() % SPARKNET_ROCE_MESH_MAX_SEGS);
        int late = rnd() % 8 == 0 ? (int)(rnd() % (uint32_t)world) : -1;
        roce_mesh_seg_t segs[SPARKNET_ROCE_MESH_MAX_SEGS];
        size_t at = 0;
        for (int s = 0; s < n; s++) {
            size_t bytes = rnd() % ((size_t)1 << (rnd() % 23));
            size_t stride = bytes + GAP + rnd() % 128u;
            segs[s] = (roce_mesh_seg_t){at, at, bytes, stride};
            at += (size_t)world * stride;
            if (kind == ROCE_MESH_OP_ALLTOALL) {
                segs[s].recv_off = at;
                at += (size_t)world * stride;
            }
        }
        for (int s = 0; s < n; s++) {
            for (int p = 0; p < world; p++) {
                uint8_t *in = slab + segs[s].recv_off + (size_t)p * segs[s].stride;
                memset(in, untouched, segs[s].stride);
                uint8_t *out = slab + segs[s].send_off + (size_t)p * segs[s].stride;
                if (kind == ROCE_MESH_OP_ALLTOALL) {
                    for (size_t i = 0; i < segs[s].nbytes; i++) out[i] = expected(rank, p, call, i);
                } else if (p == rank) {
                    for (size_t i = 0; i < segs[s].nbytes; i++) out[i] = expected(rank, 0, call * 4 + s, i);
                }
            }
        }
        if (come_together() != 0) die("barrier");
        if (rank == late) usleep(rnd() % 3000u);
        else (void)(late >= 0 ? rnd() : 0u);
        if (run(kind, segs, n) != 0) die("check");
        for (int s = 0; s < n; s++) {
            for (int p = 0; p < world; p++) {
                const uint8_t *in = slab + segs[s].recv_off + (size_t)p * segs[s].stride;
                int own = kind == ROCE_MESH_OP_ALLTOALL && p == rank;
                for (size_t i = 0; i < segs[s].stride; i++) {
                    uint8_t want = i >= segs[s].nbytes || own ? untouched
                                   : kind == ROCE_MESH_OP_ALLTOALL ? expected(p, rank, call, i)
                                                                   : expected(p, 0, call * 4 + s, i);
                    wrong += in[i] != want;
                }
            }
        }
        if (come_together() != 0) die("barrier"); /* nobody clears what is still being sent */
    }
    return wrong;
}

static void until_dead(int victim) {
    roce_mesh_seg_t s = {0, 0, 1u << 20, 1u << 20};
    double start = now_us(), begin = start;
    while (run(ROCE_MESH_OP_ALLGATHER_RING, &s, 1) == 0) {
        begin = now_us();
        if (rank == victim && begin - start > 2e5) _exit(0);
    }
    printf("rank %d: failed after %.1f ms: %s\n", rank, (now_us() - begin) / 1e3, roce_mesh_error(mesh));
}

int main(int argc, char **argv) {
    sparknet_rank_config_t cfg;
    char err[512] = "";
    if (argc < 6) {
        fprintf(stderr, "usage: mesh_ring NODES_JSON RANK HEAD_ADDRESS PORT time|check|die [N]\n");
        return 2;
    }
    rank = atoi(argv[2]);
    if (sparknet_load_rank_config(argv[1], rank, SPARKNET_TOPOLOGY_AUTO, &cfg, err, sizeof(err)) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    world = cfg.world;
    int mode = strcmp(argv[5], "time") == 0 ? 0 : strcmp(argv[5], "check") == 0 ? 1 : strcmp(argv[5], "die") == 0 ? 2 : -1;
    if (mode < 0 || (mode == 2 && (argc < 7 || argv[6][0] < '0' || argv[6][0] > '9' || atoi(argv[6]) >= world))) {
        fprintf(stderr, "time [ROUNDS [BYTES ...]], check [CALLS] or die RANK [TIMEOUT_MS] with a RANK below %d\n", world);
        return 2;
    }
    ctrl_off = DATA_BYTES + 65536u;
    size_t bytes = (ctrl_off + roce_mesh_worker_ctrl_bytes() + 65535u) & ~(size_t)65535u;
    slab = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (slab == MAP_FAILED) die("mmap");
    meet(argv[3], atoi(argv[4]));

    int timeout_ms = mode == 2 && argc > 7 ? atoi(argv[7]) : 10000;
    size_t blob_bytes = (size_t)roce_mesh_blob_bytes();
    void *blob = calloc(1, blob_bytes), *blobs = calloc((size_t)world, blob_bytes);
    if (!blob || !blobs) die("calloc");
    mesh = roce_mesh_create_from_config(&cfg, slab, bytes, blob, err, sizeof(err));
    if (!mesh) {
        fprintf(stderr, "rank %d: %s\n", rank, err);
        return 1;
    }
    share(blob, blobs, blob_bytes);
    if (roce_mesh_connect(mesh, blobs, blob_bytes * (size_t)world) != 0 || roce_mesh_start(mesh) != 0 ||
        roce_mesh_worker_start(mesh, ctrl_off, timeout_ms) != 0) die("start");
    char ready = 1, all_ready[MAX_WORLD];
    share(&ready, all_ready, 1);

    int number = argc > 6 ? atoi(argv[6]) : 0;
    long wrong = 0;
    if (mode == 0) {
        time_sizes(number > 0 ? number : 4, argc - 7, argv + 7);
    } else if (mode == 1) {
        wrong = check(number > 0 ? number : 300);
        printf("rank %d: %ld wrong bytes\n", rank, wrong);
    } else {
        until_dead(number);
        return 0;
    }
    share(&ready, all_ready, 1);
    roce_mesh_destroy(mesh);
    return wrong != 0;
}
