// RDMA proxy for the one-shot collectives (sparknet.oneshot).
//
// Derived from local-inference-lab/b12x b12x/comm/roce/_roce_proxy.c at
// f8069b2c plus the switchless, ring4 relay, mesh4 and dispatch patches
// (see docs/provenance.md). Wire ABI 10 is unchanged.
//
// One rank owns one pinned host region laid out as:
//
//   recv[src][slot]  (world * SLOTS * slot_bytes)  filled by peers' RDMA writes
//   flag[src][slot][lane] sequence number written after that route lane's
//                          payload stripe
//   send[slot]       (SLOTS * slot_bytes)          staged by the local GPU kernel
//   ctrl             (FLAG_STRIDE)                 {u32 seq, u32 nbytes, u32 error,
//                                                   u32 missing_peer} doorbell; the
//                                                  last two are set by the kernel
//                                                  when a wait times out
//
// The GPU kernel stages its input into send[seq & 1], publishes nbytes and seq
// in ctrl, then spins on flag[peer][seq & 1][lane] for every peer and route
// lane. The proxy thread below spins on ctrl.seq and, for every peer, stripes
// the payload across the HCAs selected for that peer. Each stripe is followed
// by its own 4-byte seq write on the same reliable QP, so its flag cannot become
// visible before its payload. The GPU waits for every stripe flag before
// consuming the receive slot. In explicit ring4 mode the host additionally
// forwards disjoint halves of each received stripe in both directions. The
// opposite GPU waits on twice as many flags; source slots and rank-order sums
// are unchanged. Neighbour traffic always uses its direct QPs.
//
// Each HCA's source GID is found at setup by what it is (select_gid): the one
// IPv4 RoCE v2 entry of the port's GID table in that HCA's subnet, wherever
// the kernel filed it. No GID slot is configured.
//
// This file is compiled by sparknet.oneshot._proxy at first use with the host
// gcc and libibverbs; it must stay plain C with no CUDA dependency.

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <time.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#include <unistd.h>

#ifndef CPU_SETSIZE
#define CPU_SETSIZE 1024
#endif
#define ROCE_CPU_WORDS (CPU_SETSIZE / 64)

#define ROCE_MAX_PEERS 16
#define ROCE_MAX_LOCAL_HCAS 4
#define ROCE_MAX_STRIPES 4
#define ROCE_SLOTS 2
#define ROCE_FLAG_STRIDE 128
// Control-record word (uint32) holding the collective wait timeout in
// microseconds, set by the host runtime (runtime.CTRL_TIMEOUT_WORD).
#define ROCE_CTRL_TIMEOUT_WORD 7
#define ROCE_PORT 1
#define ROCE_SEND_DEPTH 256
#define ROCE_MAX_INLINE_DATA 256u
#define ROCE_ABI_VERSION 10
// High bit of the doorbell byte count: each peer p receives its own chunk
// staged at send[slot] + p * chunk_bytes (reduce-scatter and all-to-all
// exchange). In ring4 relay mode the opposite rank's two stripe halves are
// staged into the two neighbours' unused self-receive slots (recv[m][slot] and
// flag[m][slot][fragment]) on hop 1 and forwarded into opp's recv[rank][slot]
// on hop 2, so the GPU flag wait is unchanged.
#define ROCE_MODE_EXCHANGE 0x80000000u
// Bit 30 of the doorbell byte count: send/relay over physical lane 0 only
// (halving doorbells, CQ completions and flag polls for small payloads).
// Direct neighbours write flag_lane 0; ring4 opposite peers write flag_lanes 0
// and 1 (CW and CCW halves). Ignored when mesh_rotate is active.
#define ROCE_MODE_SINGLE_LANE 0x40000000u
// Wall-clock active spin before parking the proxy thread on a futex.
// Active decode/prefill steps leave multi-millisecond gaps (vocab, drafter,
// prefill chunks, Engram reads); spin for 500 ms across active gaps, then park
// cleanly on FUTEX_WAIT_PRIVATE (overridable via SPARKNET_ROCE_IDLE_SPIN_MS).
// When host-wake mode is enabled (roce_set_host_wake(1) or
// SPARKNET_ROCE_HOST_WAKE=1), the proxy sleeps indefinitely with zero polling
// wakeups until roce_wake_all() signals incoming work; otherwise it wakes on a
// fallback timeout (default 3 ms, above GB10 LPI-3 residency).
#define ROCE_IDLE_SPIN_DEFAULT_MS 500ull
#define ROCE_IDLE_SPIN_MAX_MS 60000ull
#define ROCE_IDLE_DEEP_DEFAULT_US 3000ull
#define ROCE_IDLE_SLEEP_MAX_US 100000ull
#define ROCE_POLL_BUSY_SPIN_NS 300000ull
#define ROCE_POLL_BUSY_SLEEP_US 200ull
#define ROCE_MAX_PROXY_SLOTS 64

typedef struct {
    uint32_t abi, world, rank, ring4, mesh_rotate;
    uint64_t slot_bytes;
    uint64_t region_addr;
    uint32_t rkey[ROCE_MAX_LOCAL_HCAS];
    uint16_t lid[ROCE_MAX_LOCAL_HCAS];
    uint8_t gid[ROCE_MAX_LOCAL_HCAS][16];
    uint32_t mtu[ROCE_MAX_LOCAL_HCAS];
    uint32_t qp_num[ROCE_MAX_LOCAL_HCAS][ROCE_MAX_PEERS];
    uint8_t n_hca;
    uint8_t n_stripes;
    uint8_t route_hca[ROCE_MAX_PEERS][ROCE_MAX_STRIPES];
} roce_blob_t;

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_mr *mr;
    struct ibv_cq *cq;
    struct ibv_qp *qp[ROCE_MAX_PEERS];
    uint32_t outstanding[ROCE_MAX_PEERS];
    uint64_t writes_completed;
    uint64_t bytes_posted;
    union ibv_gid gid;
    int gid_index;
    uint16_t lid;
    enum ibv_mtu mtu;
    uint32_t max_inline_data;
} roce_hca_t;

typedef struct roce_ctx_s {
    int world;
    int rank;
    int ring4;
    int mesh_rotate;
    int n_hca;
    int n_stripes;
    int traffic_class;
    roce_hca_t hca[ROCE_MAX_LOCAL_HCAS];
    uint8_t route_hca[ROCE_MAX_PEERS][ROCE_MAX_STRIPES];
    uint8_t *region;
    size_t region_bytes;
    size_t slot_bytes;
    size_t recv_off;
    size_t flag_off;
    size_t send_off;
    size_t ctrl_off;
    int started;
    uint64_t peer_addr[ROCE_MAX_PEERS];
    uint32_t peer_rkey[ROCE_MAX_STRIPES][ROCE_MAX_PEERS];
    pthread_t thread;
    atomic_int running;
    atomic_int failed;
    int parked_slot;
    uint32_t last_seq;
    uint64_t ops_posted;
    uint64_t writes_completed;
    // Proxy thread placement (SPARKNET_ROCE_PROXY_CPU): the CPUs the thread may
    // run on (a zeroed context is unpinned) and, plus one, the CPU it first
    // ran on.
    uint64_t proxy_cpu_mask[ROCE_CPU_WORDS];
    int proxy_cpu_count;
    int proxy_cpu_observed_plus1;
    int claimed_fast_cpu_plus1;
    // Optional per-op trace (SPARKNET_ROCE_TRACE): CLOCK_MONOTONIC_RAW times of
    // the doorbell seen, the direct posts done, the ring relay done and the
    // completions drained, written by sequence into the runtime's shared trace
    // file beside the kernel's GPU timestamps. NULL when tracing is off.
    uint8_t *trace;
    size_t trace_bytes;
    uint64_t trace_header_bytes;
    uint64_t trace_records;
    uint64_t trace_record_bytes;
    uint64_t trace_proxy_word;
    char err[512];
} roce_ctx_t;

void roce_destroy(roce_ctx_t *c);

static void set_err(roce_ctx_t *c, const char *what, int e) {
    snprintf(c->err, sizeof(c->err), "%s: %s", what, e ? strerror(e) : "failed");
}

int roce_abi_version(void) { return ROCE_ABI_VERSION; }

// Trace marks, by the index of the proxy word they fill in a record. The word after
// them holds the sequence the proxy marked: all-gathers share the doorbell but run an
// untraced kernel, so a record's proxy words can belong to a later op than its kernel words.
enum { TRACE_SEEN = 0, TRACE_POSTED = 1, TRACE_RELAYED = 2, TRACE_DRAINED = 3, TRACE_SEQ = 4 };

static inline void trace_mark(roce_ctx_t *c, uint32_t seq, int which) {
    if (c->trace == NULL) {
        return;
    }
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC_RAW, &now);
    uint64_t *record = (uint64_t *)(c->trace + c->trace_header_bytes +
                                    (size_t)(seq % c->trace_records) * c->trace_record_bytes);
    if (which == TRACE_SEEN) {
        __atomic_store_n(&record[c->trace_proxy_word + TRACE_SEQ], (uint64_t)seq, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&record[c->trace_proxy_word + (uint64_t)which],
                     (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec, __ATOMIC_RELAXED);
}

static void mask_set(uint64_t *mask, long cpu) { mask[cpu / 64] |= (uint64_t)1 << (cpu % 64); }

static int mask_test(const uint64_t *mask, long cpu) { return (int)((mask[cpu / 64] >> (cpu % 64)) & 1u); }

static long read_sysfs_long(const char *path) {
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return -1;
    }
    long value = -1;
    if (fscanf(f, "%ld", &value) != 1) {
        value = -1;
    }
    fclose(f);
    return value;
}

static long cpu_max_freq_khz(long cpu) {
    char path[112];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", cpu);
    return read_sysfs_long(path);
}

static long cpu_capacity(long cpu) {
    char path[96];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpu_capacity", cpu);
    return read_sysfs_long(path);
}

static long cpu_perf_score(long cpu) {
    long freq = cpu_max_freq_khz(cpu);
    if (freq > 0) {
        return freq;
    }
    return cpu_capacity(cpu);
}

static void get_allowed_cpu_mask(uint64_t *allowed, long ncpu) {
    memset(allowed, 0, ROCE_CPU_WORDS * sizeof(uint64_t));
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int any = 0;
        for (long cpu = 0; cpu < ncpu; cpu++) {
            if (CPU_ISSET(cpu, &set)) {
                mask_set(allowed, cpu);
                any = 1;
            }
        }
        if (any) {
            return;
        }
    }
#endif
    for (long cpu = 0; cpu < ncpu; cpu++) {
        mask_set(allowed, cpu);
    }
}

// SPARKNET_ROCE_PROXY_CPU: unset, empty or "none" leaves the proxy thread to
// the scheduler; a CPU number or comma-separated list/range (e.g. "19" or
// "5-9,15-19") pins it to those cores; "big" confines it to the performance-core
// cluster intersected with sched_getaffinity (every core whose sysfs
// cpufreq/cpuinfo_max_freq or cpu_capacity lies above the host midpoint: on
// GB10, the ten Cortex-X925 cores at 3.9 GHz / capacity 997..1024 vs. the ten
// Cortex-A725 cores at 2.808 GHz / capacity 718..731); "fast", "auto" or
// "dedicated" pins it to the highest-numbered performance core in
// sched_getaffinity (CPU 19 on GB10) so the polling thread owns a dedicated
// Cortex-X925 core without migrating across worker cores. Fills the mask and
// returns the number of CPUs selected (0 = unpinned), or -1 with err set.
static atomic_uint_least64_t g_claimed_fast_cpus[ROCE_CPU_WORDS];

static long claim_distinct_fast_cpu(const uint64_t *candidates, long ncpu,
                                    long fallback_cpu, int *claimed_plus1) {
    if (claimed_plus1 != NULL) {
        *claimed_plus1 = 0;
    }
    for (long cpu = ncpu - 1; cpu >= 0; cpu--) {
        if (!mask_test(candidates, cpu)) {
            continue;
        }
        uint64_t bit = 1ull << (cpu & 63);
        uint64_t prev = atomic_fetch_or_explicit(
            &g_claimed_fast_cpus[cpu >> 6], bit, memory_order_acq_rel);
        if ((prev & bit) == 0ull) {
            if (claimed_plus1 != NULL) {
                *claimed_plus1 = (int)cpu + 1;
            }
            return cpu;
        }
    }
    return fallback_cpu;
}

static void release_claimed_fast_cpu(int claimed_plus1) {
    if (claimed_plus1 <= 0) {
        return;
    }
    long cpu = (long)(claimed_plus1 - 1);
    if (cpu >= 0 && cpu < ROCE_CPU_WORDS * 64) {
        uint64_t bit = 1ull << (cpu & 63);
        atomic_fetch_and_explicit(
            &g_claimed_fast_cpus[cpu >> 6], ~bit, memory_order_release);
    }
}

static int resolve_proxy_cpus_claimed(const char *value, uint64_t *mask,
                                      int *claimed_plus1, char *err, size_t err_len) {
    memset(mask, 0, ROCE_CPU_WORDS * sizeof(uint64_t));
    if (claimed_plus1 != NULL) {
        *claimed_plus1 = 0;
    }
    if (value == NULL || value[0] == '\0' || strcmp(value, "none") == 0) {
        return 0;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpu > CPU_SETSIZE) {
        ncpu = CPU_SETSIZE;
    }
    int want_single_fast = (
        strcmp(value, "fast") == 0 ||
        strcmp(value, "auto") == 0 ||
        strcmp(value, "dedicated") == 0
    );
    if (strcmp(value, "big") == 0 || want_single_fast) {
        long best = -1, worst = -1;
        for (long cpu = 0; cpu < ncpu; cpu++) {
            long score = cpu_perf_score(cpu);
            if (score < 0) {
                continue;
            }
            if (score > best) {
                best = score;
            }
            if (worst < 0 || score < worst) {
                worst = score;
            }
        }
        if (best < 0) {
            snprintf(err, err_len,
                     "SPARKNET_ROCE_PROXY_CPU=%s: no cpuinfo_max_freq or cpu_capacity under /sys/devices/system/cpu",
                     value);
            return -1;
        }
        uint64_t allowed[ROCE_CPU_WORDS];
        get_allowed_cpu_mask(allowed, ncpu);
        long threshold = (best + worst) / 2;
        int count = 0;
        long last_fast = -1;
        for (long cpu = 0; cpu < ncpu; cpu++) {
            if (!mask_test(allowed, cpu)) {
                continue;
            }
            long score = cpu_perf_score(cpu);
            if (score >= 0 && (best == worst || score > threshold)) {
                mask_set(mask, cpu);
                last_fast = cpu;
                count++;
            }
        }
        if (count == 0) {
            for (long cpu = 0; cpu < ncpu; cpu++) {
                if (!mask_test(allowed, cpu)) {
                    continue;
                }
                if (cpu_perf_score(cpu) >= 0) {
                    mask_set(mask, cpu);
                    last_fast = cpu;
                    count++;
                }
            }
        }
        if (want_single_fast && last_fast >= 0) {
            long picked = (claimed_plus1 != NULL)
                ? claim_distinct_fast_cpu(mask, ncpu, last_fast, claimed_plus1)
                : last_fast;
            memset(mask, 0, ROCE_CPU_WORDS * sizeof(uint64_t));
            mask_set(mask, picked);
            return 1;
        }
        return count;
    }
    const char *p = value;
    int count = 0;
    while (*p != '\0') {
        char *end = NULL;
        long start = strtol(p, &end, 10);
        if (end == p || start < 0 || start >= ncpu) {
            snprintf(err, err_len,
                     "SPARKNET_ROCE_PROXY_CPU must be none, big, fast, auto, dedicated or CPU number/range below %ld",
                     ncpu);
            return -1;
        }
        long stop = start;
        p = end;
        if (*p == '-') {
            p++;
            stop = strtol(p, &end, 10);
            if (end == p || stop < start || stop >= ncpu) {
                snprintf(err, err_len,
                         "SPARKNET_ROCE_PROXY_CPU must be none, big, fast, auto, dedicated or CPU number/range below %ld",
                         ncpu);
                return -1;
            }
            p = end;
        }
        for (long cpu = start; cpu <= stop; cpu++) {
            if (!mask_test(mask, cpu)) {
                mask_set(mask, cpu);
                count++;
            }
        }
        if (*p == ',') {
            p++;
            if (*p == '\0') {
                snprintf(err, err_len,
                         "SPARKNET_ROCE_PROXY_CPU must be none, big, fast, auto, dedicated or CPU number/range below %ld",
                         ncpu);
                return -1;
            }
        } else if (*p != '\0') {
            snprintf(err, err_len,
                     "SPARKNET_ROCE_PROXY_CPU must be none, big, fast, auto, dedicated or CPU number/range below %ld",
                     ncpu);
            return -1;
        }
    }
    return count;
}

static inline int resolve_proxy_cpus(const char *value, uint64_t *mask, char *err, size_t err_len) {
    return resolve_proxy_cpus_claimed(value, mask, NULL, err, err_len);
}

static uint8_t configured_qp_timeout(void) {
    const char *raw = getenv("SPARKNET_ROCE_QP_TIMEOUT");
    if (raw == NULL || raw[0] == '\0') {
        return 14;
    }
    char *end = NULL;
    errno = 0;
    long val = strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || val < 1 || val > 31) {
        return 14;
    }
    return (uint8_t)val;
}

#ifdef __linux__
static void apply_proxy_rt_prio(void) {
    const char *raw = getenv("SPARKNET_ROCE_PROXY_RT_PRIO");
    if (raw == NULL || raw[0] == '\0') {
        return;
    }
    char *end = NULL;
    errno = 0;
    long prio = strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || prio < 1 || prio > 99) {
        return;
    }
    struct sched_param sp;
    memset(&sp, 0, sizeof(sp));
    sp.sched_priority = (int)prio;
    (void)pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
}
#endif

// Name the proxy thread and apply the requested placement from inside it.
static int place_proxy_thread(roce_ctx_t *c) {
#ifdef __linux__
    pthread_setname_np(pthread_self(), "sparknet-proxy");
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    if (c->proxy_cpu_count > 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (long cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (mask_test(c->proxy_cpu_mask, cpu)) {
                CPU_SET(cpu, &set);
            }
        }
        int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        if (rc != 0) {
            set_err(c, "pthread_setaffinity_np", rc);
            return -1;
        }
    }
    apply_proxy_rt_prio();
    int cpu = sched_getcpu();
    c->proxy_cpu_observed_plus1 = cpu >= 0 ? cpu + 1 : 0;
#else
    (void)c;
#endif
    return 0;
}

int roce_layout(int world, uint64_t slot_bytes, uint64_t *out) {
    // out = {recv_off, flag_off, send_off, ctrl_off, total_bytes, flag_stride, slots}
    if (world < 2 || world > ROCE_MAX_PEERS || slot_bytes == 0 || (slot_bytes % 4096) != 0) {
        return -1;
    }
    // Reject a layout whose arithmetic would wrap; the caller sizes slots from
    // configuration, so a wrapped region must fail here rather than at the NIC.
    uint64_t recv_bytes, flag_bytes, send_bytes, send_off, ctrl_off, total;
    if (slot_bytes > ((uint64_t)1 << 40) ||
        __builtin_mul_overflow((uint64_t)world * ROCE_SLOTS, slot_bytes, &recv_bytes) ||
        __builtin_mul_overflow(
            (uint64_t)world * ROCE_SLOTS * ROCE_MAX_STRIPES,
            (uint64_t)ROCE_FLAG_STRIDE,
            &flag_bytes) ||
        __builtin_mul_overflow((uint64_t)ROCE_SLOTS, slot_bytes, &send_bytes) ||
        __builtin_add_overflow(recv_bytes, flag_bytes, &send_off) ||
        __builtin_add_overflow(send_off, send_bytes, &ctrl_off) ||
        __builtin_add_overflow(ctrl_off, (uint64_t)ROCE_FLAG_STRIDE, &total)) {
        return -1;
    }
    uint64_t recv_off = 0;
    uint64_t flag_off = recv_off + recv_bytes;
    out[0] = recv_off;
    out[1] = flag_off;
    out[2] = send_off;
    out[3] = ctrl_off;
    out[4] = total;
    out[5] = ROCE_FLAG_STRIDE;
    out[6] = ROCE_SLOTS;
    return 0;
}

uint64_t roce_blob_bytes(void) { return sizeof(roce_blob_t); }

// Modes: 0 direct, 1 CPU relay, 2 NIC-forwarded mesh. Only mode 1 omits opposite QPs.
static int adjacent(int world, int rank, int peer, int ring4) {
    return peer != rank && (ring4 != 1 || peer == (rank + 1) % world ||
                            peer == (rank + world - 1) % world);
}

// The source GID of HCA h: the single IPv4 RoCE v2 entry of its port's GID
// table whose address lies in network/prefix (host byte order; prefix 0 takes
// any IPv4 address). This is NCCL's own scan with NCCL_IB_GID_INDEX unset
// (NCCL_IB_ADDR_FAMILY=AF_INET, NCCL_IB_ROCE_VERSION_NUM=2, the subnet as
// NCCL_IB_ADDR_RANGE), made strict: no entry or more than one is an error that
// names the device. The kernel files a re-added address in the lowest free
// slot, so a link flap while RDMA resources still hold the old entry moves the
// GID (3 to 4 on the Spark ring); the scan finds it wherever it is.
static int select_gid_into(roce_hca_t *hca, char *err, size_t err_len,
                           const char *name, int slots,
                           uint32_t network, int prefix) {
    uint32_t mask = prefix == 0 ? 0 : 0xffffffffu << (32 - prefix);
    char subnet[24];
    snprintf(subnet, sizeof(subnet), "%u.%u.%u.%u/%d", network >> 24, (network >> 16) & 255u,
             (network >> 8) & 255u, network & 255u, prefix);
    char found[64] = "";
    int count = 0;
    for (int i = 0; i < slots; i++) {
        struct ibv_gid_entry entry;
        int rc = ibv_query_gid_ex(hca->ctx, ROCE_PORT, (uint32_t)i, &entry, 0);
        if (rc == ENODATA) {
            continue;  // an empty slot
        }
        if (rc != 0) {
            snprintf(err, err_len, "ibv_query_gid_ex(%s, index %d): %s", name, i, strerror(rc));
            return -1;
        }
        const uint8_t *raw = entry.gid.raw;
        static const uint8_t v4_mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
        if (entry.gid_type != IBV_GID_TYPE_ROCE_V2 || memcmp(raw, v4_mapped, sizeof(v4_mapped)) != 0) {
            continue;
        }
        uint32_t address = (uint32_t)raw[12] << 24 | (uint32_t)raw[13] << 16 | (uint32_t)raw[14] << 8 | raw[15];
        if ((address & mask) != (network & mask)) {
            continue;
        }
        if (count++ == 0) {
            hca->gid = entry.gid;
            hca->gid_index = i;
        }
        size_t used = strlen(found);
        snprintf(found + used, sizeof(found) - used, "%s%d", used ? ", " : "", i);
    }
    if (count == 1) {
        return 0;
    }
    if (count == 0) {
        snprintf(err, err_len, "RDMA device %s has no IPv4 RoCE v2 GID in %s (%d slots scanned)",
                 name, subnet, slots);
    } else {
        snprintf(err, err_len,
                 "RDMA device %s has %d IPv4 RoCE v2 GIDs in %s (indices %s); its port needs one address there",
                 name, count, subnet, found);
    }
    return -1;
}

static int select_gid(roce_ctx_t *c, int h, const char *name, int slots,
                      uint32_t network, int prefix) {
    return select_gid_into(&c->hca[h], c->err, sizeof(c->err), name, slots, network, prefix);
}

static int open_hca(roce_ctx_t *c, int h, const char *name, uint32_t gid_network, int gid_prefix) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (list == NULL) {
        set_err(c, "ibv_get_device_list", errno);
        return -1;
    }
    struct ibv_device *dev = NULL;
    for (int i = 0; i < num; i++) {
        if (strcmp(ibv_get_device_name(list[i]), name) == 0) {
            dev = list[i];
            break;
        }
    }
    if (dev == NULL) {
        ibv_free_device_list(list);
        snprintf(c->err, sizeof(c->err), "RDMA device %s not found", name);
        return -1;
    }
    roce_hca_t *hca = &c->hca[h];
    hca->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (hca->ctx == NULL) {
        set_err(c, "ibv_open_device", errno);
        return -1;
    }
    struct ibv_port_attr port;
    if (ibv_query_port(hca->ctx, ROCE_PORT, &port) != 0) {
        set_err(c, "ibv_query_port", errno);
        return -1;
    }
    if (port.state != IBV_PORT_ACTIVE) {
        snprintf(c->err, sizeof(c->err), "RDMA device %s port %d is not active", name, ROCE_PORT);
        return -1;
    }
    hca->lid = port.lid;
    hca->mtu = port.active_mtu;
    if (select_gid(c, h, name, port.gid_tbl_len, gid_network, gid_prefix) != 0) {
        return -1;
    }
    hca->pd = ibv_alloc_pd(hca->ctx);
    if (hca->pd == NULL) {
        set_err(c, "ibv_alloc_pd", errno);
        return -1;
    }
    hca->mr = ibv_reg_mr(hca->pd, c->region, c->region_bytes,
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (hca->mr == NULL) {
        set_err(c, "ibv_reg_mr(pinned region)", errno);
        return -1;
    }
    hca->cq = ibv_create_cq(hca->ctx, ROCE_SEND_DEPTH * ROCE_MAX_PEERS, NULL, NULL, 0);
    if (hca->cq == NULL) {
        set_err(c, "ibv_create_cq", errno);
        return -1;
    }
    hca->max_inline_data = ROCE_MAX_INLINE_DATA;
    for (int p = 0; p < c->world; p++) {
        if (!adjacent(c->world, c->rank, p, c->ring4)) {
            continue;
        }
        struct ibv_qp_init_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.send_cq = hca->cq;
        attr.recv_cq = hca->cq;
        attr.qp_type = IBV_QPT_RC;
        attr.cap.max_send_wr = ROCE_SEND_DEPTH;
        attr.cap.max_recv_wr = 1;
        attr.cap.max_send_sge = 1;
        attr.cap.max_recv_sge = 1;
        attr.cap.max_inline_data = ROCE_MAX_INLINE_DATA;
        hca->qp[p] = ibv_create_qp(hca->pd, &attr);
        if (hca->qp[p] == NULL) {
            set_err(c, "ibv_create_qp", errno);
            return -1;
        }
        if ((uint32_t)attr.cap.max_inline_data < hca->max_inline_data) {
            hca->max_inline_data = (uint32_t)attr.cap.max_inline_data;
        }
        struct ibv_qp_attr init;
        memset(&init, 0, sizeof(init));
        init.qp_state = IBV_QPS_INIT;
        init.pkey_index = 0;
        init.port_num = ROCE_PORT;
        init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        int rc = ibv_modify_qp(hca->qp[p], &init,
                               IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (rc != 0) {
            set_err(c, "ibv_modify_qp(INIT)", rc);
            return -1;
        }
    }
    return 0;
}

static int peer_width(int world, int rank, int peer, int stripes) {
    return stripes == 4 && peer != (rank + 2) % world ? 2 : stripes;
}

// gid_network/gid_prefix: each HCA's IPv4 subnet (host byte order), in which
// select_gid finds its source GID.
roce_ctx_t *roce_create(int world, int rank, const char *const *hca_names, int n_hca,
                        const int *route_hca, int n_stripes,
                        const uint32_t *gid_network, const int *gid_prefix,
                        int traffic_class, int ring4,
                        void *region, uint64_t region_bytes,
                        uint64_t slot_bytes, char *err, uint64_t err_len) {
    uint64_t layout[7];
    if (roce_layout(world, slot_bytes, layout) != 0 || layout[4] > region_bytes ||
        rank < 0 || rank >= world || n_hca < 1 || n_hca > ROCE_MAX_LOCAL_HCAS ||
        n_stripes < 1 || n_stripes > ROCE_MAX_STRIPES || route_hca == NULL ||
        gid_network == NULL || gid_prefix == NULL ||
        traffic_class < 0 || traffic_class > 255 ||
        (ring4 < 0 || ring4 > 2) || (ring4 && world != 4) ||
        (n_stripes > 2 && (n_stripes != 4 || ring4 != 2 || n_hca != 4))) {
        snprintf(err, err_len, "invalid roce runtime geometry");
        return NULL;
    }
    for (int h = 0; h < n_hca; h++) {
        if (gid_prefix[h] < 0 || gid_prefix[h] > 32) {
            snprintf(err, err_len, "invalid GID subnet prefix for HCA %d: %d", h, gid_prefix[h]);
            return NULL;
        }
    }
    for (int p = 0; p < world; p++) {
        if (!adjacent(world, rank, p, ring4)) {
            for (int lane = 0; lane < n_stripes; lane++) {
                if (route_hca[p * n_stripes + lane] != -1) {
                    snprintf(err, err_len, "non-neighbour rank %d has a route", p);
                    return NULL;
                }
            }
            continue;
        }
        for (int lane = 0; lane < n_stripes; lane++) {
            int h = route_hca[p * n_stripes + lane];
            if (lane >= peer_width(world, rank, p, n_stripes)) {
                if (h != -1) {
                    snprintf(err, err_len, "unused neighbor path has a route");
                    return NULL;
                }
                continue;
            }
            if (h < 0 || h >= n_hca) {
                snprintf(err, err_len,
                         "invalid HCA route for peer %d lane %d: %d", p, lane, h);
                return NULL;
            }
            for (int prior = 0; prior < lane; prior++) {
                if (h == route_hca[p * n_stripes + prior]) {
                    snprintf(err, err_len,
                             "duplicate HCA route for peer %d: %d", p, h);
                    return NULL;
                }
            }
        }
    }
    if (n_stripes == 4) {
        unsigned used = 0;
        for (int p = 0; p < world; p++) {
            if (p == rank || p == (rank + 2) % world) continue;
            for (int lane = 0; lane < 2; lane++) {
                unsigned bit = 1u << route_hca[p * n_stripes + lane];
                if (used & bit) {
                    snprintf(err, err_len, "neighbor paths must cover four distinct HCAs");
                    return NULL;
                }
                used |= bit;
            }
        }
    }
    roce_ctx_t *c = calloc(1, sizeof(*c));
    if (c == NULL) {
        snprintf(err, err_len, "out of memory");
        return NULL;
    }
    const char *rotate = getenv("SPARKNET_ROCE_MESH_ROTATE");
    if (rotate && strcmp(rotate, "0") && strcmp(rotate, "1")) {
        snprintf(err, err_len, "SPARKNET_ROCE_MESH_ROTATE must be 0 or 1");
        free(c); return NULL;
    }
    c->mesh_rotate = rotate && !strcmp(rotate, "1");
    if (c->mesh_rotate && n_stripes != 4) {
        snprintf(err, err_len, "rotating posts require four mesh paths");
        free(c); return NULL;
    }
    c->proxy_cpu_count = resolve_proxy_cpus_claimed(
        getenv("SPARKNET_ROCE_PROXY_CPU"), c->proxy_cpu_mask,
        &c->claimed_fast_cpu_plus1, err, err_len);
    if (c->proxy_cpu_count < 0) {
        release_claimed_fast_cpu(c->claimed_fast_cpu_plus1);
        free(c); return NULL;
    }
#ifndef __linux__
    if (c->proxy_cpu_count > 0) {
        snprintf(err, err_len, "SPARKNET_ROCE_PROXY_CPU: thread pinning is only supported on Linux");
        release_claimed_fast_cpu(c->claimed_fast_cpu_plus1);
        free(c); return NULL;
    }
#endif
    c->world = world;
    c->rank = rank;
    c->ring4 = ring4;
    c->n_hca = n_hca;
    c->n_stripes = n_stripes;
    c->traffic_class = traffic_class;
    c->region = region;
    c->region_bytes = region_bytes;
    c->slot_bytes = slot_bytes;
    c->recv_off = layout[0];
    c->flag_off = layout[1];
    c->send_off = layout[2];
    c->ctrl_off = layout[3];
    for (int p = 0; p < world; p++) {
        for (int lane = 0; lane < n_stripes; lane++) {
            c->route_hca[p][lane] = (uint8_t)route_hca[p * n_stripes + lane];
        }
    }
    for (int h = 0; h < n_hca; h++) {
        if (open_hca(c, h, hca_names[h], gid_network[h], gid_prefix[h]) != 0) {
            snprintf(err, err_len, "%s", c->err);
            roce_destroy(c);
            return NULL;
        }
    }
    return c;
}

int roce_local_blob(roce_ctx_t *c, void *out, uint64_t out_len) {
    if (out_len < sizeof(roce_blob_t)) {
        return -1;
    }
    roce_blob_t blob;
    memset(&blob, 0, sizeof(blob));
    blob.abi = ROCE_ABI_VERSION;
    blob.world = c->world;
    blob.rank = c->rank;
    blob.ring4 = c->ring4;
    blob.mesh_rotate = c->mesh_rotate;
    blob.slot_bytes = c->slot_bytes;
    blob.region_addr = (uint64_t)(uintptr_t)c->region;
    blob.n_hca = (uint8_t)c->n_hca;
    blob.n_stripes = (uint8_t)c->n_stripes;
    memcpy(blob.route_hca, c->route_hca, sizeof(blob.route_hca));
    for (int h = 0; h < c->n_hca; h++) {
        blob.rkey[h] = c->hca[h].mr->rkey;
        blob.lid[h] = c->hca[h].lid;
        blob.mtu[h] = (uint32_t)c->hca[h].mtu;
        memcpy(blob.gid[h], c->hca[h].gid.raw, 16);
        for (int p = 0; p < c->world; p++) {
            blob.qp_num[h][p] = c->hca[h].qp[p] ? c->hca[h].qp[p]->qp_num : 0;
        }
    }
    memcpy(out, &blob, sizeof(blob));
    return 0;
}

static int connect_qp(roce_ctx_t *c, int local_h, int remote_h, int p,
                      const roce_blob_t *peer) {
    roce_hca_t *hca = &c->hca[local_h];
    struct ibv_qp_attr rtr;
    memset(&rtr, 0, sizeof(rtr));
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = (enum ibv_mtu)(peer->mtu[remote_h] < (uint32_t)hca->mtu
                                      ? peer->mtu[remote_h]
                                      : (uint32_t)hca->mtu);
    rtr.dest_qp_num = peer->qp_num[remote_h][c->rank];
    rtr.rq_psn = 0;
    rtr.max_dest_rd_atomic = 1;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.is_global = 1;
    rtr.ah_attr.dlid = peer->lid[remote_h];
    rtr.ah_attr.sl = 0;
    rtr.ah_attr.src_path_bits = 0;
    rtr.ah_attr.port_num = ROCE_PORT;
    memcpy(rtr.ah_attr.grh.dgid.raw, peer->gid[remote_h], 16);
    rtr.ah_attr.grh.sgid_index = (uint8_t)hca->gid_index;
    rtr.ah_attr.grh.hop_limit = 64;
    rtr.ah_attr.grh.traffic_class = (uint8_t)c->traffic_class;
    // mlx5 maps flow label 16383 to UDP source 65535. The host fabric
    // marks only this reserved source port for intermediate NIC forwarding.
    rtr.ah_attr.grh.flow_label =
        (c->ring4 == 2 && p == (c->rank + 2) % 4) ? 16383 : 0;
    int rc = ibv_modify_qp(hca->qp[p], &rtr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) {
        set_err(c, "ibv_modify_qp(RTR)", rc);
        return -1;
    }
    struct ibv_qp_attr rts;
    memset(&rts, 0, sizeof(rts));
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = configured_qp_timeout();
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = 0;
    rts.max_rd_atomic = 1;
    rc = ibv_modify_qp(hca->qp[p], &rts,
                       IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        set_err(c, "ibv_modify_qp(RTS)", rc);
        return -1;
    }
    return 0;
}

int roce_connect(roce_ctx_t *c, const void *blobs, uint64_t blobs_len) {
    if (blobs_len < sizeof(roce_blob_t) * (uint64_t)c->world) {
        snprintf(c->err, sizeof(c->err), "peer blob buffer too small");
        return -1;
    }
    const roce_blob_t *all = (const roce_blob_t *)blobs;
    // Validate every record before connecting anything, including the opposite
    // rank whose QP is deliberately absent. Mixed modes cannot silently hang.
    for (int p = 0; p < c->world; p++) {
        if (all[p].abi != ROCE_ABI_VERSION || all[p].world != (uint32_t)c->world ||
            all[p].rank != (uint32_t)p || all[p].ring4 != (uint32_t)c->ring4 ||
            all[p].slot_bytes != c->slot_bytes ||
            all[p].n_hca < 1 || all[p].n_hca > ROCE_MAX_LOCAL_HCAS ||
            all[p].n_stripes != c->n_stripes ||
            all[p].mesh_rotate != (uint32_t)c->mesh_rotate) {
            snprintf(c->err, sizeof(c->err), "rank %d published incompatible transport geometry", p);
            return -1;
        }
        for (int q = 0; q < c->world; q++) {
            for (int lane = 0; lane < c->n_stripes; lane++) {
                unsigned h = all[p].route_hca[q][lane];
                if ((adjacent(c->world, p, q, c->ring4) &&
                     lane < peer_width(c->world, p, q, c->n_stripes))
                        ? (h >= all[p].n_hca || !all[p].qp_num[h][q])
                        : h != UINT8_MAX) {
                    snprintf(c->err, sizeof(c->err), "rank %d published invalid route to %d", p, q);
                    return -1;
                }
            }
        }
    }
    for (int p = 0; p < c->world; p++) {
        if (!adjacent(c->world, c->rank, p, c->ring4)) continue;
        c->peer_addr[p] = all[p].region_addr;
        for (int lane = 0; lane < peer_width(c->world, c->rank, p, c->n_stripes); lane++) {
            int local_h = c->route_hca[p][lane];
            int remote_h = all[p].route_hca[c->rank][lane];
            if (remote_h < 0 || remote_h >= all[p].n_hca) {
                snprintf(c->err, sizeof(c->err),
                         "rank %d published invalid HCA route for lane %d", p, lane);
                return -1;
            }
            c->peer_rkey[lane][p] = all[p].rkey[remote_h];
            if (connect_qp(c, local_h, remote_h, p, &all[p]) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static int drain_cq(roce_ctx_t *c, int h) {
    struct ibv_wc wc[32];
    int n = ibv_poll_cq(c->hca[h].cq, 32, wc);
    if (n < 0) {
        set_err(c, "ibv_poll_cq", errno);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            snprintf(c->err, sizeof(c->err),
                     "RDMA write to rank %u failed: %s (vendor_err 0x%x, seq %u)",
                     (unsigned)wc[i].wr_id, ibv_wc_status_str(wc[i].status),
                     wc[i].vendor_err, c->last_seq);
            return -1;
        }
        c->hca[h].outstanding[wc[i].wr_id] -= 1;
        c->hca[h].writes_completed += 1;
        c->writes_completed += 1;
    }
    return 0;
}

// Ring relays have two independently ordered fragments per physical lane.
// Neighbours publish one flag per lane; the opposite rank waits for both halves.
static int flag_lanes(const roce_ctx_t *c) {
    return c->n_stripes * (c->ring4 == 1 ? 2 : 1);
}

static int post_fragment(roce_ctx_t *c, uint32_t seq,
                         int origin, int p, uint8_t *send, int lane,
                         uint64_t byte_offset, uint32_t stripe_bytes, int flag_lane) {
    uint32_t slot = seq & 1u;
    uint32_t seq_copy = seq;
    {
        int h = c->route_hca[p][lane];
        roce_hca_t *hca = &c->hca[h];
        // Two work requests per stripe; keep the queue at most a quarter
        // full so a provider that needs extra entries can never fail a post.
        while (hca->outstanding[p] >= ROCE_SEND_DEPTH / 4) {
            if (drain_cq(c, h) != 0) {
                return -1;
            }
            // A peer that stopped acknowledging keeps the QP retrying for
            // a long time; honour a stop request instead of blocking
            // roce_stop (and so teardown) behind it.
            if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
                snprintf(c->err, sizeof(c->err),
                         "RoCE proxy stopped with %u writes outstanding to rank %d",
                         hca->outstanding[p], p);
                return -1;
            }
        }
        uint64_t remote = c->peer_addr[p];
        struct ibv_sge flag_sge = {
            .addr = (uint64_t)(uintptr_t)&seq_copy,
            .length = 4,
            .lkey = 0,
        };
        struct ibv_send_wr flag_wr;
        memset(&flag_wr, 0, sizeof(flag_wr));
        flag_wr.wr_id = (uint64_t)p;
        flag_wr.sg_list = &flag_sge;
        flag_wr.num_sge = 1;
        flag_wr.opcode = IBV_WR_RDMA_WRITE;
        flag_wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        flag_wr.wr.rdma.remote_addr =
            remote + c->flag_off +
            (((uint64_t)origin * ROCE_SLOTS + slot) * (uint64_t)flag_lanes(c) +
             (uint64_t)flag_lane) * ROCE_FLAG_STRIDE;
        flag_wr.wr.rdma.rkey = c->peer_rkey[lane][p];

        struct ibv_send_wr data_wr;
        struct ibv_sge data_sge;
        struct ibv_send_wr *first_wr = &flag_wr;
        if (stripe_bytes != 0) {
            data_sge = (struct ibv_sge){
                .addr = (uint64_t)(uintptr_t)(send + byte_offset),
                .length = stripe_bytes,
                .lkey = hca->mr->lkey,
            };
            memset(&data_wr, 0, sizeof(data_wr));
            data_wr.wr_id = (uint64_t)p;
            data_wr.next = &flag_wr;
            data_wr.sg_list = &data_sge;
            data_wr.num_sge = 1;
            data_wr.opcode = IBV_WR_RDMA_WRITE;
            if (stripe_bytes <= hca->max_inline_data) {
                data_wr.send_flags = IBV_SEND_INLINE;
            }
            data_wr.wr.rdma.remote_addr =
                remote + c->recv_off +
                ((uint64_t)origin * ROCE_SLOTS + slot) * c->slot_bytes +
                byte_offset;
            data_wr.wr.rdma.rkey = c->peer_rkey[lane][p];
            first_wr = &data_wr;
        }
        struct ibv_send_wr *bad = NULL;
        int rc = ibv_post_send(hca->qp[p], first_wr, &bad);
        if (rc != 0) {
            set_err(c, "ibv_post_send", rc);
            return -1;
        }
        hca->outstanding[p] += 1;
        hca->bytes_posted += stripe_bytes;
    }
    return 0;
}

static void stripe_range(uint32_t nbytes, int width, int lane,
                         uint32_t *offset, uint32_t *packs) {
    uint32_t total = nbytes / 16, remainder = total % (uint32_t)width;
    *offset = (uint32_t)lane * (total / (uint32_t)width) +
        ((uint32_t)lane < remainder ? (uint32_t)lane : remainder);
    *packs = total / (uint32_t)width + ((uint32_t)lane < remainder);
}

static int post_path(roce_ctx_t *c, uint32_t seq, uint32_t nbytes,
                     int origin, int p, uint8_t *send, int lane) {
    int width = peer_width(c->world, c->rank, p, c->n_stripes);
    int slice = c->ring4 ? lane : (int)(((uint32_t)lane + seq + (uint32_t)origin + (uint32_t)p) % (uint32_t)width);
    uint32_t offset, packs;
    stripe_range(nbytes, width, slice, &offset, &packs);
    return post_fragment(c, seq, origin, p, send, lane,
                         (uint64_t)offset * 16, packs * 16, lane);
}

static int post_peer(roce_ctx_t *c, uint32_t seq, uint32_t nbytes,
                     int origin, int p, uint8_t *send) {
    int width = peer_width(c->world, c->rank, p, c->n_stripes);
    for (int i = 0; i < width; i++) {
        int lane = (int)(((uint32_t)i + seq + (uint32_t)origin + (uint32_t)p) % (uint32_t)width);
        if (post_path(c, seq, nbytes, origin, p, send, lane) != 0) return -1;
    }
    return 0;
}

static int relay_both_directions_mode(roce_ctx_t *c, uint32_t seq, uint32_t nbytes,
                                      int exchange, int single_lane) {
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
    // The same timeout as the kernels' waits (microseconds, host-set): a relay
    // waits for the same peers, so it may wait as long and no longer.
    const int64_t limit_ns = 1000LL * (int64_t)__atomic_load_n(&ctrl[ROCE_CTRL_TIMEOUT_WORD], __ATOMIC_RELAXED);
    const int active_stripes = single_lane ? 1 : c->n_stripes;
    unsigned pending = (1u << (2 * active_stripes)) - 1u;
    for (unsigned spins = 0;; spins++) {
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err), "relay stopped at seq %u: the runtime is closing", seq);
            return -1;
        }
        uint32_t failed = __atomic_load_n(&ctrl[2], __ATOMIC_ACQUIRE);
        if (failed != 0) {
            snprintf(c->err, sizeof(c->err),
                     "relay stopped at seq %u: this rank's collective at seq %u timed out", seq, failed);
            return -1;
        }
        // Do not wait for one direction before progressing the other. Each
        // fragment can forward as soon as its own first-hop lane has arrived.
        for (int fragment = 0; fragment < 2 * active_stripes; fragment++) {
            unsigned bit = 1u << fragment;
            if (!(pending & bit)) continue;
            int direction = fragment % 2, lane = fragment / 2;
            int prev = (c->rank + c->world - 1) % c->world;
            int next = (c->rank + 1) % c->world;
            int origin = direction == 0 ? prev : next;
            int destination = direction == 0 ? next : prev;
            int stage_slot = exchange ? c->rank : origin;
            int stage_lane = exchange ? fragment : lane;
            uint32_t *flag = (uint32_t *)(c->region + c->flag_off +
                (((size_t)stage_slot * ROCE_SLOTS + (seq & 1u)) * flag_lanes(c) + stage_lane) * ROCE_FLAG_STRIDE);
            uint32_t observed = __atomic_load_n(flag, __ATOMIC_ACQUIRE);
            if ((int32_t)(observed - seq) > 0) {
                snprintf(c->err, sizeof(c->err), "relay slot overwritten: rank %d seq %u saw %u", origin, seq, observed);
                return -1;
            }
            if (observed != seq) continue;
            // Match rdma-core's device-to-CPU barrier after observing ordered
            // DMA flags; normal C acquire alone need not include the NIC domain.
#if defined(__aarch64__)
            __asm__ volatile("dmb oshld" ::: "memory");
#elif defined(__x86_64__)
            __asm__ volatile("lfence" ::: "memory");
#else
            __sync_synchronize();
#endif
            uint32_t offset, packs;
            stripe_range(nbytes, active_stripes, lane, &offset, &packs);
            // Split each physical stripe into disjoint 16-byte packs. Rotate
            // the odd pack across epochs and lanes instead of biasing one path.
            uint32_t first = (packs + ((seq + (uint32_t)lane) & 1u)) / 2;
            if (direction == 0) packs = first;
            else { offset += first; packs -= first; }
            uint8_t *received = c->region + c->recv_off +
                ((size_t)stage_slot * ROCE_SLOTS + (seq & 1u)) * c->slot_bytes;
            // Preserve the original source's slot. Its N+2 cannot begin until
            // the opposite GPU has consumed BOTH fragments of N. Zero-length
            // fragments still publish a flag, including the 16-byte case.
            if (post_fragment(c, seq, origin, destination, received, lane,
                              (uint64_t)offset * 16, packs * 16, fragment) != 0)
                return -1;
            pending &= ~bit;
        }
        if (!pending) return 0;
        if ((spins & 63u) == 0) {
            for (int h = 0; h < c->n_hca; h++)
                if (drain_cq(c, h) != 0) return -1;
        }
        if ((spins & 4095u) == 0) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            if ((now.tv_sec - start.tv_sec) * 1000000000LL + now.tv_nsec - start.tv_nsec >= limit_ns) {
                snprintf(c->err, sizeof(c->err), "relay timed out after %.3f s: seq %u pending 0x%x",
                         (double)limit_ns / 1e9, seq, pending);
                return -1;
            }
        }
    }
}

static inline int relay_both_directions(roce_ctx_t *c, uint32_t seq, uint32_t nbytes) {
    return relay_both_directions_mode(c, seq, nbytes, 0, 0);
}

static int post_op(roce_ctx_t *c, uint32_t seq, uint32_t raw_nbytes) {
    int exchange = (raw_nbytes & ROCE_MODE_EXCHANGE) != 0;
    int single_lane = ((raw_nbytes & ROCE_MODE_SINGLE_LANE) != 0) && !c->mesh_rotate;
    uint32_t nbytes = raw_nbytes & ~(ROCE_MODE_EXCHANGE | ROCE_MODE_SINGLE_LANE);
    size_t required = exchange ? (size_t)c->world * (size_t)nbytes : (size_t)nbytes;
    if (nbytes == 0 || nbytes % 16 != 0 || required > c->slot_bytes) {
        snprintf(c->err, sizeof(c->err), "invalid RoCE payload size %u (slot %zu)", nbytes, c->slot_bytes);
        return -1;
    }
    uint32_t slot = seq & 1u;
    uint8_t *send = c->region + c->send_off + (size_t)slot * c->slot_bytes;
    if (c->mesh_rotate) {
        // Equal byte striping is independent of submission order. Give each
        // HCA one write before the next round; rotate first HCA and class.
        int opposite = (c->rank + 2) % c->world;
        int first = (c->rank + (int)(seq & 3u)) % c->n_hca;
        for (int round = 0; round < 2; round++) {
            int want_opposite = (round + (int)(seq & 1u)) % 2;
            for (int offset = 0; offset < c->n_hca; offset++) {
                int h = (first + offset) % c->n_hca;
                for (int p = 0; p < c->world; p++) {
                    if (p == c->rank || ((p == opposite) != want_opposite)) continue;
                    uint8_t *peer_send = send + (exchange ? (size_t)p * nbytes : 0);
                    for (int lane = 0; lane < peer_width(c->world, c->rank, p, c->n_stripes); lane++)
                        if (c->route_hca[p][lane] == h &&
                            post_path(c, seq, nbytes, c->rank, p, peer_send, lane) != 0) return -1;
                }
            }
        }
    } else {
        int active_stripes = single_lane ? 1 : c->n_stripes;
        if (c->ring4 == 1 && exchange) {
            // Post the opposite rank's two disjoint halves first so the
            // neighbours can relay hop 2 while the direct neighbour payloads
            // traverse hop 1 on the same QPs.
            int next = (c->rank + 1) % c->world;
            int prev = (c->rank + c->world - 1) % c->world;
            int opp = (c->rank + 2) % c->world;
            uint8_t *opp_send = send + (size_t)opp * nbytes;
            for (int lane = 0; lane < active_stripes; lane++) {
                uint32_t offset, packs;
                stripe_range(nbytes, active_stripes, lane, &offset, &packs);
                uint32_t first = (packs + ((seq + (uint32_t)lane) & 1u)) / 2;
                if (post_fragment(c, seq, next, next, opp_send, lane,
                                  (uint64_t)offset * 16, first * 16, 2 * lane) != 0)
                    return -1;
                if (post_fragment(c, seq, prev, prev, opp_send, lane,
                                  (uint64_t)(offset + first) * 16, (packs - first) * 16, 2 * lane + 1) != 0)
                    return -1;
            }
        }
        for (int step = 1; step < c->world; step++) {
            int p = (c->rank + step) % c->world;
            if (adjacent(c->world, c->rank, p, c->ring4)) {
                uint8_t *peer_send = send + (exchange ? (size_t)p * nbytes : 0);
                if (single_lane) {
                    if (post_fragment(c, seq, c->rank, p, peer_send, 0, 0, nbytes, 0) != 0)
                        return -1;
                } else {
                    if (post_peer(c, seq, nbytes, c->rank, p, peer_send) != 0) return -1;
                }
            }
        }
    }
    trace_mark(c, seq, TRACE_POSTED);
    if (c->ring4 == 1) {
        if (relay_both_directions_mode(c, seq, nbytes, exchange, single_lane) != 0) return -1;
        trace_mark(c, seq, TRACE_RELAYED);
    }
    c->ops_posted += 1;
    for (int h = 0; h < c->n_hca; h++) {
        if (drain_cq(c, h) != 0) {
            return -1;
        }
    }
    trace_mark(c, seq, TRACE_DRAINED);
    return 0;
}

// Process-lifetime parked-word table so roce_wake_all() never dereferences a
// destroyed context even under concurrent teardown.
// g_wake_epoch + g_parked_count form a seq_cst Peterson-style handshake so a
// roce_wake_all() that races just before the proxy stores parked=1 is never
// lost even when the GPU doorbell will not be written for milliseconds later.
static _Alignas(64) atomic_uint g_parked_words[ROCE_MAX_PROXY_SLOTS];
static _Alignas(64) atomic_uint_least64_t g_wake_epoch;
static _Alignas(64) atomic_int g_parked_count;
static _Alignas(64) atomic_int g_host_busy;
static _Alignas(64) atomic_int g_host_poll_busy;
static atomic_int g_parked_in_use[ROCE_MAX_PROXY_SLOTS];
static atomic_int g_parked_hi;
static atomic_int g_host_wake;
static atomic_int g_host_wake_env_checked;

static inline void futex_wait_private(atomic_uint *addr, uint32_t expected,
                                      const struct timespec *timeout) {
#ifdef __linux__
    syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, expected, timeout, NULL, 0);
#else
    if (atomic_load_explicit(addr, memory_order_acquire) == expected) {
        struct timespec fallback = timeout ? *timeout : (struct timespec){0, 100000};
        if (fallback.tv_sec > 0 || fallback.tv_nsec > 1000000) {
            fallback.tv_sec = 0;
            fallback.tv_nsec = 100000;
        }
        nanosleep(&fallback, NULL);
    }
#endif
}

static inline void futex_wake_private(atomic_uint *addr) {
#ifdef __linux__
    syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
#else
    (void)addr;
#endif
}

static int alloc_parked_slot(void) {
    for (int i = 0; i < ROCE_MAX_PROXY_SLOTS; i++) {
        int expected = 0;
        if (atomic_compare_exchange_strong_explicit(
                &g_parked_in_use[i], &expected, 1,
                memory_order_acq_rel, memory_order_relaxed)) {
            atomic_store_explicit(&g_parked_words[i], 0u, memory_order_release);
            int hi = atomic_load_explicit(&g_parked_hi, memory_order_relaxed);
            while (i + 1 > hi &&
                   !atomic_compare_exchange_weak_explicit(
                       &g_parked_hi, &hi, i + 1,
                       memory_order_release, memory_order_relaxed)) {
            }
            return i;
        }
    }
    return -1;
}

static void free_parked_slot(int slot) {
    if (slot >= 0 && slot < ROCE_MAX_PROXY_SLOTS) {
        atomic_store_explicit(&g_parked_words[slot], 0u, memory_order_release);
        atomic_store_explicit(&g_parked_in_use[slot], 0, memory_order_release);
    }
}

static void wake_parked_slot(int slot) {
    if (slot >= 0 && slot < ROCE_MAX_PROXY_SLOTS) {
        atomic_store_explicit(&g_parked_words[slot], 0u, memory_order_seq_cst);
        futex_wake_private(&g_parked_words[slot]);
    }
}

static void init_host_wake_env(void) {
    if (!atomic_load_explicit(&g_host_wake_env_checked, memory_order_acquire)) {
        const char *raw = getenv("SPARKNET_ROCE_HOST_WAKE");
        if (raw != NULL && raw[0] == '1' && raw[1] == '\0') {
            atomic_store_explicit(&g_host_wake, 1, memory_order_release);
        }
        atomic_store_explicit(&g_host_wake_env_checked, 1, memory_order_release);
    }
}

void roce_wake_all(void) {
    // Increment the monotonic wake epoch with seq_cst before inspecting
    // g_parked_count. Pairs with each proxy publishing parked=1 and
    // incrementing g_parked_count (seq_cst) before re-reading g_wake_epoch:
    // either the proxy observes the new epoch and aborts parking, or this
    // caller observes g_parked_count > 0 and wakes the parked slot.
    atomic_fetch_add_explicit(&g_wake_epoch, 1u, memory_order_seq_cst);
    if (__builtin_expect(
            atomic_load_explicit(&g_parked_count, memory_order_seq_cst) > 0, 0)) {
        int hi = atomic_load_explicit(&g_parked_hi, memory_order_acquire);
        for (int i = 0; i < hi; i++) {
            if (atomic_exchange_explicit(&g_parked_words[i], 0u, memory_order_seq_cst) != 0u) {
                futex_wake_private(&g_parked_words[i]);
            }
        }
    }
}

void roce_set_host_wake(int enabled) {
    atomic_store_explicit(&g_host_wake_env_checked, 1, memory_order_release);
    int prev = atomic_exchange_explicit(&g_host_wake, enabled ? 1 : 0, memory_order_seq_cst);
    if (prev && !enabled) {
        // Wake any proxy parked indefinitely so it switches to timed fallback.
        roce_wake_all();
    }
}

int roce_get_host_wake(void) {
    init_host_wake_env();
    return atomic_load_explicit(&g_host_wake, memory_order_acquire);
}

void roce_host_busy_enter(void) {
    atomic_fetch_add_explicit(&g_host_busy, 1, memory_order_seq_cst);
    roce_wake_all();
}

void roce_host_busy_exit(void) {
    int cur = atomic_load_explicit(&g_host_busy, memory_order_acquire);
    while (cur > 0 &&
           !atomic_compare_exchange_weak_explicit(
               &g_host_busy, &cur, cur - 1,
               memory_order_seq_cst, memory_order_relaxed)) {
    }
    if (cur <= 1) {
        // Start a fresh spin countdown once all GPU steps have drained.
        atomic_fetch_add_explicit(&g_wake_epoch, 1u, memory_order_seq_cst);
    }
}

void roce_host_busy_exit_cb(void *user_data) {
    (void)user_data;
    roce_host_busy_exit();
}

int roce_get_host_busy(void) {
    return atomic_load_explicit(&g_host_busy, memory_order_acquire);
}

void roce_host_poll_busy_enter(void) {
    atomic_fetch_add_explicit(&g_host_poll_busy, 1, memory_order_seq_cst);
    roce_wake_all();
}

void roce_host_poll_busy_exit(void) {
    int cur = atomic_load_explicit(&g_host_poll_busy, memory_order_acquire);
    while (cur > 0 &&
           !atomic_compare_exchange_weak_explicit(
               &g_host_poll_busy, &cur, cur - 1,
               memory_order_seq_cst, memory_order_relaxed)) {
    }
    if (cur <= 1) {
        roce_wake_all();
    }
}

void roce_host_poll_busy_exit_cb(void *user_data) {
    (void)user_data;
    roce_host_poll_busy_exit();
}

int roce_get_host_poll_busy(void) {
    return atomic_load_explicit(&g_host_poll_busy, memory_order_acquire);
}

static uint64_t configured_idle_spin_ns(void) {
    const char *raw = getenv("SPARKNET_ROCE_IDLE_SPIN_MS");
    if (raw == NULL || raw[0] == '\0') {
        return ROCE_IDLE_SPIN_DEFAULT_MS * 1000000ull;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long val = strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0') {
        return ROCE_IDLE_SPIN_DEFAULT_MS * 1000000ull;
    }
    if (val > ROCE_IDLE_SPIN_MAX_MS) {
        val = ROCE_IDLE_SPIN_MAX_MS;
    }
    return (uint64_t)val * 1000000ull;
}

static uint64_t idle_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t configured_idle_sleep_us(void) {
    const char *raw = getenv("SPARKNET_ROCE_IDLE_SLEEP_US");
    if (raw == NULL || raw[0] == '\0') {
        return ROCE_IDLE_DEEP_DEFAULT_US;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long val = strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0') {
        return ROCE_IDLE_DEEP_DEFAULT_US;
    }
    if (val > ROCE_IDLE_SLEEP_MAX_US) {
        return ROCE_IDLE_SLEEP_MAX_US;
    }
    return (uint64_t)val;
}

static int hca_has_outstanding(const roce_hca_t *hca, int world) {
    for (int p = 0; p < world; p++) {
        if (hca->outstanding[p] != 0) {
            return 1;
        }
    }
    return 0;
}

static int any_hca_outstanding(const roce_hca_t *hcas, int n_hca, int world) {
    for (int h = 0; h < n_hca; h++) {
        if (hca_has_outstanding(&hcas[h], world)) {
            return 1;
        }
    }
    return 0;
}

static void *proxy_main(void *arg) {
    roce_ctx_t *c = (roce_ctx_t *)arg;
    volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
    if (place_proxy_thread(c) != 0) {
        atomic_store(&c->failed, 1);
        return NULL;
    }
    // Spin while ops are flowing.  After ROCE_IDLE_SPINS polls without a
    // doorbell, request a short nanosleep between polls (the OS decides the
    // actual delay) so an idle runtime does not hold a core next to the
    // serving process.  The missed-doorbell catch-up below keeps the protocol
    // correct however long the thread is away.
    uint64_t idle = 0;
    uint64_t idle_since_ns = 0;
    const uint64_t max_sleep_us = configured_idle_sleep_us();
    const uint64_t idle_spin_ns = configured_idle_spin_ns();
    init_host_wake_env();
    atomic_uint *parked = (c->parked_slot >= 0) ? &g_parked_words[c->parked_slot] : NULL;
    uint64_t seen_wake_epoch = atomic_load_explicit(&g_wake_epoch, memory_order_acquire);
    while (atomic_load_explicit(&c->running, memory_order_relaxed)) {
        uint32_t seq = __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE);
        if (seq == c->last_seq) {
            idle++;
            if ((idle & 63u) == 0) {
                for (int h = 0; h < c->n_hca; h++) {
                    if (hca_has_outstanding(&c->hca[h], c->world) && drain_cq(c, h) != 0) {
                        atomic_store(&c->failed, 1);
                        return NULL;
                    }
                }
                int host_wake = atomic_load_explicit(&g_host_wake, memory_order_relaxed);
                if (max_sleep_us > 0 || host_wake) {
                    uint64_t now = idle_now_ns();
                    uint64_t cur_epoch = atomic_load_explicit(&g_wake_epoch, memory_order_acquire);
                    int spin_busy = atomic_load_explicit(&g_host_busy, memory_order_acquire) > 0;
                    int poll_busy = !spin_busy &&
                        atomic_load_explicit(&g_host_poll_busy, memory_order_acquire) > 0;
                    uint64_t threshold_ns = poll_busy
                        ? ROCE_POLL_BUSY_SPIN_NS
                        : idle_spin_ns;
                    if (cur_epoch != seen_wake_epoch || spin_busy) {
                        seen_wake_epoch = cur_epoch;
                        idle_since_ns = now;
                    } else if (idle_since_ns == 0) {
                        idle_since_ns = now;
                    } else if ((now - idle_since_ns) >= threshold_ns &&
                               !any_hca_outstanding(c->hca, c->n_hca, c->world)) {
                        if (parked != NULL) {
                            atomic_store_explicit(parked, 1u, memory_order_seq_cst);
                            atomic_fetch_add_explicit(&g_parked_count, 1, memory_order_seq_cst);
                            uint64_t recheck = atomic_load_explicit(&g_wake_epoch, memory_order_seq_cst);
                            int recheck_spin = atomic_load_explicit(&g_host_busy, memory_order_seq_cst) > 0;
                            int recheck_poll = !recheck_spin &&
                                atomic_load_explicit(&g_host_poll_busy, memory_order_seq_cst) > 0;
                            if (recheck != seen_wake_epoch ||
                                recheck_spin ||
                                __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE) != c->last_seq ||
                                !atomic_load_explicit(&c->running, memory_order_acquire)) {
                                atomic_fetch_sub_explicit(&g_parked_count, 1, memory_order_release);
                                atomic_store_explicit(parked, 0u, memory_order_release);
                                seen_wake_epoch = recheck;
                                idle_since_ns = idle_now_ns();
                                continue;
                            }
                            if (recheck_poll) {
                                struct timespec ts = {0, (long)(ROCE_POLL_BUSY_SLEEP_US * 1000ull)};
                                futex_wait_private(parked, 1u, &ts);
                            } else if (host_wake) {
                                futex_wait_private(parked, 1u, NULL);
                            } else {
                                struct timespec ts = {
                                    (time_t)(max_sleep_us / 1000000ull),
                                    (long)((max_sleep_us % 1000000ull) * 1000ull),
                                };
                                futex_wait_private(parked, 1u, &ts);
                            }
                            atomic_fetch_sub_explicit(&g_parked_count, 1, memory_order_release);
                            atomic_store_explicit(parked, 0u, memory_order_release);
                            seen_wake_epoch = atomic_load_explicit(&g_wake_epoch, memory_order_acquire);
                            idle = 0;
                            if (!recheck_poll || seen_wake_epoch != recheck) {
                                idle_since_ns = idle_now_ns();
                            }
                        } else if (max_sleep_us > 0) {
                            struct timespec nap = {
                                (time_t)(max_sleep_us / 1000000ull),
                                (long)((max_sleep_us % 1000000ull) * 1000ull),
                            };
                            nanosleep(&nap, NULL);
                        }
                    }
                }
            }
            continue;
        }
        idle = 0;
        idle_since_ns = 0;
        // The doorbell holds only the newest sequence.  Our kernel for op N
        // completes on the peers' payloads alone, so op N+1 can ring before
        // this thread has seen op N (it slept, or the scheduler moved it).
        // Peers cannot get further than one op ahead of us, so at most
        // ROCE_SLOTS doorbells are pending and every send slot is intact:
        // post each missed sequence in order using its per-slot byte count.
        uint32_t pending = seq - c->last_seq;
        if (pending > ROCE_SLOTS) {
            snprintf(c->err, sizeof(c->err),
                     "doorbell skipped %u ops (last %u, now %u)", pending, c->last_seq, seq);
            atomic_store(&c->failed, 1);
            return NULL;
        }
        for (uint32_t s = c->last_seq + 1; pending > 0; s++, pending--) {
            trace_mark(c, s, TRACE_SEEN);
            uint32_t nbytes = ctrl[4 + (s & 1u)];
            if (post_op(c, s, nbytes) != 0) {
                atomic_store(&c->failed, 1);
                return NULL;
            }
            c->last_seq = s;
        }
    }
    return NULL;
}

// Map the runtime's trace file (header, then records of record_bytes) so the
// proxy thread can fill its words of each op's record. Call before roce_start.
int roce_trace_open(roce_ctx_t *c, const char *path, uint64_t header_bytes, uint64_t records,
                    uint64_t record_bytes, uint64_t proxy_word) {
    uint64_t bytes;
    if (c->trace != NULL || atomic_load(&c->running) || records == 0 || record_bytes % 8 != 0 ||
        (proxy_word + 5) * 8 > record_bytes ||
        __builtin_mul_overflow(records, record_bytes, &bytes) ||
        __builtin_add_overflow(bytes, header_bytes, &bytes)) {
        snprintf(c->err, sizeof(c->err), "invalid trace geometry or proxy already running");
        return -1;
    }
    int fd = open(path, O_RDWR);
    if (fd < 0) {
        set_err(c, "open trace file", errno);
        return -1;
    }
    void *map = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    int saved = errno;
    close(fd);
    if (map == MAP_FAILED) {
        set_err(c, "mmap trace file", saved);
        return -1;
    }
    c->trace = (uint8_t *)map;
    c->trace_bytes = (size_t)bytes;
    c->trace_header_bytes = header_bytes;
    c->trace_records = records;
    c->trace_record_bytes = record_bytes;
    c->trace_proxy_word = proxy_word;
    return 0;
}

int roce_start(roce_ctx_t *c) {
    if (atomic_load(&c->running)) {
        return 0;
    }
    if (!c->started) {
        // A restart continues from the last posted sequence so ops that rang
        // the doorbell while the thread was stopped are still posted.
        volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
        c->last_seq = ctrl[0];
        c->started = 1;
    }
    c->parked_slot = alloc_parked_slot();
    atomic_store(&c->failed, 0);
    atomic_store(&c->running, 1);
    int rc = pthread_create(&c->thread, NULL, proxy_main, c);
    if (rc != 0) {
        atomic_store(&c->running, 0);
        free_parked_slot(c->parked_slot);
        c->parked_slot = -1;
        set_err(c, "pthread_create", rc);
        return -1;
    }
    return 0;
}

void roce_stop(roce_ctx_t *c) {
    if (atomic_exchange(&c->running, 0)) {
        wake_parked_slot(c->parked_slot);
        pthread_join(c->thread, NULL);
        free_parked_slot(c->parked_slot);
        c->parked_slot = -1;
    }
}

int roce_host_op(roce_ctx_t *c, uint32_t seq, uint32_t raw_nbytes, uint64_t timeout_us) {
    if (c == NULL || !atomic_load_explicit(&c->running, memory_order_acquire)) {
        return -1;
    }
    int single_lane = ((raw_nbytes & ROCE_MODE_SINGLE_LANE) != 0) && !c->mesh_rotate;
    uint32_t slot = seq & 1u;
    volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
    if (timeout_us > 0) {
        uint32_t clamped = timeout_us > UINT32_MAX ? UINT32_MAX : (uint32_t)timeout_us;
        __atomic_store_n(&ctrl[ROCE_CTRL_TIMEOUT_WORD], clamped, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&ctrl[1], raw_nbytes, __ATOMIC_RELAXED);
    __atomic_store_n(&ctrl[4 + slot], raw_nbytes, __ATOMIC_RELAXED);
    __atomic_store_n(&ctrl[0], seq, __ATOMIC_RELEASE);
    roce_wake_all();

    const int64_t limit_ns = timeout_us > 0 ? (int64_t)timeout_us * 1000LL : 10000000000LL;
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    const int fl = flag_lanes(c);
    const int opp = (c->rank + 2) % c->world;
    for (unsigned spins = 0;; spins++) {
        if (atomic_load_explicit(&c->failed, memory_order_acquire) ||
            !atomic_load_explicit(&c->running, memory_order_acquire)) {
            return -1;
        }
        int all_ready = 1;
        for (int p = 0; p < c->world; p++) {
            if (p == c->rank) continue;
            int lanes = single_lane
                ? ((c->ring4 == 1 && p == opp) ? 2 : 1)
                : ((c->ring4 == 1 && p == opp) ? (2 * c->n_stripes)
                                               : peer_width(c->world, c->rank, p, c->n_stripes));
            for (int l = 0; l < lanes; l++) {
                uint32_t *f = (uint32_t *)(c->region + c->flag_off +
                    (((size_t)p * ROCE_SLOTS + slot) * (size_t)fl + (size_t)l) * ROCE_FLAG_STRIDE);
                if (__atomic_load_n(f, __ATOMIC_ACQUIRE) != seq) {
                    all_ready = 0;
                    break;
                }
            }
            if (!all_ready) break;
        }
        if (all_ready) {
#if defined(__aarch64__)
            __asm__ volatile("dmb oshld" ::: "memory");
#elif defined(__x86_64__)
            __asm__ volatile("lfence" ::: "memory");
#else
            __sync_synchronize();
#endif
            return 0;
        }
        if ((spins & 4095u) == 0) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            if ((now.tv_sec - start.tv_sec) * 1000000000LL + (now.tv_nsec - start.tv_nsec) >= limit_ns) {
                __atomic_store_n(&ctrl[2], seq, __ATOMIC_RELEASE);
                snprintf(c->err, sizeof(c->err), "host collective timed out at seq %u", seq);
                return -1;
            }
        }
    }
}

int roce_failed(roce_ctx_t *c) { return atomic_load(&c->failed); }

const char *roce_error(roce_ctx_t *c) { return c->err; }

uint64_t roce_stat(roce_ctx_t *c, int which) {
    switch (which) {
    case 0:
        return c->ops_posted;
    case 1:
        return c->writes_completed;
    case 2:
        return c->last_seq;
    case 3:
        return c->n_stripes;
    case 4:
        return c->mesh_rotate;
    case 5:
        return (uint64_t)c->proxy_cpu_count;
    case 6:
        return (uint64_t)c->proxy_cpu_observed_plus1;
    default:
        return 0;
    }
}

// The CPUs the proxy thread is pinned to, in ascending order; returns how many were written.
int roce_proxy_cpus(roce_ctx_t *c, int *out, int max) {
    int n = 0;
    for (long cpu = 0; cpu < CPU_SETSIZE && n < max; cpu++) {
        if (mask_test(c->proxy_cpu_mask, cpu)) {
            out[n++] = (int)cpu;
        }
    }
    return n;
}

uint64_t roce_hca_stat(roce_ctx_t *c, int hca, int which) {
    if (hca < 0 || hca >= c->n_hca) {
        return -1;
    }
    switch (which) {
    case 0:
        return c->hca[hca].writes_completed;
    case 1:
        return c->hca[hca].bytes_posted;
    case 2:
        return (uint64_t)c->hca[hca].gid_index;
    default:
        return 0;
    }
}

void roce_destroy(roce_ctx_t *c) {
    if (c == NULL) {
        return;
    }
    roce_stop(c);
    release_claimed_fast_cpu(c->claimed_fast_cpu_plus1);
    c->claimed_fast_cpu_plus1 = 0;
    if (c->trace != NULL) {
        munmap(c->trace, c->trace_bytes);
    }
    for (int h = 0; h < ROCE_MAX_LOCAL_HCAS; h++) {
        roce_hca_t *hca = &c->hca[h];
        for (int p = 0; p < ROCE_MAX_PEERS; p++) {
            if (hca->qp[p] != NULL) {
                ibv_destroy_qp(hca->qp[p]);
            }
        }
        if (hca->cq != NULL) {
            ibv_destroy_cq(hca->cq);
        }
        if (hca->mr != NULL) {
            ibv_dereg_mr(hca->mr);
        }
        if (hca->pd != NULL) {
            ibv_dealloc_pd(hca->pd);
        }
        if (hca->ctx != NULL) {
            ibv_close_device(hca->ctx);
        }
    }
    free(c);
}

// ============================================================================
// One-shot RoCE point-to-point (PP P2P) proxy
// ============================================================================
//
// Independent per-peer directional channels with credit flow control so sender
// and receiver can run asynchronously (multi-microbatch pipeline parallelism
// and multi-chunk streaming of arbitrarily large tensors).
//
// For a process group of size `world` (2..ROCE_MAX_PEERS), each rank indexes
// its `world - 1` remote peers by `pi = peer < rank ? peer : peer - 1`.
// One pinned host region is laid out as:
//
//   recv[pi][slot]        ((world - 1) * P2P_SLOTS * slot_bytes)
//   flag[pi][slot][lane]  ((world - 1) * P2P_SLOTS * ROCE_MAX_STRIPES * FLAG_STRIDE)
//   send[pi][slot]        ((world - 1) * P2P_SLOTS * slot_bytes)
//   tx_ctrl[pi]           ((world - 1) * FLAG_STRIDE)
//                         word 0: tx_seq doorbell; words 4..7: slot_nbytes[0..3]
//   ack_ctrl[pi]          ((world - 1) * FLAG_STRIDE)
//                         word 0: rx_ack_seq doorbell (written by receiver GPU)
//   tx_ack[pi]            ((world - 1) * FLAG_STRIDE)
//                         word 0: peer's latest consumed seq (RDMA-written by peer proxy)
//   ctrl                  (FLAG_STRIDE)
//                         shared error/timeout record matching collective offsets:
//                         word 2: error_seq, word 3: error_peer, word 6: error_lane,
//                         word 7: timeout_us, word 8: waited_us, word 9: error_kind

#define ROCE_P2P_SLOTS 4
#define ROCE_P2P_ABI_VERSION 1

typedef struct {
    uint32_t abi, world, rank;
    uint64_t slot_bytes;
    uint64_t region_addr;
    uint32_t rkey[ROCE_MAX_LOCAL_HCAS];
    uint16_t lid[ROCE_MAX_LOCAL_HCAS];
    uint8_t gid[ROCE_MAX_LOCAL_HCAS][16];
    uint32_t mtu[ROCE_MAX_LOCAL_HCAS];
    uint32_t qp_num[ROCE_MAX_LOCAL_HCAS][ROCE_MAX_PEERS];
    uint8_t n_hca;
    uint8_t n_stripes;
    uint8_t route_hca[ROCE_MAX_PEERS][ROCE_MAX_STRIPES];
} roce_p2p_blob_t;

typedef struct roce_p2p_ctx_s {
    int world;
    int rank;
    int n_hca;
    int n_stripes;
    int traffic_class;
    roce_hca_t hca[ROCE_MAX_LOCAL_HCAS];
    uint8_t route_hca[ROCE_MAX_PEERS][ROCE_MAX_STRIPES];
    uint8_t *region;
    size_t region_bytes;
    size_t slot_bytes;
    size_t recv_off;
    size_t flag_off;
    size_t send_off;
    size_t tx_ctrl_off;
    size_t ack_ctrl_off;
    size_t tx_ack_off;
    size_t ctrl_off;
    int started;
    uint64_t peer_addr[ROCE_MAX_PEERS];
    uint32_t peer_rkey[ROCE_MAX_STRIPES][ROCE_MAX_PEERS];
    pthread_t thread;
    atomic_int running;
    atomic_int failed;
    int parked_slot;
    uint32_t last_tx_seq[ROCE_MAX_PEERS];
    uint32_t last_ack_seq[ROCE_MAX_PEERS];
    uint64_t sends_posted;
    uint64_t acks_posted;
    uint64_t writes_completed;
    uint64_t proxy_cpu_mask[ROCE_CPU_WORDS];
    int proxy_cpu_count;
    int proxy_cpu_observed_plus1;
    int claimed_fast_cpu_plus1;
    char err[512];
} roce_p2p_ctx_t;

void roce_p2p_destroy(roce_p2p_ctx_t *c);

static inline int p2p_peer_slot(int rank, int peer) {
    return peer < rank ? peer : peer - 1;
}

static void p2p_set_err(roce_p2p_ctx_t *c, const char *what, int e) {
    snprintf(c->err, sizeof(c->err), "%s: %s", what, e ? strerror(e) : "failed");
}

int roce_p2p_abi_version(void) { return ROCE_P2P_ABI_VERSION; }

uint64_t roce_p2p_blob_bytes(void) { return sizeof(roce_p2p_blob_t); }

int roce_p2p_layout(int world, uint64_t slot_bytes, uint64_t *out) {
    // out = {recv_off, flag_off, send_off, tx_ctrl_off, ack_ctrl_off, tx_ack_off,
    //        ctrl_off, total_bytes, flag_stride, slots}
    if (world < 2 || world > ROCE_MAX_PEERS || slot_bytes == 0 || (slot_bytes % 4096) != 0) {
        return -1;
    }
    uint64_t peers = (uint64_t)(world - 1);
    uint64_t recv_bytes, flag_bytes, send_bytes, per_peer_ctrl;
    uint64_t flag_off, send_off, tx_ctrl_off, ack_ctrl_off, tx_ack_off, ctrl_off, total;
    if (slot_bytes > ((uint64_t)1 << 40) ||
        __builtin_mul_overflow(peers * ROCE_P2P_SLOTS, slot_bytes, &recv_bytes) ||
        __builtin_mul_overflow(peers * ROCE_P2P_SLOTS * ROCE_MAX_STRIPES,
                               (uint64_t)ROCE_FLAG_STRIDE, &flag_bytes) ||
        __builtin_mul_overflow(peers * ROCE_P2P_SLOTS, slot_bytes, &send_bytes) ||
        __builtin_mul_overflow(peers, (uint64_t)ROCE_FLAG_STRIDE, &per_peer_ctrl) ||
        __builtin_add_overflow(0, recv_bytes, &flag_off) ||
        __builtin_add_overflow(flag_off, flag_bytes, &send_off) ||
        __builtin_add_overflow(send_off, send_bytes, &tx_ctrl_off) ||
        __builtin_add_overflow(tx_ctrl_off, per_peer_ctrl, &ack_ctrl_off) ||
        __builtin_add_overflow(ack_ctrl_off, per_peer_ctrl, &tx_ack_off) ||
        __builtin_add_overflow(tx_ack_off, per_peer_ctrl, &ctrl_off) ||
        __builtin_add_overflow(ctrl_off, (uint64_t)ROCE_FLAG_STRIDE, &total)) {
        return -1;
    }
    out[0] = 0;
    out[1] = flag_off;
    out[2] = send_off;
    out[3] = tx_ctrl_off;
    out[4] = ack_ctrl_off;
    out[5] = tx_ack_off;
    out[6] = ctrl_off;
    out[7] = total;
    out[8] = ROCE_FLAG_STRIDE;
    out[9] = ROCE_P2P_SLOTS;
    return 0;
}

static int p2p_open_hca(roce_p2p_ctx_t *c, int h, const char *name,
                        uint32_t gid_network, int gid_prefix) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (list == NULL) {
        p2p_set_err(c, "ibv_get_device_list", errno);
        return -1;
    }
    struct ibv_device *dev = NULL;
    for (int i = 0; i < num; i++) {
        if (strcmp(ibv_get_device_name(list[i]), name) == 0) {
            dev = list[i];
            break;
        }
    }
    if (dev == NULL) {
        ibv_free_device_list(list);
        snprintf(c->err, sizeof(c->err), "RDMA device %s not found", name);
        return -1;
    }
    roce_hca_t *hca = &c->hca[h];
    hca->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (hca->ctx == NULL) {
        p2p_set_err(c, "ibv_open_device", errno);
        return -1;
    }
    struct ibv_port_attr port;
    if (ibv_query_port(hca->ctx, ROCE_PORT, &port) != 0) {
        p2p_set_err(c, "ibv_query_port", errno);
        return -1;
    }
    if (port.state != IBV_PORT_ACTIVE) {
        snprintf(c->err, sizeof(c->err), "RDMA device %s port %d is not active", name, ROCE_PORT);
        return -1;
    }
    hca->lid = port.lid;
    hca->mtu = port.active_mtu;
    if (select_gid_into(hca, c->err, sizeof(c->err), name, port.gid_tbl_len,
                        gid_network, gid_prefix) != 0) {
        return -1;
    }
    hca->pd = ibv_alloc_pd(hca->ctx);
    if (hca->pd == NULL) {
        p2p_set_err(c, "ibv_alloc_pd", errno);
        return -1;
    }
    hca->mr = ibv_reg_mr(hca->pd, c->region, c->region_bytes,
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (hca->mr == NULL) {
        p2p_set_err(c, "ibv_reg_mr(pinned p2p region)", errno);
        return -1;
    }
    hca->cq = ibv_create_cq(hca->ctx, ROCE_SEND_DEPTH * ROCE_MAX_PEERS, NULL, NULL, 0);
    if (hca->cq == NULL) {
        p2p_set_err(c, "ibv_create_cq", errno);
        return -1;
    }
    hca->max_inline_data = ROCE_MAX_INLINE_DATA;
    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) {
            continue;
        }
        int used = 0;
        for (int lane = 0; lane < c->n_stripes; lane++) {
            if (c->route_hca[p][lane] == (uint8_t)h) {
                used = 1;
                break;
            }
        }
        if (!used) {
            continue;
        }
        struct ibv_qp_init_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.send_cq = hca->cq;
        attr.recv_cq = hca->cq;
        attr.qp_type = IBV_QPT_RC;
        attr.cap.max_send_wr = ROCE_SEND_DEPTH;
        attr.cap.max_recv_wr = 1;
        attr.cap.max_send_sge = 1;
        attr.cap.max_recv_sge = 1;
        attr.cap.max_inline_data = ROCE_MAX_INLINE_DATA;
        hca->qp[p] = ibv_create_qp(hca->pd, &attr);
        if (hca->qp[p] == NULL) {
            p2p_set_err(c, "ibv_create_qp", errno);
            return -1;
        }
        if ((uint32_t)attr.cap.max_inline_data < hca->max_inline_data) {
            hca->max_inline_data = (uint32_t)attr.cap.max_inline_data;
        }
        struct ibv_qp_attr init;
        memset(&init, 0, sizeof(init));
        init.qp_state = IBV_QPS_INIT;
        init.pkey_index = 0;
        init.port_num = ROCE_PORT;
        init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        int rc = ibv_modify_qp(hca->qp[p], &init,
                               IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (rc != 0) {
            p2p_set_err(c, "ibv_modify_qp(INIT)", rc);
            return -1;
        }
    }
    return 0;
}

roce_p2p_ctx_t *roce_p2p_create(int world, int rank, const char *const *hca_names, int n_hca,
                                const int *route_hca, int n_stripes,
                                const uint32_t *gid_network, const int *gid_prefix,
                                int traffic_class,
                                void *region, uint64_t region_bytes,
                                uint64_t slot_bytes, char *err, uint64_t err_len) {
    uint64_t layout[10];
    if (roce_p2p_layout(world, slot_bytes, layout) != 0 || layout[7] > region_bytes ||
        rank < 0 || rank >= world || n_hca < 1 || n_hca > ROCE_MAX_LOCAL_HCAS ||
        n_stripes < 1 || n_stripes > 2 || route_hca == NULL ||
        gid_network == NULL || gid_prefix == NULL ||
        traffic_class < 0 || traffic_class > 255) {
        snprintf(err, err_len, "invalid roce p2p runtime geometry");
        return NULL;
    }
    for (int h = 0; h < n_hca; h++) {
        if (gid_prefix[h] < 0 || gid_prefix[h] > 32) {
            snprintf(err, err_len, "invalid GID subnet prefix for HCA %d: %d", h, gid_prefix[h]);
            return NULL;
        }
    }
    for (int p = 0; p < world; p++) {
        if (p == rank) {
            for (int lane = 0; lane < n_stripes; lane++) {
                if (route_hca[p * n_stripes + lane] != -1) {
                    snprintf(err, err_len, "self rank %d has a route", p);
                    return NULL;
                }
            }
            continue;
        }
        for (int lane = 0; lane < n_stripes; lane++) {
            int h = route_hca[p * n_stripes + lane];
            if (h < 0 || h >= n_hca) {
                snprintf(err, err_len, "invalid HCA route for peer %d lane %d: %d", p, lane, h);
                return NULL;
            }
            for (int prior = 0; prior < lane; prior++) {
                if (h == route_hca[p * n_stripes + prior]) {
                    snprintf(err, err_len, "duplicate HCA route for peer %d: %d", p, h);
                    return NULL;
                }
            }
        }
    }
    roce_p2p_ctx_t *c = calloc(1, sizeof(*c));
    if (c == NULL) {
        snprintf(err, err_len, "out of memory");
        return NULL;
    }
    c->proxy_cpu_count = resolve_proxy_cpus_claimed(getenv("SPARKNET_ROCE_PP_PROXY_CPU"),
                                                    c->proxy_cpu_mask,
                                                    &c->claimed_fast_cpu_plus1,
                                                    err, err_len);
    if (c->proxy_cpu_count < 0) {
        release_claimed_fast_cpu(c->claimed_fast_cpu_plus1);
        free(c);
        return NULL;
    }
#ifndef __linux__
    if (c->proxy_cpu_count > 0) {
        snprintf(err, err_len, "SPARKNET_ROCE_PP_PROXY_CPU: thread pinning is only supported on Linux");
        release_claimed_fast_cpu(c->claimed_fast_cpu_plus1);
        free(c);
        return NULL;
    }
#endif
    c->world = world;
    c->rank = rank;
    c->n_hca = n_hca;
    c->n_stripes = n_stripes;
    c->traffic_class = traffic_class;
    c->region = region;
    c->region_bytes = region_bytes;
    c->slot_bytes = slot_bytes;
    c->recv_off = layout[0];
    c->flag_off = layout[1];
    c->send_off = layout[2];
    c->tx_ctrl_off = layout[3];
    c->ack_ctrl_off = layout[4];
    c->tx_ack_off = layout[5];
    c->ctrl_off = layout[6];
    memset(c->route_hca, 255, sizeof(c->route_hca));
    for (int p = 0; p < world; p++) {
        for (int lane = 0; lane < n_stripes; lane++) {
            c->route_hca[p][lane] = (uint8_t)route_hca[p * n_stripes + lane];
        }
    }
    for (int h = 0; h < n_hca; h++) {
        if (p2p_open_hca(c, h, hca_names[h], gid_network[h], gid_prefix[h]) != 0) {
            snprintf(err, err_len, "%s", c->err);
            roce_p2p_destroy(c);
            return NULL;
        }
    }
    return c;
}

int roce_p2p_local_blob(roce_p2p_ctx_t *c, void *out, uint64_t out_len) {
    if (out_len < sizeof(roce_p2p_blob_t)) {
        return -1;
    }
    roce_p2p_blob_t blob;
    memset(&blob, 0, sizeof(blob));
    blob.abi = ROCE_P2P_ABI_VERSION;
    blob.world = (uint32_t)c->world;
    blob.rank = (uint32_t)c->rank;
    blob.slot_bytes = c->slot_bytes;
    blob.region_addr = (uint64_t)(uintptr_t)c->region;
    blob.n_hca = (uint8_t)c->n_hca;
    blob.n_stripes = (uint8_t)c->n_stripes;
    memcpy(blob.route_hca, c->route_hca, sizeof(blob.route_hca));
    for (int h = 0; h < c->n_hca; h++) {
        blob.rkey[h] = c->hca[h].mr->rkey;
        blob.lid[h] = c->hca[h].lid;
        blob.mtu[h] = (uint32_t)c->hca[h].mtu;
        memcpy(blob.gid[h], c->hca[h].gid.raw, 16);
        for (int p = 0; p < c->world; p++) {
            blob.qp_num[h][p] = c->hca[h].qp[p] ? c->hca[h].qp[p]->qp_num : 0;
        }
    }
    memcpy(out, &blob, sizeof(blob));
    return 0;
}

static int p2p_connect_qp(roce_p2p_ctx_t *c, int local_h, int remote_h, int p,
                          const roce_p2p_blob_t *peer) {
    roce_hca_t *hca = &c->hca[local_h];
    struct ibv_qp_attr rtr;
    memset(&rtr, 0, sizeof(rtr));
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = (enum ibv_mtu)(peer->mtu[remote_h] < (uint32_t)hca->mtu
                                      ? peer->mtu[remote_h]
                                      : (uint32_t)hca->mtu);
    rtr.dest_qp_num = peer->qp_num[remote_h][c->rank];
    rtr.rq_psn = 0;
    rtr.max_dest_rd_atomic = 1;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.is_global = 1;
    rtr.ah_attr.dlid = peer->lid[remote_h];
    rtr.ah_attr.sl = 0;
    rtr.ah_attr.src_path_bits = 0;
    rtr.ah_attr.port_num = ROCE_PORT;
    memcpy(rtr.ah_attr.grh.dgid.raw, peer->gid[remote_h], 16);
    rtr.ah_attr.grh.sgid_index = (uint8_t)hca->gid_index;
    rtr.ah_attr.grh.hop_limit = 64;
    rtr.ah_attr.grh.traffic_class = (uint8_t)c->traffic_class;
    rtr.ah_attr.grh.flow_label = 0;
    int rc = ibv_modify_qp(hca->qp[p], &rtr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) {
        p2p_set_err(c, "ibv_modify_qp(RTR)", rc);
        return -1;
    }
    struct ibv_qp_attr rts;
    memset(&rts, 0, sizeof(rts));
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = configured_qp_timeout();
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = 0;
    rts.max_rd_atomic = 1;
    rc = ibv_modify_qp(hca->qp[p], &rts,
                       IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        p2p_set_err(c, "ibv_modify_qp(RTS)", rc);
        return -1;
    }
    return 0;
}

int roce_p2p_connect(roce_p2p_ctx_t *c, const void *blobs, uint64_t blobs_len) {
    if (blobs_len < sizeof(roce_p2p_blob_t) * (uint64_t)c->world) {
        snprintf(c->err, sizeof(c->err), "p2p peer blob buffer too small");
        return -1;
    }
    const roce_p2p_blob_t *all = (const roce_p2p_blob_t *)blobs;
    for (int p = 0; p < c->world; p++) {
        if (all[p].abi != ROCE_P2P_ABI_VERSION || all[p].world != (uint32_t)c->world ||
            all[p].rank != (uint32_t)p || all[p].slot_bytes != c->slot_bytes ||
            all[p].n_hca < 1 || all[p].n_hca > ROCE_MAX_LOCAL_HCAS ||
            all[p].n_stripes != (uint8_t)c->n_stripes) {
            snprintf(c->err, sizeof(c->err), "rank %d published incompatible p2p transport geometry", p);
            return -1;
        }
        for (int q = 0; q < c->world; q++) {
            for (int lane = 0; lane < c->n_stripes; lane++) {
                unsigned h = all[p].route_hca[q][lane];
                if (q != p ? (h >= all[p].n_hca || !all[p].qp_num[h][q]) : h != UINT8_MAX) {
                    snprintf(c->err, sizeof(c->err), "rank %d published invalid p2p route to %d", p, q);
                    return -1;
                }
            }
        }
    }
    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) {
            continue;
        }
        c->peer_addr[p] = all[p].region_addr;
        for (int lane = 0; lane < c->n_stripes; lane++) {
            int local_h = c->route_hca[p][lane];
            int remote_h = all[p].route_hca[c->rank][lane];
            if (remote_h < 0 || remote_h >= all[p].n_hca) {
                snprintf(c->err, sizeof(c->err),
                         "rank %d published invalid p2p HCA route for lane %d", p, lane);
                return -1;
            }
            c->peer_rkey[lane][p] = all[p].rkey[remote_h];
            if (p2p_connect_qp(c, local_h, remote_h, p, &all[p]) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static int p2p_drain_cq(roce_p2p_ctx_t *c, int h) {
    struct ibv_wc wc[32];
    int n = ibv_poll_cq(c->hca[h].cq, 32, wc);
    if (n < 0) {
        p2p_set_err(c, "ibv_poll_cq", errno);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            snprintf(c->err, sizeof(c->err),
                     "P2P RDMA write to rank %u failed: %s (vendor_err 0x%x)",
                     (unsigned)wc[i].wr_id, ibv_wc_status_str(wc[i].status), wc[i].vendor_err);
            return -1;
        }
        c->hca[h].outstanding[wc[i].wr_id] -= 1;
        c->hca[h].writes_completed += 1;
        c->writes_completed += 1;
    }
    return 0;
}

static int p2p_wait_send_room(roce_p2p_ctx_t *c, int h, int p) {
    roce_hca_t *hca = &c->hca[h];
    while (hca->outstanding[p] >= ROCE_SEND_DEPTH / 4) {
        if (p2p_drain_cq(c, h) != 0) {
            return -1;
        }
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err),
                     "RoCE P2P proxy stopped with %u writes outstanding to rank %d",
                     hca->outstanding[p], p);
            return -1;
        }
    }
    return 0;
}

static int p2p_post_stripe(roce_p2p_ctx_t *c, uint32_t seq, int p, uint8_t *send,
                           int lane, uint64_t byte_offset, uint32_t stripe_bytes) {
    uint32_t slot = seq & (ROCE_P2P_SLOTS - 1u);
    uint32_t seq_copy = seq;
    int remote_pi = p2p_peer_slot(p, c->rank);
    int h = c->route_hca[p][lane];
    roce_hca_t *hca = &c->hca[h];
    if (p2p_wait_send_room(c, h, p) != 0) {
        return -1;
    }
    uint64_t remote = c->peer_addr[p];
    struct ibv_sge flag_sge = {
        .addr = (uint64_t)(uintptr_t)&seq_copy,
        .length = 4,
        .lkey = 0,
    };
    struct ibv_send_wr flag_wr;
    memset(&flag_wr, 0, sizeof(flag_wr));
    flag_wr.wr_id = (uint64_t)p;
    flag_wr.sg_list = &flag_sge;
    flag_wr.num_sge = 1;
    flag_wr.opcode = IBV_WR_RDMA_WRITE;
    flag_wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    flag_wr.wr.rdma.remote_addr =
        remote + c->flag_off +
        (((uint64_t)remote_pi * ROCE_P2P_SLOTS + slot) * (uint64_t)c->n_stripes +
         (uint64_t)lane) * ROCE_FLAG_STRIDE;
    flag_wr.wr.rdma.rkey = c->peer_rkey[lane][p];

    struct ibv_send_wr data_wr;
    struct ibv_sge data_sge;
    struct ibv_send_wr *first_wr = &flag_wr;
    if (stripe_bytes != 0) {
        data_sge = (struct ibv_sge){
            .addr = (uint64_t)(uintptr_t)(send + byte_offset),
            .length = stripe_bytes,
            .lkey = hca->mr->lkey,
        };
        memset(&data_wr, 0, sizeof(data_wr));
        data_wr.wr_id = (uint64_t)p;
        data_wr.next = &flag_wr;
        data_wr.sg_list = &data_sge;
        data_wr.num_sge = 1;
        data_wr.opcode = IBV_WR_RDMA_WRITE;
        if (stripe_bytes <= hca->max_inline_data) {
            data_wr.send_flags = IBV_SEND_INLINE;
        }
        data_wr.wr.rdma.remote_addr =
            remote + c->recv_off +
            ((uint64_t)remote_pi * ROCE_P2P_SLOTS + slot) * c->slot_bytes +
            byte_offset;
        data_wr.wr.rdma.rkey = c->peer_rkey[lane][p];
        first_wr = &data_wr;
    }
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(hca->qp[p], first_wr, &bad);
    if (rc != 0) {
        p2p_set_err(c, "ibv_post_send", rc);
        return -1;
    }
    hca->outstanding[p] += 1;
    hca->bytes_posted += stripe_bytes;
    return 0;
}

static int p2p_post_send(roce_p2p_ctx_t *c, int p, uint32_t seq, uint32_t nbytes) {
    if (nbytes == 0 || nbytes % 16 != 0 || nbytes > c->slot_bytes) {
        snprintf(c->err, sizeof(c->err), "invalid P2P payload size %u (slot %zu)", nbytes, c->slot_bytes);
        return -1;
    }
    int pi = p2p_peer_slot(c->rank, p);
    uint32_t slot = seq & (ROCE_P2P_SLOTS - 1u);
    uint8_t *send = c->region + c->send_off +
                    ((size_t)pi * ROCE_P2P_SLOTS + slot) * c->slot_bytes;
    for (int i = 0; i < c->n_stripes; i++) {
        int lane = (int)(((uint32_t)i + seq + (uint32_t)c->rank + (uint32_t)p) % (uint32_t)c->n_stripes);
        int slice = (int)(((uint32_t)lane + seq + (uint32_t)c->rank + (uint32_t)p) % (uint32_t)c->n_stripes);
        uint32_t offset, packs;
        stripe_range(nbytes, c->n_stripes, slice, &offset, &packs);
        if (p2p_post_stripe(c, seq, p, send, lane, (uint64_t)offset * 16, packs * 16) != 0) {
            return -1;
        }
    }
    return 0;
}

// Always post ACKs for a peer on lane 0 so the RC QP preserves strict FIFO
// order and tx_ack on the sender never moves backwards.
static int p2p_post_ack(roce_p2p_ctx_t *c, int p, uint32_t ack_seq) {
    uint32_t ack_copy = ack_seq;
    int remote_pi = p2p_peer_slot(p, c->rank);
    int h = c->route_hca[p][0];
    roce_hca_t *hca = &c->hca[h];
    if (p2p_wait_send_room(c, h, p) != 0) {
        return -1;
    }
    struct ibv_sge ack_sge = {
        .addr = (uint64_t)(uintptr_t)&ack_copy,
        .length = 4,
        .lkey = 0,
    };
    struct ibv_send_wr ack_wr;
    memset(&ack_wr, 0, sizeof(ack_wr));
    ack_wr.wr_id = (uint64_t)p;
    ack_wr.sg_list = &ack_sge;
    ack_wr.num_sge = 1;
    ack_wr.opcode = IBV_WR_RDMA_WRITE;
    ack_wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    ack_wr.wr.rdma.remote_addr =
        c->peer_addr[p] + c->tx_ack_off + (uint64_t)remote_pi * ROCE_FLAG_STRIDE;
    ack_wr.wr.rdma.rkey = c->peer_rkey[0][p];
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(hca->qp[p], &ack_wr, &bad);
    if (rc != 0) {
        p2p_set_err(c, "ibv_post_send(ack)", rc);
        return -1;
    }
    hca->outstanding[p] += 1;
    return 0;
}

static int p2p_place_proxy_thread(roce_p2p_ctx_t *c) {
#ifdef __linux__
    pthread_setname_np(pthread_self(), "sparknet-p2p");
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    if (c->proxy_cpu_count > 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (long cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (mask_test(c->proxy_cpu_mask, cpu)) {
                CPU_SET(cpu, &set);
            }
        }
        int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        if (rc != 0) {
            p2p_set_err(c, "pthread_setaffinity_np", rc);
            return -1;
        }
    }
    apply_proxy_rt_prio();
    int cpu = sched_getcpu();
    c->proxy_cpu_observed_plus1 = cpu >= 0 ? cpu + 1 : 0;
#else
    (void)c;
#endif
    return 0;
}

static int p2p_has_pending_doorbell(const roce_p2p_ctx_t *c) {
    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) {
            continue;
        }
        int pi = p2p_peer_slot(c->rank, p);
        volatile uint32_t *ack_ctrl =
            (volatile uint32_t *)(c->region + c->ack_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
        if (__atomic_load_n(&ack_ctrl[0], __ATOMIC_ACQUIRE) != c->last_ack_seq[pi]) {
            return 1;
        }
        volatile uint32_t *tx_ctrl =
            (volatile uint32_t *)(c->region + c->tx_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
        if (__atomic_load_n(&tx_ctrl[0], __ATOMIC_ACQUIRE) != c->last_tx_seq[pi]) {
            return 1;
        }
    }
    return 0;
}

static void *p2p_proxy_main(void *arg) {
    roce_p2p_ctx_t *c = (roce_p2p_ctx_t *)arg;
    if (p2p_place_proxy_thread(c) != 0) {
        atomic_store(&c->failed, 1);
        return NULL;
    }
    uint64_t idle = 0;
    uint64_t idle_since_ns = 0;
    const uint64_t max_sleep_us = configured_idle_sleep_us();
    const uint64_t idle_spin_ns = configured_idle_spin_ns();
    init_host_wake_env();
    atomic_uint *parked = (c->parked_slot >= 0) ? &g_parked_words[c->parked_slot] : NULL;
    uint64_t seen_wake_epoch = atomic_load_explicit(&g_wake_epoch, memory_order_acquire);
    while (atomic_load_explicit(&c->running, memory_order_relaxed)) {
        int did_work = 0;
        for (int p = 0; p < c->world; p++) {
            if (p == c->rank) {
                continue;
            }
            int pi = p2p_peer_slot(c->rank, p);
            volatile uint32_t *ack_ctrl =
                (volatile uint32_t *)(c->region + c->ack_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
            uint32_t ack_seq = __atomic_load_n(&ack_ctrl[0], __ATOMIC_ACQUIRE);
            if (ack_seq != c->last_ack_seq[pi]) {
                if (p2p_post_ack(c, p, ack_seq) != 0) {
                    atomic_store(&c->failed, 1);
                    return NULL;
                }
                c->last_ack_seq[pi] = ack_seq;
                c->acks_posted += 1;
                did_work = 1;
            }
            volatile uint32_t *tx_ctrl =
                (volatile uint32_t *)(c->region + c->tx_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
            uint32_t tx_seq = __atomic_load_n(&tx_ctrl[0], __ATOMIC_ACQUIRE);
            if (tx_seq != c->last_tx_seq[pi]) {
                uint32_t pending = tx_seq - c->last_tx_seq[pi];
                if (pending > ROCE_P2P_SLOTS) {
                    snprintf(c->err, sizeof(c->err),
                             "p2p doorbell skipped %u ops to rank %d (last %u, now %u)",
                             pending, p, c->last_tx_seq[pi], tx_seq);
                    atomic_store(&c->failed, 1);
                    return NULL;
                }
                for (uint32_t s = c->last_tx_seq[pi] + 1; pending > 0; s++, pending--) {
                    uint32_t nbytes = tx_ctrl[4 + (s & (ROCE_P2P_SLOTS - 1u))];
                    if (p2p_post_send(c, p, s, nbytes) != 0) {
                        atomic_store(&c->failed, 1);
                        return NULL;
                    }
                    c->last_tx_seq[pi] = s;
                    c->sends_posted += 1;
                }
                did_work = 1;
            }
        }
        if (did_work) {
            idle = 0;
            idle_since_ns = 0;
            for (int h = 0; h < c->n_hca; h++) {
                if (p2p_drain_cq(c, h) != 0) {
                    atomic_store(&c->failed, 1);
                    return NULL;
                }
            }
        } else {
            idle++;
            if ((idle & 63u) == 0) {
                for (int h = 0; h < c->n_hca; h++) {
                    if (hca_has_outstanding(&c->hca[h], c->world) && p2p_drain_cq(c, h) != 0) {
                        atomic_store(&c->failed, 1);
                        return NULL;
                    }
                }
                int host_wake = atomic_load_explicit(&g_host_wake, memory_order_relaxed);
                if (max_sleep_us > 0 || host_wake) {
                    uint64_t now = idle_now_ns();
                    uint64_t cur_epoch = atomic_load_explicit(&g_wake_epoch, memory_order_acquire);
                    int spin_busy = atomic_load_explicit(&g_host_busy, memory_order_acquire) > 0;
                    int poll_busy = !spin_busy &&
                        atomic_load_explicit(&g_host_poll_busy, memory_order_acquire) > 0;
                    uint64_t threshold_ns = poll_busy
                        ? ROCE_POLL_BUSY_SPIN_NS
                        : idle_spin_ns;
                    if (cur_epoch != seen_wake_epoch || spin_busy) {
                        seen_wake_epoch = cur_epoch;
                        idle_since_ns = now;
                    } else if (idle_since_ns == 0) {
                        idle_since_ns = now;
                    } else if ((now - idle_since_ns) >= threshold_ns &&
                               !any_hca_outstanding(c->hca, c->n_hca, c->world)) {
                        if (parked != NULL) {
                            atomic_store_explicit(parked, 1u, memory_order_seq_cst);
                            atomic_fetch_add_explicit(&g_parked_count, 1, memory_order_seq_cst);
                            uint64_t recheck = atomic_load_explicit(&g_wake_epoch, memory_order_seq_cst);
                            int recheck_spin = atomic_load_explicit(&g_host_busy, memory_order_seq_cst) > 0;
                            int recheck_poll = !recheck_spin &&
                                atomic_load_explicit(&g_host_poll_busy, memory_order_seq_cst) > 0;
                            if (recheck != seen_wake_epoch ||
                                recheck_spin ||
                                p2p_has_pending_doorbell(c) ||
                                !atomic_load_explicit(&c->running, memory_order_acquire)) {
                                atomic_fetch_sub_explicit(&g_parked_count, 1, memory_order_release);
                                atomic_store_explicit(parked, 0u, memory_order_release);
                                seen_wake_epoch = recheck;
                                idle_since_ns = idle_now_ns();
                                continue;
                            }
                            if (recheck_poll) {
                                struct timespec ts = {0, (long)(ROCE_POLL_BUSY_SLEEP_US * 1000ull)};
                                futex_wait_private(parked, 1u, &ts);
                            } else if (host_wake) {
                                futex_wait_private(parked, 1u, NULL);
                            } else {
                                struct timespec ts = {
                                    (time_t)(max_sleep_us / 1000000ull),
                                    (long)((max_sleep_us % 1000000ull) * 1000ull),
                                };
                                futex_wait_private(parked, 1u, &ts);
                            }
                            atomic_fetch_sub_explicit(&g_parked_count, 1, memory_order_release);
                            atomic_store_explicit(parked, 0u, memory_order_release);
                            seen_wake_epoch = atomic_load_explicit(&g_wake_epoch, memory_order_acquire);
                            idle = 0;
                            if (!recheck_poll || seen_wake_epoch != recheck) {
                                idle_since_ns = idle_now_ns();
                            }
                        } else if (max_sleep_us > 0) {
                            struct timespec nap = {
                                (time_t)(max_sleep_us / 1000000ull),
                                (long)((max_sleep_us % 1000000ull) * 1000ull),
                            };
                            nanosleep(&nap, NULL);
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

int roce_p2p_start(roce_p2p_ctx_t *c) {
    if (atomic_load(&c->running)) {
        return 0;
    }
    if (!c->started) {
        for (int p = 0; p < c->world; p++) {
            if (p == c->rank) {
                continue;
            }
            int pi = p2p_peer_slot(c->rank, p);
            volatile uint32_t *tx_ctrl =
                (volatile uint32_t *)(c->region + c->tx_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
            volatile uint32_t *ack_ctrl =
                (volatile uint32_t *)(c->region + c->ack_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
            c->last_tx_seq[pi] = tx_ctrl[0];
            c->last_ack_seq[pi] = ack_ctrl[0];
        }
        c->started = 1;
    }
    c->parked_slot = alloc_parked_slot();
    atomic_store(&c->failed, 0);
    atomic_store(&c->running, 1);
    int rc = pthread_create(&c->thread, NULL, p2p_proxy_main, c);
    if (rc != 0) {
        atomic_store(&c->running, 0);
        free_parked_slot(c->parked_slot);
        c->parked_slot = -1;
        p2p_set_err(c, "pthread_create", rc);
        return -1;
    }
    return 0;
}

void roce_p2p_stop(roce_p2p_ctx_t *c) {
    if (atomic_exchange(&c->running, 0)) {
        wake_parked_slot(c->parked_slot);
        pthread_join(c->thread, NULL);
        free_parked_slot(c->parked_slot);
        c->parked_slot = -1;
    }
}

int roce_p2p_failed(roce_p2p_ctx_t *c) { return atomic_load(&c->failed); }

const char *roce_p2p_error(roce_p2p_ctx_t *c) { return c->err; }

uint64_t roce_p2p_stat(roce_p2p_ctx_t *c, int which) {
    switch (which) {
    case 0:
        return c->sends_posted;
    case 1:
        return c->acks_posted;
    case 2:
        return c->writes_completed;
    case 3:
        return (uint64_t)c->n_stripes;
    case 4:
        return (uint64_t)c->proxy_cpu_count;
    case 5:
        return (uint64_t)c->proxy_cpu_observed_plus1;
    default:
        return 0;
    }
}

int roce_p2p_proxy_cpus(roce_p2p_ctx_t *c, int *out, int max) {
    int n = 0;
    for (long cpu = 0; cpu < CPU_SETSIZE && n < max; cpu++) {
        if (mask_test(c->proxy_cpu_mask, cpu)) {
            out[n++] = (int)cpu;
        }
    }
    return n;
}

uint64_t roce_p2p_hca_stat(roce_p2p_ctx_t *c, int hca, int which) {
    if (hca < 0 || hca >= c->n_hca) {
        return (uint64_t)-1;
    }
    switch (which) {
    case 0:
        return c->hca[hca].writes_completed;
    case 1:
        return c->hca[hca].bytes_posted;
    case 2:
        return (uint64_t)c->hca[hca].gid_index;
    default:
        return 0;
    }
}

void roce_p2p_destroy(roce_p2p_ctx_t *c) {
    if (c == NULL) {
        return;
    }
    roce_p2p_stop(c);
    release_claimed_fast_cpu(c->claimed_fast_cpu_plus1);
    c->claimed_fast_cpu_plus1 = 0;
    for (int h = 0; h < ROCE_MAX_LOCAL_HCAS; h++) {
        roce_hca_t *hca = &c->hca[h];
        for (int p = 0; p < ROCE_MAX_PEERS; p++) {
            if (hca->qp[p] != NULL) {
                ibv_destroy_qp(hca->qp[p]);
            }
        }
        if (hca->cq != NULL) {
            ibv_destroy_cq(hca->cq);
        }
        if (hca->mr != NULL) {
            ibv_dereg_mr(hca->mr);
        }
        if (hca->pd != NULL) {
            ibv_dealloc_pd(hca->pd);
        }
        if (hca->ctx != NULL) {
            ibv_close_device(hca->ctx);
        }
    }
    free(c);
}
