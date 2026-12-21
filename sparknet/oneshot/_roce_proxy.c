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
#if defined(__has_include)
#if __has_include("sparknet_config.h")
#include "sparknet_config.h"
#else
#include "../../include/sparknet_config.h"
#endif
#else
#include "sparknet_config.h"
#endif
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
#define ROCE_SEND_DEPTH 512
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
    if (count == 1 && claimed_plus1 != NULL) {
        for (long cpu = 0; cpu < ncpu; cpu++) {
            if (mask_test(mask, cpu)) {
                uint64_t bit = 1ull << (cpu & 63);
                uint64_t prev = atomic_fetch_or_explicit(
                    &g_claimed_fast_cpus[cpu >> 6], bit, memory_order_acq_rel);
                if ((prev & bit) == 0ull) {
                    *claimed_plus1 = (int)cpu + 1;
                }
                break;
            }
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

// Modes: 0 direct, 1 ring4 CPU relay, 2 mesh4 NIC-forwarded, 3 chain3 CPU relay.
static int adjacent(int world, int rank, int peer, int ring4) {
    if (peer == rank) {
        return 0;
    }
    if (ring4 == 1) {
        return peer == (rank + 1) % world || peer == (rank + world - 1) % world;
    }
    if (ring4 == 3) {
        return peer == rank - 1 || peer == rank + 1;
    }
    return 1;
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
        (ring4 < 0 || ring4 > 3) || ((ring4 == 1 || ring4 == 2) && world != 4) ||
        (ring4 == 3 && world != 3) ||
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

static int post_fragment_at(roce_ctx_t *c, uint32_t seq,
                            int origin, int p, uint8_t *src_buf, int lane,
                            uint64_t remote_offset, uint32_t stripe_bytes,
                            int flag_lane, uint64_t flag_suboff) {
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
        uint64_t tag_copy = ((uint64_t)seq << 32) | 1ull;
        struct ibv_sge flag_sge = {
            .addr = (uint64_t)(uintptr_t)(flag_suboff ? (const void *)&tag_copy : (const void *)&seq_copy),
            .length = flag_suboff ? 8u : 4u,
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
             (uint64_t)flag_lane) * ROCE_FLAG_STRIDE + flag_suboff;
        flag_wr.wr.rdma.rkey = c->peer_rkey[lane][p];

        struct ibv_send_wr data_wr;
        struct ibv_sge data_sge;
        struct ibv_send_wr *first_wr = &flag_wr;
        if (stripe_bytes != 0) {
            data_sge = (struct ibv_sge){
                .addr = (uint64_t)(uintptr_t)src_buf,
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
                remote_offset;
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

static int post_fragment(roce_ctx_t *c, uint32_t seq,
                         int origin, int p, uint8_t *send, int lane,
                         uint64_t byte_offset, uint32_t stripe_bytes, int flag_lane) {
    return post_fragment_at(c, seq, origin, p, send + byte_offset, lane,
                            byte_offset, stripe_bytes, flag_lane, 0u);
}

static int post_chunk_progress(roce_ctx_t *c, uint32_t seq,
                               int origin, int p, uint8_t *send, int lane,
                               uint64_t byte_offset, uint32_t chunk_bytes,
                               int flag_lane, uint64_t prog_val) {
    uint32_t slot = seq & 1u;
    int h = c->route_hca[p][lane];
    roce_hca_t *hca = &c->hca[h];
    while (hca->outstanding[p] >= ROCE_SEND_DEPTH / 4) {
        if (drain_cq(c, h) != 0) return -1;
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err),
                     "RoCE proxy stopped with %u writes outstanding to rank %d",
                     hca->outstanding[p], p);
            return -1;
        }
    }
    uint64_t remote = c->peer_addr[p];
    struct ibv_sge prog_sge = {
        .addr = (uint64_t)(uintptr_t)&prog_val,
        .length = sizeof(prog_val),
        .lkey = 0,
    };
    struct ibv_send_wr prog_wr;
    memset(&prog_wr, 0, sizeof(prog_wr));
    prog_wr.wr_id = (uint64_t)p;
    prog_wr.sg_list = &prog_sge;
    prog_wr.num_sge = 1;
    prog_wr.opcode = IBV_WR_RDMA_WRITE;
    prog_wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    // Cache line 1 (+64 B) of the 128-byte flag slot: disjoint from GPU flag (+0 B).
    prog_wr.wr.rdma.remote_addr =
        remote + c->flag_off +
        (((uint64_t)origin * ROCE_SLOTS + slot) * (uint64_t)flag_lanes(c) +
         (uint64_t)flag_lane) * ROCE_FLAG_STRIDE + 64u;
    prog_wr.wr.rdma.rkey = c->peer_rkey[lane][p];

    struct ibv_send_wr data_wr;
    struct ibv_sge data_sge;
    struct ibv_send_wr *first_wr = &prog_wr;
    if (chunk_bytes != 0) {
        data_sge = (struct ibv_sge){
            .addr = (uint64_t)(uintptr_t)(send + byte_offset),
            .length = chunk_bytes,
            .lkey = hca->mr->lkey,
        };
        memset(&data_wr, 0, sizeof(data_wr));
        data_wr.wr_id = (uint64_t)p;
        data_wr.next = &prog_wr;
        data_wr.sg_list = &data_sge;
        data_wr.num_sge = 1;
        data_wr.opcode = IBV_WR_RDMA_WRITE;
        if (chunk_bytes <= hca->max_inline_data) {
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
        set_err(c, "ibv_post_send(chunk_progress)", rc);
        return -1;
    }
    hca->outstanding[p] += 1;
    hca->bytes_posted += chunk_bytes;
    return 0;
}

static int post_fragment_data_only(roce_ctx_t *c, uint32_t seq,
                                   int origin, int p, uint8_t *send, int lane,
                                   uint64_t byte_offset, uint32_t chunk_bytes) {
    if (chunk_bytes == 0u) return 0;
    uint32_t slot = seq & 1u;
    int h = c->route_hca[p][lane];
    roce_hca_t *hca = &c->hca[h];
    while (hca->outstanding[p] >= ROCE_SEND_DEPTH / 4) {
        if (drain_cq(c, h) != 0) return -1;
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err),
                     "RoCE proxy stopped with %u writes outstanding to rank %d",
                     hca->outstanding[p], p);
            return -1;
        }
    }
    struct ibv_sge data_sge = {
        .addr = (uint64_t)(uintptr_t)(send + byte_offset),
        .length = chunk_bytes,
        .lkey = hca->mr->lkey,
    };
    struct ibv_send_wr data_wr;
    memset(&data_wr, 0, sizeof(data_wr));
    data_wr.wr_id = (uint64_t)p;
    data_wr.sg_list = &data_sge;
    data_wr.num_sge = 1;
    data_wr.opcode = IBV_WR_RDMA_WRITE;
    data_wr.send_flags = IBV_SEND_SIGNALED |
        (chunk_bytes <= hca->max_inline_data ? IBV_SEND_INLINE : 0);
    data_wr.wr.rdma.remote_addr =
        c->peer_addr[p] + c->recv_off +
        ((uint64_t)origin * ROCE_SLOTS + slot) * c->slot_bytes +
        byte_offset;
    data_wr.wr.rdma.rkey = c->peer_rkey[lane][p];
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(hca->qp[p], &data_wr, &bad);
    if (rc != 0) {
        set_err(c, "ibv_post_send(relay_chunk)", rc);
        return -1;
    }
    hca->outstanding[p] += 1;
    hca->bytes_posted += chunk_bytes;
    return 0;
}

static int post_split_half(roce_ctx_t *c, uint32_t seq,
                           int rel_origin, int loc_origin, int p,
                           uint8_t *rel_send, int lane,
                           uint64_t rel_off, uint32_t rel_bytes, int rel_flag_lane,
                           uint8_t *loc_send, uint64_t loc_off, uint32_t loc_bytes,
                           int loc_flag_lane) {
    uint32_t slot = seq & 1u;
    uint32_t seq_copy = seq;
    uint64_t prog_val = ((uint64_t)seq << 32) | 1ull;
    int h = c->route_hca[p][lane];
    roce_hca_t *hca = &c->hca[h];
    // Up to four work requests chained in one ibv_post_send (1 doorbell, 1 CQE).
    while (hca->outstanding[p] >= ROCE_SEND_DEPTH / 8) {
        if (drain_cq(c, h) != 0) return -1;
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err),
                     "RoCE proxy stopped with %u writes outstanding to rank %d",
                     hca->outstanding[p], p);
            return -1;
        }
    }
    uint64_t remote = c->peer_addr[p];
    uint32_t rkey = c->peer_rkey[lane][p];
    uint64_t rel_recv = remote + c->recv_off +
        ((uint64_t)rel_origin * ROCE_SLOTS + slot) * c->slot_bytes;
    uint64_t rel_flag = remote + c->flag_off +
        (((uint64_t)rel_origin * ROCE_SLOTS + slot) * (uint64_t)flag_lanes(c) +
         (uint64_t)rel_flag_lane) * ROCE_FLAG_STRIDE;
    uint64_t loc_recv = remote + c->recv_off +
        ((uint64_t)loc_origin * ROCE_SLOTS + slot) * c->slot_bytes;
    uint64_t loc_flag = remote + c->flag_off +
        (((uint64_t)loc_origin * ROCE_SLOTS + slot) * (uint64_t)flag_lanes(c) +
         (uint64_t)loc_flag_lane) * ROCE_FLAG_STRIDE;

    struct ibv_sge sge[4];
    struct ibv_send_wr wr[4];
    memset(wr, 0, sizeof(wr));
    int n = 0;

    if (rel_bytes != 0u) {
        sge[n] = (struct ibv_sge){
            .addr = (uint64_t)(uintptr_t)(rel_send + rel_off),
            .length = rel_bytes,
            .lkey = hca->mr->lkey,
        };
        wr[n].wr_id = (uint64_t)p;
        wr[n].sg_list = &sge[n];
        wr[n].num_sge = 1;
        wr[n].opcode = IBV_WR_RDMA_WRITE;
        if (rel_bytes <= hca->max_inline_data) wr[n].send_flags = IBV_SEND_INLINE;
        wr[n].wr.rdma.remote_addr = rel_recv + rel_off;
        wr[n].wr.rdma.rkey = rkey;
        n++;
    }
    // Cache line 1 (+64 B) progress word (unsignaled inline): wakes the
    // neighbour's relay immediately after rel_bytes lands, while loc_bytes
    // continues streaming on the same QP.
    sge[n] = (struct ibv_sge){
        .addr = (uint64_t)(uintptr_t)&prog_val,
        .length = sizeof(prog_val),
        .lkey = 0,
    };
    wr[n].wr_id = (uint64_t)p;
    wr[n].sg_list = &sge[n];
    wr[n].num_sge = 1;
    wr[n].opcode = IBV_WR_RDMA_WRITE;
    wr[n].send_flags = IBV_SEND_INLINE;
    wr[n].wr.rdma.remote_addr = rel_flag + 64u;
    wr[n].wr.rdma.rkey = rkey;
    n++;

    if (loc_bytes != 0u) {
        sge[n] = (struct ibv_sge){
            .addr = (uint64_t)(uintptr_t)(loc_send + loc_off),
            .length = loc_bytes,
            .lkey = hca->mr->lkey,
        };
        wr[n].wr_id = (uint64_t)p;
        wr[n].sg_list = &sge[n];
        wr[n].num_sge = 1;
        wr[n].opcode = IBV_WR_RDMA_WRITE;
        if (loc_bytes <= hca->max_inline_data) wr[n].send_flags = IBV_SEND_INLINE;
        wr[n].wr.rdma.remote_addr = loc_recv + loc_off;
        wr[n].wr.rdma.rkey = rkey;
        n++;
    }
    sge[n] = (struct ibv_sge){
        .addr = (uint64_t)(uintptr_t)&seq_copy,
        .length = sizeof(seq_copy),
        .lkey = 0,
    };
    wr[n].wr_id = (uint64_t)p;
    wr[n].sg_list = &sge[n];
    wr[n].num_sge = 1;
    wr[n].opcode = IBV_WR_RDMA_WRITE;
    wr[n].send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    wr[n].wr.rdma.remote_addr = loc_flag;
    wr[n].wr.rdma.rkey = rkey;
    n++;

    for (int i = 0; i < n - 1; i++) wr[i].next = &wr[i + 1];
    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(hca->qp[p], &wr[0], &bad);
    if (rc != 0) {
        set_err(c, "ibv_post_send(split_half)", rc);
        return -1;
    }
    hca->outstanding[p] += 1;
    hca->bytes_posted += (uint64_t)rel_bytes + (uint64_t)loc_bytes;
    return 0;
}

static inline uint32_t ring4_cutthrough_chunk(uint32_t nbytes, uint32_t rel_bytes) {
    // One-piece split-half cut-through: chaining rel_bytes + progress + loc_bytes +
    // flag into one ibv_post_send lets hop-2 queue behind loc_bytes with zero extra
    // doorbells and zero multi-chunk fragmentation.
    if (nbytes < 8192u || rel_bytes == 0u) return 0u;
    return rel_bytes;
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
    int slice = (c->ring4 == 1 || c->ring4 == 3)
        ? lane
        : (int)(((uint32_t)lane + seq + (uint32_t)origin + (uint32_t)p) % (uint32_t)width);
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
    uint32_t fwd_chunks[2 * ROCE_MAX_STRIPES] = {0};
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
        // fragment can forward as soon as its own first-hop lane (or cut-through
        // chunk) has arrived.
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
            uint8_t *flag_base = c->region + c->flag_off +
                (((size_t)stage_slot * ROCE_SLOTS + (seq & 1u)) * flag_lanes(c) + stage_lane) * ROCE_FLAG_STRIDE;
            uint32_t offset, packs;
            stripe_range(nbytes, active_stripes, lane, &offset, &packs);
            // Split each physical stripe into disjoint 16-byte packs. Rotate
            // the odd pack across epochs and lanes instead of biasing one path.
            uint32_t first = (packs + ((seq + (uint32_t)lane) & 1u)) / 2;
            if (direction == 0) packs = first;
            else { offset += first; packs -= first; }
            uint32_t rel_bytes = packs * 16u;
            uint32_t chunk = single_lane ? 0u : ring4_cutthrough_chunk(nbytes, rel_bytes);
            uint8_t *received = c->region + c->recv_off +
                ((size_t)stage_slot * ROCE_SLOTS + (seq & 1u)) * c->slot_bytes;
            if (chunk > 0u) {
                uint32_t n_chunks = (rel_bytes + chunk - 1u) / chunk;
                uint64_t *prog = (uint64_t *)(flag_base + 64u);
                uint64_t pv = __atomic_load_n(prog, __ATOMIC_ACQUIRE);
                if (pv == 0ull) continue;
                uint32_t pseq = (uint32_t)(pv >> 32);
                if ((int32_t)(pseq - seq) > 0) {
                    snprintf(c->err, sizeof(c->err), "relay slot overwritten: rank %d seq %u saw %u", origin, seq, pseq);
                    return -1;
                }
                if (pseq != seq) continue;
                uint32_t avail = (uint32_t)pv;
                if (avail > n_chunks) {
                    snprintf(c->err, sizeof(c->err), "relay chunk progress out of range: %u > %u", avail, n_chunks);
                    return -1;
                }
                if (avail <= fwd_chunks[fragment]) continue;
#if defined(__aarch64__)
                __asm__ volatile("dmb oshld" ::: "memory");
#elif defined(__x86_64__)
                __asm__ volatile("lfence" ::: "memory");
#else
                __sync_synchronize();
#endif
                uint32_t start_off = fwd_chunks[fragment] * chunk;
                uint32_t end_off = (avail == n_chunks) ? rel_bytes : (avail * chunk);
                uint32_t sub_bytes = end_off - start_off;
                uint64_t byte_off = (uint64_t)offset * 16u + (uint64_t)start_off;
                if (avail < n_chunks) {
                    if (post_fragment_data_only(c, seq, origin, destination, received, lane,
                                                byte_off, sub_bytes) != 0)
                        return -1;
                    fwd_chunks[fragment] = avail;
                } else {
                    if (post_fragment(c, seq, origin, destination, received, lane,
                                      byte_off, sub_bytes, fragment) != 0)
                        return -1;
                    fwd_chunks[fragment] = avail;
                    pending &= ~bit;
                }
                continue;
            }
            uint32_t *flag = (uint32_t *)flag_base;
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
            // Preserve the original source's slot. Its N+2 cannot begin until
            // the opposite GPU has consumed BOTH fragments of N. Zero-length
            // fragments still publish a flag, including the 16-byte case.
            if (post_fragment(c, seq, origin, destination, received, lane,
                              (uint64_t)offset * 16, rel_bytes, fragment) != 0)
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

// 3-node open chain (0 - 1 - 2): rank 1 relays rank 0 -> rank 2 and rank 2 -> rank 0.
// In flood mode each origin lands in rank 1's recv[origin][slot] with flag[origin][slot][lane].
// In exchange mode origin 0 stages chunk[2] into rank 1's unused self-slot recv[1][slot] + 0
// with flag[1][slot][lane] + 0, and origin 2 stages chunk[0] into recv[1][slot] + nbytes with
// flag[1][slot][lane] + 64 (disjoint cache line); rank 1 forwards both into the end ranks'
// recv[origin][slot] with flag[origin][slot][lane] + 0, so GPU flag waits match direct mode.
static int relay_chain3_mode(roce_ctx_t *c, uint32_t seq, uint32_t nbytes,
                             int exchange, int single_lane) {
    if (c->rank != 1) {
        return 0;
    }
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
    const int64_t limit_ns = 1000LL * (int64_t)__atomic_load_n(&ctrl[ROCE_CTRL_TIMEOUT_WORD], __ATOMIC_RELAXED);
    const int active_stripes = single_lane ? 1 : c->n_stripes;
    unsigned pending = (1u << (2 * active_stripes)) - 1u;
    for (unsigned spins = 0;; spins++) {
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err), "chain3 relay stopped at seq %u: the runtime is closing", seq);
            return -1;
        }
        uint32_t failed = __atomic_load_n(&ctrl[2], __ATOMIC_ACQUIRE);
        if (failed != 0) {
            snprintf(c->err, sizeof(c->err),
                     "chain3 relay stopped at seq %u: this rank's collective at seq %u timed out", seq, failed);
            return -1;
        }
        for (int fragment = 0; fragment < 2 * active_stripes; fragment++) {
            unsigned bit = 1u << fragment;
            if (!(pending & bit)) continue;
            int direction = fragment % 2, lane = fragment / 2;
            int origin = direction == 0 ? 0 : 2;
            int destination = direction == 0 ? 2 : 0;
            int stage_slot = exchange ? 1 : origin;
            uint64_t flag_suboff = (exchange && direction == 1) ? 64u : 0u;
            uint8_t *flag_base = c->region + c->flag_off +
                (((size_t)stage_slot * ROCE_SLOTS + (seq & 1u)) * (size_t)flag_lanes(c) + (size_t)lane) * ROCE_FLAG_STRIDE +
                flag_suboff;
            uint32_t observed;
            if (flag_suboff) {
                uint64_t tv = __atomic_load_n((uint64_t *)flag_base, __ATOMIC_ACQUIRE);
                if (tv == 0ull) continue;
                observed = (uint32_t)(tv >> 32);
            } else {
                observed = __atomic_load_n((uint32_t *)flag_base, __ATOMIC_ACQUIRE);
            }
            if ((int32_t)(observed - seq) > 0) {
                snprintf(c->err, sizeof(c->err), "chain3 relay slot overwritten: rank %d seq %u saw %u",
                         origin, seq, observed);
                return -1;
            }
            if (observed != seq) continue;
#if defined(__aarch64__)
            __asm__ volatile("dmb oshld" ::: "memory");
#elif defined(__x86_64__)
            __asm__ volatile("lfence" ::: "memory");
#else
            __sync_synchronize();
#endif
            uint32_t offset, packs;
            stripe_range(nbytes, active_stripes, lane, &offset, &packs);
            uint64_t byte_off = (uint64_t)offset * 16u;
            uint32_t rel_bytes = packs * 16u;
            uint64_t stage_off = (exchange && direction == 1) ? (uint64_t)nbytes : 0u;
            uint8_t *received = c->region + c->recv_off +
                ((size_t)stage_slot * ROCE_SLOTS + (seq & 1u)) * c->slot_bytes + stage_off;
            if (post_fragment_at(c, seq, origin, destination, received + byte_off, lane,
                                 byte_off, rel_bytes, lane, 0u) != 0)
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
                snprintf(c->err, sizeof(c->err), "chain3 relay timed out after %.3f s: seq %u pending 0x%x",
                         (double)limit_ns / 1e9, seq, pending);
                return -1;
            }
        }
    }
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
        int exchange_chained_direct = 0;
        if (c->ring4 == 3 && exchange && (c->rank == 0 || c->rank == 2)) {
            // Post the far end's chunk to rank 1's unused self-receive slot first
            // so rank 1 can relay hop 2 while the direct chunk streams on the same QP.
            int far_peer = (c->rank == 0) ? 2 : 0;
            uint8_t *far_send = send + (size_t)far_peer * nbytes;
            uint64_t stage_off = (c->rank == 2) ? (uint64_t)nbytes : 0u;
            uint64_t flag_suboff = (c->rank == 2) ? 64u : 0u;
            for (int lane = 0; lane < active_stripes; lane++) {
                uint32_t offset, packs;
                stripe_range(nbytes, active_stripes, lane, &offset, &packs);
                uint64_t byte_off = (uint64_t)offset * 16u;
                if (post_fragment_at(c, seq, 1, 1, far_send + byte_off, lane,
                                     stage_off + byte_off, packs * 16u, lane, flag_suboff) != 0)
                    return -1;
            }
        }
        if (c->ring4 == 1 && exchange) {
            // Post the opposite rank's two disjoint halves first so the
            // neighbours can relay hop 2 while the direct neighbour payloads
            // traverse hop 1 on the same QPs. When split-half cut-through is
            // active (max_chunks == 1), chain opposite relay + progress +
            // direct neighbour + GPU flag into one ibv_post_send per (lane, dir).
            int next = (c->rank + 1) % c->world;
            int prev = (c->rank + c->world - 1) % c->world;
            int opp = (c->rank + 2) % c->world;
            uint8_t *opp_send = send + (size_t)opp * nbytes;
            uint32_t max_chunks = 0u;
            uint32_t frag_off[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t frag_len[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t full_off[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t full_len[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t frag_chk[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t frag_cnt[2 * ROCE_MAX_STRIPES] = {0};
            for (int lane = 0; lane < active_stripes; lane++) {
                uint32_t offset, packs;
                stripe_range(nbytes, active_stripes, lane, &offset, &packs);
                uint32_t first = (packs + ((seq + (uint32_t)lane) & 1u)) / 2;
                int f0 = 2 * lane, f1 = 2 * lane + 1;
                full_off[f0] = full_off[f1] = offset * 16u;
                full_len[f0] = full_len[f1] = packs * 16u;
                frag_off[f0] = offset * 16u;
                frag_len[f0] = first * 16u;
                frag_off[f1] = (offset + first) * 16u;
                frag_len[f1] = (packs - first) * 16u;
                for (int f = f0; f <= f1; f++) {
                    uint32_t chk = single_lane ? 0u : ring4_cutthrough_chunk(nbytes, frag_len[f]);
                    frag_chk[f] = chk;
                    if (chk > 0u) {
                        uint32_t cnt = (frag_len[f] + chk - 1u) / chk;
                        frag_cnt[f] = cnt;
                        if (cnt > max_chunks) max_chunks = cnt;
                    }
                }
            }
            if (max_chunks == 0u) {
                for (int lane = 0; lane < active_stripes; lane++) {
                    int f0 = 2 * lane, f1 = 2 * lane + 1;
                    if (post_fragment(c, seq, next, next, opp_send, lane,
                                      frag_off[f0], frag_len[f0], f0) != 0)
                        return -1;
                    if (post_fragment(c, seq, prev, prev, opp_send, lane,
                                      frag_off[f1], frag_len[f1], f1) != 0)
                        return -1;
                }
            } else if (max_chunks == 1u) {
                for (int lane = 0; lane < active_stripes; lane++) {
                    for (int dir = 0; dir < 2; dir++) {
                        int f = 2 * lane + dir;
                        int nb = (dir == 0) ? next : prev;
                        uint8_t *nb_send = send + (size_t)nb * nbytes;
                        if (frag_chk[f] > 0u) {
                            if (post_split_half(c, seq, nb, c->rank, nb,
                                                opp_send, lane, frag_off[f], frag_len[f], f,
                                                nb_send, full_off[f], full_len[f], lane) != 0)
                                return -1;
                        } else {
                            if (post_fragment(c, seq, nb, nb, opp_send, lane,
                                              frag_off[f], frag_len[f], f) != 0)
                                return -1;
                            if (post_fragment(c, seq, c->rank, nb, nb_send, lane,
                                              full_off[f], full_len[f], lane) != 0)
                                return -1;
                        }
                    }
                }
                exchange_chained_direct = 1;
            } else {
                for (uint32_t ci = 0; ci < max_chunks; ci++) {
                    for (int lane = 0; lane < active_stripes; lane++) {
                        for (int dir = 0; dir < 2; dir++) {
                            int f = 2 * lane + dir;
                            int nb = (dir == 0) ? next : prev;
                            if (frag_chk[f] == 0u) {
                                if (ci == 0u &&
                                    post_fragment(c, seq, nb, nb, opp_send, lane,
                                                  frag_off[f], frag_len[f], f) != 0)
                                    return -1;
                                continue;
                            }
                            if (ci >= frag_cnt[f]) continue;
                            uint32_t off = ci * frag_chk[f];
                            uint32_t rem = frag_len[f] - off;
                            uint32_t cbytes = (rem > frag_chk[f]) ? frag_chk[f] : rem;
                            uint64_t pval = ((uint64_t)seq << 32) | (uint64_t)(ci + 1u);
                            if (post_chunk_progress(c, seq, nb, nb, opp_send, lane,
                                                    (uint64_t)frag_off[f] + off, cbytes, f, pval) != 0)
                                return -1;
                        }
                    }
                }
            }
        }
        if (c->ring4 == 1 && !exchange && !single_lane && nbytes >= 8192u) {
            // Split-half cut-through broadcast on ring4: chain each neighbour's
            // relayed half + progress word + local-only half + GPU flag into
            // one ibv_post_send per (lane, dir) so hop-2 starts immediately
            // behind loc_bytes with zero extra doorbells.
            int next = (c->rank + 1) % c->world;
            int prev = (c->rank + c->world - 1) % c->world;
            uint32_t max_chunks = 0u;
            uint32_t rel_off[2 * ROCE_MAX_STRIPES] = {0}, rel_len[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t loc_off[2 * ROCE_MAX_STRIPES] = {0}, loc_len[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t full_off[2 * ROCE_MAX_STRIPES] = {0}, full_len[2 * ROCE_MAX_STRIPES] = {0};
            uint32_t frag_chk[2 * ROCE_MAX_STRIPES] = {0}, frag_cnt[2 * ROCE_MAX_STRIPES] = {0};
            for (int lane = 0; lane < active_stripes; lane++) {
                uint32_t offset, packs;
                stripe_range(nbytes, active_stripes, lane, &offset, &packs);
                uint32_t first = (packs + ((seq + (uint32_t)lane) & 1u)) / 2;
                int f0 = 2 * lane, f1 = 2 * lane + 1;
                full_off[f0] = full_off[f1] = offset * 16u;
                full_len[f0] = full_len[f1] = packs * 16u;
                // dir 0 -> next relays [offset .. offset+first), local is [offset+first .. offset+packs)
                rel_off[f0] = offset * 16u;
                rel_len[f0] = first * 16u;
                loc_off[f0] = (offset + first) * 16u;
                loc_len[f0] = (packs - first) * 16u;
                // dir 1 -> prev relays [offset+first .. offset+packs), local is [offset .. offset+first)
                rel_off[f1] = (offset + first) * 16u;
                rel_len[f1] = (packs - first) * 16u;
                loc_off[f1] = offset * 16u;
                loc_len[f1] = first * 16u;
                for (int f = f0; f <= f1; f++) {
                    uint32_t chk = ring4_cutthrough_chunk(nbytes, rel_len[f]);
                    frag_chk[f] = chk;
                    if (chk > 0u) {
                        uint32_t cnt = (rel_len[f] + chk - 1u) / chk;
                        frag_cnt[f] = cnt;
                        if (cnt > max_chunks) max_chunks = cnt;
                    }
                }
            }
            if (max_chunks == 0u) {
                for (int step = 1; step < c->world; step++) {
                    int p = (c->rank + step) % c->world;
                    if (adjacent(c->world, c->rank, p, c->ring4)) {
                        if (post_peer(c, seq, nbytes, c->rank, p, send) != 0) return -1;
                    }
                }
            } else if (max_chunks == 1u) {
                for (int lane = 0; lane < active_stripes; lane++) {
                    for (int dir = 0; dir < 2; dir++) {
                        int f = 2 * lane + dir;
                        int nb = (dir == 0) ? next : prev;
                        if (frag_chk[f] > 0u) {
                            if (post_split_half(c, seq, c->rank, c->rank, nb,
                                                send, lane, rel_off[f], rel_len[f], lane,
                                                send, loc_off[f], loc_len[f], lane) != 0)
                                return -1;
                        } else {
                            if (post_fragment(c, seq, c->rank, nb, send, lane,
                                              full_off[f], full_len[f], lane) != 0)
                                return -1;
                        }
                    }
                }
            } else {
                for (uint32_t ci = 0; ci < max_chunks; ci++) {
                    for (int lane = 0; lane < active_stripes; lane++) {
                        for (int dir = 0; dir < 2; dir++) {
                            int f = 2 * lane + dir;
                            int nb = (dir == 0) ? next : prev;
                            if (frag_chk[f] == 0u || ci >= frag_cnt[f]) continue;
                            uint32_t off = ci * frag_chk[f];
                            uint32_t rem = rel_len[f] - off;
                            uint32_t cbytes = (rem > frag_chk[f]) ? frag_chk[f] : rem;
                            uint64_t pval = ((uint64_t)seq << 32) | (uint64_t)(ci + 1u);
                            if (post_chunk_progress(c, seq, c->rank, nb, send, lane,
                                                    (uint64_t)rel_off[f] + off, cbytes, lane, pval) != 0)
                                return -1;
                        }
                    }
                }
                for (int lane = 0; lane < active_stripes; lane++) {
                    for (int dir = 0; dir < 2; dir++) {
                        int f = 2 * lane + dir;
                        int nb = (dir == 0) ? next : prev;
                        if (frag_chk[f] > 0u) {
                            if (post_fragment(c, seq, c->rank, nb, send, lane,
                                              loc_off[f], loc_len[f], lane) != 0)
                                return -1;
                        } else {
                            if (post_fragment(c, seq, c->rank, nb, send, lane,
                                              full_off[f], full_len[f], lane) != 0)
                                return -1;
                        }
                    }
                }
            }
        } else if (!exchange_chained_direct) {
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
    }
    trace_mark(c, seq, TRACE_POSTED);
    if (c->ring4 == 1) {
        if (relay_both_directions_mode(c, seq, nbytes, exchange, single_lane) != 0) return -1;
        trace_mark(c, seq, TRACE_RELAYED);
    } else if (c->ring4 == 3 && c->rank == 1) {
        if (relay_chain3_mode(c, seq, nbytes, exchange, single_lane) != 0) return -1;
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

/* ============================================================================
 * Direct-MR 4-node RoCE mesh (roce_mesh_t)
 *
 * Exposes arbitrary-offset Direct-MR RDMA_WRITE + inline 8-byte flag into a
 * caller-owned GPU-visible slab plus an RDMA control broadcast channel:
 *   - ring4 == 1: 1-hop direct RDMA to CW ((r+1)&3) and CCW ((r+3)&3) on
 *     dedicated per-rail QPs, plus 2-hop cut-through pipelined dual-path
 *     relay to the opposite rank (r^2): rail 0 via CW, rail 1 via CCW.
 *   - ring4 == 0: 1-hop direct RDMA to all 3 peers across up to 2 rails.
 * Every QP has a single owner thread (no locks on the hot path).
 * ============================================================================ */

#define ROCE_MESH_ABI_VERSION 2u
#define ROCE_MESH_WORLD 4
#define ROCE_MESH_MAX_WORLD 8
#define ROCE_MESH_RELAY_SLOTS 64u
#define ROCE_MESH_RELAY_CHUNK (256u * 1024u)
#define ROCE_MESH_CTRL_SLOTS 64u
#define ROCE_MESH_CTRL_SLOT_BYTES 4096u
#define ROCE_MESH_CTRL_MAX_PAYLOAD 4080u
#define ROCE_MESH_CTRL_TRAILER_OFF 4080u
#define ROCE_MESH_SEND_DEPTH 512
#define ROCE_MESH_INTERNAL_WR_ID UINT64_MAX
#define ROCE_MESH_CREDIT_WR_ID (UINT64_MAX - 1ull)
#define ROCE_MESH_CTRL_FWD_WR_ID (UINT64_MAX - 2ull)
#define ROCE_MESH_DONE_RING_CAP 256u
#define ROCE_MESH_DESC_WIRE_BYTES 48u
#define ROCE_MESH_MAX_SEGS 4
#define ROCE_MESH_OP_RING_CAP 16u
#define ROCE_MESH_OP_FLAG_STRIDE 1024u

typedef struct sparknet_roce_mesh_seg_s {
    uint64_t send_off;
    uint64_t recv_off;
    uint64_t nbytes;
    uint64_t stride;
} roce_mesh_seg_t;

typedef enum sparknet_roce_mesh_op_kind_e {
    ROCE_MESH_OP_NONE = 0,
    ROCE_MESH_OP_ALLTOALL = 1,
    ROCE_MESH_OP_ALLGATHER_RING = 2,
} roce_mesh_op_kind_t;

typedef struct {
    int op_kind;
    int n_segs;
    uint64_t seq;
    roce_mesh_seg_t segs[ROCE_MESH_MAX_SEGS];
} roce_mesh_op_t;

typedef struct {
    uint64_t seq_head;
    uint64_t remote_data_off;
    uint64_t remote_flag_off;
    uint64_t flag_val;
    uint32_t data_bytes;
    uint32_t flags; /* bit 0: has_flag */
    uint64_t seq_tail;
    uint64_t pad[2];
} roce_mesh_relay_desc_t;

_Static_assert(sizeof(roce_mesh_relay_desc_t) == 64, "roce_mesh_relay_desc_t must be 64 bytes");

typedef struct {
    uint32_t abi, world, rank, ring4;
    uint64_t slab_addr, slab_bytes;
    uint64_t aux_addr, aux_bytes;
    uint8_t n_hca, n_stripes, pad0[2];
    uint32_t slab_rkey[ROCE_MAX_LOCAL_HCAS];
    uint32_t aux_rkey[ROCE_MAX_LOCAL_HCAS];
    uint16_t lid[ROCE_MAX_LOCAL_HCAS];
    uint8_t gid[ROCE_MAX_LOCAL_HCAS][16];
    uint32_t mtu[ROCE_MAX_LOCAL_HCAS];
    /* ring4==1: indexed by dir (0=CW, 1=CCW) and rail/lane (0..1). */
    uint8_t dir_hca[2][2];
    uint32_t dir_direct_qpn[2][2];
    uint32_t dir_relay_hop1_qpn[2];
    uint32_t dir_relay_hop2_qpn[2];
    uint32_t dir_ctrl_qpn[2];
    /* ring4==0: indexed by peer (0..ROCE_MESH_MAX_WORLD-1) and rail (0..1). */
    uint8_t sw_hca[ROCE_MESH_MAX_WORLD][2];
    uint32_t sw_direct_qpn[ROCE_MESH_MAX_WORLD][2];
    uint32_t sw_ctrl_qpn[ROCE_MESH_MAX_WORLD];
} roce_mesh_blob_t;

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_mr *slab_mr;
    struct ibv_mr *aux_mr;
    uint16_t lid;
    union ibv_gid gid;
    int gid_index;
    enum ibv_mtu mtu;
    uint32_t max_inline_data;
} roce_mesh_hca_t;

typedef struct roce_mesh {
    int rank, world, ring4, n_hca, n_stripes, traffic_class;
    void *slab_ptr;
    size_t slab_bytes;
    uint8_t *aux_buf;
    size_t aux_bytes;
    size_t ctrl_rx_off;
    size_t ctrl_tx_off;
    size_t ctrl_fwd_off;
    size_t relay_desc_off;
    size_t relay_credit_off;
    size_t relay_data_off;

    roce_mesh_hca_t hca[ROCE_MAX_LOCAL_HCAS];

    /* Peer remote memory keys & addresses (indexed by peer rank 0..world-1). */
    uint64_t peer_slab_addr[ROCE_MESH_MAX_WORLD];
    uint64_t peer_slab_bytes[ROCE_MESH_MAX_WORLD];
    uint64_t peer_aux_addr[ROCE_MESH_MAX_WORLD];
    uint32_t peer_slab_rkey[ROCE_MESH_MAX_WORLD][2];
    uint32_t peer_aux_rkey[ROCE_MESH_MAX_WORLD][2];

    /* ring4 == 1 QPs & CQs (dir 0 = CW = (r+1)&3, dir 1 = CCW = (r+3)&3). */
    int dir_peer[2];
    int dir_hca[2][2];
    struct ibv_cq *dir_direct_cq[2][2];
    struct ibv_qp *dir_direct_qp[2][2];
    struct ibv_cq *dir_relay_hop1_cq[2];
    struct ibv_qp *dir_relay_hop1_qp[2];
    struct ibv_cq *dir_relay_hop2_cq[2];
    struct ibv_qp *dir_relay_hop2_qp[2];
    struct ibv_cq *dir_ctrl_cq[2];
    struct ibv_qp *dir_ctrl_qp[2];

    /* ring4 == 0 QPs & CQs (indexed by peer 0..world-1 and rail 0..1). */
    int sw_hca[ROCE_MESH_MAX_WORLD][2];
    struct ibv_cq *sw_direct_cq[ROCE_MESH_MAX_WORLD][2];
    struct ibv_qp *sw_direct_qp[ROCE_MESH_MAX_WORLD][2];
    struct ibv_cq *sw_ctrl_cq[ROCE_MESH_MAX_WORLD];
    struct ibv_qp *sw_ctrl_qp[ROCE_MESH_MAX_WORLD];

    /* Relay hop-1 sender state (owned ONLY by caller's proxy thread). */
    uint64_t relay_tx_seq[2];
    uint64_t relay_done_ring[2][ROCE_MESH_DONE_RING_CAP];
    uint32_t relay_done_head[2];
    uint32_t relay_done_tail[2];

    /* Ctrl sender completion cache (owned ONLY by rank 0 main thread). */
    uint32_t ctrl_done_seq[ROCE_MESH_MAX_WORLD];
    int ctrl_done_valid[ROCE_MESH_MAX_WORLD];

    /* Relay thread state (ring4 == 1). */
    uint64_t proxy_cpu_mask[ROCE_CPU_WORDS];
    int proxy_cpu_count;
    int proxy_cpu_observed_plus1;
    int claimed_fast_cpu_plus1;
    atomic_uint relay_parked;
    pthread_t relay_thread;
    atomic_int running;
    atomic_int failed;
    /* Async Zero-SM collective worker state. */
    size_t worker_ctrl_off;
    int worker_timeout_ms;
    atomic_uint worker_parked;
    uint64_t worker_cpu_mask[ROCE_CPU_WORDS];
    int worker_cpu_count;
    int worker_claimed_fast_cpu_plus1;
    _Atomic uint64_t mesh_wake_epoch;
    _Atomic uint64_t worker_enq_seq;
    _Atomic uint64_t worker_done_seq;
    roce_mesh_op_t worker_ops[ROCE_MESH_OP_RING_CAP];
    pthread_t worker_thread;
    atomic_int worker_running;
    uint64_t direct_writes_posted;
    uint64_t relay_chunks_forwarded;
    uint64_t ctrl_sends_posted;
    char err[256];
} roce_mesh_t;

void roce_mesh_destroy(roce_mesh_t *m);

static inline void mesh_wake(roce_mesh_t *m) {
    if (!m) return;
    atomic_fetch_add_explicit(&m->mesh_wake_epoch, 1u, memory_order_seq_cst);
    if (atomic_exchange_explicit(&m->worker_parked, 0u, memory_order_seq_cst) != 0u) {
        futex_wake_private(&m->worker_parked);
    }
    if (atomic_exchange_explicit(&m->relay_parked, 0u, memory_order_seq_cst) != 0u) {
        futex_wake_private(&m->relay_parked);
    }
}

static void mesh_set_err(roce_mesh_t *m, const char *what, int e) {
    if (e != 0) {
        snprintf(m->err, sizeof(m->err), "%s: %s", what, strerror(e));
    } else {
        snprintf(m->err, sizeof(m->err), "%s", what);
    }
}

static int mesh_create_rc_qp(roce_mesh_t *m, int h, int cq_depth,
                             struct ibv_cq **cq_out, struct ibv_qp **qp_out) {
    roce_mesh_hca_t *hca = &m->hca[h];
    struct ibv_cq *cq = ibv_create_cq(hca->ctx, cq_depth, NULL, NULL, 0);
    if (!cq) {
        mesh_set_err(m, "ibv_create_cq(mesh)", errno);
        return -1;
    }
    struct ibv_qp_init_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.send_cq = cq;
    qa.recv_cq = cq;
    qa.qp_type = IBV_QPT_RC;
    qa.cap.max_send_wr = ROCE_MESH_SEND_DEPTH;
    qa.cap.max_recv_wr = 1;
    qa.cap.max_send_sge = 1;
    qa.cap.max_recv_sge = 1;
    qa.cap.max_inline_data = ROCE_MAX_INLINE_DATA;
    struct ibv_qp *qp = ibv_create_qp(hca->pd, &qa);
    if (!qp) {
        ibv_destroy_cq(cq);
        mesh_set_err(m, "ibv_create_qp(mesh)", errno);
        return -1;
    }
    if (qa.cap.max_inline_data > 0 &&
        (hca->max_inline_data == 0 || (uint32_t)qa.cap.max_inline_data < hca->max_inline_data)) {
        hca->max_inline_data = (uint32_t)qa.cap.max_inline_data;
    }
    struct ibv_qp_attr init;
    memset(&init, 0, sizeof(init));
    init.qp_state = IBV_QPS_INIT;
    init.pkey_index = 0;
    init.port_num = ROCE_PORT;
    init.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    int rc = ibv_modify_qp(qp, &init,
                           IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) {
        ibv_destroy_qp(qp);
        ibv_destroy_cq(cq);
        mesh_set_err(m, "ibv_modify_qp(INIT,mesh)", rc);
        return -1;
    }
    *cq_out = cq;
    *qp_out = qp;
    return 0;
}

static int mesh_connect_rc_qp(roce_mesh_t *m, struct ibv_qp *qp, int local_h,
                              const roce_mesh_blob_t *peer, int remote_h, uint32_t dest_qpn) {
    roce_mesh_hca_t *hca = &m->hca[local_h];
    struct ibv_qp_attr rtr;
    memset(&rtr, 0, sizeof(rtr));
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = (enum ibv_mtu)(peer->mtu[remote_h] < (uint32_t)hca->mtu
                                      ? peer->mtu[remote_h]
                                      : (uint32_t)hca->mtu);
    rtr.dest_qp_num = dest_qpn;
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
    rtr.ah_attr.grh.traffic_class = (uint8_t)m->traffic_class;
    int rc = ibv_modify_qp(qp, &rtr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) {
        mesh_set_err(m, "ibv_modify_qp(RTR,mesh)", rc);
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
    rc = ibv_modify_qp(qp, &rts,
                       IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        mesh_set_err(m, "ibv_modify_qp(RTS,mesh)", rc);
        return -1;
    }
    return 0;
}

static int mesh_open_hca(roce_mesh_t *m, int h, const char *name,
                         uint32_t gid_network, int gid_prefix) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (!list) {
        mesh_set_err(m, "ibv_get_device_list", errno);
        return -1;
    }
    struct ibv_device *dev = NULL;
    for (int i = 0; i < num; i++) {
        if (strcmp(ibv_get_device_name(list[i]), name) == 0) {
            dev = list[i];
            break;
        }
    }
    if (!dev) {
        ibv_free_device_list(list);
        snprintf(m->err, sizeof(m->err), "RDMA device %s not found", name);
        return -1;
    }
    roce_mesh_hca_t *hca = &m->hca[h];
    hca->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (!hca->ctx) {
        mesh_set_err(m, "ibv_open_device", errno);
        return -1;
    }
    struct ibv_port_attr port;
    if (ibv_query_port(hca->ctx, ROCE_PORT, &port) != 0) {
        mesh_set_err(m, "ibv_query_port", errno);
        return -1;
    }
    if (port.state != IBV_PORT_ACTIVE) {
        snprintf(m->err, sizeof(m->err), "RDMA device %s port %d not active", name, ROCE_PORT);
        return -1;
    }
    hca->lid = port.lid;
    hca->mtu = port.active_mtu;
    roce_hca_t tmp_gid;
    memset(&tmp_gid, 0, sizeof(tmp_gid));
    tmp_gid.ctx = hca->ctx;
    if (select_gid_into(&tmp_gid, m->err, sizeof(m->err), name, port.gid_tbl_len,
                        gid_network, gid_prefix) != 0) {
        return -1;
    }
    hca->gid = tmp_gid.gid;
    hca->gid_index = tmp_gid.gid_index;
    hca->pd = ibv_alloc_pd(hca->ctx);
    if (!hca->pd) {
        mesh_set_err(m, "ibv_alloc_pd", errno);
        return -1;
    }
    const int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    hca->slab_mr = ibv_reg_mr(hca->pd, m->slab_ptr, m->slab_bytes, acc);
    if (!hca->slab_mr) {
        mesh_set_err(m, "ibv_reg_mr(slab)", errno);
        return -1;
    }
    hca->aux_mr = ibv_reg_mr(hca->pd, m->aux_buf, m->aux_bytes, acc);
    if (!hca->aux_mr) {
        mesh_set_err(m, "ibv_reg_mr(aux)", errno);
        return -1;
    }
    hca->max_inline_data = ROCE_MAX_INLINE_DATA;
    return 0;
}

int roce_mesh_abi_version(void) { return (int)ROCE_MESH_ABI_VERSION; }
int roce_mesh_blob_size(void) { return (int)sizeof(roce_mesh_blob_t); }

static inline int mesh_uses_dir(const roce_mesh_t *m) {
    return m->ring4 == 1 || m->ring4 == 3;
}

static inline int mesh_is_relayed_peer(const roce_mesh_t *m, int peer) {
    if (m->ring4 == 1) return peer == (m->rank ^ 2);
    if (m->ring4 == 3) return (m->rank == 0 && peer == 2) || (m->rank == 2 && peer == 0);
    return 0;
}

roce_mesh_t *roce_mesh_create(
    int rank, int world, int ring4,
    void *slab_ptr, size_t slab_bytes,
    int n_hca, const char *const *hca_names,
    const uint32_t *gid_networks, const int *gid_prefixes,
    int n_stripes, const int *route_hca, int traffic_class,
    void *out_blob, char *err_buf, size_t err_cap
) {
    if (world < 2 || world > ROCE_MESH_MAX_WORLD || rank < 0 || rank >= world ||
        !slab_ptr || slab_bytes == 0 || !out_blob ||
        n_hca < 1 || n_hca > ROCE_MAX_LOCAL_HCAS || !hca_names ||
        !gid_networks || !gid_prefixes || !route_hca ||
        n_stripes < 1 || n_stripes > 2) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "invalid roce_mesh_create args");
        return NULL;
    }
    if ((ring4 != 0 && ring4 != 1 && ring4 != 3) ||
        (ring4 == 1 && world != 4) ||
        (ring4 == 3 && world != 3)) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "roce_mesh ring4 must be 0, 1 (world == 4), or 3 (world == 3)");
        return NULL;
    }
    roce_mesh_t *m = (roce_mesh_t *)calloc(1, sizeof(*m));
    if (!m) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "calloc(roce_mesh_t) failed");
        return NULL;
    }
    m->rank = rank;
    m->world = world;
    m->ring4 = ring4;
    m->n_hca = n_hca;
    m->n_stripes = n_stripes;
    m->traffic_class = traffic_class;
    m->slab_ptr = slab_ptr;
    m->slab_bytes = slab_bytes;
    atomic_store_explicit(&m->relay_parked, 0u, memory_order_relaxed);
    atomic_store_explicit(&m->worker_parked, 0u, memory_order_relaxed);
    atomic_store_explicit(&m->mesh_wake_epoch, 0u, memory_order_relaxed);
    if (ring4 == 3) {
        m->dir_peer[0] = (rank + 1 < world) ? (rank + 1) : -1; /* right: 0->1, 1->2 */
        m->dir_peer[1] = (rank > 0) ? (rank - 1) : -1;         /* left:  1->0, 2->1 */
    } else {
        m->dir_peer[0] = (rank + 1) & 3; /* CW */
        m->dir_peer[1] = (rank + 3) & 3; /* CCW */
    }

    m->ctrl_rx_off = 0u;
    m->ctrl_tx_off = m->ctrl_rx_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
    m->ctrl_fwd_off = m->ctrl_tx_off + (size_t)ROCE_MESH_MAX_WORLD * ROCE_MESH_CTRL_SLOT_BYTES;
    size_t off = m->ctrl_fwd_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
    if (mesh_uses_dir(m)) {
        size_t desc_bytes = (2u * (size_t)ROCE_MESH_RELAY_SLOTS * sizeof(roce_mesh_relay_desc_t) + 4095u) & ~(size_t)4095u;
        m->relay_desc_off = off;
        off += desc_bytes;
        m->relay_credit_off = off;
        off += 4096u;
        m->relay_data_off = off;
        off += 2u * (size_t)ROCE_MESH_RELAY_SLOTS * ROCE_MESH_RELAY_CHUNK;
    }
    m->aux_bytes = off;
    void *aux_ptr = NULL;
    if (posix_memalign(&aux_ptr, 4096, m->aux_bytes) != 0 || !aux_ptr) {
        snprintf(m->err, sizeof(m->err), "posix_memalign(aux %zu B) failed", m->aux_bytes);
        goto fail;
    }
    memset(aux_ptr, 0, m->aux_bytes);
    m->aux_buf = (uint8_t *)aux_ptr;

    if (ring4 == 1 || (ring4 == 3 && rank == 1)) {
        const char *cpu_env = getenv("SPARKNET_ROCE_MESH_RELAY_CPU");
        if (!cpu_env || !cpu_env[0]) cpu_env = "fast";
        int ncpu = resolve_proxy_cpus_claimed(cpu_env, m->proxy_cpu_mask,
                                              &m->claimed_fast_cpu_plus1,
                                              m->err, sizeof(m->err));
        if (ncpu < 0) goto fail;
        m->proxy_cpu_count = ncpu;
    }

    for (int h = 0; h < n_hca; h++) {
        if (mesh_open_hca(m, h, hca_names[h], gid_networks[h], gid_prefixes[h]) != 0) {
            goto fail;
        }
    }

    roce_mesh_blob_t blob;
    memset(&blob, 0, sizeof(blob));
    blob.abi = ROCE_MESH_ABI_VERSION;
    blob.world = (uint32_t)world;
    blob.rank = (uint32_t)rank;
    blob.ring4 = (uint32_t)ring4;
    blob.slab_addr = (uint64_t)(uintptr_t)slab_ptr;
    blob.slab_bytes = (uint64_t)slab_bytes;
    blob.aux_addr = (uint64_t)(uintptr_t)m->aux_buf;
    blob.aux_bytes = (uint64_t)m->aux_bytes;
    blob.n_hca = (uint8_t)n_hca;
    blob.n_stripes = (uint8_t)n_stripes;
    for (int h = 0; h < n_hca; h++) {
        blob.slab_rkey[h] = m->hca[h].slab_mr->rkey;
        blob.aux_rkey[h] = m->hca[h].aux_mr->rkey;
        blob.lid[h] = m->hca[h].lid;
        memcpy(blob.gid[h], m->hca[h].gid.raw, 16);
        blob.mtu[h] = (uint32_t)m->hca[h].mtu;
    }

    if (mesh_uses_dir(m)) {
        for (int dir = 0; dir < 2; dir++) {
            int p = m->dir_peer[dir];
            if (p < 0) continue;
            for (int r = 0; r < 2; r++) {
                int lane = (r < n_stripes) ? r : 0;
                int h = route_hca[p * n_stripes + lane];
                if (h < 0 || h >= n_hca) {
                    snprintf(m->err, sizeof(m->err), "invalid neighbor HCA %d for peer %d rail %d", h, p, r);
                    goto fail;
                }
                m->dir_hca[dir][r] = h;
                blob.dir_hca[dir][r] = (uint8_t)h;
                if (mesh_create_rc_qp(m, h, ROCE_MESH_SEND_DEPTH * 2,
                                      &m->dir_direct_cq[dir][r], &m->dir_direct_qp[dir][r]) != 0) {
                    goto fail;
                }
                blob.dir_direct_qpn[dir][r] = m->dir_direct_qp[dir][r]->qp_num;
            }
            int h0 = m->dir_hca[dir][0];
            int h1 = m->dir_hca[dir][1];
            if (mesh_create_rc_qp(m, h0, ROCE_MESH_SEND_DEPTH * 2,
                                  &m->dir_relay_hop1_cq[dir], &m->dir_relay_hop1_qp[dir]) != 0 ||
                mesh_create_rc_qp(m, h1, ROCE_MESH_SEND_DEPTH * 2,
                                  &m->dir_relay_hop2_cq[dir], &m->dir_relay_hop2_qp[dir]) != 0 ||
                mesh_create_rc_qp(m, h0, ROCE_MESH_SEND_DEPTH,
                                  &m->dir_ctrl_cq[dir], &m->dir_ctrl_qp[dir]) != 0) {
                goto fail;
            }
            blob.dir_relay_hop1_qpn[dir] = m->dir_relay_hop1_qp[dir]->qp_num;
            blob.dir_relay_hop2_qpn[dir] = m->dir_relay_hop2_qp[dir]->qp_num;
            blob.dir_ctrl_qpn[dir] = m->dir_ctrl_qp[dir]->qp_num;
        }
    } else {
        for (int p = 0; p < world; p++) {
            if (p == rank) continue;
            for (int r = 0; r < 2; r++) {
                int lane = (r < n_stripes) ? r : 0;
                int h = route_hca[p * n_stripes + lane];
                if (h < 0 || h >= n_hca) {
                    snprintf(m->err, sizeof(m->err), "invalid switched HCA %d for peer %d rail %d", h, p, r);
                    goto fail;
                }
                m->sw_hca[p][r] = h;
                blob.sw_hca[p][r] = (uint8_t)h;
                if (mesh_create_rc_qp(m, h, ROCE_MESH_SEND_DEPTH * 2,
                                      &m->sw_direct_cq[p][r], &m->sw_direct_qp[p][r]) != 0) {
                    goto fail;
                }
                blob.sw_direct_qpn[p][r] = m->sw_direct_qp[p][r]->qp_num;
            }
            int ch = m->sw_hca[p][0];
            if (mesh_create_rc_qp(m, ch, ROCE_MESH_SEND_DEPTH,
                                  &m->sw_ctrl_cq[p], &m->sw_ctrl_qp[p]) != 0) {
                goto fail;
            }
            blob.sw_ctrl_qpn[p] = m->sw_ctrl_qp[p]->qp_num;
        }
    }

    memcpy(out_blob, &blob, sizeof(blob));
    return m;

fail:
    if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "%s", m->err);
    roce_mesh_destroy(m);
    return NULL;
}

int roce_mesh_connect(roce_mesh_t *m, const void *all_blobs, size_t blobs_bytes) {
    if (!m || !all_blobs || blobs_bytes < sizeof(roce_mesh_blob_t) * (size_t)m->world) {
        if (m) snprintf(m->err, sizeof(m->err), "roce_mesh_connect: blob buffer too small");
        return -1;
    }
    const roce_mesh_blob_t *all = (const roce_mesh_blob_t *)all_blobs;
    for (int p = 0; p < m->world; p++) {
        if (all[p].abi != ROCE_MESH_ABI_VERSION || all[p].world != (uint32_t)m->world ||
            all[p].rank != (uint32_t)p || all[p].ring4 != (uint32_t)m->ring4 ||
            all[p].n_hca < 1 || all[p].n_hca > ROCE_MAX_LOCAL_HCAS ||
            all[p].aux_bytes != m->aux_bytes || all[p].slab_bytes == 0) {
            snprintf(m->err, sizeof(m->err), "rank %d published incompatible mesh blob", p);
            return -1;
        }
        m->peer_slab_addr[p] = all[p].slab_addr;
        m->peer_slab_bytes[p] = all[p].slab_bytes;
        m->peer_aux_addr[p] = all[p].aux_addr;
    }

    if (mesh_uses_dir(m)) {
        for (int dir = 0; dir < 2; dir++) {
            int nb = m->dir_peer[dir];
            if (nb < 0) continue;
            int peer_dir = dir ^ 1;
            for (int r = 0; r < 2; r++) {
                int lh = m->dir_hca[dir][r];
                int rh = (int)all[nb].dir_hca[peer_dir][r];
                if (rh < 0 || rh >= (int)all[nb].n_hca) {
                    snprintf(m->err, sizeof(m->err), "neighbor %d invalid HCA %d rail %d", nb, rh, r);
                    return -1;
                }
                m->peer_slab_rkey[nb][r] = all[nb].slab_rkey[rh];
                m->peer_aux_rkey[nb][r] = all[nb].aux_rkey[rh];
                if (mesh_connect_rc_qp(m, m->dir_direct_qp[dir][r], lh,
                                       &all[nb], rh, all[nb].dir_direct_qpn[peer_dir][r]) != 0) {
                    return -1;
                }
            }
            int lh0 = m->dir_hca[dir][0], rh0 = (int)all[nb].dir_hca[peer_dir][0];
            int lh1 = m->dir_hca[dir][1], rh1 = (int)all[nb].dir_hca[peer_dir][1];
            if (mesh_connect_rc_qp(m, m->dir_relay_hop1_qp[dir], lh0,
                                   &all[nb], rh0, all[nb].dir_relay_hop1_qpn[peer_dir]) != 0 ||
                mesh_connect_rc_qp(m, m->dir_relay_hop2_qp[dir], lh1,
                                   &all[nb], rh1, all[nb].dir_relay_hop2_qpn[peer_dir]) != 0 ||
                mesh_connect_rc_qp(m, m->dir_ctrl_qp[dir], lh0,
                                   &all[nb], rh0, all[nb].dir_ctrl_qpn[peer_dir]) != 0) {
                return -1;
            }
        }
    } else {
        for (int p = 0; p < m->world; p++) {
            if (p == m->rank) continue;
            for (int r = 0; r < 2; r++) {
                int lh = m->sw_hca[p][r];
                int rh = (int)all[p].sw_hca[m->rank][r];
                if (rh < 0 || rh >= (int)all[p].n_hca) {
                    snprintf(m->err, sizeof(m->err), "peer %d invalid switched HCA %d", p, rh);
                    return -1;
                }
                m->peer_slab_rkey[p][r] = all[p].slab_rkey[rh];
                m->peer_aux_rkey[p][r] = all[p].aux_rkey[rh];
                if (mesh_connect_rc_qp(m, m->sw_direct_qp[p][r], lh,
                                       &all[p], rh, all[p].sw_direct_qpn[m->rank][r]) != 0) {
                    return -1;
                }
            }
            int ch = m->sw_hca[p][0];
            int rch = (int)all[p].sw_hca[m->rank][0];
            if (mesh_connect_rc_qp(m, m->sw_ctrl_qp[p], ch,
                                   &all[p], rch, all[p].sw_ctrl_qpn[m->rank]) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static int mesh_place_relay_thread(roce_mesh_t *m) {
#ifdef __linux__
    prctl(PR_SET_NAME, "sparknet-relay", 0, 0, 0);
    if (m->proxy_cpu_count > 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (long cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (mask_test(m->proxy_cpu_mask, cpu)) CPU_SET(cpu, &set);
        }
        if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
            mesh_set_err(m, "pthread_setaffinity_np(mesh)", errno);
            return -1;
        }
        int obs = sched_getcpu();
        if (obs >= 0) m->proxy_cpu_observed_plus1 = obs + 1;
    }
    apply_proxy_rt_prio();
#else
    (void)m;
#endif
    return 0;
}

static void mesh_ensure_relay_affinity(roce_mesh_t *m) {
#ifdef __linux__
    if (m->proxy_cpu_count <= 0) return;
    int cpu = sched_getcpu();
    if (cpu >= 0 && cpu < CPU_SETSIZE && mask_test(m->proxy_cpu_mask, cpu)) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (long c = 0; c < CPU_SETSIZE; c++) {
        if (mask_test(m->proxy_cpu_mask, c)) CPU_SET(c, &set);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)m;
#endif
}

static void *mesh_relay_main(void *arg) {
    roce_mesh_t *m = (roce_mesh_t *)arg;
    if (mesh_place_relay_thread(m) != 0) {
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return NULL;
    }

    uint64_t rx_seq[2] = {1u, 1u};
    uint64_t fwd_done_seq[2] = {0u, 0u};
    uint64_t last_credit_sent[2] = {0u, 0u};
    uint64_t hop2_sig_pending[2] = {0u, 0u};
    uint32_t ctrl_fwd_seq = 0u;
    uint64_t idle_spin_ns = configured_idle_spin_ns();
    if (60ull * 1000000ull > idle_spin_ns) idle_spin_ns = 60ull * 1000000ull;
    uint64_t max_sleep_us = configured_idle_sleep_us();
    init_host_wake_env();
    uint64_t seen_wake_epoch = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_acquire);
    uint64_t idle_since_ns = 0u;
    uint32_t idle_iters = 0u;

    while (atomic_load_explicit(&m->running, memory_order_acquire)) {
        int did_work = 0;

        /* 1. Check incoming hop-1 relay descriptors on FWD_CW (s=0) and FWD_CCW (s=1). */
        for (int s = 0; s < 2; s++) {
            uint32_t slot = (uint32_t)((rx_seq[s] - 1u) & (ROCE_MESH_RELAY_SLOTS - 1u));
            size_t doff = m->relay_desc_off + ((size_t)s * ROCE_MESH_RELAY_SLOTS + slot) * sizeof(roce_mesh_relay_desc_t);
            roce_mesh_relay_desc_t *d = (roce_mesh_relay_desc_t *)(m->aux_buf + doff);
            uint64_t sh = atomic_load_explicit((_Atomic uint64_t *)&d->seq_head, memory_order_acquire);
            if (sh == rx_seq[s] &&
                atomic_load_explicit((_Atomic uint64_t *)&d->seq_tail, memory_order_acquire) == rx_seq[s]) {
                int out_dir = s;
                int out_peer = m->dir_peer[out_dir];
                int out_h = m->dir_hca[out_dir][1];
                roce_mesh_hca_t *hca = &m->hca[out_h];
                uint64_t rdata_off = d->remote_data_off;
                uint64_t rflag_off = d->remote_flag_off;
                uint64_t fval = d->flag_val;
                uint32_t dbytes = d->data_bytes;
                uint32_t flags = d->flags;
                int has_flag = (flags & 1u) != 0u;

                struct ibv_sge sge_data, sge_flag;
                struct ibv_send_wr wr_data, wr_flag, *head = NULL, *bad = NULL;

                if (dbytes > 0u) {
                    size_t loff = m->relay_data_off +
                        ((size_t)s * ROCE_MESH_RELAY_SLOTS + slot) * ROCE_MESH_RELAY_CHUNK;
                    memset(&wr_data, 0, sizeof(wr_data));
                    sge_data.addr = (uint64_t)(uintptr_t)(m->aux_buf + loff);
                    sge_data.length = dbytes;
                    sge_data.lkey = hca->aux_mr->lkey;
                    wr_data.wr_id = has_flag ? ROCE_MESH_INTERNAL_WR_ID : rx_seq[s];
                    wr_data.sg_list = &sge_data;
                    wr_data.num_sge = 1;
                    wr_data.opcode = IBV_WR_RDMA_WRITE;
                    wr_data.send_flags = (dbytes <= hca->max_inline_data ? IBV_SEND_INLINE : 0) |
                                         (has_flag ? 0 : IBV_SEND_SIGNALED);
                    wr_data.wr.rdma.remote_addr = m->peer_slab_addr[out_peer] + rdata_off;
                    wr_data.wr.rdma.rkey = m->peer_slab_rkey[out_peer][1];
                    wr_data.next = has_flag ? &wr_flag : NULL;
                    head = &wr_data;
                }
                if (has_flag) {
                    memset(&wr_flag, 0, sizeof(wr_flag));
                    sge_flag.addr = (uint64_t)(uintptr_t)&fval;
                    sge_flag.length = sizeof(fval);
                    sge_flag.lkey = 0;
                    wr_flag.wr_id = rx_seq[s];
                    wr_flag.sg_list = &sge_flag;
                    wr_flag.num_sge = 1;
                    wr_flag.opcode = IBV_WR_RDMA_WRITE;
                    wr_flag.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
                    wr_flag.wr.rdma.remote_addr = m->peer_slab_addr[out_peer] + rflag_off;
                    wr_flag.wr.rdma.rkey = m->peer_slab_rkey[out_peer][1];
                    wr_flag.next = NULL;
                    if (!head) head = &wr_flag;
                }
                if (head) {
                    int rc = ibv_post_send(m->dir_relay_hop2_qp[out_dir], head, &bad);
                    if (rc != 0) {
                        mesh_set_err(m, "ibv_post_send(relay_hop2)", rc);
                        atomic_store_explicit(&m->failed, 1, memory_order_release);
                        return NULL;
                    }
                    hop2_sig_pending[out_dir]++;
                    m->relay_chunks_forwarded++;
                }
                rx_seq[s]++;
                did_work = 1;
            }
        }

        /* 2. On Rank 1, forward Rank 0 -> Rank 2 RDMA control packets over CW. */
        if (m->rank == 1) {
            uint32_t cslot = ctrl_fwd_seq & (ROCE_MESH_CTRL_SLOTS - 1u);
            uint8_t *slot_ptr = m->aux_buf + m->ctrl_fwd_off + (size_t)cslot * ROCE_MESH_CTRL_SLOT_BYTES;
            _Atomic uint64_t *tr = (_Atomic uint64_t *)(slot_ptr + ROCE_MESH_CTRL_TRAILER_OFF);
            uint64_t tval = atomic_load_explicit(tr, memory_order_acquire);
            if ((uint32_t)tval == (ctrl_fwd_seq + 1u)) {
                uint32_t plen = (uint32_t)(tval >> 32);
                if (plen > 0u && plen <= ROCE_MESH_CTRL_MAX_PAYLOAD) {
                    int out_dir = 0; /* CW: Rank 1 -> Rank 2 */
                    int out_peer = m->dir_peer[out_dir];
                    roce_mesh_hca_t *hca = &m->hca[m->dir_hca[out_dir][1]];
                    uint64_t rbase = m->peer_aux_addr[out_peer] + m->ctrl_rx_off +
                                     (size_t)cslot * ROCE_MESH_CTRL_SLOT_BYTES;
                    struct ibv_sge sge_p, sge_t;
                    struct ibv_send_wr wr_p, wr_t, *bad = NULL;
                    memset(&wr_p, 0, sizeof(wr_p));
                    memset(&wr_t, 0, sizeof(wr_t));
                    sge_p.addr = (uint64_t)(uintptr_t)slot_ptr;
                    sge_p.length = plen;
                    sge_p.lkey = hca->aux_mr->lkey;
                    wr_p.wr_id = ROCE_MESH_CTRL_FWD_WR_ID;
                    wr_p.sg_list = &sge_p;
                    wr_p.num_sge = 1;
                    wr_p.opcode = IBV_WR_RDMA_WRITE;
                    wr_p.send_flags = (plen <= hca->max_inline_data) ? IBV_SEND_INLINE : 0;
                    wr_p.wr.rdma.remote_addr = rbase;
                    wr_p.wr.rdma.rkey = m->peer_aux_rkey[out_peer][1];
                    wr_p.next = &wr_t;

                    sge_t.addr = (uint64_t)(uintptr_t)&tval;
                    sge_t.length = sizeof(tval);
                    sge_t.lkey = 0;
                    wr_t.wr_id = ROCE_MESH_CTRL_FWD_WR_ID;
                    wr_t.sg_list = &sge_t;
                    wr_t.num_sge = 1;
                    wr_t.opcode = IBV_WR_RDMA_WRITE;
                    wr_t.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
                    wr_t.wr.rdma.remote_addr = rbase + ROCE_MESH_CTRL_TRAILER_OFF;
                    wr_t.wr.rdma.rkey = m->peer_aux_rkey[out_peer][1];
                    wr_t.next = NULL;

                    int rc = ibv_post_send(m->dir_relay_hop2_qp[out_dir], &wr_p, &bad);
                    if (rc != 0) {
                        mesh_set_err(m, "ibv_post_send(ctrl_fwd)", rc);
                        atomic_store_explicit(&m->failed, 1, memory_order_release);
                        return NULL;
                    }
                    hop2_sig_pending[out_dir]++;
                    ctrl_fwd_seq++;
                    did_work = 1;
                }
            }
        }

        /* 3. Reap hop-2 completions and return flow-control credits to hop-1 origin. */
        for (int s = 0; s < 2; s++) {
            if (hop2_sig_pending[s] > 0u) {
                struct ibv_wc wcs[32];
                int n = ibv_poll_cq(m->dir_relay_hop2_cq[s], 32, wcs);
                if (n < 0) {
                    mesh_set_err(m, "ibv_poll_cq(relay_hop2)", errno);
                    atomic_store_explicit(&m->failed, 1, memory_order_release);
                    return NULL;
                }
                if (n > 0) {
                    hop2_sig_pending[s] -= (uint64_t)n;
                }
                for (int i = 0; i < n; i++) {
                    if (wcs[i].status != IBV_WC_SUCCESS) {
                        snprintf(m->err, sizeof(m->err), "relay_hop2 WC error %d (%s)",
                                 wcs[i].status, ibv_wc_status_str(wcs[i].status));
                        atomic_store_explicit(&m->failed, 1, memory_order_release);
                        return NULL;
                    }
                    if (wcs[i].wr_id != ROCE_MESH_CREDIT_WR_ID &&
                        wcs[i].wr_id != ROCE_MESH_CTRL_FWD_WR_ID &&
                        wcs[i].wr_id != ROCE_MESH_INTERNAL_WR_ID) {
                        if (wcs[i].wr_id > fwd_done_seq[s]) {
                            fwd_done_seq[s] = wcs[i].wr_id;
                        }
                    }
                    did_work = 1;
                }
            }
            uint64_t done = fwd_done_seq[s];
            uint64_t sent = last_credit_sent[s];
            if (done > sent && (done - sent >= 4u || done == rx_seq[s] - 1u)) {
                int in_dir = s ^ 1;
                int in_peer = m->dir_peer[in_dir];
                uint64_t cval = done;
                struct ibv_sge sge_c;
                struct ibv_send_wr wr_c, *bad = NULL;
                memset(&wr_c, 0, sizeof(wr_c));
                sge_c.addr = (uint64_t)(uintptr_t)&cval;
                sge_c.length = sizeof(cval);
                sge_c.lkey = 0;
                wr_c.wr_id = ROCE_MESH_CREDIT_WR_ID;
                wr_c.sg_list = &sge_c;
                wr_c.num_sge = 1;
                wr_c.opcode = IBV_WR_RDMA_WRITE;
                wr_c.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
                wr_c.wr.rdma.remote_addr =
                    m->peer_aux_addr[in_peer] + m->relay_credit_off + (size_t)s * 64u;
                wr_c.wr.rdma.rkey = m->peer_aux_rkey[in_peer][1];
                int rc = ibv_post_send(m->dir_relay_hop2_qp[in_dir], &wr_c, &bad);
                if (rc != 0) {
                    mesh_set_err(m, "ibv_post_send(relay_credit)", rc);
                    atomic_store_explicit(&m->failed, 1, memory_order_release);
                    return NULL;
                }
                hop2_sig_pending[in_dir]++;
                last_credit_sent[s] = done;
                did_work = 1;
            }
        }

        if (did_work) {
            idle_iters = 0u;
            idle_since_ns = 0u;
        } else {
            idle_iters++;
            if ((idle_iters & 1023u) == 0u) {
                mesh_ensure_relay_affinity(m);
            }
            if ((idle_iters & 63u) == 0u) {
                int host_wake = atomic_load_explicit(&g_host_wake, memory_order_relaxed);
                uint64_t now = idle_now_ns();
                uint64_t cur_epoch = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_acquire);
                int op_pending =
                    atomic_load_explicit(&m->worker_enq_seq, memory_order_acquire) >
                    atomic_load_explicit(&m->worker_done_seq, memory_order_acquire);
                uint64_t threshold_ns = op_pending ? ROCE_POLL_BUSY_SPIN_NS : idle_spin_ns;
                if (cur_epoch != seen_wake_epoch) {
                    seen_wake_epoch = cur_epoch;
                    idle_since_ns = now;
                } else if (idle_since_ns == 0u) {
                    idle_since_ns = now;
                } else if (now - idle_since_ns >= threshold_ns &&
                           fwd_done_seq[0] == rx_seq[0] - 1u &&
                           fwd_done_seq[1] == rx_seq[1] - 1u &&
                           hop2_sig_pending[0] == 0u &&
                           hop2_sig_pending[1] == 0u) {
                    atomic_store_explicit(&m->relay_parked, 1u, memory_order_seq_cst);
                    uint64_t recheck = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_seq_cst);
                    int recheck_pending =
                        atomic_load_explicit(&m->worker_enq_seq, memory_order_acquire) >
                        atomic_load_explicit(&m->worker_done_seq, memory_order_acquire);
                    int has_rx = 0;
                    for (int s = 0; s < 2; s++) {
                        uint32_t slot = (uint32_t)((rx_seq[s] - 1u) & (ROCE_MESH_RELAY_SLOTS - 1u));
                        size_t doff = m->relay_desc_off + ((size_t)s * ROCE_MESH_RELAY_SLOTS + slot) * sizeof(roce_mesh_relay_desc_t);
                        roce_mesh_relay_desc_t *d = (roce_mesh_relay_desc_t *)(m->aux_buf + doff);
                        if (atomic_load_explicit((_Atomic uint64_t *)&d->seq_head, memory_order_acquire) == rx_seq[s]) {
                            has_rx = 1;
                        }
                    }
                    if (recheck != seen_wake_epoch || has_rx ||
                        !atomic_load_explicit(&m->running, memory_order_acquire)) {
                        atomic_store_explicit(&m->relay_parked, 0u, memory_order_release);
                        seen_wake_epoch = recheck;
                        idle_since_ns = idle_now_ns();
                        continue;
                    }
                    if (recheck_pending) {
                        struct timespec ts = {0, (long)(ROCE_POLL_BUSY_SLEEP_US * 1000ull)};
                        futex_wait_private(&m->relay_parked, 1u, &ts);
                    } else if (host_wake) {
                        futex_wait_private(&m->relay_parked, 1u, NULL);
                    } else if (max_sleep_us > 0u) {
                        struct timespec ts = {
                            (time_t)(max_sleep_us / 1000000ull),
                            (long)((max_sleep_us % 1000000ull) * 1000ull),
                        };
                        futex_wait_private(&m->relay_parked, 1u, &ts);
                    } else {
                        struct timespec nap = {0, 50000L};
                        nanosleep(&nap, NULL);
                    }
                    atomic_store_explicit(&m->relay_parked, 0u, memory_order_release);
                    seen_wake_epoch = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_acquire);
                    idle_iters = 0u;
                    if (!recheck_pending || seen_wake_epoch != recheck) {
                        idle_since_ns = idle_now_ns();
                    }
                }
            }
        }
    }
    return NULL;
}

int roce_mesh_start(roce_mesh_t *m) {
    if (!m) return -1;
    if (m->ring4 == 0 || (m->ring4 == 3 && m->rank != 1)) return 0;
    if (atomic_load_explicit(&m->running, memory_order_acquire)) return 0;
    atomic_store_explicit(&m->relay_parked, 0u, memory_order_release);
    atomic_store_explicit(&m->failed, 0, memory_order_release);
    atomic_store_explicit(&m->running, 1, memory_order_release);
    int rc = pthread_create(&m->relay_thread, NULL, mesh_relay_main, m);
    if (rc != 0) {
        atomic_store_explicit(&m->running, 0, memory_order_release);
        mesh_set_err(m, "pthread_create(mesh_relay)", rc);
        return -1;
    }
    return 0;
}

void roce_mesh_stop(roce_mesh_t *m) {
    if (!m) return;
    if (atomic_exchange(&m->running, 0)) {
        mesh_wake(m);
        pthread_join(m->relay_thread, NULL);
    }
}

static int mesh_drain_hop1_cq(roce_mesh_t *m, int dir) {
    struct ibv_wc wcs[32];
    int n = ibv_poll_cq(m->dir_relay_hop1_cq[dir], 32, wcs);
    if (n < 0) {
        mesh_set_err(m, "ibv_poll_cq(relay_hop1)", errno);
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (wcs[i].status != IBV_WC_SUCCESS) {
            snprintf(m->err, sizeof(m->err), "relay_hop1 WC error %d (%s)",
                     wcs[i].status, ibv_wc_status_str(wcs[i].status));
            atomic_store_explicit(&m->failed, 1, memory_order_release);
            return -1;
        }
        if (wcs[i].wr_id != ROCE_MESH_INTERNAL_WR_ID) {
            uint32_t next_tail = (m->relay_done_tail[dir] + 1u) & (ROCE_MESH_DONE_RING_CAP - 1u);
            if (next_tail == m->relay_done_head[dir]) {
                snprintf(m->err, sizeof(m->err), "relay_done_ring overflow");
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
            m->relay_done_ring[dir][m->relay_done_tail[dir]] = wcs[i].wr_id;
            m->relay_done_tail[dir] = next_tail;
        }
    }
    return n;
}

int roce_mesh_post_direct_write(
    roce_mesh_t *m, int peer_rank, uint32_t rail,
    size_t local_data_off, size_t remote_data_off, size_t data_bytes,
    size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
) {
    if (!m || peer_rank < 0 || peer_rank >= m->world || peer_rank == m->rank ||
        atomic_load_explicit(&m->failed, memory_order_acquire)) {
        return -1;
    }
    if (local_data_off + data_bytes > m->slab_bytes ||
        remote_data_off + data_bytes > m->peer_slab_bytes[peer_rank] ||
        remote_flag_off + sizeof(uint64_t) > m->peer_slab_bytes[peer_rank]) {
        snprintf(m->err, sizeof(m->err), "roce_mesh_post_direct_write out of slab bounds");
        return -1;
    }
    uint32_t r = rail & 1u;

    /* 2-hop pipelined relay path for ring4 opposite rank or chain3 far end. */
    if (mesh_is_relayed_peer(m, peer_rank)) {
        mesh_wake(m);
        int dir = (m->ring4 == 3) ? (m->rank == 0 ? 0 : 1) : (int)r;
        int nb = m->dir_peer[dir];
        roce_mesh_hca_t *hca = &m->hca[m->dir_hca[dir][0]];
        _Atomic uint64_t *credit_ptr =
            (_Atomic uint64_t *)(m->aux_buf + m->relay_credit_off + (size_t)dir * 64u);
        size_t chunk_sz = (size_t)ROCE_MESH_RELAY_CHUNK;
        if (data_bytes > 32768u && data_bytes < 512u * 1024u) {
            chunk_sz = 32768u;
        } else if (data_bytes >= 512u * 1024u && data_bytes < 2u * 1024u * 1024u) {
            chunk_sz = 128u * 1024u;
        }
        size_t n_chunks = (data_bytes == 0u)
            ? 1u
            : ((data_bytes + chunk_sz - 1u) / chunk_sz);

        for (size_t ci = 0; ci < n_chunks; ci++) {
            uint64_t start_ns = 0u;
            uint32_t spins = 0u;
            while (m->relay_tx_seq[dir] - atomic_load_explicit(credit_ptr, memory_order_acquire) >=
                   ROCE_MESH_RELAY_SLOTS) {
                if (mesh_drain_hop1_cq(m, dir) < 0) return -1;
                if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
                if ((++spins & 4095u) == 0u) {
                    uint64_t now = idle_now_ns();
                    if (start_ns == 0u) start_ns = now;
                    else if (now - start_ns > 5000000000ull) {
                        snprintf(m->err, sizeof(m->err),
                                 "relay credit timeout dir=%d tx=%llu credit=%llu",
                                 dir, (unsigned long long)m->relay_tx_seq[dir],
                                 (unsigned long long)atomic_load_explicit(credit_ptr, memory_order_relaxed));
                        atomic_store_explicit(&m->failed, 1, memory_order_release);
                        return -1;
                    }
                }
            }
            uint64_t rseq = ++m->relay_tx_seq[dir];
            uint32_t rslot = (uint32_t)((rseq - 1u) & (ROCE_MESH_RELAY_SLOTS - 1u));
            size_t off = ci * chunk_sz;
            size_t cbytes = (data_bytes > off) ? (data_bytes - off) : 0u;
            if (cbytes > chunk_sz) cbytes = chunk_sz;
            int is_last = (ci + 1u == n_chunks);

            roce_mesh_relay_desc_t desc;
            memset(&desc, 0, sizeof(desc));
            desc.seq_head = rseq;
            desc.remote_data_off = remote_data_off + off;
            desc.remote_flag_off = remote_flag_off;
            desc.flag_val = flag_val;
            desc.data_bytes = (uint32_t)cbytes;
            desc.flags = is_last ? 1u : 0u;
            desc.seq_tail = rseq;

            struct ibv_sge sge_data, sge_desc;
            struct ibv_send_wr wr_data, wr_desc, *head = &wr_desc, *bad = NULL;

            if (cbytes > 0u) {
                memset(&wr_data, 0, sizeof(wr_data));
                sge_data.addr = (uint64_t)(uintptr_t)((uint8_t *)m->slab_ptr + local_data_off + off);
                sge_data.length = (uint32_t)cbytes;
                sge_data.lkey = hca->slab_mr->lkey;
                wr_data.wr_id = ROCE_MESH_INTERNAL_WR_ID;
                wr_data.sg_list = &sge_data;
                wr_data.num_sge = 1;
                wr_data.opcode = IBV_WR_RDMA_WRITE;
                wr_data.send_flags = (cbytes <= hca->max_inline_data) ? IBV_SEND_INLINE : 0;
                wr_data.wr.rdma.remote_addr =
                    m->peer_aux_addr[nb] + m->relay_data_off +
                    ((size_t)dir * ROCE_MESH_RELAY_SLOTS + rslot) * ROCE_MESH_RELAY_CHUNK;
                wr_data.wr.rdma.rkey = m->peer_aux_rkey[nb][0];
                wr_data.next = &wr_desc;
                head = &wr_data;
            }
            memset(&wr_desc, 0, sizeof(wr_desc));
            sge_desc.addr = (uint64_t)(uintptr_t)&desc;
            sge_desc.length = ROCE_MESH_DESC_WIRE_BYTES;
            sge_desc.lkey = 0;
            wr_desc.wr_id = is_last ? wr_id : ROCE_MESH_INTERNAL_WR_ID;
            wr_desc.sg_list = &sge_desc;
            wr_desc.num_sge = 1;
            wr_desc.opcode = IBV_WR_RDMA_WRITE;
            wr_desc.send_flags = IBV_SEND_INLINE |
                ((is_last || (rseq & 3u) == 0u) ? IBV_SEND_SIGNALED : 0);
            wr_desc.wr.rdma.remote_addr =
                m->peer_aux_addr[nb] + m->relay_desc_off +
                ((size_t)dir * ROCE_MESH_RELAY_SLOTS + rslot) * sizeof(roce_mesh_relay_desc_t);
            wr_desc.wr.rdma.rkey = m->peer_aux_rkey[nb][0];
            wr_desc.next = NULL;

            int rc = ibv_post_send(m->dir_relay_hop1_qp[dir], head, &bad);
            if (rc != 0) {
                mesh_set_err(m, "ibv_post_send(relay_hop1)", rc);
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
        }
        m->direct_writes_posted++;
        return 0;
    }

    /* 1-hop direct RDMA write + inline 8-byte flag. */
    struct ibv_qp *qp = NULL;
    roce_mesh_hca_t *hca = NULL;
    uint32_t remote_rkey = 0u;
    if (mesh_uses_dir(m)) {
        int dir = (peer_rank == m->dir_peer[0]) ? 0 : 1;
        qp = m->dir_direct_qp[dir][r];
        hca = &m->hca[m->dir_hca[dir][r]];
        remote_rkey = m->peer_slab_rkey[peer_rank][r];
    } else {
        qp = m->sw_direct_qp[peer_rank][r];
        hca = &m->hca[m->sw_hca[peer_rank][r]];
        remote_rkey = m->peer_slab_rkey[peer_rank][r];
    }

    struct ibv_sge sge_data, sge_flag;
    struct ibv_send_wr wr_data, wr_flag, *head = &wr_flag, *bad = NULL;
    if (data_bytes > 0u) {
        memset(&wr_data, 0, sizeof(wr_data));
        sge_data.addr = (uint64_t)(uintptr_t)((uint8_t *)m->slab_ptr + local_data_off);
        sge_data.length = (uint32_t)data_bytes;
        sge_data.lkey = hca->slab_mr->lkey;
        wr_data.wr_id = wr_id;
        wr_data.sg_list = &sge_data;
        wr_data.num_sge = 1;
        wr_data.opcode = IBV_WR_RDMA_WRITE;
        wr_data.send_flags = (data_bytes <= hca->max_inline_data) ? IBV_SEND_INLINE : 0;
        wr_data.wr.rdma.remote_addr = m->peer_slab_addr[peer_rank] + remote_data_off;
        wr_data.wr.rdma.rkey = remote_rkey;
        wr_data.next = &wr_flag;
        head = &wr_data;
    }
    memset(&wr_flag, 0, sizeof(wr_flag));
    sge_flag.addr = (uint64_t)(uintptr_t)&flag_val;
    sge_flag.length = sizeof(flag_val);
    sge_flag.lkey = 0;
    wr_flag.wr_id = wr_id;
    wr_flag.sg_list = &sge_flag;
    wr_flag.num_sge = 1;
    wr_flag.opcode = IBV_WR_RDMA_WRITE;
    wr_flag.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
    wr_flag.wr.rdma.remote_addr = m->peer_slab_addr[peer_rank] + remote_flag_off;
    wr_flag.wr.rdma.rkey = remote_rkey;
    wr_flag.next = NULL;

    int rc = ibv_post_send(qp, head, &bad);
    if (rc != 0) {
        mesh_set_err(m, "ibv_post_send(direct)", rc);
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return -1;
    }
    m->direct_writes_posted++;
    return 0;
}

int roce_mesh_poll_direct_send_cq(
    roce_mesh_t *m, int peer_rank, uint32_t rail,
    uint64_t *wr_ids_out, int max_cqes
) {
    if (!m || peer_rank < 0 || peer_rank >= m->world || peer_rank == m->rank ||
        !wr_ids_out || max_cqes <= 0 ||
        atomic_load_explicit(&m->failed, memory_order_acquire)) {
        return -1;
    }
    uint32_t r = rail & 1u;
    if (mesh_is_relayed_peer(m, peer_rank)) {
        int dir = (m->ring4 == 3) ? (m->rank == 0 ? 0 : 1) : (int)r;
        if (mesh_drain_hop1_cq(m, dir) < 0) return -1;
        int out = 0;
        while (out < max_cqes && m->relay_done_head[dir] != m->relay_done_tail[dir]) {
            wr_ids_out[out++] = m->relay_done_ring[dir][m->relay_done_head[dir]];
            m->relay_done_head[dir] = (m->relay_done_head[dir] + 1u) & (ROCE_MESH_DONE_RING_CAP - 1u);
        }
        return out;
    }
    struct ibv_cq *cq = NULL;
    if (mesh_uses_dir(m)) {
        int dir = (peer_rank == m->dir_peer[0]) ? 0 : 1;
        cq = m->dir_direct_cq[dir][r];
    } else {
        cq = m->sw_direct_cq[peer_rank][r];
    }
    struct ibv_wc wcs[32];
    int cap = max_cqes < 32 ? max_cqes : 32;
    int n = ibv_poll_cq(cq, cap, wcs);
    if (n < 0) {
        mesh_set_err(m, "ibv_poll_cq(direct)", errno);
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (wcs[i].status != IBV_WC_SUCCESS) {
            snprintf(m->err, sizeof(m->err), "direct WC error %d (%s)",
                     wcs[i].status, ibv_wc_status_str(wcs[i].status));
            atomic_store_explicit(&m->failed, 1, memory_order_release);
            return -1;
        }
        wr_ids_out[i] = wcs[i].wr_id;
    }
    return n;
}

int roce_mesh_post_ctrl_send(
    roce_mesh_t *m, int peer_rank, const void *data, size_t nbytes, uint32_t seq
) {
    if (!m || m->rank != 0 || peer_rank <= 0 || peer_rank >= m->world ||
        !data || nbytes == 0u || nbytes > ROCE_MESH_CTRL_MAX_PAYLOAD ||
        atomic_load_explicit(&m->failed, memory_order_acquire)) {
        return -1;
    }
    uint32_t cslot = seq & (ROCE_MESH_CTRL_SLOTS - 1u);
    uint64_t tval = ((uint64_t)nbytes << 32) | (uint64_t)(seq + 1u);
    uint64_t wr_id = ((uint64_t)(uint32_t)peer_rank << 32) | (uint64_t)seq;

    struct ibv_qp *qp = NULL;
    roce_mesh_hca_t *hca = NULL;
    uint64_t rbase = 0u;
    uint32_t rrkey = 0u;
    if (mesh_uses_dir(m)) {
        mesh_wake(m);
        if (peer_rank == 2) {
            int nb = m->dir_peer[0]; /* Rank 1 */
            qp = m->dir_ctrl_qp[0];
            hca = &m->hca[m->dir_hca[0][0]];
            rbase = m->peer_aux_addr[nb] + m->ctrl_fwd_off + (size_t)cslot * ROCE_MESH_CTRL_SLOT_BYTES;
            rrkey = m->peer_aux_rkey[nb][0];
        } else {
            int dir = (peer_rank == m->dir_peer[0]) ? 0 : 1;
            qp = m->dir_ctrl_qp[dir];
            hca = &m->hca[m->dir_hca[dir][0]];
            rbase = m->peer_aux_addr[peer_rank] + m->ctrl_rx_off + (size_t)cslot * ROCE_MESH_CTRL_SLOT_BYTES;
            rrkey = m->peer_aux_rkey[peer_rank][0];
        }
    } else {
        qp = m->sw_ctrl_qp[peer_rank];
        hca = &m->hca[m->sw_hca[peer_rank][0]];
        rbase = m->peer_aux_addr[peer_rank] + m->ctrl_rx_off + (size_t)cslot * ROCE_MESH_CTRL_SLOT_BYTES;
        rrkey = m->peer_aux_rkey[peer_rank][0];
    }

    int use_inline = (nbytes <= hca->max_inline_data);
    uint8_t *tx_stage = m->aux_buf + m->ctrl_tx_off + (size_t)(peer_rank - 1) * ROCE_MESH_CTRL_SLOT_BYTES;
    if (!use_inline) {
        memcpy(tx_stage, data, nbytes);
    }

    struct ibv_sge sge_p, sge_t;
    struct ibv_send_wr wr_p, wr_t, *bad = NULL;
    memset(&wr_p, 0, sizeof(wr_p));
    memset(&wr_t, 0, sizeof(wr_t));
    sge_p.addr = use_inline ? (uint64_t)(uintptr_t)data : (uint64_t)(uintptr_t)tx_stage;
    sge_p.length = (uint32_t)nbytes;
    sge_p.lkey = use_inline ? 0u : hca->aux_mr->lkey;
    wr_p.wr_id = wr_id;
    wr_p.sg_list = &sge_p;
    wr_p.num_sge = 1;
    wr_p.opcode = IBV_WR_RDMA_WRITE;
    wr_p.send_flags = use_inline ? IBV_SEND_INLINE : 0;
    wr_p.wr.rdma.remote_addr = rbase;
    wr_p.wr.rdma.rkey = rrkey;
    wr_p.next = &wr_t;

    sge_t.addr = (uint64_t)(uintptr_t)&tval;
    sge_t.length = sizeof(tval);
    sge_t.lkey = 0;
    wr_t.wr_id = wr_id;
    wr_t.sg_list = &sge_t;
    wr_t.num_sge = 1;
    wr_t.opcode = IBV_WR_RDMA_WRITE;
    wr_t.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
    wr_t.wr.rdma.remote_addr = rbase + ROCE_MESH_CTRL_TRAILER_OFF;
    wr_t.wr.rdma.rkey = rrkey;
    wr_t.next = NULL;

    int rc = ibv_post_send(qp, &wr_p, &bad);
    if (rc != 0) {
        mesh_set_err(m, "ibv_post_send(ctrl)", rc);
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return -1;
    }
    m->ctrl_sends_posted++;
    return 0;
}

int roce_mesh_wait_ctrl_send(roce_mesh_t *m, int peer_rank, uint32_t seq, int timeout_ms) {
    if (!m || m->rank != 0 || peer_rank <= 0 || peer_rank >= m->world ||
        atomic_load_explicit(&m->failed, memory_order_acquire)) {
        return -1;
    }
    struct ibv_cq *cq = NULL;
    if (mesh_uses_dir(m)) {
        int dir = (peer_rank == 2 || peer_rank == m->dir_peer[0]) ? 0 : 1;
        cq = m->dir_ctrl_cq[dir];
    } else {
        cq = m->sw_ctrl_cq[peer_rank];
    }
    uint64_t start_ns = 0u;
    uint64_t limit_ns = (uint64_t)(timeout_ms > 0 ? timeout_ms : 5000) * 1000000ull;
    uint32_t spins = 0u;
    for (;;) {
        if (m->ctrl_done_valid[peer_rank] &&
            (int32_t)(m->ctrl_done_seq[peer_rank] - seq) >= 0) {
            return 0;
        }
        struct ibv_wc wcs[8];
        int n = ibv_poll_cq(cq, 8, wcs);
        if (n < 0) {
            mesh_set_err(m, "ibv_poll_cq(ctrl)", errno);
            atomic_store_explicit(&m->failed, 1, memory_order_release);
            return -1;
        }
        for (int i = 0; i < n; i++) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                snprintf(m->err, sizeof(m->err), "ctrl WC error %d (%s)",
                         wcs[i].status, ibv_wc_status_str(wcs[i].status));
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
            int pr = (int)(wcs[i].wr_id >> 32);
            uint32_t ps = (uint32_t)wcs[i].wr_id;
            if (pr > 0 && pr < m->world) {
                m->ctrl_done_seq[pr] = ps;
                m->ctrl_done_valid[pr] = 1;
            }
        }
        if (m->ctrl_done_valid[peer_rank] &&
            (int32_t)(m->ctrl_done_seq[peer_rank] - seq) >= 0) {
            return 0;
        }
        if ((++spins & 4095u) == 0u) {
            uint64_t now = idle_now_ns();
            if (start_ns == 0u) start_ns = now;
            else if (now - start_ns > limit_ns) {
                snprintf(m->err, sizeof(m->err), "ctrl send timeout peer=%d seq=%u", peer_rank, seq);
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
        }
    }
}

int roce_mesh_try_poll_ctrl_recv(
    roce_mesh_t *m, uint32_t expected_seq, const uint8_t **data_out, size_t *len_out
) {
    if (!m || m->rank == 0 || !data_out || !len_out ||
        atomic_load_explicit(&m->failed, memory_order_acquire)) {
        return -1;
    }
    uint32_t cslot = expected_seq & (ROCE_MESH_CTRL_SLOTS - 1u);
    uint8_t *slot_ptr = m->aux_buf + m->ctrl_rx_off + (size_t)cslot * ROCE_MESH_CTRL_SLOT_BYTES;
    _Atomic uint64_t *tr = (_Atomic uint64_t *)(slot_ptr + ROCE_MESH_CTRL_TRAILER_OFF);
    uint64_t tval = atomic_load_explicit(tr, memory_order_acquire);
    if ((uint32_t)tval != (expected_seq + 1u)) {
        if (mesh_uses_dir(m) && atomic_load_explicit(&m->relay_parked, memory_order_relaxed) != 0u) {
            mesh_wake(m);
        }
        return 0;
    }
    uint32_t plen = (uint32_t)(tval >> 32);
    if (plen == 0u || plen > ROCE_MESH_CTRL_MAX_PAYLOAD) {
        snprintf(m->err, sizeof(m->err), "ctrl recv invalid len=%u seq=%u", plen, expected_seq);
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return -1;
    }
    *data_out = slot_ptr;
    *len_out = (size_t)plen;
    return 1;
}

int roce_mesh_is_ring4(const roce_mesh_t *m) { return m ? m->ring4 : 0; }
int roce_mesh_failed(const roce_mesh_t *m) {
    return !m || atomic_load_explicit(&m->failed, memory_order_acquire);
}
const char *roce_mesh_error(const roce_mesh_t *m) { return m ? m->err : "null mesh"; }
uint64_t roce_mesh_stat(const roce_mesh_t *m, int which) {
    if (!m) return 0;
    switch (which) {
    case 0: return m->direct_writes_posted;
    case 1: return m->relay_chunks_forwarded;
    case 2: return m->ctrl_sends_posted;
    case 3: return (uint64_t)m->proxy_cpu_observed_plus1;
    default: return 0;
    }
}

static inline size_t mesh_align64(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static int mesh_post_direct_raw(
    roce_mesh_t *m, int peer_rank, uint32_t rail,
    size_t local_data_off, size_t remote_data_off, size_t data_bytes,
    int has_flag, size_t remote_flag_off, uint64_t flag_val,
    int signaled, uint64_t wr_id
) {
    uint32_t r = rail & 1u;
    struct ibv_qp *qp = NULL;
    roce_mesh_hca_t *hca = NULL;
    uint32_t remote_rkey = 0u;
    if (mesh_uses_dir(m)) {
        int dir = (peer_rank == m->dir_peer[0]) ? 0 : 1;
        qp = m->dir_direct_qp[dir][r];
        hca = &m->hca[m->dir_hca[dir][r]];
        remote_rkey = m->peer_slab_rkey[peer_rank][r];
    } else {
        qp = m->sw_direct_qp[peer_rank][r];
        hca = &m->hca[m->sw_hca[peer_rank][r]];
        remote_rkey = m->peer_slab_rkey[peer_rank][r];
    }
    struct ibv_sge sge_data, sge_flag;
    struct ibv_send_wr wr_data, wr_flag, *head = NULL, *bad = NULL;
    if (data_bytes > 0u) {
        memset(&wr_data, 0, sizeof(wr_data));
        sge_data.addr = (uint64_t)(uintptr_t)((uint8_t *)m->slab_ptr + local_data_off);
        sge_data.length = (uint32_t)data_bytes;
        sge_data.lkey = hca->slab_mr->lkey;
        wr_data.wr_id = wr_id;
        wr_data.sg_list = &sge_data;
        wr_data.num_sge = 1;
        wr_data.opcode = IBV_WR_RDMA_WRITE;
        wr_data.send_flags = ((data_bytes <= hca->max_inline_data) ? IBV_SEND_INLINE : 0) |
                             ((!has_flag && signaled) ? IBV_SEND_SIGNALED : 0);
        wr_data.wr.rdma.remote_addr = m->peer_slab_addr[peer_rank] + remote_data_off;
        wr_data.wr.rdma.rkey = remote_rkey;
        wr_data.next = has_flag ? &wr_flag : NULL;
        head = &wr_data;
    }
    if (has_flag) {
        memset(&wr_flag, 0, sizeof(wr_flag));
        sge_flag.addr = (uint64_t)(uintptr_t)&flag_val;
        sge_flag.length = sizeof(flag_val);
        sge_flag.lkey = 0;
        wr_flag.wr_id = wr_id;
        wr_flag.sg_list = &sge_flag;
        wr_flag.num_sge = 1;
        wr_flag.opcode = IBV_WR_RDMA_WRITE;
        wr_flag.send_flags = IBV_SEND_INLINE | (signaled ? IBV_SEND_SIGNALED : 0);
        wr_flag.wr.rdma.remote_addr = m->peer_slab_addr[peer_rank] + remote_flag_off;
        wr_flag.wr.rdma.rkey = remote_rkey;
        wr_flag.next = NULL;
        if (!head) head = &wr_flag;
    }
    if (!head) return 0;
    int rc = ibv_post_send(qp, head, &bad);
    if (rc != 0) {
        mesh_set_err(m, "ibv_post_send(direct_raw)", rc);
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return -1;
    }
    m->direct_writes_posted++;
    return 0;
}

static int mesh_drain_direct_cq_exact(
    roce_mesh_t *m, int peer_rank, uint32_t rail, int needed, int timeout_ms
) {
    if (needed <= 0) return 0;
    uint32_t r = rail & 1u;
    struct ibv_cq *cq = NULL;
    if (mesh_uses_dir(m)) {
        int dir = (peer_rank == m->dir_peer[0]) ? 0 : 1;
        cq = m->dir_direct_cq[dir][r];
    } else {
        cq = m->sw_direct_cq[peer_rank][r];
    }
    int got = 0;
    uint64_t deadline = (timeout_ms > 0)
        ? (idle_now_ns() + (uint64_t)timeout_ms * 1000000ull)
        : 0u;
    uint32_t spins = 0u;
    struct ibv_wc wcs[32];
    while (got < needed) {
        int want = needed - got;
        if (want > 32) want = 32;
        int n = ibv_poll_cq(cq, want, wcs);
        if (n < 0) {
            mesh_set_err(m, "ibv_poll_cq(direct_exact)", errno);
            atomic_store_explicit(&m->failed, 1, memory_order_release);
            return -1;
        }
        for (int i = 0; i < n; i++) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                snprintf(m->err, sizeof(m->err), "direct WC error %d (%s)",
                         wcs[i].status, ibv_wc_status_str(wcs[i].status));
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
            got++;
        }
        if (got < needed && (++spins & 4095u) == 0u) {
            if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
            if (deadline && idle_now_ns() > deadline) {
                snprintf(m->err, sizeof(m->err), "direct send CQ timeout peer=%d rail=%u (%d/%d)",
                         peer_rank, r, got, needed);
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
        }
    }
    return 0;
}

static int mesh_wait_flags_eq(
    roce_mesh_t *m, const size_t *flag_offs, int n_flags, uint64_t expected, int timeout_ms
) {
    uint64_t deadline = (timeout_ms > 0)
        ? (idle_now_ns() + (uint64_t)timeout_ms * 1000000ull)
        : 0u;
    uint32_t spins = 0u;
    for (;;) {
        int all_ready = 1;
        for (int i = 0; i < n_flags; i++) {
            _Atomic uint64_t *fp = (_Atomic uint64_t *)((uint8_t *)m->slab_ptr + flag_offs[i]);
            if (atomic_load_explicit(fp, memory_order_acquire) != expected) {
                all_ready = 0;
                break;
            }
        }
        if (all_ready) return 0;
        if ((++spins & 4095u) == 0u) {
            if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
            if (deadline && idle_now_ns() > deadline) {
                snprintf(m->err, sizeof(m->err), "roce_mesh flag wait timeout seq=%llu",
                         (unsigned long long)expected);
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
        }
    }
}

/* Interleaved dual-rail 2-hop relay to opposite rank (ring4 == 1).
 * Posts chunks alternately on dir=0 (CW) and dir=1 (CCW) so both cut-through
 * relay pipes run in lockstep from chunk 0, then reaps both hop1 completions.
 */
static int mesh_post_opp_dual_rail(
    roce_mesh_t *m,
    int n_rails,
    const size_t local_offs[2],
    const size_t remote_offs[2],
    const size_t bytes[2],
    const size_t flag_offs[2],
    uint64_t flag_val,
    int timeout_ms
) {
    size_t chunk_sz[2], n_chunks[2], ci[2] = {0u, 0u};
    int done_posted[2] = {0, 0};
    for (int dir = 0; dir < n_rails; dir++) {
        size_t sz = (size_t)ROCE_MESH_RELAY_CHUNK;
        if (bytes[dir] > 32768u && bytes[dir] < 512u * 1024u) sz = 32768u;
        else if (bytes[dir] >= 512u * 1024u && bytes[dir] < 2u * 1024u * 1024u) sz = 128u * 1024u;
        chunk_sz[dir] = sz;
        n_chunks[dir] = (bytes[dir] == 0u) ? 1u : ((bytes[dir] + sz - 1u) / sz);
    }
    uint64_t deadline = (timeout_ms > 0)
        ? (idle_now_ns() + (uint64_t)timeout_ms * 1000000ull)
        : 0u;
    uint32_t spins = 0u;
    while ((n_rails >= 1 && !done_posted[0]) || (n_rails >= 2 && !done_posted[1])) {
        int progressed = 0;
        for (int dir = 0; dir < n_rails; dir++) {
            if (done_posted[dir]) continue;
            _Atomic uint64_t *credit_ptr =
                (_Atomic uint64_t *)(m->aux_buf + m->relay_credit_off + (size_t)dir * 64u);
            if (m->relay_tx_seq[dir] - atomic_load_explicit(credit_ptr, memory_order_acquire) >=
                ROCE_MESH_RELAY_SLOTS) {
                if (mesh_drain_hop1_cq(m, dir) < 0) return -1;
                continue;
            }
            int nb = m->dir_peer[dir];
            roce_mesh_hca_t *hca = &m->hca[m->dir_hca[dir][0]];
            uint64_t rseq = ++m->relay_tx_seq[dir];
            uint32_t rslot = (uint32_t)((rseq - 1u) & (ROCE_MESH_RELAY_SLOTS - 1u));
            size_t off = ci[dir] * chunk_sz[dir];
            size_t cbytes = (bytes[dir] > off) ? (bytes[dir] - off) : 0u;
            if (cbytes > chunk_sz[dir]) cbytes = chunk_sz[dir];
            int is_last = (ci[dir] + 1u == n_chunks[dir]);

            roce_mesh_relay_desc_t desc;
            memset(&desc, 0, sizeof(desc));
            desc.seq_head = rseq;
            desc.remote_data_off = remote_offs[dir] + off;
            desc.remote_flag_off = flag_offs[dir];
            desc.flag_val = flag_val;
            desc.data_bytes = (uint32_t)cbytes;
            desc.flags = is_last ? 1u : 0u;
            desc.seq_tail = rseq;

            struct ibv_sge sge_data, sge_desc;
            struct ibv_send_wr wr_data, wr_desc, *head = &wr_desc, *bad = NULL;
            if (cbytes > 0u) {
                memset(&wr_data, 0, sizeof(wr_data));
                sge_data.addr = (uint64_t)(uintptr_t)((uint8_t *)m->slab_ptr + local_offs[dir] + off);
                sge_data.length = (uint32_t)cbytes;
                sge_data.lkey = hca->slab_mr->lkey;
                wr_data.wr_id = ROCE_MESH_INTERNAL_WR_ID;
                wr_data.sg_list = &sge_data;
                wr_data.num_sge = 1;
                wr_data.opcode = IBV_WR_RDMA_WRITE;
                wr_data.send_flags = (cbytes <= hca->max_inline_data) ? IBV_SEND_INLINE : 0;
                wr_data.wr.rdma.remote_addr =
                    m->peer_aux_addr[nb] + m->relay_data_off +
                    ((size_t)dir * ROCE_MESH_RELAY_SLOTS + rslot) * ROCE_MESH_RELAY_CHUNK;
                wr_data.wr.rdma.rkey = m->peer_aux_rkey[nb][0];
                wr_data.next = &wr_desc;
                head = &wr_data;
            }
            memset(&wr_desc, 0, sizeof(wr_desc));
            sge_desc.addr = (uint64_t)(uintptr_t)&desc;
            sge_desc.length = ROCE_MESH_DESC_WIRE_BYTES;
            sge_desc.lkey = 0;
            wr_desc.wr_id = is_last ? (flag_val * 2u + (uint64_t)dir) : ROCE_MESH_INTERNAL_WR_ID;
            wr_desc.sg_list = &sge_desc;
            wr_desc.num_sge = 1;
            wr_desc.opcode = IBV_WR_RDMA_WRITE;
            wr_desc.send_flags = IBV_SEND_INLINE |
                ((is_last || (rseq & 3u) == 0u) ? IBV_SEND_SIGNALED : 0);
            wr_desc.wr.rdma.remote_addr =
                m->peer_aux_addr[nb] + m->relay_desc_off +
                ((size_t)dir * ROCE_MESH_RELAY_SLOTS + rslot) * sizeof(roce_mesh_relay_desc_t);
            wr_desc.wr.rdma.rkey = m->peer_aux_rkey[nb][0];
            wr_desc.next = NULL;

            int rc = ibv_post_send(m->dir_relay_hop1_qp[dir], head, &bad);
            if (rc != 0) {
                mesh_set_err(m, "ibv_post_send(opp_dual_rail)", rc);
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
            ci[dir]++;
            if (is_last) {
                done_posted[dir] = 1;
                m->direct_writes_posted++;
            }
            progressed = 1;
        }
        if (!progressed && (++spins & 4095u) == 0u) {
            if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
            if (deadline && idle_now_ns() > deadline) {
                snprintf(m->err, sizeof(m->err), "opp dual-rail credit timeout seq=%llu",
                         (unsigned long long)flag_val);
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                return -1;
            }
        }
    }
    /* Reap both hop-1 completion markers. */
    int opp = m->rank ^ 2;
    for (int dir = 0; dir < n_rails; dir++) {
        uint64_t want_id = flag_val * 2u + (uint64_t)dir;
        int got = 0;
        spins = 0u;
        while (!got) {
            uint64_t ids[16];
            int n = roce_mesh_poll_direct_send_cq(m, opp, (uint32_t)dir, ids, 16);
            if (n < 0) return -1;
            for (int i = 0; i < n; i++) {
                if (ids[i] == want_id) got = 1;
            }
            if (!got && (++spins & 4095u) == 0u) {
                if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
                if (deadline && idle_now_ns() > deadline) {
                    snprintf(m->err, sizeof(m->err), "opp hop1 CQ timeout dir=%d seq=%llu",
                             dir, (unsigned long long)flag_val);
                    atomic_store_explicit(&m->failed, 1, memory_order_release);
                    return -1;
                }
            }
        }
    }
    return 0;
}

int roce_mesh_exchange_alltoall(
    roce_mesh_t *m,
    size_t send_off,
    size_t recv_off,
    size_t peer_bytes,
    size_t peer_stride,
    size_t flag_off,
    uint64_t seq,
    int timeout_ms
) {
    if (!m || atomic_load_explicit(&m->failed, memory_order_acquire) ||
        peer_bytes > peer_stride ||
        send_off + (size_t)m->world * peer_stride > m->slab_bytes ||
        recv_off + (size_t)m->world * peer_stride > m->slab_bytes ||
        flag_off + ROCE_MESH_OP_FLAG_STRIDE > m->slab_bytes) {
        if (m) snprintf(m->err, sizeof(m->err), "roce_mesh_exchange_alltoall invalid bounds");
        return -1;
    }
    int n_rails = (m->n_stripes >= 2 && peer_bytes >= 256u) ? 2 : 1;
    size_t h0 = (n_rails == 2) ? mesh_align64(peer_bytes / 2u) : peer_bytes;
    if (h0 > peer_bytes) h0 = peer_bytes;
    size_t h1 = peer_bytes - h0;
    size_t r_off[2] = {0u, h0};
    size_t r_len[2] = {h0, h1};
    size_t wait_offs[ROCE_MESH_MAX_WORLD * 2];
    int n_wait = 0;

    if (m->ring4 == 1) {
        mesh_wake(m);
        int cw = m->dir_peer[0];
        int ccw = m->dir_peer[1];
        int opp = m->rank ^ 2;
        int dirs[2] = {cw, ccw};
        for (int r = 0; r < n_rails; r++) {
            for (int d = 0; d < 2; d++) {
                int p = dirs[d];
                size_t lo = send_off + (size_t)p * peer_stride + r_off[r];
                size_t ro = recv_off + (size_t)m->rank * peer_stride + r_off[r];
                size_t fo = flag_off + (size_t)m->rank * 16u + (size_t)r * 8u;
                if (mesh_post_direct_raw(m, p, (uint32_t)r, lo, ro, r_len[r], 1, fo, seq, 1, seq) != 0) {
                    return -1;
                }
            }
        }
        size_t opp_lo[2], opp_ro[2], opp_len[2], opp_fo[2];
        for (int r = 0; r < n_rails; r++) {
            opp_lo[r] = send_off + (size_t)opp * peer_stride + r_off[r];
            opp_ro[r] = recv_off + (size_t)m->rank * peer_stride + r_off[r];
            opp_len[r] = r_len[r];
            opp_fo[r] = flag_off + (size_t)m->rank * 16u + (size_t)r * 8u;
        }
        if (mesh_post_opp_dual_rail(m, n_rails, opp_lo, opp_ro, opp_len, opp_fo, seq, timeout_ms) != 0) {
            return -1;
        }
        for (int p = 0; p < m->world; p++) {
            if (p == m->rank) continue;
            for (int r = 0; r < n_rails; r++) {
                wait_offs[n_wait++] = flag_off + (size_t)p * 16u + (size_t)r * 8u;
            }
        }
        if (mesh_wait_flags_eq(m, wait_offs, n_wait, seq, timeout_ms) != 0) return -1;
        for (int r = 0; r < n_rails; r++) {
            if (mesh_drain_direct_cq_exact(m, cw, (uint32_t)r, 1, timeout_ms) != 0) return -1;
            if (mesh_drain_direct_cq_exact(m, ccw, (uint32_t)r, 1, timeout_ms) != 0) return -1;
        }
        return 0;
    }

    if (m->ring4 == 3) {
        mesh_wake(m);
        int far_peer = (m->rank == 0) ? 2 : (m->rank == 2 ? 0 : -1);
        for (int r = 0; r < n_rails; r++) {
            for (int d = 0; d < 2; d++) {
                int p = m->dir_peer[d];
                if (p < 0) continue;
                size_t lo = send_off + (size_t)p * peer_stride + r_off[r];
                size_t ro = recv_off + (size_t)m->rank * peer_stride + r_off[r];
                size_t fo = flag_off + (size_t)m->rank * 16u + (size_t)r * 8u;
                if (mesh_post_direct_raw(m, p, (uint32_t)r, lo, ro, r_len[r], 1, fo, seq, 1, seq) != 0) {
                    return -1;
                }
            }
        }
        if (far_peer >= 0) {
            size_t lo = send_off + (size_t)far_peer * peer_stride;
            size_t ro = recv_off + (size_t)m->rank * peer_stride;
            size_t fo = flag_off + (size_t)m->rank * 16u;
            if (roce_mesh_post_direct_write(m, far_peer, 0u, lo, ro, peer_bytes, fo, seq, seq) != 0) {
                return -1;
            }
        }
        for (int p = 0; p < m->world; p++) {
            if (p == m->rank) continue;
            if (p == far_peer) {
                wait_offs[n_wait++] = flag_off + (size_t)p * 16u;
            } else {
                for (int r = 0; r < n_rails; r++) {
                    wait_offs[n_wait++] = flag_off + (size_t)p * 16u + (size_t)r * 8u;
                }
            }
        }
        if (mesh_wait_flags_eq(m, wait_offs, n_wait, seq, timeout_ms) != 0) return -1;
        if (far_peer >= 0) {
            /* Signal rank 1 that our 2-hop relay completed so rank 1 cannot
             * enter seq+1 and overwrite recv[1]/flag[1] while we still wait. */
            size_t ack_off = flag_off + 64u + (size_t)m->rank * 8u;
            if (mesh_post_direct_raw(m, 1, 0u, 0u, 0u, 0u, 1, ack_off, seq, 1, seq) != 0) {
                return -1;
            }
        }
        for (int r = 0; r < n_rails; r++) {
            for (int d = 0; d < 2; d++) {
                int p = m->dir_peer[d];
                if (p < 0) continue;
                int expected_cqes = (far_peer >= 0 && p == 1 && r == 0) ? 2 : 1;
                if (mesh_drain_direct_cq_exact(m, p, (uint32_t)r, expected_cqes, timeout_ms) != 0) return -1;
            }
        }
        if (m->rank == 1) {
            size_t ack_offs[2] = {flag_off + 64u, flag_off + 64u + 16u};
            if (mesh_wait_flags_eq(m, ack_offs, 2, seq, timeout_ms) != 0) return -1;
        }
        if (far_peer >= 0) {
            uint64_t deadline = (timeout_ms > 0)
                ? (idle_now_ns() + (uint64_t)timeout_ms * 1000000ull)
                : 0u;
            int got = 0;
            uint32_t spins = 0u;
            while (got < 1) {
                uint64_t ids[16];
                int n = roce_mesh_poll_direct_send_cq(m, far_peer, 0u, ids, 16);
                if (n < 0) return -1;
                got += n;
                if (got < 1 && (++spins & 4095u) == 0u) {
                    if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
                    if (deadline && idle_now_ns() > deadline) {
                        snprintf(m->err, sizeof(m->err), "chain3 exchange hop1 CQ timeout seq=%llu",
                                 (unsigned long long)seq);
                        atomic_store_explicit(&m->failed, 1, memory_order_release);
                        return -1;
                    }
                }
            }
        }
        return 0;
    }

    /* ring4 == 0: 1-hop direct dual-rail to all 3 peers. */
    for (int r = 0; r < n_rails; r++) {
        for (int p = 0; p < m->world; p++) {
            if (p == m->rank) continue;
            size_t lo = send_off + (size_t)p * peer_stride + r_off[r];
            size_t ro = recv_off + (size_t)m->rank * peer_stride + r_off[r];
            size_t fo = flag_off + (size_t)m->rank * 16u + (size_t)r * 8u;
            if (mesh_post_direct_raw(m, p, (uint32_t)r, lo, ro, r_len[r], 1, fo, seq, 1, seq) != 0) {
                return -1;
            }
            wait_offs[n_wait++] = flag_off + (size_t)p * 16u + (size_t)r * 8u;
        }
    }
    if (mesh_wait_flags_eq(m, wait_offs, n_wait, seq, timeout_ms) != 0) return -1;
    for (int r = 0; r < n_rails; r++) {
        for (int p = 0; p < m->world; p++) {
            if (p == m->rank) continue;
            if (mesh_drain_direct_cq_exact(m, p, (uint32_t)r, 1, timeout_ms) != 0) return -1;
        }
    }
    return 0;
}

#define ROCE_MESH_AG_WAVE_BYTES (2u * 1024u * 1024u)
#define ROCE_MESH_PREFILL_SPIN_NS (60ull * 1000000ull)

static inline int mesh_post_ag_ring_dir_wave(
    roce_mesh_t *m,
    int dir,
    int peer,
    int n_rails,
    const roce_mesh_seg_t *segs,
    int n_segs,
    int step,
    size_t w_idx,
    size_t wave_bytes,
    size_t step_flag_base,
    uint64_t fval
) {
    int src = (dir == 0) ? ((m->rank - step + 4) & 3) : ((m->rank + step) & 3);
    size_t f_off0 = step_flag_base + (dir == 0 ? 0u : 16u);
    size_t f_off1 = step_flag_base + (dir == 0 ? 8u : 24u);
    for (int si = 0; si < n_segs; si++) {
        int is_last = (si == n_segs - 1);
        size_t nb = (size_t)segs[si].nbytes;
        size_t st = (size_t)segs[si].stride;
        size_t h0 = mesh_align64(nb / 2u);
        if (h0 > nb) h0 = nb;
        size_t h1 = nb - h0;
        size_t half_off = (dir == 0) ? 0u : h0;
        size_t half_len = (dir == 0) ? h0 : h1;
        size_t w_off = (wave_bytes > 0u) ? (w_idx * wave_bytes) : 0u;
        if (w_off > half_len) w_off = half_len;
        size_t w_len = half_len - w_off;
        if (wave_bytes > 0u && w_len > wave_bytes) w_len = wave_bytes;

        size_t base_lo = (size_t)(step == 0 ? segs[si].send_off : segs[si].recv_off) +
                         (size_t)src * st + half_off + w_off;
        size_t base_ro = (size_t)segs[si].recv_off +
                         (size_t)src * st + half_off + w_off;

        if (n_rails == 2) {
            size_t q0 = (w_len >= 128u) ? mesh_align64(w_len / 2u) : w_len;
            if (q0 > w_len) q0 = w_len;
            size_t q1 = w_len - q0;
            if (mesh_post_direct_raw(m, peer, 0u, base_lo, base_ro, q0,
                                     is_last, f_off0, fval, is_last, fval) != 0) return -1;
            if (mesh_post_direct_raw(m, peer, 1u, base_lo + q0, base_ro + q0, q1,
                                     is_last, f_off1, fval, is_last, fval) != 0) return -1;
        } else {
            if (mesh_post_direct_raw(m, peer, 0u, base_lo, base_ro, w_len,
                                     is_last, f_off0, fval, is_last, fval) != 0) return -1;
        }
    }
    return 0;
}

static inline int mesh_flags_ge(roce_mesh_t *m, size_t f0, size_t f1, int n_rails, uint64_t fval) {
    _Atomic uint64_t *p0 = (_Atomic uint64_t *)((uint8_t *)m->slab_ptr + f0);
    if (atomic_load_explicit(p0, memory_order_acquire) < fval) return 0;
    if (n_rails == 2) {
        _Atomic uint64_t *p1 = (_Atomic uint64_t *)((uint8_t *)m->slab_ptr + f1);
        if (atomic_load_explicit(p1, memory_order_acquire) < fval) return 0;
    }
    return 1;
}

static inline int mesh_post_ag_chain3_wave(
    roce_mesh_t *m,
    int dir,
    int peer,
    int src,
    int from_send,
    int n_rails,
    const roce_mesh_seg_t *segs,
    int n_segs,
    size_t w_idx,
    size_t wave_bytes,
    size_t step_flag_base,
    uint64_t fval
) {
    size_t f_off0 = step_flag_base + (dir == 0 ? 0u : 16u);
    size_t f_off1 = step_flag_base + (dir == 0 ? 8u : 24u);
    for (int si = 0; si < n_segs; si++) {
        int is_last = (si == n_segs - 1);
        size_t nb = (size_t)segs[si].nbytes;
        size_t st = (size_t)segs[si].stride;
        size_t w_off = (wave_bytes > 0u) ? (w_idx * wave_bytes) : 0u;
        if (w_off > nb) w_off = nb;
        size_t w_len = nb - w_off;
        if (wave_bytes > 0u && w_len > wave_bytes) w_len = wave_bytes;

        size_t base_lo = (size_t)(from_send ? segs[si].send_off : segs[si].recv_off) +
                         (size_t)src * st + w_off;
        size_t base_ro = (size_t)segs[si].recv_off +
                         (size_t)src * st + w_off;

        if (n_rails == 2) {
            size_t q0 = (w_len >= 128u) ? mesh_align64(w_len / 2u) : w_len;
            if (q0 > w_len) q0 = w_len;
            size_t q1 = w_len - q0;
            if (mesh_post_direct_raw(m, peer, 0u, base_lo, base_ro, q0,
                                     is_last, f_off0, fval, is_last, fval) != 0) return -1;
            if (mesh_post_direct_raw(m, peer, 1u, base_lo + q0, base_ro + q0, q1,
                                     is_last, f_off1, fval, is_last, fval) != 0) return -1;
        } else {
            if (mesh_post_direct_raw(m, peer, 0u, base_lo, base_ro, w_len,
                                     is_last, f_off0, fval, is_last, fval) != 0) return -1;
        }
    }
    return 0;
}

int roce_mesh_allgather_ring(
    roce_mesh_t *m,
    const roce_mesh_seg_t *segs,
    int n_segs,
    size_t flag_off,
    uint64_t seq,
    int timeout_ms
) {
    if (!m || !segs || n_segs < 1 || n_segs > ROCE_MESH_MAX_SEGS ||
        atomic_load_explicit(&m->failed, memory_order_acquire) ||
        flag_off + ROCE_MESH_OP_FLAG_STRIDE > m->slab_bytes) {
        if (m) snprintf(m->err, sizeof(m->err), "roce_mesh_allgather_ring invalid args");
        return -1;
    }
    for (int si = 0; si < n_segs; si++) {
        if (segs[si].nbytes > segs[si].stride ||
            segs[si].send_off + (size_t)m->world * segs[si].stride > m->slab_bytes ||
            segs[si].recv_off + (size_t)m->world * segs[si].stride > m->slab_bytes) {
            snprintf(m->err, sizeof(m->err), "roce_mesh_allgather_ring seg %d out of bounds", si);
            return -1;
        }
    }

    int n_rails = (m->n_stripes >= 2) ? 2 : 1;

    if (m->ring4 == 1) {
        mesh_wake(m);
        /* Wave-pipelined 3-hop bidirectional 4-lane ring AllGather with
         * independent CW/CCW rail advancement (zero cross-rail bubbles,
         * 1.5x wire bytes/port, zero GPU SMs).
         */
        int peers[2] = {m->dir_peer[0], m->dir_peer[1]};
        size_t max_half = 0u;
        for (int si = 0; si < n_segs; si++) {
            size_t nb = (size_t)segs[si].nbytes;
            size_t h0 = mesh_align64(nb / 2u);
            if (h0 > nb) h0 = nb;
            size_t h1 = nb - h0;
            size_t hm = (h0 > h1) ? h0 : h1;
            if (hm > max_half) max_half = hm;
        }
        size_t wave_bytes = ROCE_MESH_AG_WAVE_BYTES;
        size_t n_waves = 1u;
        if (wave_bytes > 0u && max_half > wave_bytes) {
            n_waves = (max_half + wave_bytes - 1u) / wave_bytes;
            if (n_waves > 64u) {
                wave_bytes = mesh_align64((max_half + 63u) / 64u);
                n_waves = (max_half + wave_bytes - 1u) / wave_bytes;
            }
        } else {
            wave_bytes = 0u;
        }

        uint8_t step_posted[2][64];
        memset(step_posted, 0, sizeof(step_posted));
        size_t done_waves[2] = {0u, 0u};
        int cq_posted[2][2] = {{0, 0}, {0, 0}};
        int cq_drained[2][2] = {{0, 0}, {0, 0}};
        uint64_t deadline = (timeout_ms > 0)
            ? (idle_now_ns() + (uint64_t)timeout_ms * 1000000ull)
            : 0u;
        uint32_t spins = 0u;

        while (done_waves[0] < n_waves || done_waves[1] < n_waves) {
            int progressed = 0;
            for (int dir = 0; dir < 2; dir++) {
                /* Drain send CQs non-blocking so SQ never stalls across waves. */
                for (int r = 0; r < n_rails; r++) {
                    if (cq_drained[dir][r] < cq_posted[dir][r]) {
                        uint64_t ids[16];
                        int got = roce_mesh_poll_direct_send_cq(m, peers[dir], (uint32_t)r, ids, 16);
                        if (got < 0) return -1;
                        if (got > 0) {
                            cq_drained[dir][r] += got;
                            progressed = 1;
                        }
                    }
                }
                /* Advance completed waves for this direction independently. */
                while (done_waves[dir] < n_waves) {
                    size_t w = done_waves[dir];
                    if (step_posted[dir][w] < 3u) break;
                    uint64_t fval = (seq << 16) | (uint64_t)(w + 1u);
                    size_t fb = flag_off + ((w & 3u) * 3u + 2u) * 64u;
                    size_t f0 = fb + (dir == 0 ? 0u : 16u);
                    size_t f1 = fb + (dir == 0 ? 8u : 24u);
                    if (!mesh_flags_ge(m, f0, f1, n_rails, fval)) break;
                    done_waves[dir]++;
                    progressed = 1;
                }
                /* Post ready steps for up to 4 in-flight waves on this direction. */
                size_t win_end = done_waves[dir] + 4u;
                if (win_end > n_waves) win_end = n_waves;
                for (size_t w = done_waves[dir]; w < win_end; w++) {
                    uint8_t s = step_posted[dir][w];
                    if (s >= 3u) continue;
                    /* Keep SQ headroom comfortable. */
                    if ((cq_posted[dir][0] - cq_drained[dir][0]) * (n_segs + 1) >= (ROCE_MESH_SEND_DEPTH / 2)) {
                        break;
                    }
                    uint64_t fval = (seq << 16) | (uint64_t)(w + 1u);
                    if (s > 0u) {
                        size_t prev_fb = flag_off + ((w & 3u) * 3u + (size_t)(s - 1u)) * 64u;
                        size_t pf0 = prev_fb + (dir == 0 ? 0u : 16u);
                        size_t pf1 = prev_fb + (dir == 0 ? 8u : 24u);
                        if (!mesh_flags_ge(m, pf0, pf1, n_rails, fval)) continue;
                    }
                    size_t fb = flag_off + ((w & 3u) * 3u + (size_t)s) * 64u;
                    if (mesh_post_ag_ring_dir_wave(
                            m, dir, peers[dir], n_rails, segs, n_segs,
                            (int)s, w, wave_bytes, fb, fval) != 0) {
                        return -1;
                    }
                    step_posted[dir][w] = (uint8_t)(s + 1u);
                    for (int r = 0; r < n_rails; r++) cq_posted[dir][r]++;
                    progressed = 1;
                }
            }
            if (!progressed && (++spins & 4095u) == 0u) {
                if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
                if (deadline && idle_now_ns() > deadline) {
                    snprintf(m->err, sizeof(m->err),
                             "roce_mesh_allgather_ring timeout seq=%llu done=%zu/%zu cw=%zu ccw=%zu",
                             (unsigned long long)seq, done_waves[0], done_waves[1], n_waves, n_waves);
                    atomic_store_explicit(&m->failed, 1, memory_order_release);
                    return -1;
                }
            }
        }
        for (int dir = 0; dir < 2; dir++) {
            for (int r = 0; r < n_rails; r++) {
                int rem = cq_posted[dir][r] - cq_drained[dir][r];
                if (rem > 0) {
                    if (mesh_drain_direct_cq_exact(m, peers[dir], (uint32_t)r, rem, timeout_ms) != 0) {
                        return -1;
                    }
                }
            }
        }
        return 0;
    }

    if (m->ring4 == 3) {
        mesh_wake(m);
        /* Wave-pipelined 2-step dual-rail open-chain AllGather (0 - 1 - 2).
         * Capped at 4 waves so every wave owns dedicated step-0 and step-1 flag
         * slots inside ROCE_MESH_OP_FLAG_STRIDE with zero intra-op slot reuse.
         */
        size_t max_nb = 0u;
        for (int si = 0; si < n_segs; si++) {
            if ((size_t)segs[si].nbytes > max_nb) max_nb = (size_t)segs[si].nbytes;
        }
        size_t wave_bytes = ROCE_MESH_AG_WAVE_BYTES;
        size_t n_waves = 1u;
        if (wave_bytes > 0u && max_nb > wave_bytes) {
            n_waves = (max_nb + wave_bytes - 1u) / wave_bytes;
            if (n_waves > 4u) {
                wave_bytes = mesh_align64((max_nb + 3u) / 4u);
                n_waves = (max_nb + wave_bytes - 1u) / wave_bytes;
            }
        } else {
            wave_bytes = 0u;
        }

        int cq_posted[2][2] = {{0, 0}, {0, 0}};
        int cq_drained[2][2] = {{0, 0}, {0, 0}};
        uint8_t fwd_posted[2][4];
        memset(fwd_posted, 0, sizeof(fwd_posted));

        /* Step 0: every rank sends its own shard along every valid neighbor direction. */
        for (size_t w = 0; w < n_waves; w++) {
            uint64_t fval = (seq << 16) | (uint64_t)(w + 1u);
            size_t fb0 = flag_off + (w * 3u + 0u) * 64u;
            for (int dir = 0; dir < 2; dir++) {
                int peer = m->dir_peer[dir];
                if (peer < 0) continue;
                if (mesh_post_ag_chain3_wave(
                        m, dir, peer, m->rank, 1, n_rails, segs, n_segs,
                        w, wave_bytes, fb0, fval) != 0) {
                    return -1;
                }
                for (int r = 0; r < n_rails; r++) cq_posted[dir][r]++;
            }
        }

        uint64_t deadline = (timeout_ms > 0)
            ? (idle_now_ns() + (uint64_t)timeout_ms * 1000000ull)
            : 0u;
        uint32_t spins = 0u;
        for (;;) {
            int progressed = 0;
            int all_done = 1;
            for (int dir = 0; dir < 2; dir++) {
                int peer = m->dir_peer[dir];
                if (peer < 0) continue;
                for (int r = 0; r < n_rails; r++) {
                    if (cq_drained[dir][r] < cq_posted[dir][r]) {
                        uint64_t ids[16];
                        int got = roce_mesh_poll_direct_send_cq(m, peer, (uint32_t)r, ids, 16);
                        if (got < 0) return -1;
                        if (got > 0) {
                            cq_drained[dir][r] += got;
                            progressed = 1;
                        }
                    }
                }
            }
            for (size_t w = 0; w < n_waves; w++) {
                uint64_t fval = (seq << 16) | (uint64_t)(w + 1u);
                size_t fb0 = flag_off + (w * 3u + 0u) * 64u;
                size_t fb1 = flag_off + (w * 3u + 1u) * 64u;
                if (m->rank == 0) {
                    /* Receive shard[1] (step 0 from dir=1 of rank 1) and shard[2] (step 1). */
                    if (!mesh_flags_ge(m, fb0 + 16u, fb0 + 24u, n_rails, fval) ||
                        !mesh_flags_ge(m, fb1 + 16u, fb1 + 24u, n_rails, fval)) {
                        all_done = 0;
                    }
                } else if (m->rank == 2) {
                    /* Receive shard[1] (step 0 from dir=0 of rank 1) and shard[0] (step 1). */
                    if (!mesh_flags_ge(m, fb0 + 0u, fb0 + 8u, n_rails, fval) ||
                        !mesh_flags_ge(m, fb1 + 0u, fb1 + 8u, n_rails, fval)) {
                        all_done = 0;
                    }
                } else {
                    /* Rank 1 receives shard[0] (fb0 + 0/8) -> forwards to rank 2 (dir=0, fb1 + 0/8)
                     * and receives shard[2] (fb0 + 16/24) -> forwards to rank 0 (dir=1, fb1 + 16/24). */
                    if (!fwd_posted[0][w]) {
                        if (mesh_flags_ge(m, fb0 + 0u, fb0 + 8u, n_rails, fval)) {
                            if (mesh_post_ag_chain3_wave(
                                    m, 0, m->dir_peer[0], 0, 0, n_rails, segs, n_segs,
                                    w, wave_bytes, fb1, fval) != 0) {
                                return -1;
                            }
                            fwd_posted[0][w] = 1;
                            for (int r = 0; r < n_rails; r++) cq_posted[0][r]++;
                            progressed = 1;
                        } else {
                            all_done = 0;
                        }
                    }
                    if (!fwd_posted[1][w]) {
                        if (mesh_flags_ge(m, fb0 + 16u, fb0 + 24u, n_rails, fval)) {
                            if (mesh_post_ag_chain3_wave(
                                    m, 1, m->dir_peer[1], 2, 0, n_rails, segs, n_segs,
                                    w, wave_bytes, fb1, fval) != 0) {
                                return -1;
                            }
                            fwd_posted[1][w] = 1;
                            for (int r = 0; r < n_rails; r++) cq_posted[1][r]++;
                            progressed = 1;
                        } else {
                            all_done = 0;
                        }
                    }
                }
            }
            if (all_done) break;
            if (!progressed && (++spins & 4095u) == 0u) {
                if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
                if (deadline && idle_now_ns() > deadline) {
                    snprintf(m->err, sizeof(m->err),
                             "roce_mesh_allgather_ring(chain3) timeout seq=%llu rank=%d",
                             (unsigned long long)seq, m->rank);
                    atomic_store_explicit(&m->failed, 1, memory_order_release);
                    return -1;
                }
            }
        }
        if (m->rank != 1) {
            /* Signal rank 1 that all waves have landed so rank 1 cannot enter
             * seq+1 and overwrite recv[1] before end ranks observe seq. */
            int ack_dir = (m->rank == 0) ? 0 : 1;
            size_t ack_off = flag_off + 768u + (size_t)m->rank * 8u;
            if (mesh_post_direct_raw(m, 1, 0u, 0u, 0u, 0u, 1, ack_off, seq, 1, seq) != 0) {
                return -1;
            }
            cq_posted[ack_dir][0]++;
        }
        for (int dir = 0; dir < 2; dir++) {
            int peer = m->dir_peer[dir];
            if (peer < 0) continue;
            for (int r = 0; r < n_rails; r++) {
                int rem = cq_posted[dir][r] - cq_drained[dir][r];
                if (rem > 0) {
                    if (mesh_drain_direct_cq_exact(m, peer, (uint32_t)r, rem, timeout_ms) != 0) {
                        return -1;
                    }
                }
            }
        }
        if (m->rank == 1) {
            size_t ack_offs[2] = {flag_off + 768u, flag_off + 768u + 16u};
            if (mesh_wait_flags_eq(m, ack_offs, 2, seq, timeout_ms) != 0) return -1;
        }
        return 0;
    }

    /* ring4 == 0: 1-hop direct dual-rail AllGather to all 3 peers. */
    size_t wait_offs[ROCE_MESH_MAX_WORLD * 2];
    int n_wait = 0;
    for (int p = 0; p < m->world; p++) {
        if (p == m->rank) continue;
        for (int si = 0; si < n_segs; si++) {
            int is_last = (si == n_segs - 1);
            size_t nb = (size_t)segs[si].nbytes;
            size_t st = (size_t)segs[si].stride;
            size_t base_lo = (size_t)segs[si].send_off + (size_t)m->rank * st;
            size_t base_ro = (size_t)segs[si].recv_off + (size_t)m->rank * st;
            size_t h0 = (n_rails == 2) ? mesh_align64(nb / 2u) : nb;
            if (h0 > nb) h0 = nb;
            size_t h1 = nb - h0;
            if (mesh_post_direct_raw(m, p, 0u, base_lo, base_ro, h0,
                                     is_last, flag_off + (size_t)m->rank * 16u + 0u, seq, is_last, seq) != 0) return -1;
            if (n_rails == 2) {
                if (mesh_post_direct_raw(m, p, 1u, base_lo + h0, base_ro + h0, h1,
                                         is_last, flag_off + (size_t)m->rank * 16u + 8u, seq, is_last, seq) != 0) return -1;
            }
        }
        for (int r = 0; r < n_rails; r++) {
            wait_offs[n_wait++] = flag_off + (size_t)p * 16u + (size_t)r * 8u;
        }
    }
    if (mesh_wait_flags_eq(m, wait_offs, n_wait, seq, timeout_ms) != 0) return -1;
    for (int p = 0; p < m->world; p++) {
        if (p == m->rank) continue;
        for (int r = 0; r < n_rails; r++) {
            if (mesh_drain_direct_cq_exact(m, p, (uint32_t)r, 1, timeout_ms) != 0) return -1;
        }
    }
    return 0;
}

size_t roce_mesh_worker_ctrl_bytes(void) {
    /* 128B doorbells + 128B done + 16 * 1024B RDMA flag slots = 16640 -> 20480B (page-aligned) */
    return 20480u;
}

size_t roce_mesh_worker_doorbell_off(size_t ctrl_off, uint32_t slot) {
    return ctrl_off + (size_t)(slot & (ROCE_MESH_OP_RING_CAP - 1u)) * sizeof(uint64_t);
}

size_t roce_mesh_worker_done_off(size_t ctrl_off, uint32_t slot) {
    return ctrl_off + 128u + (size_t)(slot & (ROCE_MESH_OP_RING_CAP - 1u)) * sizeof(uint64_t);
}

static int mesh_place_worker_thread(roce_mesh_t *m) {
#ifdef __linux__
    pthread_setname_np(pthread_self(), "sparknet-mesh");
    prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
    if (m->worker_cpu_count > 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (long cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (mask_test(m->worker_cpu_mask, cpu)) CPU_SET(cpu, &set);
        }
        int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        if (rc != 0) {
            mesh_set_err(m, "pthread_setaffinity_np(mesh_worker)", rc);
            return -1;
        }
    }
    apply_proxy_rt_prio();
#else
    (void)m;
#endif
    return 0;
}

static void mesh_ensure_worker_affinity(roce_mesh_t *m) {
#ifdef __linux__
    if (m->worker_cpu_count <= 0) return;
    int cpu = sched_getcpu();
    if (cpu >= 0 && cpu < CPU_SETSIZE && mask_test(m->worker_cpu_mask, cpu)) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (long c = 0; c < CPU_SETSIZE; c++) {
        if (mask_test(m->worker_cpu_mask, c)) CPU_SET(c, &set);
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)m;
#endif
}

static void *mesh_worker_main(void *arg) {
    roce_mesh_t *m = (roce_mesh_t *)arg;
    if (mesh_place_worker_thread(m) != 0) {
        atomic_store_explicit(&m->failed, 1, memory_order_release);
        return NULL;
    }
    uint64_t next_seq = 1u;
    uint64_t idle_spin_ns = configured_idle_spin_ns();
    if (ROCE_MESH_PREFILL_SPIN_NS > idle_spin_ns) idle_spin_ns = ROCE_MESH_PREFILL_SPIN_NS;
    uint64_t max_sleep_us = configured_idle_sleep_us();
    init_host_wake_env();
    uint64_t seen_wake_epoch = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_acquire);
    uint64_t idle_since_ns = 0u;
    uint32_t idle_iters = 0u;

    while (atomic_load_explicit(&m->worker_running, memory_order_acquire)) {
        uint32_t slot = (uint32_t)((next_seq - 1u) & (ROCE_MESH_OP_RING_CAP - 1u));
        _Atomic uint64_t *db = (_Atomic uint64_t *)((uint8_t *)m->slab_ptr +
                                                    roce_mesh_worker_doorbell_off(m->worker_ctrl_off, slot));
        if (atomic_load_explicit(db, memory_order_acquire) >= next_seq) {
            roce_mesh_op_t op = m->worker_ops[slot];
            size_t flag_off = m->worker_ctrl_off + 256u + (size_t)slot * ROCE_MESH_OP_FLAG_STRIDE;
            int rc = 0;
            if (op.op_kind == ROCE_MESH_OP_ALLTOALL) {
                if (m->ring4 == 1) mesh_wake(m);
                rc = roce_mesh_exchange_alltoall(
                    m,
                    (size_t)op.segs[0].send_off,
                    (size_t)op.segs[0].recv_off,
                    (size_t)op.segs[0].nbytes,
                    (size_t)op.segs[0].stride,
                    flag_off,
                    next_seq,
                    m->worker_timeout_ms
                );
            } else if (op.op_kind == ROCE_MESH_OP_ALLGATHER_RING) {
                rc = roce_mesh_allgather_ring(
                    m,
                    op.segs,
                    op.n_segs,
                    flag_off,
                    next_seq,
                    m->worker_timeout_ms
                );
            }
            if (rc != 0) {
                fprintf(stderr, "[sparknet-mesh rank=%d] op=%d seq=%llu failed: %s\n",
                        m->rank, op.op_kind, (unsigned long long)next_seq, m->err);
                fflush(stderr);
                atomic_store_explicit(&m->failed, 1, memory_order_release);
                _Atomic uint64_t *done = (_Atomic uint64_t *)((uint8_t *)m->slab_ptr +
                                                              roce_mesh_worker_done_off(m->worker_ctrl_off, slot));
                atomic_store_explicit(done, next_seq, memory_order_release);
                atomic_store_explicit(&m->worker_done_seq, next_seq, memory_order_release);
                return NULL;
            }
            _Atomic uint64_t *done = (_Atomic uint64_t *)((uint8_t *)m->slab_ptr +
                                                          roce_mesh_worker_done_off(m->worker_ctrl_off, slot));
            atomic_store_explicit(done, next_seq, memory_order_release);
            atomic_store_explicit(&m->worker_done_seq, next_seq, memory_order_release);
            next_seq++;
            idle_iters = 0u;
            idle_since_ns = 0u;
            continue;
        }
        idle_iters++;
        if ((idle_iters & 1023u) == 0u) {
            mesh_ensure_worker_affinity(m);
        }
        if ((idle_iters & 63u) == 0u) {
            int host_wake = atomic_load_explicit(&g_host_wake, memory_order_relaxed);
            uint64_t now = idle_now_ns();
            uint64_t cur_epoch = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_acquire);
            int op_pending =
                atomic_load_explicit(&m->worker_enq_seq, memory_order_acquire) >= next_seq;
            uint64_t threshold_ns = op_pending ? ROCE_POLL_BUSY_SPIN_NS : idle_spin_ns;
            if (cur_epoch != seen_wake_epoch) {
                seen_wake_epoch = cur_epoch;
                idle_since_ns = now;
            } else if (idle_since_ns == 0u) {
                idle_since_ns = now;
            } else if (now - idle_since_ns >= threshold_ns) {
                atomic_store_explicit(&m->worker_parked, 1u, memory_order_seq_cst);
                uint64_t recheck = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_seq_cst);
                int recheck_pending =
                    atomic_load_explicit(&m->worker_enq_seq, memory_order_acquire) >= next_seq;
                if (recheck != seen_wake_epoch ||
                    atomic_load_explicit(db, memory_order_acquire) >= next_seq ||
                    !atomic_load_explicit(&m->worker_running, memory_order_acquire)) {
                    atomic_store_explicit(&m->worker_parked, 0u, memory_order_release);
                    seen_wake_epoch = recheck;
                    idle_since_ns = idle_now_ns();
                    continue;
                }
                if (recheck_pending) {
                    struct timespec ts = {0, (long)(ROCE_POLL_BUSY_SLEEP_US * 1000ull)};
                    futex_wait_private(&m->worker_parked, 1u, &ts);
                } else if (host_wake) {
                    futex_wait_private(&m->worker_parked, 1u, NULL);
                } else if (max_sleep_us > 0u) {
                    struct timespec ts = {
                        (time_t)(max_sleep_us / 1000000ull),
                        (long)((max_sleep_us % 1000000ull) * 1000ull),
                    };
                    futex_wait_private(&m->worker_parked, 1u, &ts);
                } else {
                    struct timespec nap = {0, 50000L};
                    nanosleep(&nap, NULL);
                }
                atomic_store_explicit(&m->worker_parked, 0u, memory_order_release);
                seen_wake_epoch = atomic_load_explicit(&m->mesh_wake_epoch, memory_order_acquire);
                idle_iters = 0u;
                if (!recheck_pending || seen_wake_epoch != recheck) {
                    idle_since_ns = idle_now_ns();
                }
            }
        }
    }
    return NULL;
}

int roce_mesh_worker_start(roce_mesh_t *m, size_t ctrl_off, int timeout_ms) {
    if (!m || ctrl_off + roce_mesh_worker_ctrl_bytes() > m->slab_bytes) {
        if (m) snprintf(m->err, sizeof(m->err), "roce_mesh_worker_start: ctrl region out of slab bounds");
        return -1;
    }
    if (atomic_load_explicit(&m->worker_running, memory_order_acquire)) return 0;
    m->worker_ctrl_off = ctrl_off;
    m->worker_timeout_ms = timeout_ms > 0 ? timeout_ms : 10000;
    atomic_store_explicit(&m->worker_enq_seq, 0u, memory_order_release);
    atomic_store_explicit(&m->worker_done_seq, 0u, memory_order_release);
    memset((uint8_t *)m->slab_ptr + ctrl_off, 0, roce_mesh_worker_ctrl_bytes());
    const char *cpu_env = getenv("SPARKNET_ROCE_MESH_WORKER_CPU");
    if (!cpu_env || !cpu_env[0]) cpu_env = "fast";
    int ncpu = resolve_proxy_cpus_claimed(cpu_env, m->worker_cpu_mask,
                                          &m->worker_claimed_fast_cpu_plus1,
                                          m->err, sizeof(m->err));
    if (ncpu < 0) return -1;
    m->worker_cpu_count = ncpu;
    atomic_store_explicit(&m->worker_parked, 0u, memory_order_release);
    atomic_store_explicit(&m->worker_running, 1, memory_order_release);
    int rc = pthread_create(&m->worker_thread, NULL, mesh_worker_main, m);
    if (rc != 0) {
        atomic_store_explicit(&m->worker_running, 0, memory_order_release);
        release_claimed_fast_cpu(m->worker_claimed_fast_cpu_plus1);
        m->worker_claimed_fast_cpu_plus1 = 0;
        mesh_set_err(m, "pthread_create(mesh_worker)", rc);
        return -1;
    }
    return 0;
}

void roce_mesh_worker_stop(roce_mesh_t *m) {
    if (!m) return;
    if (atomic_exchange(&m->worker_running, 0)) {
        mesh_wake(m);
        pthread_join(m->worker_thread, NULL);
    }
    release_claimed_fast_cpu(m->worker_claimed_fast_cpu_plus1);
    m->worker_claimed_fast_cpu_plus1 = 0;
}

int roce_mesh_worker_active(const roce_mesh_t *m) {
    return m && atomic_load_explicit(&m->worker_running, memory_order_acquire) &&
           !atomic_load_explicit(&m->failed, memory_order_acquire);
}

int roce_mesh_worker_enqueue(
    roce_mesh_t *m,
    int op_kind,
    const roce_mesh_seg_t *segs,
    int n_segs,
    uint32_t *out_slot,
    uint64_t *out_seq
) {
    if (!m || !segs || n_segs < 1 || n_segs > ROCE_MESH_MAX_SEGS ||
        !out_slot || !out_seq ||
        !atomic_load_explicit(&m->worker_running, memory_order_acquire) ||
        atomic_load_explicit(&m->failed, memory_order_acquire)) {
        return -1;
    }
    /* Wait briefly if ring is full (16 deep; normally never blocks). */
    uint64_t next_seq = atomic_load_explicit(&m->worker_enq_seq, memory_order_relaxed) + 1u;
    uint64_t deadline = idle_now_ns() + (uint64_t)m->worker_timeout_ms * 1000000ull;
    while (next_seq - atomic_load_explicit(&m->worker_done_seq, memory_order_acquire) >
           ROCE_MESH_OP_RING_CAP) {
        if (atomic_load_explicit(&m->failed, memory_order_acquire)) return -1;
        if (idle_now_ns() > deadline) {
            snprintf(m->err, sizeof(m->err), "roce_mesh_worker ring full timeout");
            atomic_store_explicit(&m->failed, 1, memory_order_release);
            return -1;
        }
    }
    uint32_t slot = (uint32_t)((next_seq - 1u) & (ROCE_MESH_OP_RING_CAP - 1u));
    roce_mesh_op_t *op = &m->worker_ops[slot];
    op->op_kind = op_kind;
    op->n_segs = n_segs;
    op->seq = next_seq;
    for (int i = 0; i < n_segs; i++) op->segs[i] = segs[i];
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&m->worker_enq_seq, next_seq, memory_order_release);
    *out_slot = slot;
    *out_seq = next_seq;
    mesh_wake(m);
    return 0;
}

void roce_mesh_worker_stop(roce_mesh_t *m);

void roce_mesh_destroy(roce_mesh_t *m) {
    if (!m) return;
    roce_mesh_worker_stop(m);
    roce_mesh_stop(m);
    release_claimed_fast_cpu(m->claimed_fast_cpu_plus1);
    m->claimed_fast_cpu_plus1 = 0;
    for (int dir = 0; dir < 2; dir++) {
        for (int r = 0; r < 2; r++) {
            if (m->dir_direct_qp[dir][r]) ibv_destroy_qp(m->dir_direct_qp[dir][r]);
            if (m->dir_direct_cq[dir][r]) ibv_destroy_cq(m->dir_direct_cq[dir][r]);
        }
        if (m->dir_relay_hop1_qp[dir]) ibv_destroy_qp(m->dir_relay_hop1_qp[dir]);
        if (m->dir_relay_hop1_cq[dir]) ibv_destroy_cq(m->dir_relay_hop1_cq[dir]);
        if (m->dir_relay_hop2_qp[dir]) ibv_destroy_qp(m->dir_relay_hop2_qp[dir]);
        if (m->dir_relay_hop2_cq[dir]) ibv_destroy_cq(m->dir_relay_hop2_cq[dir]);
        if (m->dir_ctrl_qp[dir]) ibv_destroy_qp(m->dir_ctrl_qp[dir]);
        if (m->dir_ctrl_cq[dir]) ibv_destroy_cq(m->dir_ctrl_cq[dir]);
    }
    for (int p = 0; p < ROCE_MESH_MAX_WORLD; p++) {
        for (int r = 0; r < 2; r++) {
            if (m->sw_direct_qp[p][r]) ibv_destroy_qp(m->sw_direct_qp[p][r]);
            if (m->sw_direct_cq[p][r]) ibv_destroy_cq(m->sw_direct_cq[p][r]);
        }
        if (m->sw_ctrl_qp[p]) ibv_destroy_qp(m->sw_ctrl_qp[p]);
        if (m->sw_ctrl_cq[p]) ibv_destroy_cq(m->sw_ctrl_cq[p]);
    }
    for (int h = 0; h < ROCE_MAX_LOCAL_HCAS; h++) {
        if (m->hca[h].slab_mr) ibv_dereg_mr(m->hca[h].slab_mr);
        if (m->hca[h].aux_mr) ibv_dereg_mr(m->hca[h].aux_mr);
        if (m->hca[h].pd) ibv_dealloc_pd(m->hca[h].pd);
        if (m->hca[h].ctx) ibv_close_device(m->hca[h].ctx);
    }
    free(m->aux_buf);
    free(m);
}

uint64_t roce_mesh_blob_bytes(void) {
    return (uint64_t)roce_mesh_blob_size();
}

roce_ctx_t *roce_create_from_config(const sparknet_rank_config_t *cfg,
                                    void *region, uint64_t region_bytes,
                                    uint64_t slot_bytes, char *err, size_t err_cap) {
    if (!cfg) {
        if (err && err_cap) snprintf(err, err_cap, "roce_create_from_config: NULL config");
        return NULL;
    }
    if (cfg->n_hca < 1 || cfg->n_hca > ROCE_MAX_LOCAL_HCAS) {
        if (err && err_cap) snprintf(err, err_cap, "roce_create_from_config: invalid n_hca %d", cfg->n_hca);
        return NULL;
    }
    const char *hca_ptrs[ROCE_MAX_LOCAL_HCAS];
    for (int h = 0; h < cfg->n_hca; h++) hca_ptrs[h] = cfg->hca_names[h];
    return roce_create(
        cfg->world, cfg->rank, hca_ptrs, cfg->n_hca,
        cfg->route_hca, cfg->n_stripes,
        cfg->gid_network, cfg->gid_prefix,
        cfg->traffic_class, cfg->ring4,
        region, region_bytes, slot_bytes, err, (uint64_t)err_cap);
}

roce_p2p_ctx_t *roce_p2p_create_from_config(const sparknet_rank_config_t *cfg,
                                            void *region, uint64_t region_bytes,
                                            uint64_t slot_bytes, char *err, size_t err_cap) {
    if (!cfg) {
        if (err && err_cap) snprintf(err, err_cap, "roce_p2p_create_from_config: NULL config");
        return NULL;
    }
    if (cfg->n_hca < 1 || cfg->n_hca > ROCE_MAX_LOCAL_HCAS) {
        if (err && err_cap) snprintf(err, err_cap, "roce_p2p_create_from_config: invalid n_hca %d", cfg->n_hca);
        return NULL;
    }
    const char *hca_ptrs[ROCE_MAX_LOCAL_HCAS];
    for (int h = 0; h < cfg->n_hca; h++) hca_ptrs[h] = cfg->hca_names[h];
    return roce_p2p_create(
        cfg->world, cfg->rank, hca_ptrs, cfg->n_hca,
        cfg->route_hca, cfg->n_stripes,
        cfg->gid_network, cfg->gid_prefix,
        cfg->traffic_class,
        region, region_bytes, slot_bytes, err, (uint64_t)err_cap);
}

roce_mesh_t *roce_mesh_create_from_config(const sparknet_rank_config_t *cfg,
                                          void *slab_ptr, size_t slab_bytes,
                                          void *out_blob, char *err_buf, size_t err_cap) {
    if (!cfg) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "roce_mesh_create_from_config: NULL config");
        return NULL;
    }
    if (cfg->n_hca < 1 || cfg->n_hca > ROCE_MAX_LOCAL_HCAS) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "roce_mesh_create_from_config: invalid n_hca %d", cfg->n_hca);
        return NULL;
    }
    const char *hca_ptrs[ROCE_MAX_LOCAL_HCAS];
    for (int h = 0; h < cfg->n_hca; h++) hca_ptrs[h] = cfg->hca_names[h];
    return roce_mesh_create(
        cfg->rank, cfg->world, cfg->ring4,
        slab_ptr, slab_bytes,
        cfg->n_hca, hca_ptrs, cfg->gid_network, cfg->gid_prefix,
        cfg->n_stripes, cfg->route_hca, cfg->traffic_class,
        out_blob, err_buf, err_cap);
}
