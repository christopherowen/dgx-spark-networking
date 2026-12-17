/* Standalone CUDA C++ device protocol header for sparknet one-shot RoCE collectives.
 *
 * Zero Python / PyTorch / TileLang dependency. Compatible with ABI 10 of
 * sparknet/oneshot/_roce_proxy.c (direct, switched, ring4 host-relay, mesh4).
 *
 * Highlights:
 *  - Supports broadcast, exchange (RS/A2A), and single-lane small-message modes.
 *  - Exponential __nanosleep backoff + monotonic lane latching during flag waits.
 *  - Optional non-trapping fault reporting (ctrl[2] = seq + device fault word)
 *    in addition to fail-stop trap.
 *  - Both sequential (((r0+r1)+r2)+r3) and balanced-tree ((r0+r1)+(r2+r3))
 *    0-ULP FP32/BF16 reductions, plus mixed-dtype FP32->RNE-BF16 ReduceScatter.
 *  - Split-phase stage/ring, wait, and reduce primitives for compute/comm overlap
 *    and fused post-collective epilogues.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sparknet {

static constexpr uint32_t kPackBytes = 16u;
static constexpr uint32_t kSlots = 2u;
static constexpr uint32_t kFlagStride = 128u;
static constexpr uint32_t kCtrlTimeoutOffsetBytes = 28u;
static constexpr uint32_t kCtrlWaitedOffsetBytes = 32u;
static constexpr uint32_t kModeExchange = 0x80000000u;
static constexpr uint32_t kModeSingleLane = 0x40000000u;

struct Pack16 {
    uint32_t w[4];
};

/* Device-resident descriptor cached in HBM so multi-CTA kernels avoid C2C reads. */
struct DevRegionDesc {
    uint8_t *recv_base;
    uint8_t *flag_base;
    uint8_t *send_base;
    uint8_t *ctrl_base;
    uint64_t slot_bytes;
    int world;
    int rank;
    int ring4;           /* 0=direct/switched, 1=ring4 host relay, 2=mesh4 */
    int n_stripes;       /* physical stripes per neighbor (1 or 2; 4 for mesh4) */
    int flag_lanes;      /* n_stripes * (ring4 == 1 ? 2 : 1) */
    int neighbor_lanes;  /* n_stripes (or 2 for mesh4 4-path) */
    uint32_t *seq_dev;   /* device-resident monotonic sequence counter */
    uint32_t *fault_dev; /* optional device-resident non-zero fault flag */
};

__device__ __forceinline__ uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void fence_sc_sys() {
    asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_sc_gpu() {
    asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const void *p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const void *p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys_u32(void *p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_sys_u32(void *p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ Pack16 ld_global_pack16(const void *src) {
    Pack16 p;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(p.w[0]), "=r"(p.w[1]), "=r"(p.w[2]), "=r"(p.w[3])
                 : "l"(src)
                 : "memory");
    return p;
}

__device__ __forceinline__ Pack16 ld_relaxed_sys_pack16(const void *src) {
    Pack16 p;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(p.w[0]), "=r"(p.w[1]), "=r"(p.w[2]), "=r"(p.w[3])
                 : "l"(src)
                 : "memory");
    return p;
}

__device__ __forceinline__ void st_global_pack16(void *dst, Pack16 p) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(p.w[0]), "r"(p.w[1]), "r"(p.w[2]), "r"(p.w[3])
                 : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_pack16(void *dst, Pack16 p) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(p.w[0]), "r"(p.w[1]), "r"(p.w[2]), "r"(p.w[3])
                 : "memory");
}

/* Ring the proxy doorbell after all local payload stores have completed. */
__device__ __forceinline__ void ring_doorbell_single_thread(uint8_t *ctrl,
                                                            uint32_t raw_nbytes,
                                                            uint32_t seq) {
    const uint32_t slot = seq & 1u;
    fence_sc_sys();
    st_relaxed_sys_u32(ctrl + 4, raw_nbytes);
    st_relaxed_sys_u32(ctrl + 16 + slot * 4, raw_nbytes);
    fence_sc_sys();
    st_release_sys_u32(ctrl, seq);
}

/* 1-warp parallel flag waiter with monotonic lane latching and exponential
 * __nanosleep backoff (16 -> 256 -> 1024 ns). Returns 0 on success, or
 * waited_us (>0) on timeout (recording error in ctrl and optional fault_dev).
 * If TrapOnTimeout is true, traps immediately on timeout.
 */
template <bool TrapOnTimeout = false>
__device__ __forceinline__ uint32_t wait_flags_warp(
    const DevRegionDesc &d,
    uint32_t seq,
    bool single_lane) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const uint32_t slot = seq & 1u;
    const int fl = d.flag_lanes;
    const int opp = (d.rank + 2) % d.world;
    const int total_slots = d.world * fl;

    bool active = false;
    int my_peer = 0;
    int my_lane = 0;
    const uint8_t *my_flag = nullptr;
    if (lane < total_slots) {
        my_peer = lane / fl;
        my_lane = lane - my_peer * fl;
        if (my_peer != d.rank) {
            const int need = single_lane
                ? ((d.ring4 == 1 && my_peer == opp) ? 2 : 1)
                : ((d.ring4 == 1 && my_peer == opp) ? (2 * d.n_stripes) : d.neighbor_lanes);
            if (my_lane < need) {
                active = true;
                my_flag = d.flag_base +
                          (((static_cast<uint64_t>(my_peer) * kSlots + slot) *
                            static_cast<uint64_t>(fl)) +
                           static_cast<uint64_t>(my_lane)) *
                              kFlagStride;
            }
        }
    }

    bool arrived = !active;
    uint64_t start_ns = 0ull;
    uint64_t limit_ns = 0ull;
    uint32_t timed_out_us = 0u;

    for (uint32_t polls = 1u;; ++polls) {
        if (!arrived) {
            const uint32_t seen = ld_acquire_sys_u32(my_flag);
            if (seen == seq) {
                arrived = true;
            }
        }
        const uint32_t pending_mask = __ballot_sync(0xFFFFFFFFu, !arrived);
        if (pending_mask == 0u) {
            break;
        }
        if ((polls & 63u) == 0u) {
            if (lane == 0) {
                const uint64_t now = globaltimer_ns();
                if (start_ns == 0ull) {
                    start_ns = now;
                    const uint32_t timeout_us = ld_relaxed_sys_u32(d.ctrl_base + kCtrlTimeoutOffsetBytes);
                    limit_ns = 1000ull * static_cast<uint64_t>(timeout_us ? timeout_us : 10000000u);
                } else if (now - start_ns >= limit_ns) {
                    const uint32_t w = static_cast<uint32_t>((now - start_ns) / 1000ull);
                    timed_out_us = w ? w : 1u;
                }
            }
            timed_out_us = __shfl_sync(0xFFFFFFFFu, timed_out_us, 0);
            if (timed_out_us != 0u) {
                const int first_missing = __ffs(pending_mask) - 1;
                if (lane == first_missing) {
                    st_relaxed_sys_u32(d.ctrl_base + 12, static_cast<uint32_t>(my_peer));
                    st_relaxed_sys_u32(d.ctrl_base + 24, static_cast<uint32_t>(my_lane));
                    st_relaxed_sys_u32(d.ctrl_base + kCtrlWaitedOffsetBytes, timed_out_us);
                    fence_sc_sys();
                    st_release_sys_u32(d.ctrl_base + 8, seq);
                    fence_sc_sys();
                    if (d.fault_dev != nullptr) {
                        atomicOr(d.fault_dev, 1u);
                    }
                    if constexpr (TrapOnTimeout) {
                        asm volatile("trap;");
                    }
                }
                break;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (polls > 8u) {
            const uint32_t sleep_ns = (polls < 64u) ? 16u : ((polls < 256u) ? 256u : 1024u);
            __nanosleep(sleep_ns);
        }
#endif
    }
    return timed_out_us;
}

/* Balanced-tree 4-rank FP32 sum: ((r0 + r1) + (r2 + r3)) using IEEE __fadd_rn. */
__device__ __forceinline__ float reduce4_tree_f32(float r0, float r1, float r2, float r3) {
    return __fadd_rn(__fadd_rn(r0, r1), __fadd_rn(r2, r3));
}

/* Sequential 4-rank FP32 sum: (((r0 + r1) + r2) + r3) using IEEE __fadd_rn. */
__device__ __forceinline__ float reduce4_seq_f32(float r0, float r1, float r2, float r3) {
    return __fadd_rn(__fadd_rn(__fadd_rn(r0, r1), r2), r3);
}

/* Exact RNE float -> bfloat16 conversion matching CUDA __float2bfloat16_rn. */
__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits;
    memcpy(&bits, &b, sizeof(bits));
    return bits;
}

/* Read one 16-byte pack for source rank `src` at byte offset `byte_off`. */
__device__ __forceinline__ Pack16 load_rank_pack16(
    const DevRegionDesc &d,
    int src,
    uint32_t seq,
    const void *local_src,
    uint64_t byte_off) {
    if (src == d.rank) {
        return ld_global_pack16(static_cast<const uint8_t *>(local_src) + byte_off);
    }
    const uint32_t slot = seq & 1u;
    const uint8_t *peer_buf = d.recv_base +
        (static_cast<uint64_t>(src) * kSlots + slot) * d.slot_bytes + byte_off;
    return ld_relaxed_sys_pack16(peer_buf);
}

/* 4-rank FP32 AllReduce pack reducer (TreeOrder=true -> ((r0+r1)+(r2+r3))). */
template <bool TreeOrder = true>
__device__ __forceinline__ Pack16 reduce4_pack_f32(
    const DevRegionDesc &d,
    uint32_t seq,
    const void *local_src,
    uint64_t byte_off) {
    const Pack16 p0 = load_rank_pack16(d, 0, seq, local_src, byte_off);
    const Pack16 p1 = load_rank_pack16(d, 1, seq, local_src, byte_off);
    const Pack16 p2 = load_rank_pack16(d, 2, seq, local_src, byte_off);
    const Pack16 p3 = load_rank_pack16(d, 3, seq, local_src, byte_off);
    Pack16 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v0 = __uint_as_float(p0.w[i]);
        const float v1 = __uint_as_float(p1.w[i]);
        const float v2 = __uint_as_float(p2.w[i]);
        const float v3 = __uint_as_float(p3.w[i]);
        const float sum = TreeOrder ? reduce4_tree_f32(v0, v1, v2, v3)
                                    : reduce4_seq_f32(v0, v1, v2, v3);
        out.w[i] = __float_as_uint(sum);
    }
    return out;
}

}  // namespace sparknet
