#ifndef SPARKNET_ROCE_MESH_H
#define SPARKNET_ROCE_MESH_H

#include <stddef.h>
#include <stdint.h>

#include "sparknet_config.h"
#include "sparknet_version.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Direct-MR RoCE mesh with 1-hop direct neighbor RDMA, 2-hop 3-tier
 * cut-through pipelined relay (64 x 256 KiB staging slots) for
 * switchless tp4-ring (ring4=1) and tp3-chain (ring4=3), switched/direct mode
 * (ring4=0), and an RDMA control broadcast channel (rank 0 -> 1..world-1).
 */
#define SPARKNET_ROCE_MESH_ABI_VERSION 2
#define SPARKNET_ROCE_MESH_WORLD 4
#define SPARKNET_ROCE_MESH_MAX_WORLD 8
#define SPARKNET_ROCE_MESH_RELAY_SLOTS 64
#define SPARKNET_ROCE_MESH_RELAY_CHUNK (256u * 1024u)
#define SPARKNET_ROCE_MESH_CTRL_SLOTS 64
#define SPARKNET_ROCE_MESH_CTRL_SLOT_BYTES 4096u
#define SPARKNET_ROCE_MESH_CTRL_MAX_PAYLOAD 4080u
#define SPARKNET_ROCE_MESH_MAX_SEGS 4
#define SPARKNET_ROCE_MESH_OP_RING_CAP 16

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

typedef enum sparknet_roce_mesh_stat_e {
    SPARKNET_ROCE_MESH_STAT_DIRECT_WRITES_POSTED = 0,
    SPARKNET_ROCE_MESH_STAT_RELAY_CHUNKS_FORWARDED = 1,
    SPARKNET_ROCE_MESH_STAT_CTRL_SENDS_POSTED = 2,
    SPARKNET_ROCE_MESH_STAT_PROXY_CPU_OBSERVED_PLUS1 = 3,
} sparknet_roce_mesh_stat_t;

typedef struct roce_mesh roce_mesh_t;

int roce_mesh_abi_version(void);
int roce_mesh_blob_size(void);
uint64_t roce_mesh_blob_bytes(void);

/* Create a Direct-MR mesh on caller's already-allocated GPU-visible slab.
 *
 * hca_names: n_hca local RDMA device names (e.g. ["rocep1s0f0", "roceP2p1s0f0"]).
 * gid_networks / gid_prefixes: per-HCA IPv4 subnet filter for RoCE v2 GID lookup
 *   (host byte order network + prefix length; 0/0 matches any single IPv4 RoCE v2 GID).
 * route_hca: flat [world * n_stripes] local HCA index for each peer and rail
 *   (-1 / 0xff for self, ring4 opposite peer, or non-adjacent chain3 end peer).
 *   n_stripes is 1 or 2; for ring4=1 / ring4=3 with n_stripes=2 (dual-PCIe-lane
 *   ConnectX-7 ports), direct rail 0 and relay hop-1 use lane 0 while direct
 *   rail 1 and relay hop-2 use lane 1, saturating both 100G PCIe lanes.
 * out_blob: receives this rank's exchange blob (roce_mesh_blob_bytes() bytes).
 */
roce_mesh_t *roce_mesh_create(
    int rank,
    int world,
    int ring4,
    void *slab_ptr,
    size_t slab_bytes,
    int n_hca,
    const char *const *hca_names,
    const uint32_t *gid_networks,
    const int *gid_prefixes,
    int n_stripes,
    const int *route_hca,
    int traffic_class,
    void *out_blob,
    char *err_buf,
    size_t err_cap
);

/* Create a Direct-MR mesh from a parsed sparknet_rank_config_t. */
roce_mesh_t *roce_mesh_create_from_config(
    const sparknet_rank_config_t *cfg,
    void *slab_ptr,
    size_t slab_bytes,
    void *out_blob,
    char *err_buf,
    size_t err_cap
);

/* Connect all QPs from the gathered [world * roce_mesh_blob_bytes()] blobs. */
int roce_mesh_connect(roce_mesh_t *m, const void *all_blobs, size_t blobs_bytes);

/* Start the 2-hop relay thread (no-op when ring4 == 0, or on chain3 endpoints). */
int roce_mesh_start(roce_mesh_t *m);
void roce_mesh_stop(roce_mesh_t *m);
void roce_mesh_destroy(roce_mesh_t *m);

/* Direct-MR RDMA write from local slab + inline 8-byte flag into remote slab.
 * On ring4=1:
 *   - CW/CCW neighbors use 1-hop direct RDMA write on direct_qp[dir][rail & 1].
 *   - Opposite rank (rank ^ 2) uses 2-hop 3-tier cut-through pipelined relay
 *     (up to 256 KiB chunks across 64 staging slots): rail 0 via CW neighbor,
 *     rail 1 via CCW neighbor.
 * On ring4=0: all peers use 1-hop direct RDMA write on direct_qp[peer][rail & 1].
 * Returns 0 on success, -1 on error (see roce_mesh_error).
 */
int roce_mesh_post_direct_write(
    roce_mesh_t *m,
    int peer_rank,
    uint32_t rail,
    size_t local_data_off,
    size_t remote_data_off,
    size_t data_bytes,
    size_t remote_flag_off,
    uint64_t flag_val,
    uint64_t wr_id
);

/* Poll completed caller wr_ids for (peer_rank, rail). Returns count >= 0, or -1 on error. */
int roce_mesh_poll_direct_send_cq(
    roce_mesh_t *m,
    int peer_rank,
    uint32_t rail,
    uint64_t *wr_ids_out,
    int max_cqes
);

/* RDMA control broadcast (rank 0 -> workers 1..3; 1-hop to CW/CCW, 2-hop via CW to rank 2).
 * Uses pure RDMA_WRITE + 8-byte inline trailer (no recv WQEs required).
 */
int roce_mesh_post_ctrl_send(
    roce_mesh_t *m,
    int peer_rank,
    const void *data,
    size_t nbytes,
    uint32_t seq
);
int roce_mesh_wait_ctrl_send(
    roce_mesh_t *m,
    int peer_rank,
    uint32_t seq,
    int timeout_ms
);
/* Returns 1 if packet for expected_seq arrived, 0 if not yet, -1 on error. */
int roce_mesh_try_poll_ctrl_recv(
    roce_mesh_t *m,
    uint32_t expected_seq,
    const uint8_t **data_out,
    size_t *len_out
);

int roce_mesh_is_ring4(const roce_mesh_t *m);
int roce_mesh_failed(const roce_mesh_t *m);
const char *roce_mesh_error(const roce_mesh_t *m);
uint64_t roce_mesh_stat(const roce_mesh_t *m, int which);

/* Synchronous Zero-SM Direct-MR large collectives on the registered slab.
 *
 * roce_mesh_exchange_alltoall: exchanges send[peer] (send_off + peer * peer_stride,
 *   peer_bytes) -> peer's recv[my_rank] (recv_off + my_rank * peer_stride) across
 *   all peers != rank using interleaved dual-rail 1-hop direct + 2-hop pipelined
 *   relay (ring4=1) or 1-hop direct dual-rail (ring4=0).
 * roce_mesh_allgather_ring: gathers n_segs (1..SPARKNET_ROCE_MESH_MAX_SEGS)
 *   rank-owned segments at seg[i].send_off + rank * seg[i].stride into all ranks'
 *   seg[i].recv_off + p * seg[i].stride using a 3-hop 4-lane bidirectional ring
 *   (ring4=1, zero relay hops, 1.5 * nbytes/port) or 1-hop dual-rail (ring4=0).
 * flag_off must point to >= 1024 bytes of reserved scratch inside slab_ptr.
 * Returns 0 on success, -1 on error (timeout or verb failure).
 */
int roce_mesh_exchange_alltoall(
    roce_mesh_t *m,
    size_t send_off,
    size_t recv_off,
    size_t peer_bytes,
    size_t peer_stride,
    size_t flag_off,
    uint64_t seq,
    int timeout_ms
);

int roce_mesh_allgather_ring(
    roce_mesh_t *m,
    const roce_mesh_seg_t *segs,
    int n_segs,
    size_t flag_off,
    uint64_t seq,
    int timeout_ms
);

/* Asynchronous GPU-stream-synchronized collective worker (Zero-SM).
 * Uses cuStreamWriteValue64 on doorbell[slot] and cuStreamWaitValue64 on
 * done[slot] inside a caller-reserved control region of the registered slab.
 */
size_t roce_mesh_worker_ctrl_bytes(void);
size_t roce_mesh_worker_doorbell_off(size_t ctrl_off, uint32_t slot);
size_t roce_mesh_worker_done_off(size_t ctrl_off, uint32_t slot);
int roce_mesh_worker_start(roce_mesh_t *m, size_t ctrl_off, int timeout_ms);
void roce_mesh_worker_stop(roce_mesh_t *m);
int roce_mesh_worker_active(const roce_mesh_t *m);
int roce_mesh_worker_enqueue(
    roce_mesh_t *m,
    int op_kind,
    const roce_mesh_seg_t *segs,
    int n_segs,
    uint32_t *out_slot,
    uint64_t *out_seq
);

#ifdef __cplusplus
}
#endif

#endif /* SPARKNET_ROCE_MESH_H */
