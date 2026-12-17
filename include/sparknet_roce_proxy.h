/* Public C/C++ interface for sparknet's one-shot RoCE proxy (ABI 10).
 *
 * Plain C with no CUDA or Python dependency. Build libsparknet_roce.so / .a
 * from sparknet/oneshot/_roce_proxy.c and _roce_config.c with -libverbs -lpthread.
 */
#ifndef SPARKNET_ROCE_PROXY_H
#define SPARKNET_ROCE_PROXY_H

#include <stddef.h>
#include <stdint.h>

#include "sparknet_config.h"
#include "sparknet_version.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPARKNET_ROCE_MAX_PEERS 16
#define SPARKNET_ROCE_MAX_LOCAL_HCAS 4
#define SPARKNET_ROCE_MAX_STRIPES 4
#define SPARKNET_ROCE_SLOTS 2
#define SPARKNET_ROCE_FLAG_STRIDE 128
#define SPARKNET_ROCE_CTRL_TIMEOUT_WORD 7
#define SPARKNET_ROCE_MAX_INLINE_DATA 256u
#define SPARKNET_ROCE_ABI_VERSION 10

/* Doorbell raw_nbytes mode bits. */
#define SPARKNET_ROCE_MODE_EXCHANGE 0x80000000u
#define SPARKNET_ROCE_MODE_SINGLE_LANE 0x40000000u

/* P2P constants. */
#define SPARKNET_ROCE_P2P_SLOTS 4
#define SPARKNET_ROCE_P2P_ABI_VERSION 1

/* Named stat selectors for roce_stat(), roce_hca_stat(), roce_p2p_stat(). */
typedef enum sparknet_roce_stat_e {
    SPARKNET_ROCE_STAT_OPS_POSTED = 0,
    SPARKNET_ROCE_STAT_WRITES_COMPLETED = 1,
    SPARKNET_ROCE_STAT_LAST_SEQ = 2,
    SPARKNET_ROCE_STAT_N_STRIPES = 3,
    SPARKNET_ROCE_STAT_MESH_ROTATE = 4,
    SPARKNET_ROCE_STAT_PROXY_CPU_COUNT = 5,
    SPARKNET_ROCE_STAT_PROXY_CPU_OBSERVED_PLUS1 = 6,
} sparknet_roce_stat_t;

typedef enum sparknet_roce_hca_stat_e {
    SPARKNET_ROCE_HCA_STAT_WRITES_COMPLETED = 0,
    SPARKNET_ROCE_HCA_STAT_BYTES_POSTED = 1,
    SPARKNET_ROCE_HCA_STAT_GID_INDEX = 2,
} sparknet_roce_hca_stat_t;

typedef enum sparknet_roce_p2p_stat_e {
    SPARKNET_ROCE_P2P_STAT_SENDS_POSTED = 0,
    SPARKNET_ROCE_P2P_STAT_ACKS_POSTED = 1,
    SPARKNET_ROCE_P2P_STAT_WRITES_COMPLETED = 2,
    SPARKNET_ROCE_P2P_STAT_N_STRIPES = 3,
    SPARKNET_ROCE_P2P_STAT_PROXY_CPU_COUNT = 4,
    SPARKNET_ROCE_P2P_STAT_PROXY_CPU_OBSERVED_PLUS1 = 5,
} sparknet_roce_p2p_stat_t;

typedef struct roce_ctx_s roce_ctx_t;
typedef struct roce_p2p_ctx_s roce_p2p_ctx_t;

/* Collective proxy API. */
int roce_abi_version(void);
int roce_layout(int world, uint64_t slot_bytes, uint64_t *out7);
uint64_t roce_blob_bytes(void);

roce_ctx_t *roce_create(int world, int rank, const char *const *hca_names, int n_hca,
                        const int *route_hca, int n_stripes,
                        const uint32_t *gid_network, const int *gid_prefix,
                        int traffic_class, int ring4,
                        void *region, uint64_t region_bytes,
                        uint64_t slot_bytes, char *err, uint64_t err_len);

roce_ctx_t *roce_create_from_config(const sparknet_rank_config_t *cfg,
                                    void *region, uint64_t region_bytes,
                                    uint64_t slot_bytes, char *err, size_t err_cap);

int roce_local_blob(roce_ctx_t *c, void *out, uint64_t out_len);
int roce_connect(roce_ctx_t *c, const void *blobs, uint64_t blobs_len);
int roce_trace_open(roce_ctx_t *c, const char *path, uint64_t header_bytes,
                    uint64_t records, uint64_t record_bytes, uint64_t proxy_word);
int roce_start(roce_ctx_t *c);
void roce_stop(roce_ctx_t *c);
int roce_failed(roce_ctx_t *c);
const char *roce_error(roce_ctx_t *c);
uint64_t roce_stat(roce_ctx_t *c, int which);
int roce_proxy_cpus(roce_ctx_t *c, int *out, int max);
uint64_t roce_hca_stat(roce_ctx_t *c, int hca, int which);
void roce_destroy(roce_ctx_t *c);

/* Synchronous host-side collective helper using a running roce_ctx_t proxy.
 * Caller fills send[seq & 1] in region before calling; on return 0, peers'
 * payloads are visible in recv[peer][seq & 1] with a device-to-CPU barrier.
 */
int roce_host_op(roce_ctx_t *c, uint32_t seq, uint32_t raw_nbytes, uint64_t timeout_us);

/* Event-driven futex idle parking and busy-state controls. */
void roce_wake_all(void);
void roce_set_host_wake(int enabled);
int roce_get_host_wake(void);
void roce_host_busy_enter(void);
void roce_host_busy_exit(void);
void roce_host_busy_exit_cb(void *user_data);
int roce_get_host_busy(void);
void roce_host_poll_busy_enter(void);
void roce_host_poll_busy_exit(void);
void roce_host_poll_busy_exit_cb(void *user_data);
int roce_get_host_poll_busy(void);

/* Point-to-point (PP P2P) proxy API. */
int roce_p2p_abi_version(void);
uint64_t roce_p2p_blob_bytes(void);
int roce_p2p_layout(int world, uint64_t slot_bytes, uint64_t *out10);
roce_p2p_ctx_t *roce_p2p_create(int world, int rank, const char *const *hca_names, int n_hca,
                                const int *route_hca, int n_stripes,
                                const uint32_t *gid_network, const int *gid_prefix,
                                int traffic_class,
                                void *region, uint64_t region_bytes,
                                uint64_t slot_bytes, char *err, uint64_t err_len);
roce_p2p_ctx_t *roce_p2p_create_from_config(const sparknet_rank_config_t *cfg,
                                            void *region, uint64_t region_bytes,
                                            uint64_t slot_bytes, char *err, size_t err_cap);
int roce_p2p_local_blob(roce_p2p_ctx_t *c, void *out, uint64_t out_len);
int roce_p2p_connect(roce_p2p_ctx_t *c, const void *blobs, uint64_t blobs_len);
int roce_p2p_start(roce_p2p_ctx_t *c);
void roce_p2p_stop(roce_p2p_ctx_t *c);
int roce_p2p_failed(roce_p2p_ctx_t *c);
const char *roce_p2p_error(roce_p2p_ctx_t *c);
uint64_t roce_p2p_stat(roce_p2p_ctx_t *c, int which);
int roce_p2p_proxy_cpus(roce_p2p_ctx_t *c, int *out, int max);
void roce_p2p_destroy(roce_p2p_ctx_t *c);

#ifdef __cplusplus
}
#endif

#endif /* SPARKNET_ROCE_PROXY_H */
