/* Header-only C++17 RAII bindings for dgx-spark-networking (libsparknet_roce).
 *
 * Wraps the plain-C libsparknet_roce API (sparknet_config.h, sparknet_roce_proxy.h,
 * sparknet_roce_mesh.h) with move-only RAII handles, std::string error reporting,
 * and scoped host-busy guards. No CUDA or Python dependencies.
 */
#pragma once

#include "sparknet.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace sparknet {

inline const char *version_string() noexcept { return sparknet_version_string(); }
inline int version_number() noexcept { return sparknet_version_number(); }

inline void wake_all() noexcept { roce_wake_all(); }
inline void set_host_wake(bool enabled) noexcept { roce_set_host_wake(enabled ? 1 : 0); }
inline bool get_host_wake() noexcept { return roce_get_host_wake() != 0; }

/* Scoped guard keeping RoCE proxy threads awake across an active inference step. */
class HostBusyGuard {
public:
    explicit HostBusyGuard(bool poll_busy = false) noexcept : poll_(poll_busy) {
        if (poll_) roce_host_poll_busy_enter();
        else roce_host_busy_enter();
    }
    ~HostBusyGuard() {
        if (active_) {
            if (poll_) roce_host_poll_busy_exit();
            else roce_host_busy_exit();
        }
    }
    HostBusyGuard(const HostBusyGuard &) = delete;
    HostBusyGuard &operator=(const HostBusyGuard &) = delete;
    HostBusyGuard(HostBusyGuard &&o) noexcept : poll_(o.poll_), active_(o.active_) { o.active_ = false; }
    HostBusyGuard &operator=(HostBusyGuard &&) = delete;

private:
    bool poll_ = false;
    bool active_ = true;
};

/* Value-type wrapper around sparknet_rank_config_t. */
class RankConfig {
public:
    RankConfig() noexcept { std::memset(&raw_, 0, sizeof(raw_)); }

    static bool from_file(const std::string &path, int rank, RankConfig &out,
                          std::string &err,
                          int topology_override = SPARKNET_TOPOLOGY_AUTO) {
        char buf[512] = {0};
        if (sparknet_load_rank_config(path.c_str(), rank, topology_override,
                                      &out.raw_, buf, sizeof(buf)) != 0) {
            err = buf[0] ? buf : "sparknet_load_rank_config failed";
            return false;
        }
        return true;
    }

    static bool from_json(const std::string &json_text, int rank, RankConfig &out,
                          std::string &err,
                          int topology_override = SPARKNET_TOPOLOGY_AUTO) {
        char buf[512] = {0};
        if (sparknet_parse_rank_config(json_text.c_str(), rank, topology_override,
                                       &out.raw_, buf, sizeof(buf)) != 0) {
            err = buf[0] ? buf : "sparknet_parse_rank_config failed";
            return false;
        }
        return true;
    }

    const sparknet_rank_config_t &raw() const noexcept { return raw_; }
    sparknet_rank_config_t &raw() noexcept { return raw_; }

    int world() const noexcept { return raw_.world; }
    int rank() const noexcept { return raw_.rank; }
    int ring4() const noexcept { return raw_.ring4; }
    int n_hca() const noexcept { return raw_.n_hca; }
    int n_stripes() const noexcept { return raw_.n_stripes; }
    int traffic_class() const noexcept { return raw_.traffic_class; }
    void set_traffic_class(int tc) noexcept { raw_.traffic_class = tc; }

    std::string hca_name(int h) const {
        if (h < 0 || h >= raw_.n_hca) return {};
        return std::string(raw_.hca_names[h]);
    }
    uint32_t gid_network(int h) const noexcept { return raw_.gid_network[h]; }
    int gid_prefix(int h) const noexcept { return raw_.gid_prefix[h]; }
    int route_hca(int peer, int lane) const noexcept {
        return raw_.route_hca[peer * raw_.n_stripes + lane];
    }

private:
    sparknet_rank_config_t raw_{};
};

/* Move-only RAII wrapper for roce_ctx_t (one-shot RoCE collectives proxy). */
class RoceProxy {
public:
    RoceProxy() noexcept = default;
    ~RoceProxy() { reset(); }

    RoceProxy(const RoceProxy &) = delete;
    RoceProxy &operator=(const RoceProxy &) = delete;

    RoceProxy(RoceProxy &&o) noexcept : ctx_(o.ctx_), started_(o.started_) {
        o.ctx_ = nullptr;
        o.started_ = false;
    }
    RoceProxy &operator=(RoceProxy &&o) noexcept {
        if (this != &o) {
            reset();
            ctx_ = o.ctx_;
            started_ = o.started_;
            o.ctx_ = nullptr;
            o.started_ = false;
        }
        return *this;
    }

    bool init(const RankConfig &cfg, void *region, uint64_t region_bytes,
              uint64_t slot_bytes, std::string &err) {
        reset();
        char buf[512] = {0};
        ctx_ = roce_create_from_config(&cfg.raw(), region, region_bytes, slot_bytes, buf, sizeof(buf));
        if (!ctx_) {
            err = buf[0] ? buf : "roce_create_from_config failed";
            return false;
        }
        return true;
    }

    bool local_blob(std::vector<uint8_t> &out, std::string &err) const {
        if (!ctx_) { err = "RoceProxy not initialized"; return false; }
        const uint64_t n = roce_blob_bytes();
        out.assign(static_cast<size_t>(n), 0u);
        if (roce_local_blob(ctx_, out.data(), n) != 0) {
            err = error();
            return false;
        }
        return true;
    }

    bool connect(const void *all_blobs, uint64_t blobs_bytes, std::string &err) {
        if (!ctx_) { err = "RoceProxy not initialized"; return false; }
        if (roce_connect(ctx_, all_blobs, blobs_bytes) != 0) {
            err = error();
            return false;
        }
        return true;
    }

    bool start(std::string &err) {
        if (!ctx_) { err = "RoceProxy not initialized"; return false; }
        if (roce_start(ctx_) != 0) {
            err = error();
            return false;
        }
        started_ = true;
        return true;
    }

    void stop() noexcept {
        if (ctx_ && started_) {
            roce_stop(ctx_);
            started_ = false;
        }
    }

    void reset() noexcept {
        if (ctx_) {
            stop();
            roce_destroy(ctx_);
            ctx_ = nullptr;
        }
    }

    bool host_op(uint32_t seq, uint32_t raw_nbytes, uint64_t timeout_us, std::string &err) {
        if (!ctx_) { err = "RoceProxy not initialized"; return false; }
        if (roce_host_op(ctx_, seq, raw_nbytes, timeout_us) != 0) {
            err = error();
            return false;
        }
        return true;
    }

    bool failed() const noexcept { return ctx_ != nullptr && roce_failed(ctx_) != 0; }
    std::string error() const {
        if (!ctx_) return "RoceProxy not initialized";
        const char *e = roce_error(ctx_);
        return e ? std::string(e) : std::string();
    }
    uint64_t stat(sparknet_roce_stat_t which) const noexcept {
        return ctx_ ? roce_stat(ctx_, static_cast<int>(which)) : 0ull;
    }
    uint64_t hca_stat(int hca, sparknet_roce_hca_stat_t which) const noexcept {
        return ctx_ ? roce_hca_stat(ctx_, hca, static_cast<int>(which)) : 0ull;
    }

    roce_ctx_t *handle() noexcept { return ctx_; }
    const roce_ctx_t *handle() const noexcept { return ctx_; }
    explicit operator bool() const noexcept { return ctx_ != nullptr; }

private:
    roce_ctx_t *ctx_ = nullptr;
    bool started_ = false;
};

/* Move-only RAII wrapper for roce_mesh_t (Direct-MR 4-node RoCE mesh). */
class RoceMesh {
public:
    RoceMesh() noexcept = default;
    ~RoceMesh() { reset(); }

    RoceMesh(const RoceMesh &) = delete;
    RoceMesh &operator=(const RoceMesh &) = delete;

    RoceMesh(RoceMesh &&o) noexcept : mesh_(o.mesh_), started_(o.started_) {
        o.mesh_ = nullptr;
        o.started_ = false;
    }
    RoceMesh &operator=(RoceMesh &&o) noexcept {
        if (this != &o) {
            reset();
            mesh_ = o.mesh_;
            started_ = o.started_;
            o.mesh_ = nullptr;
            o.started_ = false;
        }
        return *this;
    }

    bool init(const RankConfig &cfg, void *slab_ptr, size_t slab_bytes,
              std::vector<uint8_t> &local_blob_out, std::string &err) {
        reset();
        const uint64_t blob_sz = roce_mesh_blob_bytes();
        local_blob_out.assign(static_cast<size_t>(blob_sz), 0u);
        char buf[512] = {0};
        mesh_ = roce_mesh_create_from_config(
            &cfg.raw(), slab_ptr, slab_bytes, local_blob_out.data(), buf, sizeof(buf));
        if (!mesh_) {
            err = buf[0] ? buf : "roce_mesh_create_from_config failed";
            return false;
        }
        return true;
    }

    bool connect(const void *all_blobs, size_t blobs_bytes, std::string &err) {
        if (!mesh_) { err = "RoceMesh not initialized"; return false; }
        if (roce_mesh_connect(mesh_, all_blobs, blobs_bytes) != 0) {
            err = error();
            return false;
        }
        return true;
    }

    bool start(std::string &err) {
        if (!mesh_) { err = "RoceMesh not initialized"; return false; }
        if (roce_mesh_start(mesh_) != 0) {
            err = error();
            return false;
        }
        started_ = true;
        return true;
    }

    void stop() noexcept {
        if (mesh_ && started_) {
            roce_mesh_stop(mesh_);
            started_ = false;
        }
    }

    void reset() noexcept {
        if (mesh_) {
            stop();
            roce_mesh_destroy(mesh_);
            mesh_ = nullptr;
        }
    }

    bool post_direct_write(int peer_rank, uint32_t rail,
                           size_t local_data_off, size_t remote_data_off,
                           size_t data_bytes, size_t remote_flag_off,
                           uint64_t flag_val, uint64_t wr_id) noexcept {
        return mesh_ != nullptr &&
               roce_mesh_post_direct_write(mesh_, peer_rank, rail,
                                           local_data_off, remote_data_off, data_bytes,
                                           remote_flag_off, flag_val, wr_id) == 0;
    }

    int poll_direct_send_cq(int peer_rank, uint32_t rail,
                            uint64_t *wr_ids_out, int max_cqes) noexcept {
        return mesh_ ? roce_mesh_poll_direct_send_cq(mesh_, peer_rank, rail, wr_ids_out, max_cqes) : -1;
    }

    bool post_ctrl_send(int peer_rank, const void *data, size_t nbytes, uint32_t seq) noexcept {
        return mesh_ != nullptr && roce_mesh_post_ctrl_send(mesh_, peer_rank, data, nbytes, seq) == 0;
    }

    bool wait_ctrl_send(int peer_rank, uint32_t seq, int timeout_ms) noexcept {
        return mesh_ != nullptr && roce_mesh_wait_ctrl_send(mesh_, peer_rank, seq, timeout_ms) == 0;
    }

    int try_poll_ctrl_recv(uint32_t expected_seq, const uint8_t **data_out, size_t *len_out) noexcept {
        return mesh_ ? roce_mesh_try_poll_ctrl_recv(mesh_, expected_seq, data_out, len_out) : -1;
    }

    bool exchange_alltoall(size_t send_off, size_t recv_off,
                           size_t peer_bytes, size_t peer_stride,
                           size_t flag_off, uint64_t seq, int timeout_ms) noexcept {
        return mesh_ != nullptr &&
               roce_mesh_exchange_alltoall(mesh_, send_off, recv_off, peer_bytes,
                                           peer_stride, flag_off, seq, timeout_ms) == 0;
    }

    bool allgather_ring(const roce_mesh_seg_t *segs, int n_segs,
                        size_t flag_off, uint64_t seq, int timeout_ms) noexcept {
        return mesh_ != nullptr &&
               roce_mesh_allgather_ring(mesh_, segs, n_segs, flag_off, seq, timeout_ms) == 0;
    }

    bool worker_start(size_t ctrl_off, int timeout_ms) noexcept {
        return mesh_ != nullptr && roce_mesh_worker_start(mesh_, ctrl_off, timeout_ms) == 0;
    }
    void worker_stop() noexcept {
        if (mesh_) roce_mesh_worker_stop(mesh_);
    }
    bool worker_active() const noexcept {
        return mesh_ != nullptr && roce_mesh_worker_active(mesh_) != 0;
    }
    bool worker_enqueue(roce_mesh_op_kind_t op_kind,
                        const roce_mesh_seg_t *segs, int n_segs,
                        uint32_t &out_slot, uint64_t &out_seq) noexcept {
        return mesh_ != nullptr &&
               roce_mesh_worker_enqueue(mesh_, static_cast<int>(op_kind),
                                        segs, n_segs, &out_slot, &out_seq) == 0;
    }

    bool is_ring4() const noexcept { return mesh_ != nullptr && roce_mesh_is_ring4(mesh_) != 0; }
    bool failed() const noexcept { return mesh_ != nullptr && roce_mesh_failed(mesh_) != 0; }
    std::string error() const {
        if (!mesh_) return "RoceMesh not initialized";
        const char *e = roce_mesh_error(mesh_);
        return e ? std::string(e) : std::string();
    }
    uint64_t stat(sparknet_roce_mesh_stat_t which) const noexcept {
        return mesh_ ? roce_mesh_stat(mesh_, static_cast<int>(which)) : 0ull;
    }

    roce_mesh_t *handle() noexcept { return mesh_; }
    const roce_mesh_t *handle() const noexcept { return mesh_; }
    explicit operator bool() const noexcept { return mesh_ != nullptr; }

private:
    roce_mesh_t *mesh_ = nullptr;
    bool started_ = false;
};

/* Move-only RAII wrapper for roce_p2p_ctx_t (PP P2P transport). */
class RoceP2P {
public:
    RoceP2P() noexcept = default;
    ~RoceP2P() { reset(); }

    RoceP2P(const RoceP2P &) = delete;
    RoceP2P &operator=(const RoceP2P &) = delete;

    RoceP2P(RoceP2P &&o) noexcept : ctx_(o.ctx_), started_(o.started_) {
        o.ctx_ = nullptr;
        o.started_ = false;
    }
    RoceP2P &operator=(RoceP2P &&o) noexcept {
        if (this != &o) {
            reset();
            ctx_ = o.ctx_;
            started_ = o.started_;
            o.ctx_ = nullptr;
            o.started_ = false;
        }
        return *this;
    }

    bool init(const RankConfig &cfg, void *region, uint64_t region_bytes,
              uint64_t slot_bytes, std::string &err) {
        reset();
        char buf[512] = {0};
        ctx_ = roce_p2p_create_from_config(&cfg.raw(), region, region_bytes, slot_bytes, buf, sizeof(buf));
        if (!ctx_) {
            err = buf[0] ? buf : "roce_p2p_create_from_config failed";
            return false;
        }
        return true;
    }

    bool local_blob(std::vector<uint8_t> &out, std::string &err) const {
        if (!ctx_) { err = "RoceP2P not initialized"; return false; }
        const uint64_t n = roce_p2p_blob_bytes();
        out.assign(static_cast<size_t>(n), 0u);
        if (roce_p2p_local_blob(ctx_, out.data(), n) != 0) {
            err = error();
            return false;
        }
        return true;
    }

    bool connect(const void *all_blobs, uint64_t blobs_bytes, std::string &err) {
        if (!ctx_) { err = "RoceP2P not initialized"; return false; }
        if (roce_p2p_connect(ctx_, all_blobs, blobs_bytes) != 0) {
            err = error();
            return false;
        }
        return true;
    }

    bool start(std::string &err) {
        if (!ctx_) { err = "RoceP2P not initialized"; return false; }
        if (roce_p2p_start(ctx_) != 0) {
            err = error();
            return false;
        }
        started_ = true;
        return true;
    }

    void stop() noexcept {
        if (ctx_ && started_) {
            roce_p2p_stop(ctx_);
            started_ = false;
        }
    }

    void reset() noexcept {
        if (ctx_) {
            stop();
            roce_p2p_destroy(ctx_);
            ctx_ = nullptr;
        }
    }

    bool failed() const noexcept { return ctx_ != nullptr && roce_p2p_failed(ctx_) != 0; }
    std::string error() const {
        if (!ctx_) return "RoceP2P not initialized";
        const char *e = roce_p2p_error(ctx_);
        return e ? std::string(e) : std::string();
    }
    uint64_t stat(sparknet_roce_p2p_stat_t which) const noexcept {
        return ctx_ ? roce_p2p_stat(ctx_, static_cast<int>(which)) : 0ull;
    }

    roce_p2p_ctx_t *handle() noexcept { return ctx_; }
    const roce_p2p_ctx_t *handle() const noexcept { return ctx_; }
    explicit operator bool() const noexcept { return ctx_ != nullptr; }

private:
    roce_p2p_ctx_t *ctx_ = nullptr;
    bool started_ = false;
};

} // namespace sparknet
