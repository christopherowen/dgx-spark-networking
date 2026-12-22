/* Compile with -Ithis-directory -pthread -fsanitize=address,undefined.
 * Includes the real C proxy. Only verbs and the GPU endpoint are simulated.
 * Payload source bytes are read at delivery, not at post time, to expose reuse.
 */
#include "../../sparknet/oneshot/_roce_proxy.c"
#include <assert.h>
#include <unistd.h>

struct transfer {
    struct transfer *next;
    uint8_t *source, *dest;
    size_t bytes;
    uint8_t inline_buf[ROCE_MAX_INLINE_DATA];
    int inline_data, is_flag, signaled;
    uint64_t id;
};
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static roce_ctx_t *ranks[4];
static roce_p2p_ctx_t *p2p_ranks[4];
static roce_mesh_t *mesh_ranks[4];
static uint32_t rng = 1;
static unsigned random_u32(void) { rng ^= rng << 13; rng ^= rng >> 17; return rng ^= rng << 5; }
static int world, ring4, stripes, rotate, exchange_mode, single_lane_mode, p2p_mode, mesh_mode;
static uint64_t messages, inline_payloads, cutthrough_progress_writes, cutthrough_relay_chunks;
static size_t sim_slot_bytes = 4096;
static unsigned posted_in_round[4];
static uint32_t posted_seq[4];
static uint64_t direct_bytes[4][4], relay_bytes[4][4], stage_bytes[4][4];
static unsigned written_seq[4][4][4096 / 16];
static unsigned char written_valid[4][4][4096 / 16];

int ibv_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad) {
    (void)bad;
    assert(qp && qp->source != qp->dest);
    if (mesh_mode) {
        roce_mesh_t *c = mesh_ranks[qp->source], *d = mesh_ranks[qp->dest];
        if (c->ring4 == 1) assert((qp->source + 2) % 4 != qp->dest);
        pthread_mutex_lock(&lock);
        for (; wr; wr = wr->next) {
            assert(wr->num_sge == 1 && wr->opcode == IBV_WR_RDMA_WRITE);
            struct transfer *t = calloc(1, sizeof(*t));
            t->source = (uint8_t *)(uintptr_t)wr->sg_list->addr;
            t->dest = (uint8_t *)(uintptr_t)wr->wr.rdma.remote_addr;
            t->bytes = wr->sg_list->length;
            int dest_in_slab = (t->dest >= (uint8_t *)d->slab_ptr &&
                                t->dest + t->bytes <= (uint8_t *)d->slab_ptr + d->slab_bytes);
            int dest_in_aux = (t->dest >= d->aux_buf &&
                               t->dest + t->bytes <= d->aux_buf + d->aux_bytes);
            assert(dest_in_slab || dest_in_aux);
            if (dest_in_slab) {
                assert(wr->wr.rdma.rkey == c->peer_slab_rkey[qp->dest][qp->hca & 1]);
            } else {
                assert(wr->wr.rdma.rkey == c->peer_aux_rkey[qp->dest][qp->hca & 1]);
            }
            t->inline_data = !!(wr->send_flags & IBV_SEND_INLINE);
            t->is_flag = (wr->next == NULL);
            t->signaled = !!(wr->send_flags & IBV_SEND_SIGNALED);
            if (t->inline_data) {
                assert(t->bytes > 0 && t->bytes <= c->hca[qp->hca].max_inline_data);
                memcpy(t->inline_buf, t->source, t->bytes);
                if (!t->is_flag) inline_payloads++;
            } else {
                int src_in_slab = (t->source >= (uint8_t *)c->slab_ptr &&
                                   t->source + t->bytes <= (uint8_t *)c->slab_ptr + c->slab_bytes);
                int src_in_aux = (t->source >= c->aux_buf &&
                                  t->source + t->bytes <= c->aux_buf + c->aux_bytes);
                assert(src_in_slab || src_in_aux);
                if (src_in_slab) assert(wr->sg_list->lkey == c->hca[qp->hca].slab_mr->lkey);
                else assert(wr->sg_list->lkey == c->hca[qp->hca].aux_mr->lkey);
            }
            t->id = wr->wr_id;
            if (qp->tail) qp->tail->next = t; else qp->head = t;
            qp->tail = t;
            messages++;
        }
        pthread_mutex_unlock(&lock);
        return 0;
    }
    if (p2p_mode) {
        pthread_mutex_lock(&lock);
        for (; wr; wr = wr->next) {
            assert(wr->num_sge == 1 && wr->opcode == IBV_WR_RDMA_WRITE);
            struct transfer *t = calloc(1, sizeof(*t));
            t->source = (uint8_t *)(uintptr_t)wr->sg_list->addr;
            t->dest = (uint8_t *)(uintptr_t)wr->wr.rdma.remote_addr;
            t->bytes = wr->sg_list->length;
            roce_p2p_ctx_t *c = p2p_ranks[qp->source], *d = p2p_ranks[qp->dest];
            assert(t->dest >= d->region && t->dest + t->bytes <= d->region + d->region_bytes);
            t->inline_data = !!(wr->send_flags & IBV_SEND_INLINE);
            t->is_flag = (wr->next == NULL);
            t->signaled = !!(wr->send_flags & IBV_SEND_SIGNALED);
            if (t->inline_data) {
                assert(t->bytes > 0 && t->bytes <= c->hca[qp->hca].max_inline_data);
                if (t->is_flag) {
                    assert(t->bytes == 4);
                } else {
                    inline_payloads++;
                }
                memcpy(t->inline_buf, t->source, t->bytes);
            } else {
                assert(t->source >= c->region && t->source + t->bytes <= c->region + c->region_bytes);
                assert(wr->sg_list->lkey == c->hca[qp->hca].mr->lkey);
            }
            int path = -1;
            for (int i = 0; i < c->n_stripes; i++)
                if (c->route_hca[qp->dest][i] == qp->hca) path = i;
            assert(path >= 0);
            assert(wr->wr.rdma.rkey == c->peer_rkey[path][qp->dest]);
            t->id = wr->wr_id;
            if (qp->tail) qp->tail->next = t; else qp->head = t;
            qp->tail = t;
            messages++;
        }
        pthread_mutex_unlock(&lock);
        return 0;
    }
    if (ring4 == 1) assert((qp->source + 2) % 4 != qp->dest);
    if (rotate) {
        struct ibv_send_wr *last = wr;
        while (last->next) last = last->next;
        uint32_t seq;
        memcpy(&seq, (void *)(uintptr_t)last->sg_list->addr, sizeof(seq));
        int r = qp->source;
        if (!posted_in_round[r] || posted_seq[r] != seq) {
            assert(!posted_in_round[r] || posted_in_round[r] == 8);
            posted_seq[r] = seq; posted_in_round[r] = 0;
        }
        unsigned ordinal = posted_in_round[r]++;
        assert(ordinal < 8);
        assert(qp->hca == (r + (int)(seq & 3u) + (int)(ordinal % 4)) % 4);
        assert((qp->dest == (r+2)%4) == ((ordinal / 4 + (seq & 1u)) % 2));
    } else if (ring4 == 0 && !single_lane_mode) {
        struct ibv_send_wr *last = wr;
        while (last->next) last = last->next;
        uint32_t seq;
        memcpy(&seq, (void *)(uintptr_t)last->sg_list->addr, sizeof(seq));
        int r = qp->source;
        unsigned per_op = (unsigned)((world - 1) * stripes);
        if (!posted_in_round[r] || posted_seq[r] != seq) {
            assert(!posted_in_round[r] || posted_in_round[r] == per_op);
            posted_seq[r] = seq; posted_in_round[r] = 0;
        }
        unsigned ordinal = posted_in_round[r]++;
        assert(ordinal < per_op);
        assert(qp->dest == (r + 1 + (int)(ordinal / (unsigned)stripes)) % world);
    }
    pthread_mutex_lock(&lock);
    for (; wr; wr = wr->next) {
        assert(wr->num_sge == 1 && wr->opcode == IBV_WR_RDMA_WRITE);
        struct transfer *t = calloc(1, sizeof(*t));
        t->source = (uint8_t *)(uintptr_t)wr->sg_list->addr;
        t->dest = (uint8_t *)(uintptr_t)wr->wr.rdma.remote_addr;
        t->bytes = wr->sg_list->length;
        roce_ctx_t *c = ranks[qp->source], *d = ranks[qp->dest];
        assert(t->dest >= d->region && t->dest + t->bytes <= d->region + d->region_bytes);
        t->inline_data = !!(wr->send_flags & IBV_SEND_INLINE);
        t->is_flag = (t->dest >= d->region + d->flag_off && t->dest < d->region + d->send_off);
        t->signaled = !!(wr->send_flags & IBV_SEND_SIGNALED);
        if (t->inline_data) {
            assert(t->bytes > 0 && t->bytes <= c->hca[qp->hca].max_inline_data);
            memcpy(t->inline_buf, t->source, t->bytes);
            if (t->is_flag) {
                assert(t->bytes == 4 || t->bytes == 8);
                if (t->bytes == 8) cutthrough_progress_writes++;
            } else {
                inline_payloads++;
            }
        } else {
            assert(t->source >= c->region && t->source + t->bytes <= c->region + c->region_bytes);
            assert(wr->sg_list->lkey == c->hca[qp->hca].mr->lkey);
        }
        if (!t->is_flag && ring4 == 1) {
            size_t offset = (size_t)(t->dest - d->region - d->recv_off);
            int origin = (int)(offset / (2 * d->slot_bytes));
            assert(origin >= 0 && origin < world);
            uint32_t seq;
            if (wr->next && (wr->next->send_flags & IBV_SEND_INLINE)) {
                if (wr->next->sg_list->length == 4) {
                    memcpy(&seq, (void *)(uintptr_t)wr->next->sg_list->addr, 4);
                } else {
                    assert(wr->next->sg_list->length == 8);
                    uint64_t pv;
                    memcpy(&pv, (void *)(uintptr_t)wr->next->sg_list->addr, 8);
                    seq = (uint32_t)(pv >> 32);
                }
            } else {
                assert(origin != qp->source && origin != qp->dest);
                seq = c->last_seq + 1u;
                cutthrough_relay_chunks++;
            }
            if (origin == qp->source) {
                assert(qp->dest == (origin + 1) % 4 || qp->dest == (origin + 3) % 4);
                direct_bytes[origin][qp->dest] += t->bytes;
            } else if (origin == qp->dest) {
                assert(exchange_mode);
                assert(qp->dest == (qp->source + 1) % 4 || qp->dest == (qp->source + 3) % 4);
                stage_bytes[qp->source][qp->dest] += t->bytes;
            } else {
                assert(qp->dest == (origin + 2) % 4);
                relay_bytes[qp->source][qp->dest] += t->bytes;
            }
            // Every pack reaches each consumer exactly once, even when
            // the two routes deliver flags/data at very different times.
            if (d->slot_bytes == 4096) {
                size_t begin = (offset % d->slot_bytes) / 16;
                for (size_t i = begin; i < begin + t->bytes / 16; i++) {
                    assert(!written_valid[origin][qp->dest][i] || written_seq[origin][qp->dest][i] != seq);
                    written_valid[origin][qp->dest][i] = 1;
                    written_seq[origin][qp->dest][i] = seq;
                }
            }
        }
        int path = -1;
        for (int i = 0; i < peer_width(world, qp->source, qp->dest, stripes); i++)
            if (c->route_hca[qp->dest][i] == qp->hca) path = i;
        assert(path >= 0);
        assert(wr->wr.rdma.rkey == c->peer_rkey[path][qp->dest]);
        t->id = wr->wr_id;
        if (qp->tail) qp->tail->next = t; else qp->head = t;
        qp->tail = t;
        messages++;
    }
    pthread_mutex_unlock(&lock);
    return 0;
}
int ibv_poll_cq(struct ibv_cq *cq, int max, struct ibv_wc *wc) {
    pthread_mutex_lock(&lock);
    int n = 0;
    while (n < max && cq->read != cq->write) wc[n++] = cq->entries[cq->read++ % 1024];
    pthread_mutex_unlock(&lock);
    return n;
}
static void deliver_mesh_desc(struct transfer *t) {
    roce_mesh_relay_desc_t src_d;
    memset(&src_d, 0, sizeof(src_d));
    memcpy(&src_d, t->inline_buf, ROCE_MESH_DESC_WIRE_BYTES);
    roce_mesh_relay_desc_t *dst_d = (roce_mesh_relay_desc_t *)t->dest;
    dst_d->remote_data_off = src_d.remote_data_off;
    dst_d->remote_flag_off = src_d.remote_flag_off;
    dst_d->flag_val = src_d.flag_val;
    dst_d->data_bytes = src_d.data_bytes;
    dst_d->flags = src_d.flags;
    __atomic_store_n(&dst_d->seq_head, src_d.seq_head, __ATOMIC_RELEASE);
    __atomic_store_n(&dst_d->seq_tail, src_d.seq_tail, __ATOMIC_RELEASE);
}
static void deliver(struct ibv_qp *q) {
    if (!q || !q->head) return;
    struct transfer *t = q->head;
    if (t->inline_data && t->is_flag && t->bytes == 4) {
        uint32_t v;
        memcpy(&v, t->inline_buf, 4);
        __atomic_store_n((uint32_t *)t->dest, v, __ATOMIC_RELEASE);
    } else if (t->inline_data && t->is_flag && t->bytes == 8) {
        uint64_t v;
        memcpy(&v, t->inline_buf, 8);
        __atomic_store_n((uint64_t *)t->dest, v, __ATOMIC_RELEASE);
    } else if (t->inline_data && t->is_flag && t->bytes == ROCE_MESH_DESC_WIRE_BYTES) {
        deliver_mesh_desc(t);
    } else if (t->inline_data) {
        memcpy(t->dest, t->inline_buf, t->bytes);
    } else {
        memcpy(t->dest, t->source, t->bytes);
    }
    if (t->signaled) {
        assert(q->cq->write - q->cq->read < 1024);
        q->cq->entries[q->cq->write++ % 1024] = (struct ibv_wc){.wr_id=t->id, .status=IBV_WC_SUCCESS};
    }
    q->head = t->next;
    if (!q->head) q->tail = NULL;
    free(t);
}
static void progress(void) {
    pthread_mutex_lock(&lock);
    // Independently delay each direction and stripe; preserve RC QP FIFO only.
    for (int i = 0; i < 8; i++) {
        int r = random_u32() % world, h = random_u32() % ranks[r]->n_hca, p = random_u32() % world;
        deliver(ranks[r]->hca[h].qp[p]);
    }
    pthread_mutex_unlock(&lock);
}
static uint32_t *flag(roce_ctx_t *c, int src, uint32_t seq, int lane) {
    return (uint32_t *)(c->region + c->flag_off + (((size_t)src * 2 + (seq & 1)) * flag_lanes(c) + lane) * ROCE_FLAG_STRIDE);
}
static int receive_lanes(int rank, int peer) {
    if (single_lane_mode && !rotate) {
        return (ring4 == 1 && peer == (rank + 2) % world) ? 2 : 1;
    }
    if (ring4 == 1 && peer == (rank + 2) % world) return 2 * stripes;
    return peer_width(world, rank, peer, stripes);
}
static uint8_t pattern(int source, uint32_t seq, size_t i) { return (uint8_t)(source * 53 + seq * 7 + i * 11); }
static uint8_t pattern_ex(int source, int dest, uint32_t seq, size_t i) { return (uint8_t)(source * 53 + dest * 19 + seq * 7 + i * 11); }
static unsigned size_at(uint32_t seq) {
    const unsigned sizes[] = {16, 32, 48, 4096, 128, 64, 4000};
    const unsigned ex_sizes[] = {16, 32, 48, 1024, 128, 64, 960};
    return (exchange_mode ? ex_sizes : sizes)[seq % 7];
}
static void setup(uint32_t seed) {
    memset(posted_in_round, 0, sizeof(posted_in_round));
    memset(direct_bytes, 0, sizeof(direct_bytes));
    memset(relay_bytes, 0, sizeof(relay_bytes));
    memset(stage_bytes, 0, sizeof(stage_bytes));
    memset(written_valid, 0, sizeof(written_valid));
    uint64_t layout[7];
    assert(!roce_layout(world, sim_slot_bytes, layout));
    for (int r = 0; r < world; r++) {
        roce_ctx_t *c = ranks[r] = calloc(1, sizeof(*c));
        c->world = world; c->rank = r; c->ring4 = ring4; c->n_stripes = stripes; c->mesh_rotate = rotate; c->n_hca = stripes == 4 ? 4 : 2 * stripes;
        c->slot_bytes=sim_slot_bytes; c->region_bytes=layout[4]; c->region=calloc(1, layout[4]);
        c->recv_off=layout[0]; c->flag_off=layout[1]; c->send_off=layout[2]; c->ctrl_off=layout[3];
        memset(c->route_hca, 255, sizeof(c->route_hca));
        for (int h = 0; h < c->n_hca; h++) {
            c->hca[h].cq=calloc(1, sizeof(struct ibv_cq));
            c->hca[h].mr=calloc(1, sizeof(struct ibv_mr));
            c->hca[h].mr->lkey = c->hca[h].mr->rkey = 100 + r*4+h;
            c->hca[h].gid_index = 3 + (r + h) % 3;  // per-HCA slots, as after a link flap
            c->hca[h].max_inline_data = ROCE_MAX_INLINE_DATA;
        }
        int edge=0;
        for (int p=0; p<world; p++) {
            for (int lane=0; lane<flag_lanes(c); lane++)
                for (int slot=0; slot<2; slot++) *flag(c,p,slot,lane)=seed;
            for (int lane=0; lane<stripes; lane++) {
                if (p==r || (ring4 == 1 && p==(r+2)%4) ||
                    lane >= peer_width(world, r, p, stripes)) continue;
                int h = stripes == 4 ? (p == (r+2)%4 ? lane :
                    (p == (r+1)%4 ? 0 : 2) + lane) : (edge % 2)*stripes+lane;
                c->route_hca[p][lane]=h;
                struct ibv_qp *q=c->hca[h].qp[p]=calloc(1,sizeof(*q));
                q->source=r; q->dest=p; q->hca=h; q->cq=c->hca[h].cq; q->qp_num=1+r*16+h*4+p;
            }
            if (p!=r && (ring4 != 1 || p!=(r+2)%4)) edge++;
        }
        *(uint32_t *)(c->region+c->ctrl_off)=seed;
        // The runtime sets the wait timeout before any collective (10 s, in us).
        ((uint32_t *)(c->region+c->ctrl_off))[ROCE_CTRL_TIMEOUT_WORD]=10000000;
    }
    roce_blob_t blobs[4];
    for(int r=0;r<world;r++) assert(!roce_local_blob(ranks[r], &blobs[r], sizeof(blobs[r])));
    blobs[2].abi--;
    assert(roce_connect(ranks[0],blobs,sizeof(blobs))==-1);
    blobs[2].abi++;
    // Mixed geometry must be rejected, including the rank without a direct QP.
    blobs[2].ring4 ^= 1;
    assert(roce_connect(ranks[0],blobs,sizeof(blobs))==-1);
    blobs[2].ring4 ^= 1;
    blobs[2].mesh_rotate ^= 1;
    assert(roce_connect(ranks[0],blobs,sizeof(blobs))==-1);
    blobs[2].mesh_rotate ^= 1;
    for(int r=0;r<world;r++) assert(!roce_connect(ranks[r],blobs,sizeof(blobs)));
}
static void cleanup(void) {
    for(int r=0;r<world;r++) roce_stop(ranks[r]);
    for(int r=0;r<world;r++) {
        roce_ctx_t *c=ranks[r]; uint8_t *region=c->region;
        // A failed/stop test may intentionally leave pending network traffic.
        for(int h=0;h<c->n_hca;h++) for(int p=0;p<world;p++) {
            struct ibv_qp *q=c->hca[h].qp[p];
            if(q) while(q->head) {struct transfer *t=q->head; q->head=t->next; free(t);}
        }
        roce_destroy(c); free(region);
    }
}
static void run(unsigned count, uint32_t seed) {
    setup(seed);
    uint32_t next[4]; unsigned done[4]={0}; int active[4]={0};
    for(int r=0;r<world;r++) {next[r]=seed+1; assert(!roce_start(ranks[r]));}
    // Stop rank 0's proxy until its GPU has rung two pending doorbells. This
    // exercises the actual catch-up path, rather than assuming lockstep hosts.
    roce_stop(ranks[0]);
    int resumed=0;
    unsigned remaining=count*world;
    while(remaining) {
        progress();
        uint32_t *doorbell=(uint32_t *)(ranks[0]->region+ranks[0]->ctrl_off);
        if(!resumed && __atomic_load_n(doorbell,__ATOMIC_ACQUIRE)==seed+2) {
            assert(!roce_start(ranks[0])); resumed=1;
        }
        for(int r=0;r<world;r++) {
            roce_ctx_t *c=ranks[r]; assert(!roce_failed(c));
            uint32_t seq=next[r]; unsigned bytes=size_at(seq);
            if(!active[r] && done[r]<count && random_u32()%5==0) {
                uint8_t *send=c->region+c->send_off+(seq&1)*c->slot_bytes;
                if (exchange_mode) {
                    for(int p=0;p<world;p++) if(p!=r)
                        for(unsigned i=0;i<bytes;i++) send[(size_t)p*bytes+i]=pattern_ex(r,p,seq,i);
                } else {
                    for(unsigned i=0;i<bytes;i++) send[i]=pattern(r,seq,i);
                }
                uint32_t *ctrl=(uint32_t *)(c->region+c->ctrl_off);
                uint32_t raw_nb = bytes | (exchange_mode ? ROCE_MODE_EXCHANGE : 0u) | (single_lane_mode ? ROCE_MODE_SINGLE_LANE : 0u);
                __atomic_store_n(&ctrl[4+(seq&1)],raw_nb,__ATOMIC_RELEASE);
                __atomic_store_n(ctrl,seq,__ATOMIC_RELEASE); active[r]=1;
            }
            if(active[r]) {
                int ready=1;
                for(int p=0;p<world;p++) if(p!=r) for(int l=0;l<receive_lanes(r,p);l++)
                    ready &= __atomic_load_n(flag(c,p,seq,l),__ATOMIC_ACQUIRE)==seq;
                if(ready) {
                    for(int p=0;p<world;p++) if(p!=r) {
                        uint8_t *recv=c->region+c->recv_off+((size_t)p*2+(seq&1))*c->slot_bytes;
                        for(unsigned i=0;i<bytes;i++)
                            assert(recv[i]==(exchange_mode?pattern_ex(p,r,seq,i):pattern(p,seq,i)));
                    }
                    done[r]++; next[r]++; active[r]=0; remaining--;
                }
            }
        }
    }
    // Wait for the final operation to be posted on every proxy before teardown.
    // GPU completion alone need not mean its own host proxy has finished.
    for(int i=0;i<1000;i++) progress();
    if (ring4 == 0 && stripes == 2 && !single_lane_mode) {
        for (int r = 0; r < world; r++) {
            uint64_t lane0 = ranks[r]->hca[0].bytes_posted + ranks[r]->hca[2].bytes_posted;
            uint64_t lane1 = ranks[r]->hca[1].bytes_posted + ranks[r]->hca[3].bytes_posted;
            assert((lane0 > lane1 ? lane0 - lane1 : lane1 - lane0) <= (uint64_t)(world - 1) * 16);
        }
    }
    if (single_lane_mode && stripes == 2 && !rotate) {
        for (int r = 0; r < world; r++) {
            assert(ranks[r]->hca[1].bytes_posted == 0);
            if (ranks[r]->n_hca > 3) assert(ranks[r]->hca[3].bytes_posted == 0);
        }
    }
    if (ring4 == 1) {
        uint64_t total = 0;
        for (unsigned i=1;i<=count;i++) total += size_at(seed+i);
        for (int r=0;r<4;r++) {
            int next=(r+1)%4, prev=(r+3)%4;
            assert(direct_bytes[r][next] == total && direct_bytes[r][prev] == total);
            assert(relay_bytes[r][next] + relay_bytes[r][prev] == total);
            assert(relay_bytes[r][next] && relay_bytes[r][prev]);
            uint64_t a=relay_bytes[r][next], b=relay_bytes[r][prev];
            // At most one 16-byte remainder per lane and collective.
            assert((a>b?a-b:b-a) <= (uint64_t)count*stripes*16);
            if (exchange_mode) {
                assert(stage_bytes[r][next] == relay_bytes[next][(r+2)%4]);
                assert(stage_bytes[r][prev] == relay_bytes[prev][(r+2)%4]);
                assert(stage_bytes[r][next] + stage_bytes[r][prev] == total);
            }
        }
    }
    cleanup();
}
static void failures(void) {
    setup(0); roce_ctx_t *c=ranks[0];
    atomic_store(&c->running,1);
    assert(post_op(c,1,4096+16)==-1);
    assert(post_op(c,1,(1024+16)|ROCE_MODE_EXCHANGE)==-1);
    atomic_store(&c->running,0);
    assert(!roce_start(c));
    uint32_t *ctrl=(uint32_t *)(c->region+c->ctrl_off);
    __atomic_store_n(&ctrl[5],16,__ATOMIC_RELEASE);
    __atomic_store_n(&ctrl[0],1,__ATOMIC_RELEASE);
    usleep(10000); roce_stop(c); // predecessor never publishes: stop must unblock.
    assert(roce_failed(c));
    cleanup();
    setup(0); c=ranks[0];
    atomic_store(&c->running,1);
    ctrl=(uint32_t *)(c->region+c->ctrl_off); ctrl[2]=1;
    assert(relay_both_directions(c,1,16)==-1);
    assert(strstr(c->err, "this rank's collective at seq 1 timed out"));
    atomic_store(&c->running,0); cleanup();
    // A relay waits no longer than the runtime's timeout (here 2 ms).
    setup(0); c=ranks[0]; atomic_store(&c->running,1);
    ctrl=(uint32_t *)(c->region+c->ctrl_off); ctrl[ROCE_CTRL_TIMEOUT_WORD]=2000;
    assert(relay_both_directions(c,1,16)==-1);
    assert(strstr(c->err, "relay timed out after 0.002 s"));
    atomic_store(&c->running,0); cleanup();
    setup(0); c=ranks[0]; atomic_store(&c->running,1);
    __atomic_store_n(flag(c,3,1,0),3,__ATOMIC_RELEASE);
    assert(relay_both_directions(c,1,16)==-1); atomic_store(&c->running,0); cleanup();
}

static void independent_directions(void) {
    // Publish only one neighbour's input. It must be forwarded while the
    // other neighbour is still absent, in BOTH choices of delayed direction.
    for (int ready_peer=1;ready_peer<=3;ready_peer+=2) {
        setup(0);
        roce_ctx_t *c=ranks[0];
        const uint32_t seq=1, bytes=128;
        uint8_t *recv=c->region+c->recv_off+((size_t)ready_peer*2+1)*c->slot_bytes;
        for (unsigned i=0;i<bytes;i++) recv[i]=pattern(ready_peer,seq,i);
        for (int lane=0;lane<stripes;lane++)
            __atomic_store_n(flag(c,ready_peer,seq,lane),seq,__ATOMIC_RELEASE);
        uint32_t *ctrl=(uint32_t *)(c->region+c->ctrl_off);
        assert(!roce_start(c));
        __atomic_store_n(&ctrl[5],bytes,__ATOMIC_RELEASE);
        __atomic_store_n(ctrl,seq,__ATOMIC_RELEASE);
        int dest=(ready_peer+2)%4, direction=ready_peer==3?0:1, ready=0;
        for (int attempt=0;attempt<10000 && !ready;attempt++) {
            progress();
            ready=1;
            for (int lane=0;lane<stripes;lane++)
                ready &= __atomic_load_n(flag(ranks[dest],ready_peer,seq,2*lane+direction),__ATOMIC_ACQUIRE)==seq;
            if (!ready) usleep(10);
        }
        assert(ready);
        for (int lane=0;lane<stripes;lane++)
            assert(__atomic_load_n(flag(ranks[dest],ready_peer,seq,2*lane+1-direction),__ATOMIC_ACQUIRE)==0);
        roce_stop(c); // Other direction still missing; stop must unblock it.
        assert(roce_failed(c));
        cleanup();
    }
}

// One GID-table slot: an IPv4-mapped address, or (ipv4 == 0) the port's fe80 default.
static void gid_slot(struct ibv_context *x, int i, uint32_t type, uint32_t ipv4) {
    struct ibv_gid_entry *e = &x->gid[i];
    memset(e, 0, sizeof(*e));
    e->gid_index = (uint32_t)i; e->port_num = ROCE_PORT; e->gid_type = type;
    if (ipv4) {
        e->gid.raw[10] = e->gid.raw[11] = 0xff;
        for (int b = 0; b < 4; b++) e->gid.raw[12 + b] = (uint8_t)(ipv4 >> (24 - 8 * b));
    } else {
        e->gid.raw[0] = 0xfe; e->gid.raw[1] = 0x80; e->gid.raw[15] = 0x2b;
    }
    x->filled[i] = 1;
}

// select_gid against the tables a ConnectX-7 port shows: the selection is by
// type, family and subnet, never by slot, and none or two is an error.
static void gid_selection(void) {
    const uint32_t cable = 0x0a0e0100u, here = 0x0a0e0104u;  // 10.14.1.0/24, 10.14.1.4
    roce_ctx_t *c = calloc(1, sizeof(*c));
    struct ibv_context x;
    c->n_hca = 1; c->hca[0].ctx = &x;
    // Healthy: link-local v1/v2, then the address as v1 and v2.
    memset(&x, 0, sizeof x);
    gid_slot(&x, 0, IBV_GID_TYPE_ROCE_V1, 0); gid_slot(&x, 1, IBV_GID_TYPE_ROCE_V2, 0);
    gid_slot(&x, 2, IBV_GID_TYPE_ROCE_V1, here); gid_slot(&x, 3, IBV_GID_TYPE_ROCE_V2, here);
    assert(!select_gid(c, 0, "rocep1s0f0", 16, cable, 24) && c->hca[0].gid_index == 3);
    assert(!memcmp(c->hca[0].gid.raw, x.gid[3].gid.raw, 16));
    // After a flap under live RDMA: slot 3 empty, the address re-added at 4.
    x.filled[3] = 0; gid_slot(&x, 4, IBV_GID_TYPE_ROCE_V2, here);
    assert(!select_gid(c, 0, "rocep1s0f0", 16, cable, 24) && c->hca[0].gid_index == 4);
    assert(roce_hca_stat(c, 0, 2) == 4);
    // Another subnet's address beside the cable's is not a candidate.
    gid_slot(&x, 3, IBV_GID_TYPE_ROCE_V2, 0xc0a80004u);
    assert(!select_gid(c, 0, "rocep1s0f0", 16, cable, 24) && c->hca[0].gid_index == 4);
    // ...but with no subnet declared (prefix 0) the port has two IPv4 RoCE v2 GIDs.
    assert(select_gid(c, 0, "rocep1s0f0", 16, 0, 0) == -1);
    assert(strstr(c->err, "rocep1s0f0 has 2 IPv4 RoCE v2 GIDs in 0.0.0.0/0 (indices 3, 4)"));
    // Two addresses in the cable's subnet.
    gid_slot(&x, 5, IBV_GID_TYPE_ROCE_V2, 0x0a0e0109u);
    assert(select_gid(c, 0, "rocep1s0f0", 16, cable, 24) == -1);
    assert(strstr(c->err, "has 2 IPv4 RoCE v2 GIDs in 10.14.1.0/24 (indices 4, 5)"));
    // Only the RoCE v1 entry, or only another cable's address: nothing to take.
    memset(&x, 0, sizeof x);
    gid_slot(&x, 0, IBV_GID_TYPE_ROCE_V1, 0); gid_slot(&x, 1, IBV_GID_TYPE_ROCE_V2, 0);
    gid_slot(&x, 2, IBV_GID_TYPE_ROCE_V1, here); gid_slot(&x, 3, IBV_GID_TYPE_ROCE_V2, 0x0a0c0104u);
    assert(select_gid(c, 0, "roceP2p1s0f1", 16, cable, 24) == -1);
    assert(strstr(c->err, "roceP2p1s0f1 has no IPv4 RoCE v2 GID in 10.14.1.0/24 (16 slots scanned)"));
    // Any IPv4 address with no subnet declared.
    assert(!select_gid(c, 0, "roceP2p1s0f1", 16, 0, 0) && c->hca[0].gid_index == 3);
    // A failing query names the device and the slot.
    x.query_error = EIO;
    assert(select_gid(c, 0, "rocep1s0f1", 16, cable, 24) == -1 && strstr(c->err, "ibv_query_gid_ex(rocep1s0f1, index 0)"));
    free(c);
    char err[160];
    const char *names[2] = {"a", "b"};
    int routes[3] = {-1, 0, 0};
    uint32_t networks[2] = {cable, cable};
    int prefixes[2] = {24, 33};
    assert(roce_create(3, 0, names, 2, routes, 1, networks, prefixes, 0, 0, NULL, 4096 * 64, 4096, err, sizeof err) == NULL);
    assert(strstr(err, "invalid GID subnet prefix for HCA 1: 33"));
}

static void placement(void) {
    // SPARKNET_ROCE_PROXY_CPU parsing (none, one core, the big-core set) and, on
    // Linux, that a pinned proxy thread reports the CPUs it was given and ran on.
    char err[160];
    uint64_t mask[ROCE_CPU_WORDS];
    assert(resolve_proxy_cpus(NULL, mask, err, sizeof err) == 0);
    assert(resolve_proxy_cpus("", mask, err, sizeof err) == 0);
    assert(resolve_proxy_cpus("none", mask, err, sizeof err) == 0);
    assert(resolve_proxy_cpus("0", mask, err, sizeof err) == 1 && mask_test(mask, 0) && !mask_test(mask, 1));
    assert(resolve_proxy_cpus("x", mask, err, sizeof err) == -1 && strstr(err, "SPARKNET_ROCE_PROXY_CPU"));
    assert(resolve_proxy_cpus("-1", mask, err, sizeof err) == -1);
    assert(resolve_proxy_cpus("1000000", mask, err, sizeof err) == -1);
    int big = resolve_proxy_cpus("big", mask, err, sizeof err);
    assert(big >= 1 || strstr(err, "cpu_capacity"));  // hosts without sysfs perf metrics refuse "big"
    if (big >= 1) {
        int selected = 0;
        long highest_big = -1;
        for (long cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (mask_test(mask, cpu)) {
                selected++;
                highest_big = cpu;
            }
        }
        assert(selected == big && highest_big >= 0);
        uint64_t fast_mask[ROCE_CPU_WORDS];
        assert(resolve_proxy_cpus("fast", fast_mask, err, sizeof err) == 1);
        assert(mask_test(fast_mask, highest_big));
        assert(resolve_proxy_cpus("auto", fast_mask, err, sizeof err) == 1);
        assert(mask_test(fast_mask, highest_big));
        assert(resolve_proxy_cpus("dedicated", fast_mask, err, sizeof err) == 1);
        assert(mask_test(fast_mask, highest_big));
        if (big >= 2) {
            uint64_t m1[ROCE_CPU_WORDS], m2[ROCE_CPU_WORDS];
            int c1 = 0, c2 = 0;
            assert(resolve_proxy_cpus_claimed("fast", m1, &c1, err, sizeof err) == 1 && c1 == highest_big + 1);
            assert(resolve_proxy_cpus_claimed("fast", m2, &c2, err, sizeof err) == 1 && c2 > 0 && c2 != c1);
            assert(mask_test(m1, c1 - 1) && mask_test(m2, c2 - 1));
            release_claimed_fast_cpu(c1);
            release_claimed_fast_cpu(c2);
            int c3 = 0;
            assert(resolve_proxy_cpus_claimed("fast", m1, &c3, err, sizeof err) == 1 && c3 == highest_big + 1);
            release_claimed_fast_cpu(c3);
        }
    }
    if (sysconf(_SC_NPROCESSORS_CONF) >= 2) {
        assert(resolve_proxy_cpus("0-1", mask, err, sizeof err) == 2 && mask_test(mask, 0) && mask_test(mask, 1));
        assert(resolve_proxy_cpus("0,1", mask, err, sizeof err) == 2 && mask_test(mask, 0) && mask_test(mask, 1));
        assert(resolve_proxy_cpus("1-0", mask, err, sizeof err) == -1);
        assert(resolve_proxy_cpus("0,", mask, err, sizeof err) == -1);
    }
#ifdef __linux__
    if (big >= 2) {
        cpu_set_t orig_set, sub_set;
        CPU_ZERO(&orig_set);
        if (sched_getaffinity(0, sizeof(orig_set), &orig_set) == 0) {
            long first_big = -1, second_big = -1;
            for (long cpu = 0; cpu < CPU_SETSIZE; cpu++) {
                if (mask_test(mask, cpu)) {
                    if (first_big < 0) first_big = cpu;
                    else if (second_big < 0) { second_big = cpu; break; }
                }
            }
            if (first_big >= 0 && second_big >= 0) {
                CPU_ZERO(&sub_set);
                CPU_SET(first_big, &sub_set);
                if (sched_setaffinity(0, sizeof(sub_set), &sub_set) == 0) {
                    uint64_t sub_mask[ROCE_CPU_WORDS];
                    assert(resolve_proxy_cpus("big", sub_mask, err, sizeof err) == 1);
                    assert(mask_test(sub_mask, first_big) && !mask_test(sub_mask, second_big));
                    assert(resolve_proxy_cpus("fast", sub_mask, err, sizeof err) == 1);
                    assert(mask_test(sub_mask, first_big));
                    sched_setaffinity(0, sizeof(orig_set), &orig_set);
                }
            }
        }
    }
    world = 3; ring4 = 0; stripes = 1; rotate = 0;
    setup(0);
    mask_set(ranks[0]->proxy_cpu_mask, 0);
    ranks[0]->proxy_cpu_count = 1;
    assert(!roce_start(ranks[0]));
    for (int i = 0; i < 10000 && roce_stat(ranks[0], 6) == 0; i++) usleep(100);
    assert(roce_stat(ranks[0], 5) == 1 && roce_stat(ranks[0], 6) == 1);
    int cpus[4];
    assert(roce_proxy_cpus(ranks[0], cpus, 4) == 1 && cpus[0] == 0);
    assert(!roce_failed(ranks[0]));
    cleanup();
#endif
}

static void p2p_progress(void) {
    pthread_mutex_lock(&lock);
    for (int i = 0; i < 12; i++) {
        int r = random_u32() % world, h = random_u32() % p2p_ranks[r]->n_hca, p = random_u32() % world;
        deliver(p2p_ranks[r]->hca[h].qp[p]);
    }
    pthread_mutex_unlock(&lock);
}

static uint32_t *p2p_flag(roce_p2p_ctx_t *c, int src, uint32_t seq, int lane) {
    int pi = p2p_peer_slot(c->rank, src);
    uint32_t slot = seq & (ROCE_P2P_SLOTS - 1u);
    return (uint32_t *)(c->region + c->flag_off +
                        (((size_t)pi * ROCE_P2P_SLOTS + slot) * (size_t)c->n_stripes + (size_t)lane) * ROCE_FLAG_STRIDE);
}

static uint32_t *p2p_tx_ctrl(roce_p2p_ctx_t *c, int dst) {
    int pi = p2p_peer_slot(c->rank, dst);
    return (uint32_t *)(c->region + c->tx_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
}

static uint32_t *p2p_ack_ctrl(roce_p2p_ctx_t *c, int src) {
    int pi = p2p_peer_slot(c->rank, src);
    return (uint32_t *)(c->region + c->ack_ctrl_off + (size_t)pi * ROCE_FLAG_STRIDE);
}

static uint32_t *p2p_tx_ack(roce_p2p_ctx_t *c, int dst) {
    int pi = p2p_peer_slot(c->rank, dst);
    return (uint32_t *)(c->region + c->tx_ack_off + (size_t)pi * ROCE_FLAG_STRIDE);
}

static void p2p_setup(uint32_t seed) {
    p2p_mode = 1;
    uint64_t layout[10];
    assert(!roce_p2p_layout(world, 4096, layout));
    assert(layout[9] == ROCE_P2P_SLOTS);
    for (int r = 0; r < world; r++) {
        roce_p2p_ctx_t *c = p2p_ranks[r] = calloc(1, sizeof(*c));
        c->world = world; c->rank = r; c->n_stripes = stripes; c->n_hca = stripes;
        c->slot_bytes = 4096; c->region_bytes = layout[7]; c->region = calloc(1, layout[7]);
        c->recv_off = layout[0]; c->flag_off = layout[1]; c->send_off = layout[2];
        c->tx_ctrl_off = layout[3]; c->ack_ctrl_off = layout[4]; c->tx_ack_off = layout[5];
        c->ctrl_off = layout[6];
        memset(c->route_hca, 255, sizeof(c->route_hca));
        for (int h = 0; h < c->n_hca; h++) {
            c->hca[h].cq = calloc(1, sizeof(struct ibv_cq));
            c->hca[h].mr = calloc(1, sizeof(struct ibv_mr));
            c->hca[h].mr->lkey = c->hca[h].mr->rkey = 200 + r * 4 + h;
            c->hca[h].gid_index = (r + h) % 6 + 2;
            c->hca[h].max_inline_data = ROCE_MAX_INLINE_DATA;
        }
        for (int p = 0; p < world; p++) {
            if (p == r) continue;
            for (int lane = 0; lane < stripes; lane++) {
                c->route_hca[p][lane] = (uint8_t)lane;
                struct ibv_qp *q = c->hca[lane].qp[p] = calloc(1, sizeof(*q));
                q->source = r; q->dest = p; q->hca = lane; q->cq = c->hca[lane].cq;
                q->qp_num = 100 + r * 16 + lane * 4 + p;
                for (uint32_t slot = 0; slot < ROCE_P2P_SLOTS; slot++) {
                    *p2p_flag(c, p, slot, lane) = seed;
                }
            }
            p2p_tx_ctrl(c, p)[0] = seed;
            p2p_ack_ctrl(c, p)[0] = seed;
            p2p_tx_ack(c, p)[0] = seed;
        }
        ((uint32_t *)(c->region + c->ctrl_off))[ROCE_CTRL_TIMEOUT_WORD] = 10000000;
    }
    roce_p2p_blob_t blobs[4];
    for (int r = 0; r < world; r++) {
        assert(!roce_p2p_local_blob(p2p_ranks[r], &blobs[r], sizeof(blobs[r])));
    }
    blobs[world - 1].abi--;
    assert(roce_p2p_connect(p2p_ranks[0], blobs, sizeof(roce_p2p_blob_t) * (size_t)world) == -1);
    blobs[world - 1].abi++;
    blobs[world - 1].slot_bytes += 4096;
    assert(roce_p2p_connect(p2p_ranks[0], blobs, sizeof(roce_p2p_blob_t) * (size_t)world) == -1);
    blobs[world - 1].slot_bytes -= 4096;
    for (int r = 0; r < world; r++) {
        assert(!roce_p2p_connect(p2p_ranks[r], blobs, sizeof(roce_p2p_blob_t) * (size_t)world));
    }
}

static void p2p_cleanup(void) {
    for (int r = 0; r < world; r++) roce_p2p_stop(p2p_ranks[r]);
    for (int r = 0; r < world; r++) {
        roce_p2p_ctx_t *c = p2p_ranks[r]; uint8_t *region = c->region;
        for (int h = 0; h < c->n_hca; h++) for (int p = 0; p < world; p++) {
            struct ibv_qp *q = c->hca[h].qp[p];
            if (q) while (q->head) { struct transfer *t = q->head; q->head = t->next; free(t); }
        }
        roce_p2p_destroy(c); free(region);
        p2p_ranks[r] = NULL;
    }
    p2p_mode = 0;
}

static void p2p_run(unsigned count, uint32_t seed) {
    p2p_setup(seed);
    uint32_t tx_next[4][4], rx_next[4][4];
    unsigned tx_done[4][4] = {{0}}, rx_done[4][4] = {{0}};
    for (int r = 0; r < world; r++) {
        for (int p = 0; p < world; p++) {
            tx_next[r][p] = seed + 1;
            rx_next[r][p] = seed + 1;
        }
        assert(!roce_p2p_start(p2p_ranks[r]));
    }
    // Pause rank 0's proxy until its GPU has rung all 4 slots (catches up 4 pending sends).
    roce_p2p_stop(p2p_ranks[0]);
    int resumed = 0;
    unsigned remaining = count * (unsigned)world * (unsigned)(world - 1);
    while (remaining) {
        p2p_progress();
        if (!resumed && __atomic_load_n(&p2p_tx_ctrl(p2p_ranks[0], 1)[0], __ATOMIC_ACQUIRE) == seed + ROCE_P2P_SLOTS) {
            assert(!roce_p2p_start(p2p_ranks[0]));
            resumed = 1;
        }
        for (int r = 0; r < world; r++) {
            roce_p2p_ctx_t *c = p2p_ranks[r];
            assert(!roce_p2p_failed(c));
            for (int p = 0; p < world; p++) {
                if (p == r) continue;
                // Asynchronous sender: may run up to ROCE_P2P_SLOTS ahead of receiver ACK.
                if (tx_done[r][p] < count && random_u32() % 3 == 0) {
                    uint32_t seq = tx_next[r][p];
                    uint32_t seen_ack = __atomic_load_n(p2p_tx_ack(c, p), __ATOMIC_ACQUIRE);
                    if ((int32_t)(seen_ack - (seq - ROCE_P2P_SLOTS)) >= 0) {
                        unsigned bytes = size_at(seq + (uint32_t)p);
                        int pi = p2p_peer_slot(r, p);
                        uint32_t slot = seq & (ROCE_P2P_SLOTS - 1u);
                        uint8_t *send = c->region + c->send_off + ((size_t)pi * ROCE_P2P_SLOTS + slot) * c->slot_bytes;
                        for (unsigned i = 0; i < bytes; i++) send[i] = pattern(r * 4 + p, seq, i);
                        uint32_t *ctrl = p2p_tx_ctrl(c, p);
                        __atomic_store_n(&ctrl[4 + slot], bytes, __ATOMIC_RELEASE);
                        __atomic_store_n(&ctrl[0], seq, __ATOMIC_RELEASE);
                        tx_next[r][p]++;
                        tx_done[r][p]++;
                    }
                }
                // Asynchronous receiver: polls stripe flags, verifies payload, rings ACK doorbell.
                if (rx_done[r][p] < count && random_u32() % 3 == 0) {
                    uint32_t seq = rx_next[r][p];
                    int ready = 1;
                    for (int lane = 0; lane < stripes; lane++) {
                        ready &= __atomic_load_n(p2p_flag(c, p, seq, lane), __ATOMIC_ACQUIRE) == seq;
                    }
                    if (ready) {
                        unsigned bytes = size_at(seq + (uint32_t)r);
                        int pi = p2p_peer_slot(r, p);
                        uint32_t slot = seq & (ROCE_P2P_SLOTS - 1u);
                        uint8_t *recv = c->region + c->recv_off + ((size_t)pi * ROCE_P2P_SLOTS + slot) * c->slot_bytes;
                        for (unsigned i = 0; i < bytes; i++) {
                            assert(recv[i] == pattern(p * 4 + r, seq, i));
                        }
                        __atomic_store_n(&p2p_ack_ctrl(c, p)[0], seq, __ATOMIC_RELEASE);
                        rx_next[r][p]++;
                        rx_done[r][p]++;
                        remaining--;
                    }
                }
            }
        }
    }
    // Drain final ACKs and completions.
    for (int i = 0; i < 1000; i++) p2p_progress();
    if (stripes == 2) {
        for (int r = 0; r < world; r++) {
            uint64_t a = p2p_ranks[r]->hca[0].bytes_posted;
            uint64_t b = p2p_ranks[r]->hca[1].bytes_posted;
            assert((a > b ? a - b : b - a) <= (uint64_t)(world - 1) * 32);
        }
    }
    p2p_cleanup();
}

static void p2p_failures(void) {
    world = 2; stripes = 2;
    p2p_setup(0);
    roce_p2p_ctx_t *c = p2p_ranks[0];
    atomic_store(&c->running, 1);
    assert(p2p_post_send(c, 1, 1, 0) == -1);
    assert(p2p_post_send(c, 1, 1, 17) == -1);
    assert(p2p_post_send(c, 1, 1, 4096 + 16) == -1);
    atomic_store(&c->running, 0);
    // Skipping more than ROCE_P2P_SLOTS doorbells fails-stop.
    assert(!roce_p2p_start(c));
    __atomic_store_n(&p2p_tx_ctrl(c, 1)[0], ROCE_P2P_SLOTS + 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 10000 && !roce_p2p_failed(c); i++) usleep(100);
    assert(roce_p2p_failed(c));
    assert(strstr(roce_p2p_error(c), "p2p doorbell skipped"));
    p2p_cleanup();
}

struct host_op_arg {
    int rank;
    unsigned count;
};
static atomic_int host_op_done;

static void *host_op_worker(void *arg) {
    struct host_op_arg *a = (struct host_op_arg *)arg;
    roce_ctx_t *c = ranks[a->rank];
    for (unsigned i = 1; i <= a->count; i++) {
        uint32_t seq = i;
        unsigned bytes = size_at(seq);
        int ex = (i & 1u) != 0;
        int sl = (i & 2u) != 0;
        uint8_t *send = c->region + c->send_off + (seq & 1u) * c->slot_bytes;
        if (ex) {
            for (int p = 0; p < world; p++) if (p != a->rank)
                for (unsigned j = 0; j < bytes; j++) send[(size_t)p * bytes + j] = pattern_ex(a->rank, p, seq, j);
        } else {
            for (unsigned j = 0; j < bytes; j++) send[j] = pattern(a->rank, seq, j);
        }
        uint32_t raw_nb = bytes | (ex ? ROCE_MODE_EXCHANGE : 0u) | (sl ? ROCE_MODE_SINGLE_LANE : 0u);
        assert(roce_host_op(c, seq, raw_nb, 5000000ull) == 0);
        for (int p = 0; p < world; p++) if (p != a->rank) {
            uint8_t *recv = c->region + c->recv_off + ((size_t)p * 2 + (seq & 1u)) * c->slot_bytes;
            for (unsigned j = 0; j < bytes; j++)
                assert(recv[j] == (ex ? pattern_ex(p, a->rank, seq, j) : pattern(p, seq, j)));
        }
    }
    atomic_fetch_add(&host_op_done, 1);
    return NULL;
}

static void host_op_ring4_test(void) {
    world = 4; ring4 = 1; stripes = 2; rotate = 0; exchange_mode = 1; single_lane_mode = 0;
    setup(0);
    roce_set_host_wake(1);
    roce_host_poll_busy_enter();
    assert(roce_get_host_poll_busy() == 1);
    for (int r = 0; r < world; r++) assert(!roce_start(ranks[r]));
    atomic_store(&host_op_done, 0);
    pthread_t th[4];
    struct host_op_arg args[4];
    for (int r = 0; r < world; r++) {
        args[r] = (struct host_op_arg){.rank = r, .count = 200};
        assert(pthread_create(&th[r], NULL, host_op_worker, &args[r]) == 0);
    }
    while (atomic_load(&host_op_done) < world) {
        progress();
    }
    for (int r = 0; r < world; r++) pthread_join(th[r], NULL);
    for (int i = 0; i < 1000; i++) progress();
    roce_host_poll_busy_exit();
    assert(roce_get_host_poll_busy() == 0);
    roce_set_host_wake(0);
    exchange_mode = 0;
    cleanup();
}

struct cutthrough_arg { int rank; uint32_t seed; };
static atomic_int cutthrough_done;
static void *cutthrough_worker(void *arg) {
    struct cutthrough_arg *a = (struct cutthrough_arg *)arg;
    roce_ctx_t *c = ranks[a->rank];
    const uint32_t bc_sizes[] = {8192u, 15360u, 30720u, 163840u, 524288u, 1048576u, 163856u};
    const uint32_t ex_sizes[] = {8192u, 30720u, 163840u, 524288u, 262160u};
    uint32_t seq = a->seed;
    for (unsigned i = 0; i < 7; i++) {
        seq++;
        uint32_t bytes = bc_sizes[i];
        uint8_t *send = c->region + c->send_off + (seq & 1u) * c->slot_bytes;
        for (uint32_t j = 0; j < bytes; j += 16u) {
            uint8_t v = pattern(a->rank, seq, j);
            memset(send + j, v, 16u);
            send[j + 15u] = (uint8_t)(v ^ (uint8_t)(j >> 4));
        }
        assert(roce_host_op(c, seq, bytes, 10000000ull) == 0);
        for (int p = 0; p < world; p++) if (p != a->rank) {
            uint8_t *recv = c->region + c->recv_off + ((size_t)p * 2 + (seq & 1u)) * c->slot_bytes;
            for (uint32_t j = 0; j < bytes; j += 16u) {
                uint8_t v = pattern(p, seq, j);
                assert(recv[j] == v && recv[j + 15u] == (uint8_t)(v ^ (uint8_t)(j >> 4)));
            }
        }
    }
    for (unsigned i = 0; i < 5; i++) {
        seq++;
        uint32_t bytes = ex_sizes[i];
        uint8_t *send = c->region + c->send_off + (seq & 1u) * c->slot_bytes;
        for (int p = 0; p < world; p++) if (p != a->rank) {
            for (uint32_t j = 0; j < bytes; j += 16u) {
                uint8_t v = pattern_ex(a->rank, p, seq, j);
                memset(send + (size_t)p * bytes + j, v, 16u);
                send[(size_t)p * bytes + j + 15u] = (uint8_t)(v ^ (uint8_t)(j >> 4));
            }
        }
        assert(roce_host_op(c, seq, bytes | ROCE_MODE_EXCHANGE, 10000000ull) == 0);
        for (int p = 0; p < world; p++) if (p != a->rank) {
            uint8_t *recv = c->region + c->recv_off + ((size_t)p * 2 + (seq & 1u)) * c->slot_bytes;
            for (uint32_t j = 0; j < bytes; j += 16u) {
                uint8_t v = pattern_ex(p, a->rank, seq, j);
                assert(recv[j] == v && recv[j + 15u] == (uint8_t)(v ^ (uint8_t)(j >> 4)));
            }
        }
    }
    atomic_fetch_add(&cutthrough_done, 1);
    return NULL;
}

static void cutthrough_ring4_test(uint32_t seed) {
    world = 4; ring4 = 1; stripes = 2; rotate = 0; exchange_mode = 1; single_lane_mode = 0;
    sim_slot_bytes = 2u * 1024u * 1024u;
    setup(seed);
    for (int r = 0; r < world; r++) {
        ranks[r]->last_seq = seed;
        assert(!roce_start(ranks[r]));
    }
    atomic_store(&cutthrough_done, 0);
    pthread_t th[4];
    struct cutthrough_arg args[4];
    for (int r = 0; r < world; r++) {
        args[r] = (struct cutthrough_arg){.rank = r, .seed = seed};
        assert(pthread_create(&th[r], NULL, cutthrough_worker, &args[r]) == 0);
    }
    while (atomic_load(&cutthrough_done) < world) {
        progress();
    }
    for (int r = 0; r < world; r++) pthread_join(th[r], NULL);
    for (int i = 0; i < 4000; i++) progress();
    assert(cutthrough_progress_writes > 0);
    assert(cutthrough_relay_chunks == 0);
    exchange_mode = 0;
    sim_slot_bytes = 4096;
    cleanup();
}

static void mesh_progress(int is_ring4) {
    pthread_mutex_lock(&lock);
    for (int i = 0; i < 16; i++) {
        int r = random_u32() % 4;
        roce_mesh_t *m = mesh_ranks[r];
        if (is_ring4) {
            int dir = random_u32() % 2;
            int which = random_u32() % 5;
            if (which == 0) deliver(m->dir_direct_qp[dir][0]);
            else if (which == 1) deliver(m->dir_direct_qp[dir][1]);
            else if (which == 2) deliver(m->dir_relay_hop1_qp[dir]);
            else if (which == 3) deliver(m->dir_relay_hop2_qp[dir]);
            else deliver(m->dir_ctrl_qp[dir]);
        } else {
            int p = random_u32() % 4;
            if (p == r) continue;
            int which = random_u32() % 3;
            if (which == 0) deliver(m->sw_direct_qp[p][0]);
            else if (which == 1) deliver(m->sw_direct_qp[p][1]);
            else deliver(m->sw_ctrl_qp[p]);
        }
    }
    pthread_mutex_unlock(&lock);
}

static atomic_int mesh_prog_stop;
static int mesh_prog_ring4;
static void *mesh_progress_thread(void *arg) {
    (void)arg;
    while (!atomic_load_explicit(&mesh_prog_stop, memory_order_acquire)) {
        mesh_progress(mesh_prog_ring4);
        usleep(50);
    }
    return NULL;
}

static void mesh_run_test(int is_ring4) {
    mesh_mode = 1;
    const size_t slab_sz = 16u * 1024u * 1024u;
    uint8_t *slabs[4];
    roce_mesh_blob_t blobs[4];
    for (int r = 0; r < 4; r++) {
        assert(posix_memalign((void **)&slabs[r], 4096, slab_sz) == 0);
        memset(slabs[r], 0, slab_sz);
        roce_mesh_t *m = mesh_ranks[r] = calloc(1, sizeof(*m));
        m->rank = r;
        m->world = 4;
        m->ring4 = is_ring4;
        m->n_hca = is_ring4 ? 4 : 2;
        m->n_stripes = 2;
        m->slab_ptr = slabs[r];
        m->slab_bytes = slab_sz;
        m->dir_peer[0] = (r + 1) & 3;
        m->dir_peer[1] = (r + 3) & 3;
        m->ctrl_rx_off = 0u;
        m->ctrl_tx_off = m->ctrl_rx_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
        m->ctrl_fwd_off = m->ctrl_tx_off + 3u * ROCE_MESH_CTRL_SLOT_BYTES;
        size_t off = m->ctrl_fwd_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
        if (is_ring4) {
            size_t desc_bytes = (2u * (size_t)ROCE_MESH_RELAY_SLOTS * sizeof(roce_mesh_relay_desc_t) + 4095u) & ~(size_t)4095u;
            m->relay_desc_off = off; off += desc_bytes;
            m->relay_credit_off = off; off += 4096u;
            m->relay_data_off = off;
            off += 2u * (size_t)ROCE_MESH_RELAY_SLOTS * ROCE_MESH_RELAY_CHUNK;
        }
        m->aux_bytes = off;
        assert(posix_memalign((void **)&m->aux_buf, 4096, m->aux_bytes) == 0);
        memset(m->aux_buf, 0, m->aux_bytes);

        memset(&blobs[r], 0, sizeof(blobs[r]));
        blobs[r].abi = ROCE_MESH_ABI_VERSION;
        blobs[r].world = 4;
        blobs[r].rank = (uint32_t)r;
        blobs[r].ring4 = (uint32_t)is_ring4;
        blobs[r].slab_addr = (uint64_t)(uintptr_t)m->slab_ptr;
        blobs[r].slab_bytes = m->slab_bytes;
        blobs[r].aux_addr = (uint64_t)(uintptr_t)m->aux_buf;
        blobs[r].aux_bytes = m->aux_bytes;
        blobs[r].n_hca = (uint8_t)m->n_hca;
        blobs[r].n_stripes = (uint8_t)m->n_stripes;
        for (int h = 0; h < m->n_hca; h++) {
            m->hca[h].slab_mr = calloc(1, sizeof(struct ibv_mr));
            m->hca[h].aux_mr = calloc(1, sizeof(struct ibv_mr));
            m->hca[h].slab_mr->lkey = m->hca[h].slab_mr->rkey = (uint32_t)(500 + r * 8 + h);
            m->hca[h].aux_mr->lkey = m->hca[h].aux_mr->rkey = (uint32_t)(700 + r * 8 + h);
            m->hca[h].gid_index = 3 + h;
            m->hca[h].mtu = IBV_MTU_4096;
            m->hca[h].max_inline_data = ROCE_MAX_INLINE_DATA;
            blobs[r].slab_rkey[h] = m->hca[h].slab_mr->rkey;
            blobs[r].aux_rkey[h] = m->hca[h].aux_mr->rkey;
            blobs[r].mtu[h] = IBV_MTU_4096;
        }
        uint32_t qpn = (uint32_t)(1000 + r * 64);
        if (is_ring4) {
            for (int dir = 0; dir < 2; dir++) {
                int nb = m->dir_peer[dir];
                for (int rl = 0; rl < 2; rl++) {
                    int h = dir * 2 + rl;
                    m->dir_hca[dir][rl] = h;
                    blobs[r].dir_hca[dir][rl] = (uint8_t)h;
                    m->dir_direct_cq[dir][rl] = calloc(1, sizeof(struct ibv_cq));
                    struct ibv_qp *q = m->dir_direct_qp[dir][rl] = calloc(1, sizeof(*q));
                    q->source = r; q->dest = nb; q->hca = h; q->cq = m->dir_direct_cq[dir][rl]; q->qp_num = qpn++;
                    blobs[r].dir_direct_qpn[dir][rl] = q->qp_num;
                }
                int h0 = m->dir_hca[dir][0];
                int h1 = m->dir_hca[dir][1];
                m->dir_relay_hop1_cq[dir] = calloc(1, sizeof(struct ibv_cq));
                struct ibv_qp *q1 = m->dir_relay_hop1_qp[dir] = calloc(1, sizeof(*q1));
                q1->source = r; q1->dest = nb; q1->hca = h0; q1->cq = m->dir_relay_hop1_cq[dir]; q1->qp_num = qpn++;
                blobs[r].dir_relay_hop1_qpn[dir] = q1->qp_num;

                m->dir_relay_hop2_cq[dir] = calloc(1, sizeof(struct ibv_cq));
                struct ibv_qp *q2 = m->dir_relay_hop2_qp[dir] = calloc(1, sizeof(*q2));
                q2->source = r; q2->dest = nb; q2->hca = h1; q2->cq = m->dir_relay_hop2_cq[dir]; q2->qp_num = qpn++;
                blobs[r].dir_relay_hop2_qpn[dir] = q2->qp_num;

                m->dir_ctrl_cq[dir] = calloc(1, sizeof(struct ibv_cq));
                struct ibv_qp *qc = m->dir_ctrl_qp[dir] = calloc(1, sizeof(*qc));
                qc->source = r; qc->dest = nb; qc->hca = h0; qc->cq = m->dir_ctrl_cq[dir]; qc->qp_num = qpn++;
                blobs[r].dir_ctrl_qpn[dir] = qc->qp_num;
            }
        } else {
            for (int p = 0; p < 4; p++) {
                if (p == r) continue;
                for (int rl = 0; rl < 2; rl++) {
                    m->sw_hca[p][rl] = rl;
                    blobs[r].sw_hca[p][rl] = (uint8_t)rl;
                    m->sw_direct_cq[p][rl] = calloc(1, sizeof(struct ibv_cq));
                    struct ibv_qp *q = m->sw_direct_qp[p][rl] = calloc(1, sizeof(*q));
                    q->source = r; q->dest = p; q->hca = rl; q->cq = m->sw_direct_cq[p][rl]; q->qp_num = qpn++;
                    blobs[r].sw_direct_qpn[p][rl] = q->qp_num;
                }
                m->sw_ctrl_cq[p] = calloc(1, sizeof(struct ibv_cq));
                struct ibv_qp *qc = m->sw_ctrl_qp[p] = calloc(1, sizeof(*qc));
                qc->source = r; qc->dest = p; qc->hca = 0; qc->cq = m->sw_ctrl_cq[p]; qc->qp_num = qpn++;
                blobs[r].sw_ctrl_qpn[p] = qc->qp_num;
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        assert(roce_mesh_connect(mesh_ranks[r], blobs, sizeof(blobs)) == 0);
        assert(roce_mesh_start(mesh_ranks[r]) == 0);
    }

    /* 1. Exercise direct + 2-hop relay across 0 B, 64 B, 256 B, 64 KiB, and 2.5 MiB (multi-chunk credit wrap). */
    const size_t test_sizes[] = {0u, 64u, 256u, 65536u, 2560u * 1024u};
    const size_t flag_base = 15u * 1024u * 1024u;
    const size_t rx_stride = 3u * 1024u * 1024u;
    uint64_t seq = 1u;
    for (int rep = 0; rep < 3; rep++) {
        for (size_t si = 0; si < sizeof(test_sizes) / sizeof(test_sizes[0]); si++) {
            size_t sz = test_sizes[si];
            for (int r = 0; r < 4; r++) {
                for (size_t j = 0; j < sz; j++) slabs[r][j] = (uint8_t)((r * 37u + seq * 13u + j) & 0xFFu);
            }
            for (int r = 0; r < 4; r++) {
                for (int p = 0; p < 4; p++) {
                    if (p == r) continue;
                    int dual = (sz >= 65536u);
                    size_t half = dual ? (sz / 2u) : sz;
                    size_t rx_off = 3u * 1024u * 1024u + (size_t)r * rx_stride;
                    size_t f0 = flag_base + ((size_t)r * 2u + 0u) * 64u;
                    size_t f1 = flag_base + ((size_t)r * 2u + 1u) * 64u;
                    uint64_t wid0 = ((uint64_t)0 << 60) | seq;
                    uint64_t wid1 = ((uint64_t)1 << 60) | seq;
                    assert(roce_mesh_post_direct_write(mesh_ranks[r], p, 0u, 0u, rx_off, half, f0, seq, wid0) == 0);
                    if (dual) {
                        assert(roce_mesh_post_direct_write(mesh_ranks[r], p, 1u, half, rx_off + half, sz - half, f1, seq, wid1) == 0);
                    }
                }
            }
            int done_flags = 0, done_cqes = 0;
            int need_flags = 0, need_cqes = 0;
            int dual = (sz >= 65536u);
            need_flags = 4 * 3 * (dual ? 2 : 1);
            need_cqes = need_flags;
            int cq_got[4][4][2];
            memset(cq_got, 0, sizeof(cq_got));
            while (done_flags < need_flags || done_cqes < need_cqes) {
                mesh_progress(is_ring4);
                done_flags = 0;
                for (int dst = 0; dst < 4; dst++) {
                    for (int src = 0; src < 4; src++) {
                        if (src == dst) continue;
                        uint64_t *pf0 = (uint64_t *)(slabs[dst] + flag_base + ((size_t)src * 2u + 0u) * 64u);
                        uint64_t *pf1 = (uint64_t *)(slabs[dst] + flag_base + ((size_t)src * 2u + 1u) * 64u);
                        if (__atomic_load_n(pf0, __ATOMIC_ACQUIRE) == seq) done_flags++;
                        if (dual && __atomic_load_n(pf1, __ATOMIC_ACQUIRE) == seq) done_flags++;
                    }
                }
                for (int r = 0; r < 4; r++) {
                    for (int p = 0; p < 4; p++) {
                        if (p == r) continue;
                        for (int rl = 0; rl < (dual ? 2 : 1); rl++) {
                            if (cq_got[r][p][rl]) continue;
                            uint64_t wids[8];
                            int n = roce_mesh_poll_direct_send_cq(mesh_ranks[r], p, (uint32_t)rl, wids, 8);
                            assert(n >= 0);
                            for (int k = 0; k < n; k++) {
                                assert(wids[k] == (((uint64_t)rl << 60) | seq));
                                cq_got[r][p][rl] = 1;
                                done_cqes++;
                            }
                        }
                    }
                }
            }
            for (int dst = 0; dst < 4; dst++) {
                for (int src = 0; src < 4; src++) {
                    if (src == dst) continue;
                    uint8_t *rx = slabs[dst] + 3u * 1024u * 1024u + (size_t)src * rx_stride;
                    for (size_t j = 0; j < sz; j++) {
                        uint8_t exp = (uint8_t)((src * 37u + seq * 13u + j) & 0xFFu);
                        assert(rx[j] == exp);
                    }
                }
            }
            for (int k = 0; k < 64; k++) mesh_progress(is_ring4);
            seq++;
        }
    }

    /* 2. Exercise RDMA control broadcast (rank 0 -> 1, 2, 3) across 80 packets (wrapping 64-slot ring). */
    for (uint32_t cseq = 0; cseq < 80u; cseq++) {
        size_t clen = (cseq & 1u) ? 64u : 1536u;
        uint8_t pkt[1536];
        for (size_t j = 0; j < clen; j++) pkt[j] = (uint8_t)((cseq * 29u + j * 3u) & 0xFFu);
        for (int p = 1; p < 4; p++) {
            assert(roce_mesh_post_ctrl_send(mesh_ranks[0], p, pkt, clen, cseq) == 0);
        }
        int recvd[4] = {1, 0, 0, 0};
        while (!recvd[1] || !recvd[2] || !recvd[3]) {
            mesh_progress(is_ring4);
            for (int p = 1; p < 4; p++) {
                if (recvd[p]) continue;
                const uint8_t *out_p = NULL;
                size_t out_n = 0;
                int rc = roce_mesh_try_poll_ctrl_recv(mesh_ranks[p], cseq, &out_p, &out_n);
                assert(rc >= 0);
                if (rc == 1) {
                    assert(out_n == clen);
                    assert(memcmp(out_p, pkt, clen) == 0);
                    recvd[p] = 1;
                }
            }
        }
        for (int p = 1; p < 4; p++) {
            /* Drain rank 0 send CQ */
            for (int k = 0; k < 20; k++) mesh_progress(is_ring4);
            assert(roce_mesh_wait_ctrl_send(mesh_ranks[0], p, cseq, 5000) == 0);
        }
    }

    /* 3. Credit-window backpressure stress (ring4: >32 chunks > 16 relay slots in flight). */
    if (is_ring4) {
        mesh_prog_ring4 = 1;
        atomic_store_explicit(&mesh_prog_stop, 0, memory_order_release);
        pthread_t pth;
        assert(pthread_create(&pth, NULL, mesh_progress_thread, NULL) == 0);
        const size_t big_sz = 2560u * 1024u; /* 2.5 MiB -> 3 chunks per rail */
        const uint64_t start_seq = seq;
        for (int burst = 0; burst < 10; burst++) { /* 30 chunks > 16 slots per dir! */
            for (int r = 0; r < 4; r++) {
                int opp = r ^ 2;
                size_t rx_off = 3u * 1024u * 1024u + (size_t)r * rx_stride;
                size_t f0 = flag_base + ((size_t)r * 2u + 0u) * 64u;
                size_t f1 = flag_base + ((size_t)r * 2u + 1u) * 64u;
                assert(roce_mesh_post_direct_write(mesh_ranks[r], opp, 0u, 0u, rx_off, big_sz / 2u, f0, seq, seq) == 0);
                assert(roce_mesh_post_direct_write(mesh_ranks[r], opp, 1u, big_sz / 2u, rx_off + big_sz / 2u, big_sz / 2u, f1, seq, seq) == 0);
            }
            seq++;
        }
        uint64_t target_seq = seq - 1u;
        for (;;) {
            int ok = 1;
            for (int r = 0; r < 4; r++) {
                int opp = r ^ 2;
                uint64_t *pf0 = (uint64_t *)(slabs[r] + flag_base + ((size_t)opp * 2u + 0u) * 64u);
                uint64_t *pf1 = (uint64_t *)(slabs[r] + flag_base + ((size_t)opp * 2u + 1u) * 64u);
                if (__atomic_load_n(pf0, __ATOMIC_ACQUIRE) != target_seq ||
                    __atomic_load_n(pf1, __ATOMIC_ACQUIRE) != target_seq) {
                    ok = 0;
                    break;
                }
            }
            if (ok) break;
            usleep(100);
        }
        for (int r = 0; r < 4; r++) {
            int opp = r ^ 2;
            for (uint32_t rl = 0; rl < 2; rl++) {
                int got = 0;
                while (got < 10) {
                    uint64_t wids[16];
                    int n = roce_mesh_poll_direct_send_cq(mesh_ranks[r], opp, rl, wids, 16);
                    assert(n >= 0);
                    for (int k = 0; k < n; k++) {
                        assert(wids[k] == start_seq + (uint64_t)got);
                        got++;
                    }
                    if (got < 10) usleep(50);
                }
            }
        }
        atomic_store_explicit(&mesh_prog_stop, 1, memory_order_release);
        pthread_join(pth, NULL);
    }

    for (int r = 0; r < 4; r++) {
        assert(!roce_mesh_failed(mesh_ranks[r]));
        roce_mesh_stop(mesh_ranks[r]);
    }
    for (int k = 0; k < 256; k++) mesh_progress(is_ring4);
    for (int r = 0; r < 4; r++) {
        roce_mesh_destroy(mesh_ranks[r]);
        mesh_ranks[r] = NULL;
        free(slabs[r]);
    }
    mesh_mode = 0;
}

/* ring4 DirectMesh: one rank posts late, after the other ranks' relays have
 * gone idle and parked. With host wake on, the relay used to park on an
 * untimed futex that only local posts wake, so the late rank's hop-1
 * descriptors (RDMA writes from the neighbor) were never forwarded and the
 * opposite rank never received its halves (issue #13). */
#include <dirent.h>

/* CPU seconds used by all sparknet-relay threads of this process. */
static double relay_cpu_seconds(void) {
    DIR *dp = opendir("/proc/self/task");
    struct dirent *de;
    double total = 0.0;
    long hz = sysconf(_SC_CLK_TCK);
    assert(dp != NULL);
    while ((de = readdir(dp)) != NULL) {
        char path[300], comm[64] = {0}, buf[1024];
        snprintf(path, sizeof(path), "/proc/self/task/%s/comm", de->d_name);
        FILE *f = fopen(path, "r");
        if (f == NULL) continue;
        if (fgets(comm, sizeof(comm), f) == NULL) { fclose(f); continue; }
        fclose(f);
        if (strncmp(comm, "sparknet-relay", 14) != 0) continue;
        snprintf(path, sizeof(path), "/proc/self/task/%s/stat", de->d_name);
        f = fopen(path, "r");
        if (f == NULL) continue;
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = '\0';
        char *fields = strrchr(buf, ')');
        if (fields == NULL) continue;
        unsigned long ut = 0, st = 0;
        int idx = 0;
        for (char *tok = strtok(fields + 2, " "); tok != NULL; tok = strtok(NULL, " "), idx++) {
            if (idx == 11) ut = strtoul(tok, NULL, 10);
            if (idx == 12) st = strtoul(tok, NULL, 10);
        }
        total += (double)(ut + st) / (double)hz;
    }
    closedir(dp);
    return total;
}

/* ring4 DirectMesh relays idle under host wake. After the bounded wait was
 * introduced for issue #13, a wait that only timed out restarted the idle
 * spin budget, so idle relays busy-polled for idle_spin_ns after every 3 ms
 * timeout (about one full core per relay). Idle relays must stay parked
 * between bounded waits. */
static void mesh_idle_relay_cpu_test(int host_wake) {
    mesh_mode = 1;
    const size_t slab_sz = 16u * 1024u * 1024u;
    uint8_t *slabs[4];
    roce_mesh_blob_t blobs[4];
    for (int r = 0; r < 4; r++) {
        assert(posix_memalign((void **)&slabs[r], 4096, slab_sz) == 0);
        memset(slabs[r], 0, slab_sz);
        roce_mesh_t *m = mesh_ranks[r] = calloc(1, sizeof(*m));
        m->rank = r;
        m->world = 4;
        m->ring4 = 1;
        m->n_hca = 4;
        m->n_stripes = 2;
        m->slab_ptr = slabs[r];
        m->slab_bytes = slab_sz;
        m->dir_peer[0] = (r + 1) & 3;
        m->dir_peer[1] = (r + 3) & 3;
        m->ctrl_rx_off = 0u;
        m->ctrl_tx_off = m->ctrl_rx_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
        m->ctrl_fwd_off = m->ctrl_tx_off + 3u * ROCE_MESH_CTRL_SLOT_BYTES;
        size_t off = m->ctrl_fwd_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
        size_t desc_bytes = (2u * (size_t)ROCE_MESH_RELAY_SLOTS * sizeof(roce_mesh_relay_desc_t) + 4095u) & ~(size_t)4095u;
        m->relay_desc_off = off; off += desc_bytes;
        m->relay_credit_off = off; off += 4096u;
        m->relay_data_off = off;
        off += 2u * (size_t)ROCE_MESH_RELAY_SLOTS * ROCE_MESH_RELAY_CHUNK;
        m->aux_bytes = off;
        assert(posix_memalign((void **)&m->aux_buf, 4096, m->aux_bytes) == 0);
        memset(m->aux_buf, 0, m->aux_bytes);

        memset(&blobs[r], 0, sizeof(blobs[r]));
        blobs[r].abi = ROCE_MESH_ABI_VERSION;
        blobs[r].world = 4;
        blobs[r].rank = (uint32_t)r;
        blobs[r].ring4 = 1u;
        blobs[r].slab_addr = (uint64_t)(uintptr_t)m->slab_ptr;
        blobs[r].slab_bytes = m->slab_bytes;
        blobs[r].aux_addr = (uint64_t)(uintptr_t)m->aux_buf;
        blobs[r].aux_bytes = m->aux_bytes;
        blobs[r].n_hca = (uint8_t)m->n_hca;
        blobs[r].n_stripes = (uint8_t)m->n_stripes;
        for (int h = 0; h < m->n_hca; h++) {
            m->hca[h].slab_mr = calloc(1, sizeof(struct ibv_mr));
            m->hca[h].aux_mr = calloc(1, sizeof(struct ibv_mr));
            m->hca[h].slab_mr->lkey = m->hca[h].slab_mr->rkey = (uint32_t)(500 + r * 8 + h);
            m->hca[h].aux_mr->lkey = m->hca[h].aux_mr->rkey = (uint32_t)(700 + r * 8 + h);
            m->hca[h].gid_index = 3 + h;
            m->hca[h].mtu = IBV_MTU_4096;
            m->hca[h].max_inline_data = ROCE_MAX_INLINE_DATA;
            blobs[r].slab_rkey[h] = m->hca[h].slab_mr->rkey;
            blobs[r].aux_rkey[h] = m->hca[h].aux_mr->rkey;
            blobs[r].mtu[h] = IBV_MTU_4096;
        }
        uint32_t qpn = (uint32_t)(1000 + r * 64);
        for (int dir = 0; dir < 2; dir++) {
            int nb = m->dir_peer[dir];
            for (int rl = 0; rl < 2; rl++) {
                int h = dir * 2 + rl;
                m->dir_hca[dir][rl] = h;
                blobs[r].dir_hca[dir][rl] = (uint8_t)h;
                m->dir_direct_cq[dir][rl] = calloc(1, sizeof(struct ibv_cq));
                struct ibv_qp *q = m->dir_direct_qp[dir][rl] = calloc(1, sizeof(*q));
                q->source = r; q->dest = nb; q->hca = h; q->cq = m->dir_direct_cq[dir][rl]; q->qp_num = qpn++;
                blobs[r].dir_direct_qpn[dir][rl] = q->qp_num;
            }
            int h0 = m->dir_hca[dir][0];
            int h1 = m->dir_hca[dir][1];
            m->dir_relay_hop1_cq[dir] = calloc(1, sizeof(struct ibv_cq));
            struct ibv_qp *q1 = m->dir_relay_hop1_qp[dir] = calloc(1, sizeof(*q1));
            q1->source = r; q1->dest = nb; q1->hca = h0; q1->cq = m->dir_relay_hop1_cq[dir]; q1->qp_num = qpn++;
            blobs[r].dir_relay_hop1_qpn[dir] = q1->qp_num;

            m->dir_relay_hop2_cq[dir] = calloc(1, sizeof(struct ibv_cq));
            struct ibv_qp *q2 = m->dir_relay_hop2_qp[dir] = calloc(1, sizeof(*q2));
            q2->source = r; q2->dest = nb; q2->hca = h1; q2->cq = m->dir_relay_hop2_cq[dir]; q2->qp_num = qpn++;
            blobs[r].dir_relay_hop2_qpn[dir] = q2->qp_num;

            m->dir_ctrl_cq[dir] = calloc(1, sizeof(struct ibv_cq));
            struct ibv_qp *qc = m->dir_ctrl_qp[dir] = calloc(1, sizeof(*qc));
            qc->source = r; qc->dest = nb; qc->hca = h0; qc->cq = m->dir_ctrl_cq[dir]; qc->qp_num = qpn++;
            blobs[r].dir_ctrl_qpn[dir] = qc->qp_num;
        }
    }
    for (int r = 0; r < 4; r++) {
        assert(roce_mesh_connect(mesh_ranks[r], blobs, sizeof(blobs)) == 0);
        assert(roce_mesh_start(mesh_ranks[r]) == 0);
    }
    roce_set_host_wake(host_wake);

    /* Past the 60 ms minimum relay spin, so every relay has parked at least once. */
    usleep(1500000);
    double c0 = relay_cpu_seconds();
    usleep(2000000);
    double used = relay_cpu_seconds() - c0;
    if (used > 0.5) {
        fprintf(stderr, "ring4 idle relays (host wake %d): %.2f s CPU over 2 s wall across 4 relays\n",
                host_wake, used);
    }
    assert(used <= 0.5);

    roce_set_host_wake(0);
    for (int r = 0; r < 4; r++) {
        assert(!roce_mesh_failed(mesh_ranks[r]));
        roce_mesh_stop(mesh_ranks[r]);
    }
    for (int r = 0; r < 4; r++) {
        roce_mesh_destroy(mesh_ranks[r]);
        mesh_ranks[r] = NULL;
        free(slabs[r]);
    }
    mesh_mode = 0;
}

static void mesh_late_rank_relay_test(int late_rank, int late_ms, int host_wake) {
    mesh_mode = 1;
    const int is_ring4 = 1;
    const size_t slab_sz = 16u * 1024u * 1024u;
    uint8_t *slabs[4];
    roce_mesh_blob_t blobs[4];
    for (int r = 0; r < 4; r++) {
        assert(posix_memalign((void **)&slabs[r], 4096, slab_sz) == 0);
        memset(slabs[r], 0, slab_sz);
        roce_mesh_t *m = mesh_ranks[r] = calloc(1, sizeof(*m));
        m->rank = r;
        m->world = 4;
        m->ring4 = is_ring4;
        m->n_hca = 4;
        m->n_stripes = 2;
        m->slab_ptr = slabs[r];
        m->slab_bytes = slab_sz;
        m->dir_peer[0] = (r + 1) & 3;
        m->dir_peer[1] = (r + 3) & 3;
        m->ctrl_rx_off = 0u;
        m->ctrl_tx_off = m->ctrl_rx_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
        m->ctrl_fwd_off = m->ctrl_tx_off + 3u * ROCE_MESH_CTRL_SLOT_BYTES;
        size_t off = m->ctrl_fwd_off + (size_t)ROCE_MESH_CTRL_SLOTS * ROCE_MESH_CTRL_SLOT_BYTES;
        size_t desc_bytes = (2u * (size_t)ROCE_MESH_RELAY_SLOTS * sizeof(roce_mesh_relay_desc_t) + 4095u) & ~(size_t)4095u;
        m->relay_desc_off = off; off += desc_bytes;
        m->relay_credit_off = off; off += 4096u;
        m->relay_data_off = off;
        off += 2u * (size_t)ROCE_MESH_RELAY_SLOTS * ROCE_MESH_RELAY_CHUNK;
        m->aux_bytes = off;
        assert(posix_memalign((void **)&m->aux_buf, 4096, m->aux_bytes) == 0);
        memset(m->aux_buf, 0, m->aux_bytes);

        memset(&blobs[r], 0, sizeof(blobs[r]));
        blobs[r].abi = ROCE_MESH_ABI_VERSION;
        blobs[r].world = 4;
        blobs[r].rank = (uint32_t)r;
        blobs[r].ring4 = 1u;
        blobs[r].slab_addr = (uint64_t)(uintptr_t)m->slab_ptr;
        blobs[r].slab_bytes = m->slab_bytes;
        blobs[r].aux_addr = (uint64_t)(uintptr_t)m->aux_buf;
        blobs[r].aux_bytes = m->aux_bytes;
        blobs[r].n_hca = (uint8_t)m->n_hca;
        blobs[r].n_stripes = (uint8_t)m->n_stripes;
        for (int h = 0; h < m->n_hca; h++) {
            m->hca[h].slab_mr = calloc(1, sizeof(struct ibv_mr));
            m->hca[h].aux_mr = calloc(1, sizeof(struct ibv_mr));
            m->hca[h].slab_mr->lkey = m->hca[h].slab_mr->rkey = (uint32_t)(500 + r * 8 + h);
            m->hca[h].aux_mr->lkey = m->hca[h].aux_mr->rkey = (uint32_t)(700 + r * 8 + h);
            m->hca[h].gid_index = 3 + h;
            m->hca[h].mtu = IBV_MTU_4096;
            m->hca[h].max_inline_data = ROCE_MAX_INLINE_DATA;
            blobs[r].slab_rkey[h] = m->hca[h].slab_mr->rkey;
            blobs[r].aux_rkey[h] = m->hca[h].aux_mr->rkey;
            blobs[r].mtu[h] = IBV_MTU_4096;
        }
        uint32_t qpn = (uint32_t)(1000 + r * 64);
        for (int dir = 0; dir < 2; dir++) {
            int nb = m->dir_peer[dir];
            for (int rl = 0; rl < 2; rl++) {
                int h = dir * 2 + rl;
                m->dir_hca[dir][rl] = h;
                blobs[r].dir_hca[dir][rl] = (uint8_t)h;
                m->dir_direct_cq[dir][rl] = calloc(1, sizeof(struct ibv_cq));
                struct ibv_qp *q = m->dir_direct_qp[dir][rl] = calloc(1, sizeof(*q));
                q->source = r; q->dest = nb; q->hca = h; q->cq = m->dir_direct_cq[dir][rl]; q->qp_num = qpn++;
                blobs[r].dir_direct_qpn[dir][rl] = q->qp_num;
            }
            int h0 = m->dir_hca[dir][0];
            int h1 = m->dir_hca[dir][1];
            m->dir_relay_hop1_cq[dir] = calloc(1, sizeof(struct ibv_cq));
            struct ibv_qp *q1 = m->dir_relay_hop1_qp[dir] = calloc(1, sizeof(*q1));
            q1->source = r; q1->dest = nb; q1->hca = h0; q1->cq = m->dir_relay_hop1_cq[dir]; q1->qp_num = qpn++;
            blobs[r].dir_relay_hop1_qpn[dir] = q1->qp_num;

            m->dir_relay_hop2_cq[dir] = calloc(1, sizeof(struct ibv_cq));
            struct ibv_qp *q2 = m->dir_relay_hop2_qp[dir] = calloc(1, sizeof(*q2));
            q2->source = r; q2->dest = nb; q2->hca = h1; q2->cq = m->dir_relay_hop2_cq[dir]; q2->qp_num = qpn++;
            blobs[r].dir_relay_hop2_qpn[dir] = q2->qp_num;

            m->dir_ctrl_cq[dir] = calloc(1, sizeof(struct ibv_cq));
            struct ibv_qp *qc = m->dir_ctrl_qp[dir] = calloc(1, sizeof(*qc));
            qc->source = r; qc->dest = nb; qc->hca = h0; qc->cq = m->dir_ctrl_cq[dir]; qc->qp_num = qpn++;
            blobs[r].dir_ctrl_qpn[dir] = qc->qp_num;
        }
    }
    for (int r = 0; r < 4; r++) {
        assert(roce_mesh_connect(mesh_ranks[r], blobs, sizeof(blobs)) == 0);
        assert(roce_mesh_start(mesh_ranks[r]) == 0);
    }
    roce_set_host_wake(host_wake);

    mesh_prog_ring4 = 1;
    atomic_store_explicit(&mesh_prog_stop, 0, memory_order_release);
    pthread_t pth;
    assert(pthread_create(&pth, NULL, mesh_progress_thread, NULL) == 0);

    const size_t flag_base = 15u * 1024u * 1024u;
    const size_t sz = 65536u;
    for (int r = 0; r < 4; r++) {
        for (size_t j = 0; j < sz; j++) slabs[r][j] = (uint8_t)((r * 37u + 13u + j) & 0xFFu);
    }
    usleep(20000);
    /* Pass 0: every rank but late_rank posts. Pass 1: late_rank posts late_ms later. */
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) usleep((useconds_t)late_ms * 1000u);
        for (int r = 0; r < 4; r++) {
            if ((pass == 1) != (r == late_rank)) continue;
            for (int p = 0; p < 4; p++) {
                if (p == r) continue;
                for (unsigned rl = 0; rl < 2; rl++) {
                    assert(roce_mesh_post_direct_write(mesh_ranks[r], p, rl, rl * sz / 2u,
                        3u * 1024u * 1024u * (1u + (size_t)r) + rl * sz / 2u, sz / 2u,
                        flag_base + ((size_t)r * 2u + rl) * 64u, 1u, 1u) == 0);
                }
            }
        }
    }

    /* Every other rank must see both halves of late_rank, the opposite one through the relays. */
    uint64_t t0 = idle_now_ns();
    int got[4] = {0, 0, 0, 0};
    int all = 0;
    while (idle_now_ns() - t0 < 4000000000ull) {
        all = 1;
        for (int d = 0; d < 4; d++) {
            if (d == late_rank) continue;
            int n = 0;
            for (unsigned rl = 0; rl < 2; rl++) {
                n += __atomic_load_n((uint64_t *)(slabs[d] + flag_base + ((size_t)late_rank * 2u + rl) * 64u),
                                     __ATOMIC_ACQUIRE) == 1u;
            }
            got[d] = n;
            if (n != 2) all = 0;
        }
        if (all) break;
        usleep(100);
    }
    int opp = late_rank ^ 2;
    if (!all) {
        fprintf(stderr, "ring4 late rank %d (%d ms, host wake %d): halves received",
                late_rank, late_ms, host_wake);
        for (int d = 0; d < 4; d++) {
            if (d != late_rank) fprintf(stderr, " rank%d%s=%d/2", d, d == opp ? "(opposite)" : "", got[d]);
        }
        fprintf(stderr, " after %.0f ms\n", (double)(idle_now_ns() - t0) / 1e6);
    }
    assert(all);

    /* The relayed payload bytes must match the late rank's source, not only its flags. */
    for (int d = 0; d < 4; d++) {
        if (d == late_rank) continue;
        const uint8_t *rx = slabs[d] + 3u * 1024u * 1024u * (1u + (size_t)late_rank);
        for (size_t j = 0; j < sz; j++) {
            if (rx[j] != (uint8_t)((late_rank * 37u + 13u + j) & 0xFFu)) {
                fprintf(stderr, "ring4 late rank %d (%d ms, host wake %d): rank%d payload byte %zu is %u\n",
                        late_rank, late_ms, host_wake, d, j, rx[j]);
                assert(0);
            }
        }
    }

    atomic_store_explicit(&mesh_prog_stop, 1, memory_order_release);
    pthread_join(pth, NULL);
    roce_set_host_wake(0);
    for (int r = 0; r < 4; r++) {
        assert(!roce_mesh_failed(mesh_ranks[r]));
        roce_mesh_stop(mesh_ranks[r]);
    }
    for (int k = 0; k < 256; k++) mesh_progress(is_ring4);
    for (int r = 0; r < 4; r++) {
        roce_mesh_destroy(mesh_ranks[r]);
        mesh_ranks[r] = NULL;
        free(slabs[r]);
    }
    mesh_mode = 0;
}

int main(void) {
    for(stripes=1;stripes<=2;stripes++) {
        world=3;ring4=0;run(1000,0);
        exchange_mode=1;run(500,0);exchange_mode=0;
        single_lane_mode=1;run(500,0);exchange_mode=1;run(300,0);exchange_mode=0;single_lane_mode=0;
        world=4;ring4=1;run(3000,0);run(1000,UINT32_MAX-100);
        exchange_mode=1;run(1000,0);run(500,UINT32_MAX-100);exchange_mode=0;
        single_lane_mode=1;run(1000,0);exchange_mode=1;run(500,0);exchange_mode=0;single_lane_mode=0;
        failures(); independent_directions();
        world=4;ring4=2;run(3000,0);run(1000,UINT32_MAX-100);
        exchange_mode=1;run(500,0);exchange_mode=0;
    }
    stripes=4;world=4;ring4=2;run(3000,0);run(1000,UINT32_MAX-100);
    exchange_mode=1;run(500,0);exchange_mode=0;
    rotate=1;run(3000,0);run(1000,UINT32_MAX-100);
    exchange_mode=1;run(500,0);exchange_mode=0;rotate=0;
    for(stripes=1;stripes<=2;stripes++) {
        world=2;p2p_run(500,0);p2p_run(200,UINT32_MAX-100);
        world=4;p2p_run(200,0);p2p_run(100,UINT32_MAX-100);
    }
    p2p_failures();
    host_op_ring4_test();
    cutthrough_ring4_test(0);
    cutthrough_ring4_test(UINT32_MAX - 4u);
    mesh_run_test(1);
    mesh_run_test(0);
    mesh_late_rank_relay_test(1, 100, 1);
    mesh_late_rank_relay_test(1, 900, 1);
    mesh_late_rank_relay_test(1, 900, 0);
    mesh_late_rank_relay_test(3, 900, 1);
    mesh_idle_relay_cpu_test(1);
    mesh_idle_relay_cpu_test(0);
    placement();
    gid_selection();
    assert(inline_payloads > 0);
    printf("PASS: direct3/ring4/mesh4, 1/2/4 paths, single-lane+inline(%llu), cutthrough(%llu/%llu), host-op+futex, broadcast+exchange, p2p credit ring, bidirectional byte balance, independent directions, no duplicate packs, wrap, delayed DMA, stop/errors, thread placement, GID selection by address (%llu writes)\n", (unsigned long long)inline_payloads, (unsigned long long)cutthrough_progress_writes, (unsigned long long)cutthrough_relay_chunks, (unsigned long long)messages);
}

/* Setup/teardown stubs. Contexts are supplied by setup; no fake successful NIC discovery. */
const char *ibv_wc_status_str(int s) {(void)s;return "fake completion error";}
struct ibv_device **ibv_get_device_list(int *n) {*n=0;return NULL;}
const char *ibv_get_device_name(struct ibv_device *p) {(void)p;return "none";}
void ibv_free_device_list(struct ibv_device **p) {(void)p;}
struct ibv_context *ibv_open_device(struct ibv_device *p) {(void)p;return NULL;}
int ibv_query_port(struct ibv_context *c,int p,struct ibv_port_attr *a) {(void)c;(void)p;(void)a;return -1;}
int ibv_query_gid_ex(struct ibv_context *c,uint32_t p,uint32_t i,struct ibv_gid_entry *e,uint32_t f) {
    assert(p==ROCE_PORT && f==0 && i<16);
    if(c->query_error) return c->query_error;
    if(!c->filled[i]) return ENODATA;
    *e=c->gid[i]; return 0;
}
struct ibv_pd *ibv_alloc_pd(struct ibv_context *c) {(void)c;return NULL;}
struct ibv_mr *ibv_reg_mr(struct ibv_pd *p,void *a,size_t n,int f) {(void)p;(void)a;(void)n;(void)f;return NULL;}
struct ibv_cq *ibv_create_cq(struct ibv_context *c,int n,void *a,void *b,int v) {(void)c;(void)n;(void)a;(void)b;(void)v;return NULL;}
struct ibv_qp *ibv_create_qp(struct ibv_pd *p,struct ibv_qp_init_attr *a) {(void)p;(void)a;return NULL;}
int ibv_modify_qp(struct ibv_qp *q,struct ibv_qp_attr *a,int f) {(void)f;assert(q); if(a->qp_state==IBV_QPS_RTR) {assert(a->dest_qp_num); if (mesh_mode) { assert(a->ah_attr.grh.flow_label == 0); assert(a->ah_attr.grh.sgid_index == mesh_ranks[q->source]->hca[q->hca].gid_index); } else if (p2p_mode) { assert(a->ah_attr.grh.flow_label == 0); assert(a->ah_attr.grh.sgid_index == p2p_ranks[q->source]->hca[q->hca].gid_index); } else { assert(a->ah_attr.grh.flow_label == ((ring4 == 2 && q->dest == (q->source+2)%4) ? 16383 : 0)); assert(a->ah_attr.grh.sgid_index == ranks[q->source]->hca[q->hca].gid_index); }} return 0;}
int ibv_destroy_qp(struct ibv_qp *p) {free(p);return 0;}
int ibv_destroy_cq(struct ibv_cq *p) {free(p);return 0;}
int ibv_dereg_mr(struct ibv_mr *p) {free(p);return 0;}
int ibv_dealloc_pd(struct ibv_pd *p) {free(p);return 0;}
int ibv_close_device(struct ibv_context *p) {free(p);return 0;}
