"""TileLang kernel for the RoCE one-shot all-to-all exchange.

Stages each peer p's chunk (p != rank) into send[slot] + p * chunk_bytes (and
optionally copies rank's own chunk into out[rank]), rings the proxy doorbell in
exchange mode (ROCE_MODE_EXCHANGE), waits for every peer's stripe flags, and
copies each peer's received chunk into out[p]. Multi-stage launches execute
all stages inside a single persistent kernel across the two slots.
"""

# No postponed annotations: TileLang evaluates the prim_func's annotations
# when the function is defined, and the symbolic shapes must be visible then.

import functools
import logging
import time
from typing import Callable

from ._device import PACK_BYTES, default_single_lane_max_bytes, render_source
from ._freeze import raise_if_kernel_resolution_frozen
from ._kernels import Launch
from ._oneshot_tilelang import _lanes, _pass_configs, _resident_blocks

logger = logging.getLogger(__name__)

_PREPARED_LAUNCHERS: set[tuple[object, ...]] = set()


def _build(
    world_size: int,
    rank: int,
    threads: int,
    slots: int,
    flag_stride: int,
    hca_count: int,
    ring4: bool,
):
    import tilelang
    import tilelang.language as T

    lanes, neighbor_lanes = _lanes(hca_count, ring4)
    source = render_source(
        world_size=world_size,
        rank=rank,
        slots=slots,
        flag_stride=flag_stride,
        hca_count=lanes,
        neighbor_lanes=neighbor_lanes,
        ring4=ring4,
        single_lane_max_bytes=default_single_lane_max_bytes(hca_count, ring4),
    )
    resident = _resident_blocks(threads)
    pack_words = PACK_BYTES // 4

    @tilelang.jit(pass_configs=_pass_configs())
    def program():
        n_in, n_out, n_counters = T.dynamic("n_in, n_out, n_counters")

        @T.prim_func
        def oneshot_exchange(
            inp: T.Tensor((n_in,), T.int32),
            out: T.Tensor((n_out,), T.int32),
            counters: T.Tensor((n_counters,), T.int32),
            region_base: T.int64,
            chunk_packs: T.int32,
            chunk_bytes: T.int32,
            src_peer_packs: T.int32,
            dst_peer_packs: T.int32,
            total_src_packs: T.int32,
            valid_out_packs: T.int32,
            copy_self: T.int32,
            recv_off: T.int32,
            flag_off: T.int32,
            send_off: T.int32,
            ctrl_off: T.int32,
            slot_bytes: T.int32,
            stage_index: T.int32,
            tail_index: T.int32,
            rung_index: T.int32,
            arrival_index: T.int32,
            grid_x: T.int32,
            num_stages: T.int32,
            stage_packs: T.int32,
        ):
            with T.Kernel(grid_x, threads=threads) as bx:
                T.annotate_min_blocks_per_sm(resident)
                T.import_source(source)
                # PDL: wait for the producer grid before any global read (counters[0], inp)
                T.pdl_sync()
                tx = T.get_thread_binding()
                epoch = T.alloc_var(T.uint32)
                epoch = T.call_extern(
                    "roce_ld_relaxed_gpu_u32", T.address_of(counters[0]), dtype=T.uint32
                )
                seq = T.alloc_var(T.uint32)
                slot = T.alloc_var(T.int32)
                send_slot = T.alloc_var(T.int32)
                index = T.alloc_var(T.int32)
                index = bx * threads + tx
                stride = T.alloc_var(T.int32)
                stride = grid_x * threads
                stage_offset = T.alloc_var(T.int32)
                cur_packs = T.alloc_var(T.int32)
                cur_total_src = T.alloc_var(T.int32)
                cur_valid_out = T.alloc_var(T.int32)
                count = T.alloc_var(T.int32)
                rang = T.alloc_var(T.uint32)

                for s in T.serial(num_stages):
                    seq = epoch + T.uint32(1) + T.cast(s, T.uint32)
                    slot = T.cast(seq & T.uint32(slots - 1), T.int32)
                    send_slot = send_off + slot * slot_bytes
                    stage_offset = s * stage_packs
                    cur_packs = T.min(stage_packs, chunk_packs - stage_offset)
                    cur_total_src = T.max(0, total_src_packs - stage_offset)
                    cur_valid_out = T.min(cur_packs, T.max(0, valid_out_packs - stage_offset))
                    count = T.max(0, (cur_packs - index + stride - 1) // stride)

                    # 1. stage each peer's chunk into its slice of the pinned send slot
                    for i in T.serial(count):
                        T.call_extern(
                            "roce_stage_exchange_pack",
                            T.address_of(inp[stage_offset * pack_words]),
                            T.call_extern(
                                "roce_ptr",
                                region_base + T.cast(send_slot, T.int64),
                                dtype="handle",
                            ),
                            index + i * stride,
                            cur_packs,
                            src_peer_packs,
                            dst_peer_packs,
                            cur_total_src,
                            cur_valid_out,
                            copy_self,
                            T.address_of(out[stage_offset * pack_words]),
                            dtype="handle",
                        )
                    T.sync_threads()
                    # 2. the last block to finish staging rings the proxy doorbell in exchange mode
                    if tx == 0:
                        rang = T.call_extern(
                            "roce_doorbell_exchange",
                            T.address_of(counters[stage_index]),
                            T.cast(grid_x, T.uint32),
                            T.call_extern(
                                "roce_ptr",
                                region_base + T.cast(ctrl_off, T.int64),
                                dtype="handle",
                            ),
                            T.cast(cur_packs * PACK_BYTES, T.uint32),
                            seq,
                            dtype=T.uint32,
                        )
                        if rang != T.uint32(0):
                            T.call_extern(
                                "roce_st_release_gpu_u32",
                                T.address_of(counters[rung_index]),
                                seq,
                                dtype="handle",
                            )
                    # PDL: after the last stage's doorbell let dependents launch (they read out
                    # only after their own pdl_sync, which waits for this whole grid)
                    if s == num_stages - 1:
                        T.pdl_trigger()
                    # 3. block 0 waits for every peer's payload-stripe flags, the other blocks for block 0
                    T.call_extern(
                        "roce_wait_peers",
                        bx,
                        tx,
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(flag_off, T.int64),
                            dtype="handle",
                        ),
                        seq,
                        T.call_extern(
                            "roce_ptr",
                            region_base + T.cast(ctrl_off, T.int64),
                            dtype="handle",
                        ),
                        T.address_of(counters[rung_index]),
                        T.address_of(counters[arrival_index]),
                        T.cast(cur_packs * PACK_BYTES, T.uint32),
                        dtype="handle",
                    )
                    T.sync_threads()
                    if bx == 0:
                        if tx == 0:
                            T.call_extern(
                                "roce_st_release_gpu_u32",
                                T.address_of(counters[arrival_index]),
                                seq,
                                dtype="handle",
                            )
                    # 4. copy each peer's received chunk into its slice of out
                    for i in T.serial(count):
                        T.call_extern(
                            "roce_exchange_pack",
                            T.call_extern(
                                "roce_ptr",
                                region_base + T.cast(recv_off, T.int64),
                                dtype="handle",
                            ),
                            T.cast(slot_bytes, T.int64),
                            seq,
                            index + i * stride,
                            dst_peer_packs,
                            cur_valid_out,
                            T.address_of(out[stage_offset * pack_words]),
                            dtype="handle",
                        )
                    T.sync_threads()

                # 5. the last block to finish publishes the next epoch
                T.call_extern("roce_fence_sc_gpu", dtype="handle")
                T.sync_threads()
                if tx == 0:
                    T.call_extern(
                        "roce_tail",
                        T.address_of(counters[tail_index]),
                        T.cast(grid_x, T.uint32),
                        T.address_of(counters[0]),
                        epoch + T.cast(num_stages, T.uint32),
                        dtype="handle",
                    )

        return oneshot_exchange

    return program


def _process_key(
    world_size, rank, threads, slots, flag_stride, hca_count, device_index, ring4=False
):
    return (
        int(world_size),
        int(rank),
        int(threads),
        int(slots),
        int(flag_stride),
        int(hca_count),
        int(device_index),
        bool(ring4),
    )


def is_launcher_prepared(*key) -> bool:
    """True when the launcher for ``key`` is already compiled."""
    return _process_key(*key) in _PREPARED_LAUNCHERS


@functools.cache
def get_launcher(
    world_size: int,
    rank: int,
    threads: int,
    slots: int,
    flag_stride: int,
    hca_count: int,
    device_index: int,
    ring4: bool = False,
) -> Callable[[Launch], None]:
    """Compile the launcher for the key once and return it."""
    lanes, _ = _lanes(hca_count, ring4)
    if int(threads) < int(world_size) * lanes:
        raise ValueError(
            "RoCE kernels need threads >= world_size * hca_count (one thread per stripe flag), "
            f"got threads={threads} world_size={world_size} hca_count={lanes}"
        )
    process_key = _process_key(
        world_size, rank, threads, slots, flag_stride, hca_count, device_index, ring4
    )
    cache_key = process_key[:-2] + (bool(ring4),)
    raise_if_kernel_resolution_frozen(
        "tilelang.jit", target="oneshot_exchange", cache_key=cache_key
    )
    started = time.monotonic()
    kernel = _build(world_size, rank, threads, slots, flag_stride, hca_count, ring4)()
    logger.info(
        "compiled tilelang oneshot.exchange %s in %.1f s",
        cache_key,
        time.monotonic() - started,
    )

    def run(launch: Launch) -> None:
        """Launch the compiled kernel on the current stream (bound through the tensor arguments)."""
        chunk_packs = int(launch.size_packs)
        src_stride = (
            int(launch.src_peer_packs) if launch.src_peer_packs else chunk_packs
        )
        dst_stride = (
            int(launch.dst_peer_packs) if launch.dst_peer_packs else chunk_packs
        )
        total_src = (
            int(launch.total_src_packs)
            if launch.total_src_packs
            else int(world_size) * src_stride
        )
        valid_out = (
            int(launch.valid_out_packs)
            if launch.valid_out_packs >= 0
            else chunk_packs
        )
        num_stages = int(launch.num_stages) if launch.num_stages > 0 else 1
        stage_packs = int(launch.stage_packs) if launch.stage_packs > 0 else chunk_packs
        kernel(
            launch.input,
            launch.output,
            launch.counters,
            int(launch.region.data_ptr()),
            chunk_packs,
            int(launch.nbytes),
            src_stride,
            dst_stride,
            total_src,
            valid_out,
            int(launch.copy_self),
            int(launch.recv_off),
            int(launch.flag_off),
            int(launch.send_off),
            int(launch.ctrl_off),
            int(launch.slot_bytes),
            int(launch.stage_index),
            int(launch.tail_index),
            int(launch.rung_index),
            int(launch.arrival_index),
            int(launch.grid_x),
            num_stages,
            stage_packs,
        )

    _PREPARED_LAUNCHERS.add(process_key)
    return run


launcher = get_launcher

__all__ = ["PACK_BYTES", "get_launcher", "is_launcher_prepared"]
