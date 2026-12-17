"""4-node (or 2..8-node) GPU verification and wire-speed benchmark for DirectMesh.

Tests:
  1. 100-iter random-payload bit-exact AllGather (single-seg & multi-seg up to 4 segs)
     matching torch.distributed.all_gather bit-for-bit.
  2. 100-iter random-payload bit-exact AllToAll exchange (direct slab fast path and
     arbitrary device tensor chunked path) matching torch.distributed.all_to_all_single.
  3. Zero-SM concurrent compute overlap: measures GEMM latency alone vs GEMM running
     concurrently with DirectMesh AllGather (21.4 MB) and AllToAll (10.4 MB/peer).
  4. Wire-speed latency & bandwidth on exact DS4.1 prefill shapes:
     - SWA records + scales: (4048, 528) u8 = 2.14 MB/rank
     - x_q + scales + routes: (4048, 5120) u8 + (4048, 160) u8 + (4048, 6) i32/f32
     - Banded MoE exchange (B=4): 10.36 MB/peer
     - Full MoE exchange (B=1): 41.45 MB/peer
  5. Idle futex wakeup verification: sleeps 2 s with SPARKNET_ROCE_HOST_WAKE=1 and
     checks voluntary context switches of sparknet-mesh / sparknet-relay threads.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from sparknet.oneshot import DirectMesh
from sparknet.oneshot._proxy import set_host_wake


def _thread_voluntary_ctxt_switches(substr: str) -> dict[str, int]:
    out: dict[str, int] = {}
    task_dir = Path("/proc/self/task")
    if not task_dir.is_dir():
        return out
    for tid in task_dir.iterdir():
        try:
            comm = (tid / "comm").read_text().strip()
            if substr in comm:
                for line in (tid / "status").read_text().splitlines():
                    if line.startswith("voluntary_ctxt_switches:"):
                        out[f"{comm}:{tid.name}"] = int(line.split(":")[1].strip())
        except OSError:
            pass
    return out


def _bench_ms(fn, iters: int = 30, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) * 1e3 / iters


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    set_host_wake(True)
    mesh = DirectMesh(
        dist.group.WORLD,
        slab_bytes=768 * 1024 * 1024,
        timeout_ms=10_000,
        device=device,
    )
    if rank == 0:
        print(
            f"[DirectMesh] world={world} ring4={mesh.ring4} n_stripes={mesh.n_stripes} "
            f"slab={mesh.slab_bytes // (1024*1024)} MiB",
            flush=True,
        )

    # 1. Bit-exact AllGather (multi-segment, 100 iterations, varied shapes including unaligned/small)
    gen = torch.Generator(device=device)
    gen.manual_seed(1234 + rank)
    for it in range(100):
        rows = [1, 7, 17, 64, 512, 4048][it % 6]
        a = torch.randint(0, 256, (rows, 128), dtype=torch.uint8, device=device, generator=gen)
        b = torch.randint(0, 256, (rows, 37), dtype=torch.uint8, device=device, generator=gen)
        c = torch.randint(-1000, 1000, (rows, 6), dtype=torch.int32, device=device, generator=gen)
        (ga, gb, gc), wait = mesh.allgather_many_async((a, b, c))
        wait()
        torch.cuda.synchronize()

        ref_a = [torch.empty_like(a.cpu()) for _ in range(world)]
        ref_b = [torch.empty_like(b.cpu()) for _ in range(world)]
        ref_c = [torch.empty_like(c.cpu()) for _ in range(world)]
        dist.all_gather(ref_a, a.cpu())
        dist.all_gather(ref_b, b.cpu())
        dist.all_gather(ref_c, c.cpu())
        assert torch.equal(ga.cpu(), torch.cat(ref_a, dim=0)), f"AG-a mismatch iter {it}"
        assert torch.equal(gb.cpu(), torch.cat(ref_b, dim=0)), f"AG-b mismatch iter {it}"
        assert torch.equal(gc.cpu(), torch.cat(ref_c, dim=0)), f"AG-c mismatch iter {it}"
    if rank == 0:
        print("PASS: 100-iter multi-seg AllGather bit-exact", flush=True)

    # 2. Bit-exact AllToAll exchange (slab fast path + arbitrary device tensor path)
    for it in range(100):
        rows = [1, 13, 128, 1024, 4048][it % 5]
        cols = [64, 1280][it % 2]
        send = torch.randint(
            0, 256, (world, rows, cols), dtype=torch.uint8, device=device, generator=gen
        )
        recv = torch.empty_like(send)
        mesh.exchange_into(send, recv, copy_self=True)
        torch.cuda.synchronize()

        ref_recv = torch.empty_like(send.cpu())
        dist.all_to_all_single(ref_recv, send.cpu())
        assert torch.equal(recv.cpu(), ref_recv), f"A2A device mismatch iter {it}"

        # Fast-path zero-copy inside slab
        peer_bytes = rows * cols
        s_off = mesh.exchange_arena_base
        r_off = s_off + ((world * peer_bytes + 4095) & ~4095)
        s_slab = mesh.view(s_off, (world, rows, cols), torch.uint8)
        r_slab = mesh.view(r_off, (world, rows, cols), torch.uint8)
        s_slab.copy_(send)
        r_slab[rank].copy_(send[rank])
        wait = mesh.exchange_async(s_off, r_off, peer_bytes, peer_bytes)
        wait()
        torch.cuda.synchronize()
        assert torch.equal(r_slab.cpu(), ref_recv), f"A2A slab mismatch iter {it}"
    if rank == 0:
        print("PASS: 100-iter AllToAll (device + zero-copy slab) bit-exact", flush=True)

    # 2b. Bit-exact ReduceScatter, AllReduce, and Broadcast (rank-order FP32)
    for rows in (16, 1024):
        src = torch.randn((world * rows, 512), dtype=torch.bfloat16, device=device, generator=gen)
        dst_rs = torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
        mesh.reduce_scatter_into(dst_rs, src, dim=0)
        torch.cuda.synchronize()
        all_src = [torch.empty_like(src.cpu()) for _ in range(world)]
        dist.all_gather(all_src, src.cpu())
        ref_rs = torch.zeros((rows, 512), dtype=torch.float32)
        for p in range(world):
            ref_rs += all_src[p][rank * rows : (rank + 1) * rows].float()
        assert torch.equal(dst_rs.cpu().view(torch.int16), ref_rs.to(torch.bfloat16).view(torch.int16))

        ar_t = src.clone()
        mesh.all_reduce_into(ar_t)
        torch.cuda.synchronize()
        ref_ar = torch.zeros_like(src.cpu(), dtype=torch.float32)
        for p in range(world):
            ref_ar += all_src[p].float()
        assert torch.equal(ar_t.cpu().view(torch.int16), ref_ar.to(torch.bfloat16).view(torch.int16))

        bc_t = src.clone()
        mesh.broadcast_into(bc_t, src=world - 1)
        torch.cuda.synchronize()
        assert torch.equal(bc_t.cpu().view(torch.int16), all_src[world - 1].view(torch.int16))
    if rank == 0:
        print("PASS: ReduceScatter, AllReduce, and Broadcast bit-exact (rank-order FP32)", flush=True)

    # 3. Wire-speed latency & bandwidth on DS4.1 shapes
    swa = torch.empty((4048, 528), dtype=torch.uint8, device=device)
    xq_v = torch.empty((4048, 5120), dtype=torch.uint8, device=device)
    xq_s = torch.empty((4048, 160), dtype=torch.uint8, device=device)
    rt_i = torch.empty((4048, 6), dtype=torch.int32, device=device)
    rt_w = torch.empty((4048, 6), dtype=torch.float32, device=device)

    def run_ag_swa():
        _, w = mesh.allgather_many_async((swa,))
        w()

    def run_ag_xq():
        _, w = mesh.allgather_many_async((xq_v, xq_s, rt_i, rt_w))
        w()

    # Zero-copy slab AllGather (no staging copy)
    xq_tot = 4048 * 5120
    ag_off = 0

    def run_ag_xq_zc():
        w = mesh.allgather_async(((ag_off, ag_off, xq_tot, xq_tot),))
        w()

    # Banded (10.36 MB/peer) and full (41.45 MB/peer) zero-copy slab exchange
    b4_peer = 4048 * 1280 * 2
    b4_s = mesh.exchange_arena_base
    b4_r = b4_s + ((world * b4_peer + 4095) & ~4095)

    def run_ex_b4():
        w = mesh.exchange_async(b4_s, b4_r, b4_peer, b4_peer)
        w()

    b1_peer = 4048 * 5120 * 2
    b1_s = mesh.exchange_arena_base
    b1_r = b1_s + ((world * b1_peer + 4095) & ~4095)

    def run_ex_b1():
        w = mesh.exchange_async(b1_s, b1_r, b1_peer, b1_peer)
        w()

    ms_swa = _bench_ms(run_ag_swa)
    ms_xq = _bench_ms(run_ag_xq)
    ms_xq_zc = _bench_ms(run_ag_xq_zc)
    ms_b4 = _bench_ms(run_ex_b4)
    ms_b1 = _bench_ms(run_ex_b1)

    # 4. Zero-SM concurrent compute overlap test: BF16 GEMM alone vs overlapped with DirectMesh
    A = torch.randn((4048, 5120), dtype=torch.bfloat16, device=device)
    B = torch.randn((5120, 4608), dtype=torch.bfloat16, device=device)
    C = torch.empty((4048, 4608), dtype=torch.bfloat16, device=device)
    gemm_solo_ms = _bench_ms(lambda: torch.mm(A, B, out=C))

    def run_overlap_ag():
        w = mesh.allgather_async(((ag_off, ag_off, xq_tot, xq_tot),))
        torch.mm(A, B, out=C)
        w()

    def run_overlap_ex():
        w = mesh.exchange_async(b4_s, b4_r, b4_peer, b4_peer)
        torch.mm(A, B, out=C)
        w()

    ov_ag_ms = _bench_ms(run_overlap_ag)
    ov_ex_ms = _bench_ms(run_overlap_ex)

    if rank == 0:
        print(
            f"BENCH SWA AG (2.14 MB/rank, staged):   {ms_swa:.3f} ms",
            flush=True,
        )
        print(
            f"BENCH x_q+routes AG (21.6 MB, staged): {ms_xq:.3f} ms  "
            f"(zero-copy 20.7 MB: {ms_xq_zc:.3f} ms, eff={(world-1)*xq_tot/1e9/(ms_xq_zc/1e3):.1f} GB/s)",
            flush=True,
        )
        print(
            f"BENCH B=4 exchange (10.36 MB/peer):    {ms_b4:.3f} ms  "
            f"(eff={(world-1)*b4_peer/1e9/(ms_b4/1e3):.1f} GB/s)",
            flush=True,
        )
        print(
            f"BENCH B=1 exchange (41.45 MB/peer):    {ms_b1:.3f} ms  "
            f"(eff={(world-1)*b1_peer/1e9/(ms_b1/1e3):.1f} GB/s)",
            flush=True,
        )
        print(
            f"OVERLAP GEMM solo={gemm_solo_ms:.3f} ms | "
            f"GEMM+AG(20.7MB)={ov_ag_ms:.3f} ms (delta={ov_ag_ms-gemm_solo_ms:+.3f} ms) | "
            f"GEMM+B4_EX(10.4MB/p)={ov_ex_ms:.3f} ms (delta={ov_ex_ms-gemm_solo_ms:+.3f} ms)",
            flush=True,
        )

    # 5. Idle futex wakeup verification (2 s idle with host_wake=1)
    torch.cuda.synchronize()
    dist.barrier()
    time.sleep(0.2)
    c0 = _thread_voluntary_ctxt_switches("sparknet-")
    time.sleep(2.0)
    c1 = _thread_voluntary_ctxt_switches("sparknet-")
    deltas = {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}
    if rank == 0:
        print(f"IDLE_WAKEUPS_2S: {deltas}", flush=True)
    for k, d in deltas.items():
        assert d <= 2, f"rank {rank} {k} woke {d} times while idle"

    mesh.close()
    dist.destroy_process_group()
    if rank == 0:
        print("ALL DIRECT_MESH TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
