"""one-shot adapter for vLLM's CUDA device communicator (multi-node DGX Spark TP).

A thin shim: capability voting, construction, preparation and size gating live
here; the protocol lives in ``sparknet.oneshot``. It replaces the
``B12xRoceAllReduce`` class of the Local Inference Lab vLLM fork one for one
(same constructor keywords, same methods), and keeps the fail-stop policy of
that fork's explicit-collective-policy patch:

- Every rank parses the size limits and checks the API version before the
  vote; the parsed limits are exchanged and must be identical, and the
  runtime itself refuses ranks whose ABI, HCA count, slot geometry, spin
  limit or launch geometry differ. Any rank that cannot take part aborts
  initialization on every rank. Explicit multi-node selection is a policy,
  not a request to try other backends on failure.
- Dispatch is rank-invariant: eligibility depends on dtype, shape, contiguity
  and size, never on pointer values, so all ranks route the same collective.
- Failures are fail-stop, never a fallback: a wait that times out freezes the
  runtime, later launches do nothing, and ``check_health`` (called by the
  worker after each step's host synchronization) raises so the step's output
  never leaves the worker. Peers starve on the stalled rank and raise too.
- The runtime orders collectives across streams with an event and requires a
  single stream inside a CUDA graph capture, which is how vLLM captures.

The adapter prepares the launchers at construction (all ranks construct
together, before any graph capture), so no JIT happens inside a serving step.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

REQUIRED_API_VERSION = 3
ENV_ALLREDUCE_LIMIT = ("SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES",)
ENV_ALLGATHER_LIMIT = ("SPARKNET_ROCE_ALLGATHER_MAX_BYTES",)


def parse_byte_size(value: str) -> int:
    """``2MB`` or ``2097152``; KB/MB/GB are binary units, as vLLM parses them."""
    match = re.fullmatch(r"\s*([1-9][0-9]*)\s*(B|KB|MB|GB)?\s*", str(value), re.I)
    if not match:
        raise ValueError(f"invalid byte size {value!r}")
    unit = (match[2] or "B").upper()
    return int(match[1]) * {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}[unit]


def _env(names: Sequence[str], default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


class SparknetOneShotAllReduce:
    """Route eligible tensor-parallel all-reduces and all-gathers to ``sparknet.oneshot``."""

    backend_name = "SPARKNET_ONESHOT"

    def __init__(
        self,
        group: ProcessGroup,
        device_group: ProcessGroup | None,
        device: torch.device,
        *,
        global_ranks: Sequence[int] | None = None,
        nccl_available: bool = True,
        in_the_same_node: Sequence[bool] | None = None,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device_group = device_group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self._runtime = None
        self.direct_mesh = None
        self._announced = False
        self._announced_gather = False
        self._announced_reduce_scatter = False
        self._announced_exchange = False
        self._announced_a2a = False
        self.global_ranks = tuple(int(r) for r in (global_ranks if global_ranks is not None else range(self.world_size)))
        if len(self.global_ranks) != self.world_size:
            raise ValueError("RoCE global ranks must match the process group")
        if device_group is None:
            raise RuntimeError("the one-shot adapter requires a CUDA process group.")
        if in_the_same_node is not None and all(in_the_same_node):
            logger.info("one-shot collectives skipped: group is single-node.")
            return

        mesh_mb_raw = os.environ.get("SPARKNET_ROCE_DIRECT_MESH_MB", "0").strip()
        mesh_mb = int(mesh_mb_raw) if mesh_mb_raw else 0
        # Vote before the collective constructor so a rank that cannot take
        # part fails initialization on every rank instead of leaving peers in
        # the runtime's setup exchange. The parsed limits travel with the vote.
        reason, limits = self._local_capability()
        if not nccl_available and mesh_mb <= 0:
            reason = "one-shot policy requires an available NCCL communicator or DirectMesh"
        verdict = self._exchange_vote(reason, limits)
        if verdict is not None:
            raise RuntimeError(f"one-shot policy unavailable: {verdict}")
        max_size, max_gather = limits

        from sparknet import oneshot

        # Default to a dedicated fast performance core on heterogeneous hosts
        # (GB10 Cortex-X925 vs. Cortex-A725) when no explicit policy was set.
        if "SPARKNET_ROCE_PROXY_CPU" not in os.environ:
            os.environ["SPARKNET_ROCE_PROXY_CPU"] = "fast"

        try:
            # Exchange setup over the CPU (gloo) group: using the torch NCCL
            # group would create a torch NCCL communicator that vLLM otherwise
            # never needs, costing about 3.4 GB of unified memory per rank.
            self._runtime = oneshot.AllReduce.from_exchange_group(
                exchange_group=group, device=device, max_size=max_size, max_gather_bytes=max_gather,
            )
            self._runtime.prepare((torch.float16, torch.bfloat16, torch.float32), padded_gather=True)
            if mesh_mb > 0 and 2 <= self.world_size <= 8:
                self.direct_mesh = oneshot.DirectMesh(
                    group=group,
                    slab_bytes=mesh_mb * 1024 * 1024,
                    timeout_ms=self._runtime.timeout_ms,
                    device=device,
                )
        except Exception as exc:  # noqa: BLE001 - the runtime already coordinated ranks
            if self.direct_mesh is not None:
                self.direct_mesh.close()
                self.direct_mesh = None
            raise RuntimeError("one-shot policy initialization failed") from exc
        self.disabled = False
        if self.rank == 0:
            logger.info(
                "Using one-shot RoCE collectives: world=%d, topology=%s, hcas=%s, "
                "all-reduce dispatch <=%d bytes, registered all-reduce capacity=%d bytes, "
                "all-gather input shard <=%d bytes, direct_mesh=%d MiB. Backend failures are fatal.",
                self.world_size, self._runtime.topology, ",".join(self._runtime.hca_names),
                self.all_reduce_max_bytes, self.all_reduce_capacity_bytes, self.all_gather_max_bytes,
                mesh_mb if self.direct_mesh is not None else 0,
            )

    def _local_capability(self) -> tuple[str | None, tuple[int, int] | None]:
        try:
            from sparknet import oneshot
        except ImportError as exc:  # missing package or a broken native build
            return f"sparknet.oneshot is not importable: {exc}", None
        api = getattr(oneshot, "API_VERSION", None)
        if api != REQUIRED_API_VERSION:
            return f"sparknet.oneshot API version {api}, adapter needs {REQUIRED_API_VERSION}", None
        if not oneshot.is_supported(self.device):
            return "needs an integrated GPU with an active RDMA device", None
        try:
            limits = (parse_byte_size(_env(ENV_ALLREDUCE_LIMIT, "2MB")), parse_byte_size(_env(ENV_ALLGATHER_LIMIT, "4MB")))
        except Exception as exc:  # noqa: BLE001 - reported through the vote
            return f"invalid one-shot size limit: {exc}", None
        return None, limits

    def _exchange_vote(self, reason: str | None, limits: tuple[int, int] | None) -> str | None:
        votes: list[tuple[str | None, tuple[int, int] | None]] = [(None, None)] * self.world_size
        dist.all_gather_object(votes, (reason, limits), group=self.group)
        failures = [f"rank {i}: {r}" for i, (r, _) in enumerate(votes) if r]
        if failures:
            return "; ".join(failures)
        reference = votes[0][1]
        differing = [f"rank {i}: {lim}" for i, (_, lim) in enumerate(votes) if lim != reference]
        if differing:
            return f"size limits differ across ranks (rank 0: {reference}; " + "; ".join(differing) + ")"
        return None

    # -- policy surface ----------------------------------------------------------

    @property
    def all_reduce_max_bytes(self) -> int:
        """The largest message ``should_custom_ar`` accepts; 0 when disabled."""
        return 0 if self.disabled else int(self._runtime.dispatch_max_bytes)

    @property
    def all_reduce_capacity_bytes(self) -> int:
        """Registered/primed capacity, independent of the dispatch cutoff."""
        return 0 if self.disabled else int(self._runtime.max_size)

    @property
    def all_gather_max_bytes(self) -> int:
        """Largest eligible input shard, not the gathered output size."""
        return 0 if self.disabled else int(self._runtime.max_gather_bytes)

    def check_health(self) -> None:
        if not self.disabled and self._runtime is not None:
            self._runtime.check_health()
        if not self.disabled and self.direct_mesh is not None and self.direct_mesh.failed:
            raise RuntimeError(f"DirectMesh collective failed: {self.direct_mesh.error()}")

    def failure(self) -> str | None:
        """The runtime's failure report, or None. After a CUDA error, it says
        whether a collective stopped the GPU and which peer it waited for."""
        if self.disabled or self._runtime is None:
            return None
        err = self._runtime.failure()
        if err is not None:
            return err
        if self.direct_mesh is not None and self.direct_mesh.failed:
            return f"DirectMesh: {self.direct_mesh.error()}"
        return None

    def _can_use_direct_mesh(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and self.direct_mesh is not None
            and not self.direct_mesh.failed
            and inp.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        )

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if self._runtime.should_allreduce(inp):
            return True
        return self._can_use_direct_mesh(inp)

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        if self.disabled:
            return None
        if self._runtime.should_allreduce(inp):
            if not self._announced:
                self._announced = True
                log = logger.info if self.rank == 0 else logger.debug
                log("one-shot all-reduce is live: first routed all-reduce is %d bytes (%s); dispatch limit=%d bytes, registered capacity=%d bytes.",
                    inp.numel() * inp.element_size(), str(inp.dtype).replace("torch.", ""),
                    self.all_reduce_max_bytes, self.all_reduce_capacity_bytes)
            return self._runtime.all_reduce(inp)
        if self._can_use_direct_mesh(inp):
            out = inp.clone()
            self.direct_mesh.all_reduce_into(out)
            return out
        return None

    def _max_collective_bytes(self) -> int:
        val = os.environ.get("SPARKNET_ROCE_MAX_COLLECTIVE_BYTES")
        if val is not None:
            return parse_byte_size(val)
        return 64 * 1024 * 1024

    def should_all_gather(self, inp: torch.Tensor, dim: int) -> bool:
        if self.disabled:
            return False
        sliced = os.environ.get("SPARKNET_ROCE_SLICED_ALLGATHER", "1") != "0"
        if (
            self.world_size * inp.numel() * inp.element_size() <= self._max_collective_bytes()
            and self._runtime.should_all_gather(inp, dim, sliced=sliced)
        ):
            return True
        return self._can_use_direct_mesh(inp)

    def all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor:
        sliced = os.environ.get("SPARKNET_ROCE_SLICED_ALLGATHER", "1") != "0"
        if (
            self.world_size * inp.numel() * inp.element_size() <= self._max_collective_bytes()
            and self._runtime.should_all_gather(inp, dim, sliced=sliced)
        ):
            if not self._announced_gather:
                self._announced_gather = True
                log = logger.info if self.rank == 0 else logger.debug
                log("one-shot all-gather is live: first routed shard is %s %s along dim %d; input shard dispatch limit=%d bytes.",
                    tuple(inp.shape), str(inp.dtype).replace("torch.", ""), dim, self.all_gather_max_bytes)
            return self._runtime.all_gather(inp, dim=dim, sliced=sliced)
        assert self.direct_mesh is not None
        d = dim if dim >= 0 else inp.ndim + dim
        if d == 0:
            out = torch.empty((self.world_size * inp.shape[0], *inp.shape[1:]), dtype=inp.dtype, device=inp.device)
            self.direct_mesh.all_gather_into(out, inp)
            return out
        inp_m = inp.movedim(d, 0).contiguous()
        out_m = torch.empty((self.world_size * inp_m.shape[0], *inp_m.shape[1:]), dtype=inp.dtype, device=inp.device)
        self.direct_mesh.all_gather_into(out_m, inp_m)
        return out_m.movedim(0, d).contiguous()

    def should_reduce_scatter(self, inp: torch.Tensor, dim: int = 0) -> bool:
        if self.disabled:
            return False
        if (
            inp.numel() * inp.element_size() <= self._max_collective_bytes()
            and self._runtime.should_reduce_scatter(inp, dim=dim)
        ):
            return True
        return self._can_use_direct_mesh(inp) and inp.shape[dim] % self.world_size == 0

    def reduce_scatter(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if (
            inp.numel() * inp.element_size() <= self._max_collective_bytes()
            and self._runtime.should_reduce_scatter(inp, dim=dim)
        ):
            if not self._announced_reduce_scatter:
                self._announced_reduce_scatter = True
                log = logger.info if self.rank == 0 else logger.debug
                log("one-shot reduce-scatter is live: first routed input is %s %s along dim %d.",
                    tuple(inp.shape), str(inp.dtype).replace("torch.", ""), dim)
            return self._runtime.reduce_scatter(inp, dim=dim)
        assert self.direct_mesh is not None
        d = dim if dim >= 0 else inp.ndim + dim
        out_shape = list(inp.shape)
        out_shape[d] //= self.world_size
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        self.direct_mesh.reduce_scatter_into(out, inp, dim=d)
        return out

    def should_exchange(self, chunks: torch.Tensor, parts: torch.Tensor | None = None) -> bool:
        if self.disabled:
            return False
        if (
            chunks.numel() * chunks.element_size() <= self._max_collective_bytes()
            and self._runtime.should_exchange(chunks, parts)
        ):
            return True
        return self._can_use_direct_mesh(chunks) and chunks.shape[0] == self.world_size

    def exchange_into(self, chunks: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
        if (
            chunks.numel() * chunks.element_size() <= self._max_collective_bytes()
            and self._runtime.should_exchange(chunks, parts)
        ):
            if not self._announced_exchange:
                self._announced_exchange = True
                log = logger.info if self.rank == 0 else logger.debug
                log("one-shot exchange is live: first routed tensor is %s %s.",
                    tuple(chunks.shape), str(chunks.dtype).replace("torch.", ""))
            return self._runtime.exchange(chunks, out=parts)
        assert self.direct_mesh is not None
        self.direct_mesh.exchange_into(chunks, parts, copy_self=False)
        return parts

    def should_all_to_all_rows(self, inp: torch.Tensor, rows: int) -> bool:
        if self.disabled:
            return False
        if (
            inp.numel() * inp.element_size() <= self._max_collective_bytes()
            and self._runtime.should_all_to_all_rows(inp, rows)
        ):
            return True
        return (
            self._can_use_direct_mesh(inp)
            and rows > 0
            and 0 < inp.shape[0] <= self.world_size * rows
        )

    def all_to_all_rows(self, inp: torch.Tensor, rows: int) -> torch.Tensor:
        if (
            inp.numel() * inp.element_size() <= self._max_collective_bytes()
            and self._runtime.should_all_to_all_rows(inp, rows)
        ):
            if not self._announced_a2a:
                self._announced_a2a = True
                log = logger.info if self.rank == 0 else logger.debug
                log("one-shot all-to-all rows is live: first routed tensor is %s %s (rows=%d).",
                    tuple(inp.shape), str(inp.dtype).replace("torch.", ""), rows)
            return self._runtime.all_to_all_rows(inp, rows)
        assert self.direct_mesh is not None
        padded_rows = self.world_size * rows
        tail = inp.shape[1:]
        if inp.shape[0] == padded_rows and inp.is_contiguous():
            send = inp.view(self.world_size, rows, *tail)
        else:
            send = torch.empty((self.world_size, rows, *tail), dtype=inp.dtype, device=inp.device)
            flat = send.view(padded_rows, *tail)
            flat[: inp.shape[0]].copy_(inp)
            if inp.shape[0] < padded_rows:
                flat[inp.shape[0] :].zero_()
        recv = torch.empty_like(send)
        self.direct_mesh.exchange_into(send, recv, copy_self=True)
        return recv

    def should_broadcast(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if inp.is_contiguous():
            flat = inp.view(-1)
            sliced = os.environ.get("SPARKNET_ROCE_SLICED_ALLGATHER", "1") != "0"
            if (
                self.world_size * flat.numel() * flat.element_size() <= self._max_collective_bytes()
                and self._runtime.should_all_gather(flat, 0, sliced=sliced)
            ):
                return True
        return self._can_use_direct_mesh(inp)

    def broadcast(self, inp: torch.Tensor, src: int = 0) -> torch.Tensor:
        if inp.is_contiguous():
            flat = inp.view(-1)
            sliced = os.environ.get("SPARKNET_ROCE_SLICED_ALLGATHER", "1") != "0"
            if (
                self.world_size * flat.numel() * flat.element_size() <= self._max_collective_bytes()
                and self._runtime.should_all_gather(flat, 0, sliced=sliced)
            ):
                gathered = self._runtime.all_gather(flat, dim=0, sliced=sliced)
                if self.rank != src:
                    flat.copy_(gathered.view(self.world_size, -1)[src])
                return inp
        assert self.direct_mesh is not None
        self.direct_mesh.broadcast_into(inp, src=src)
        return inp

    def supports_fused_add_rms_norm(self) -> bool:
        return False

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        if self.disabled:
            yield
            return
        with self._runtime.capture(stream=stream):
            yield

    def close(self) -> None:
        if self.direct_mesh is not None:
            self.direct_mesh.close()
            self.direct_mesh = None
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self.disabled = True


__all__ = ["REQUIRED_API_VERSION", "SparknetOneShotAllReduce", "parse_byte_size"]
