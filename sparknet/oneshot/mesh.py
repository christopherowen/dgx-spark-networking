"""Zero-SM Direct-MR 4-node RoCE mesh collectives (``DirectMesh``).

Allocates a single GPU-visible mapped UMA slab (``cudaHostAllocMapped``),
registers it directly with ConnectX-7 HCAs via ``roce_mesh_t``, and drives
large all-gather and all-to-all collectives from a dedicated C worker thread
synchronized with CUDA streams via ``cuStreamWriteValue64_v2`` and
``cuStreamWaitValue64_v2`` — consuming zero GPU SMs and zero host copies.
"""

from __future__ import annotations

import ctypes
import ipaddress
import os
from typing import Callable, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ._proxy import _traffic_class, load as _load_proxy_library
from .runtime import (
    DEFAULT_TIMEOUT_MS,
    ENV_TIMEOUT_MS,
    _checked_timeout_ms,
    _env_int,
    _gid_networks,
    _resolve_hca_topology,
    _subnets_from_env,
)

ROCE_MESH_MAX_SEGS = 4
ROCE_MESH_OP_ALLTOALL = 1
ROCE_MESH_OP_ALLGATHER_RING = 2


class _RoceMeshSeg(ctypes.Structure):
    _fields_ = [
        ("send_off", ctypes.c_uint64),
        ("recv_off", ctypes.c_uint64),
        ("nbytes", ctypes.c_uint64),
        ("stride", ctypes.c_uint64),
    ]


class _CudaArrayView:
    """Minimal ``__cuda_array_interface__`` wrapper for a mapped UMA slab."""

    def __init__(self, dev_ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(dev_ptr), False),
            "version": 3,
        }


_BOUND = False
_LIBCUDA: ctypes.CDLL | None = None
_LIBCUDART: ctypes.CDLL | None = None
_LIBC: ctypes.CDLL | None = None


def _bind_mesh_symbols(lib: ctypes.CDLL) -> None:
    global _BOUND
    if _BOUND:
        return
    p = ctypes.c_void_p
    sz = ctypes.c_size_t
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int

    lib.roce_mesh_abi_version.restype = i32
    lib.roce_mesh_abi_version.argtypes = []
    lib.roce_mesh_blob_bytes.restype = u64
    lib.roce_mesh_blob_bytes.argtypes = []
    lib.roce_mesh_create.restype = p
    lib.roce_mesh_create.argtypes = [
        i32,
        i32,
        i32,
        p,
        sz,
        i32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(u32),
        ctypes.POINTER(i32),
        i32,
        ctypes.POINTER(i32),
        i32,
        p,
        ctypes.c_char_p,
        sz,
    ]
    lib.roce_mesh_connect.restype = i32
    lib.roce_mesh_connect.argtypes = [p, p, sz]
    lib.roce_mesh_start.restype = i32
    lib.roce_mesh_start.argtypes = [p]
    lib.roce_mesh_stop.restype = None
    lib.roce_mesh_stop.argtypes = [p]
    lib.roce_mesh_destroy.restype = None
    lib.roce_mesh_destroy.argtypes = [p]
    lib.roce_mesh_failed.restype = i32
    lib.roce_mesh_failed.argtypes = [p]
    lib.roce_mesh_error.restype = ctypes.c_char_p
    lib.roce_mesh_error.argtypes = [p]
    lib.roce_mesh_is_ring4.restype = i32
    lib.roce_mesh_is_ring4.argtypes = [p]
    lib.roce_mesh_stat.restype = u64
    lib.roce_mesh_stat.argtypes = [p, i32]

    lib.roce_mesh_exchange_alltoall.restype = i32
    lib.roce_mesh_exchange_alltoall.argtypes = [p, sz, sz, sz, sz, sz, u64, i32]
    lib.roce_mesh_allgather_ring.restype = i32
    lib.roce_mesh_allgather_ring.argtypes = [
        p,
        ctypes.POINTER(_RoceMeshSeg),
        i32,
        sz,
        u64,
        i32,
    ]

    lib.roce_mesh_worker_ctrl_bytes.restype = sz
    lib.roce_mesh_worker_ctrl_bytes.argtypes = []
    lib.roce_mesh_worker_doorbell_off.restype = sz
    lib.roce_mesh_worker_doorbell_off.argtypes = [sz, u32]
    lib.roce_mesh_worker_done_off.restype = sz
    lib.roce_mesh_worker_done_off.argtypes = [sz, u32]
    lib.roce_mesh_worker_start.restype = i32
    lib.roce_mesh_worker_start.argtypes = [p, sz, i32]
    lib.roce_mesh_worker_stop.restype = None
    lib.roce_mesh_worker_stop.argtypes = [p]
    lib.roce_mesh_worker_active.restype = i32
    lib.roce_mesh_worker_active.argtypes = [p]
    lib.roce_mesh_worker_enqueue.restype = i32
    lib.roce_mesh_worker_enqueue.argtypes = [
        p,
        i32,
        ctypes.POINTER(_RoceMeshSeg),
        i32,
        ctypes.POINTER(u32),
        ctypes.POINTER(u64),
    ]
    _BOUND = True


def _load_cuda_libs() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    global _LIBCUDA, _LIBCUDART
    if _LIBCUDA is None:
        libcuda = ctypes.CDLL("libcuda.so.1")
        libcuda.cuStreamWriteValue64_v2.restype = ctypes.c_int
        libcuda.cuStreamWriteValue64_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint,
        ]
        libcuda.cuStreamWaitValue64_v2.restype = ctypes.c_int
        libcuda.cuStreamWaitValue64_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint,
        ]
        _LIBCUDA = libcuda
    if _LIBCUDART is None:
        libcudart = ctypes.CDLL("libcudart.so")
        libcudart.cudaHostAlloc.restype = ctypes.c_int
        libcudart.cudaHostAlloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        libcudart.cudaHostGetDevicePointer.restype = ctypes.c_int
        libcudart.cudaHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        libcudart.cudaFreeHost.restype = ctypes.c_int
        libcudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
        libcudart.cudaHostRegister.restype = ctypes.c_int
        libcudart.cudaHostRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        libcudart.cudaHostUnregister.restype = ctypes.c_int
        libcudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        _LIBCUDART = libcudart
    return _LIBCUDA, _LIBCUDART


def _load_libc() -> ctypes.CDLL | None:
    global _LIBC
    if _LIBC is None:
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.mmap.restype = ctypes.c_void_p
            libc.mmap.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_long,
            ]
            libc.munmap.restype = ctypes.c_int
            libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.memset.restype = ctypes.c_void_p
            libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            _LIBC = libc
        except OSError:
            return None
    return _LIBC


def _resolve_mesh_timeout_ms(timeout_ms: int | None) -> int:
    """Resolve ``DirectMesh``'s wait timeout from an explicit argument or ``SPARKNET_ROCE_TIMEOUT_MS``."""
    if timeout_ms is None:
        return _checked_timeout_ms(_env_int(*ENV_TIMEOUT_MS, default=DEFAULT_TIMEOUT_MS))
    return _checked_timeout_ms(timeout_ms)


class DirectMesh:
    """Zero-SM Direct-MR 4-node RoCE collective runtime on a GPU-visible UMA slab."""

    def __init__(
        self,
        group: ProcessGroup,
        *,
        slab_bytes: int = 256 * 1024 * 1024,
        timeout_ms: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if not 2 <= self.world_size <= 8:
            raise ValueError(
                f"DirectMesh requires 2 <= world_size <= 8, got {self.world_size}"
            )

        self._lib = _load_proxy_library()
        _bind_mesh_symbols(self._lib)
        self._libcuda, self._libcudart = _load_cuda_libs()

        self.device = device or torch.device("cuda", torch.cuda.current_device())
        ctrl_bytes = int(self._lib.roce_mesh_worker_ctrl_bytes())
        total_bytes = ((int(slab_bytes) + ctrl_bytes + 65535) // 65536) * 65536
        self.usable_bytes = total_bytes - ctrl_bytes
        self.slab_bytes = total_bytes
        self._ctrl_off = self.usable_bytes
        self._timeout_ms = _resolve_mesh_timeout_ms(timeout_ms)
        self._mesh = None
        self._host_ptr = ctypes.c_void_p(0)
        self._dev_ptr = ctypes.c_uint64(0)
        self._mmap_bytes = 0
        self._libc = _load_libc()

        # Resolve fabric configuration identically to RoceAllReduce.
        topo = os.environ.get("SPARKNET_ROCE_TOPOLOGY", "").strip().lower()
        if not topo:
            topo = "direct"
        env_hcas = os.environ.get("SPARKNET_ROCE_HCA", "").strip()
        explicit_hcas = tuple(h.strip() for h in env_hcas.split(",") if h.strip()) if env_hcas else None
        hca_names, peer_routes, n_stripes = _resolve_hca_topology(
            world_size=self.world_size,
            rank=self.rank,
            hca_names=explicit_hcas,
            peer_hca_names=None,
            topology=topo,
        )
        ring4 = 1 if topo == "ring4" else 0
        hca_index = {name: i for i, name in enumerate(hca_names)}
        peer_indices = []
        for p in range(self.world_size):
            route = peer_routes[p]
            if not route:
                peer_indices.append(tuple(-1 for _ in range(n_stripes)))
            else:
                peer_indices.append(
                    tuple(
                        hca_index[route[i]] if i < len(route) else -1
                        for i in range(n_stripes)
                    )
                )

        subnets = _subnets_from_env()
        gid_nets = _gid_networks(hca_names, subnets)
        self.ring4 = bool(ring4)
        self.n_stripes = n_stripes

        # Allocate GPU-visible mapped UMA slab. Prefer anonymous mmap +
        # cudaHostRegister(cudaHostRegisterMapped): on coherent UMA platforms
        # (GB10 NVLink-C2C), cudaHostAllocMapped bypasses GPU L2 cache (2-3.5x
        # slower compute reads), whereas mmap + cudaHostRegister preserves full
        # GPU L2 caching while remaining hardware-coherent with ConnectX-7 RDMA.
        with torch.cuda.device(self.device):
            registered = False
            if self._libc is not None:
                # PROT_READ | PROT_WRITE = 3, MAP_PRIVATE | MAP_ANONYMOUS = 0x22
                addr = self._libc.mmap(None, total_bytes, 3, 0x22, -1, 0)
                if addr and addr != ctypes.c_void_p(-1).value:
                    self._libc.memset(ctypes.c_void_p(addr), 0, total_bytes)
                    rc = self._libcudart.cudaHostRegister(
                        ctypes.c_void_p(addr),
                        ctypes.c_size_t(total_bytes),
                        ctypes.c_uint(2),
                    )
                    if rc == 0:
                        self._host_ptr = ctypes.c_void_p(addr)
                        self._mmap_bytes = total_bytes
                        registered = True
                    else:
                        self._libc.munmap(ctypes.c_void_p(addr), total_bytes)
            if not registered:
                rc = self._libcudart.cudaHostAlloc(
                    ctypes.byref(self._host_ptr),
                    ctypes.c_size_t(total_bytes),
                    ctypes.c_uint(2),
                )
                if rc != 0:
                    raise RuntimeError(f"cudaHostAlloc({total_bytes} B) failed: {rc}")
            rc = self._libcudart.cudaHostGetDevicePointer(
                ctypes.byref(self._dev_ptr), self._host_ptr, ctypes.c_uint(0)
            )
            if rc != 0:
                if self._mmap_bytes:
                    self._libcudart.cudaHostUnregister(self._host_ptr)
                    assert self._libc is not None
                    self._libc.munmap(self._host_ptr, self._mmap_bytes)
                    self._mmap_bytes = 0
                else:
                    self._libcudart.cudaFreeHost(self._host_ptr)
                self._host_ptr = ctypes.c_void_p(0)
                raise RuntimeError(f"cudaHostGetDevicePointer failed: {rc}")
            self.slab_tensor = torch.as_tensor(
                _CudaArrayView(self._dev_ptr.value, self.usable_bytes),
                device=self.device,
            )

        blob_bytes = int(self._lib.roce_mesh_blob_bytes())
        local_blob = ctypes.create_string_buffer(blob_bytes)
        err = ctypes.create_string_buffer(512)
        c_names = (ctypes.c_char_p * len(hca_names))(*[n.encode() for n in hca_names])
        c_nets = (ctypes.c_uint32 * len(hca_names))(
            *[int(n.network_address) for n in gid_nets]
        )
        c_pref = (ctypes.c_int * len(hca_names))(*[n.prefixlen for n in gid_nets])
        flat_routes = [idx for row in peer_indices for idx in row]
        c_routes = (ctypes.c_int * len(flat_routes))(*flat_routes)

        mesh = self._lib.roce_mesh_create(
            self.rank,
            self.world_size,
            ring4,
            self._host_ptr,
            ctypes.c_size_t(total_bytes),
            len(hca_names),
            c_names,
            c_nets,
            c_pref,
            n_stripes,
            c_routes,
            _traffic_class(),
            local_blob,
            err,
            ctypes.c_size_t(len(err)),
        )
        if not mesh:
            self.close()
            raise RuntimeError(f"roce_mesh_create failed: {err.value.decode()}")
        self._mesh = mesh

        all_blobs: list[bytes | None] = [None] * self.world_size
        dist.all_gather_object(all_blobs, local_blob.raw, group=group)
        packed = b"".join(b for b in all_blobs if b is not None)
        packed_buf = ctypes.create_string_buffer(packed, len(packed))
        if self._lib.roce_mesh_connect(mesh, packed_buf, ctypes.c_size_t(len(packed))) != 0:
            msg = self._lib.roce_mesh_error(mesh).decode()
            self.close()
            raise RuntimeError(f"roce_mesh_connect failed: {msg}")
        if self._lib.roce_mesh_start(mesh) != 0:
            msg = self._lib.roce_mesh_error(mesh).decode()
            self.close()
            raise RuntimeError(f"roce_mesh_start failed: {msg}")
        if (
            self._lib.roce_mesh_worker_start(
                mesh, ctypes.c_size_t(self._ctrl_off), self._timeout_ms
            )
            != 0
        ):
            msg = self._lib.roce_mesh_error(mesh).decode()
            self.close()
            raise RuntimeError(f"roce_mesh_worker_start failed: {msg}")
        # Ensure every rank has zeroed its worker control region before any rank
        # can post seq=1 RDMA flags into a peer's control region.
        dist.barrier(group=group)

        # Precompute per-slot device pointers for cuStreamWriteValue64 / WaitValue64.
        self._db_dev = [
            int(
                self._dev_ptr.value
                + int(self._lib.roce_mesh_worker_doorbell_off(self._ctrl_off, s))
            )
            for s in range(16)
        ]
        self._done_dev = [
            int(
                self._dev_ptr.value
                + int(self._lib.roce_mesh_worker_done_off(self._ctrl_off, s))
            )
            for s in range(16)
        ]
        # Partition usable_bytes into:
        #   [0, _ag_end): cyclic bump arena for AllGather outputs (zero-copy views)
        #   [_ag_end, usable_bytes): exchange send/recv arena
        self._ag_end = (self.usable_bytes // 2) & ~4095
        self._ag_cursor = 0
        self._ex_base = self._ag_end
        self._ex_bytes = self.usable_bytes - self._ex_base
        self._ex_parity = 0
        self._closed = False

    def view(
        self, offset: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Zero-copy GPU tensor view into the registered UMA slab at ``offset``."""
        numel = 1
        for d in shape:
            numel *= int(d)
        nbytes = numel * dtype.itemsize
        if offset < 0 or offset + nbytes > self.usable_bytes:
            raise ValueError(
                f"DirectMesh slab view [{offset}, {offset + nbytes}) exceeds {self.usable_bytes}"
            )
        return self.slab_tensor[offset : offset + nbytes].view(dtype).view(shape)

    def _enqueue_and_trigger(
        self,
        op_kind: int,
        segs: Sequence[tuple[int, int, int, int]],
        stream: torch.cuda.Stream | None,
    ) -> Callable[[torch.cuda.Stream | None], None]:
        n_segs = len(segs)
        if not 1 <= n_segs <= ROCE_MESH_MAX_SEGS:
            raise ValueError(f"DirectMesh expects 1..{ROCE_MESH_MAX_SEGS} segs, got {n_segs}")
        c_segs = (_RoceMeshSeg * n_segs)(
            *[_RoceMeshSeg(int(a), int(b), int(c), int(d)) for a, b, c, d in segs]
        )
        slot = ctypes.c_uint32(0)
        seq = ctypes.c_uint64(0)
        rc = self._lib.roce_mesh_worker_enqueue(
            self._mesh,
            op_kind,
            c_segs,
            n_segs,
            ctypes.byref(slot),
            ctypes.byref(seq),
        )
        if rc != 0:
            raise RuntimeError(
                f"roce_mesh_worker_enqueue failed: {self._lib.roce_mesh_error(self._mesh).decode()}"
            )
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        db_ptr = self._db_dev[slot.value]
        done_ptr = self._done_dev[slot.value]
        seq_val = seq.value
        rc_w = self._libcuda.cuStreamWriteValue64_v2(
            ctypes.c_void_p(st.cuda_stream),
            ctypes.c_uint64(db_ptr),
            ctypes.c_uint64(seq_val),
            ctypes.c_uint(0),
        )
        if rc_w != 0:
            raise RuntimeError(f"cuStreamWriteValue64_v2 failed: {rc_w}")

        waited = False

        def wait(wait_stream: torch.cuda.Stream | None = None) -> None:
            nonlocal waited
            if waited:
                return
            waited = True
            wst = (
                wait_stream
                if wait_stream is not None
                else torch.cuda.current_stream(self.device)
            )
            rc_r = self._libcuda.cuStreamWaitValue64_v2(
                ctypes.c_void_p(wst.cuda_stream),
                ctypes.c_uint64(done_ptr),
                ctypes.c_uint64(seq_val),
                ctypes.c_uint(0),  # CU_STREAM_WAIT_VALUE_GEQ
            )
            if rc_r != 0:
                raise RuntimeError(f"cuStreamWaitValue64_v2 failed: {rc_r}")

        return wait

    def allgather_async(
        self,
        segs: Sequence[tuple[int, int, int, int]],
        stream: torch.cuda.Stream | None = None,
    ) -> Callable[[torch.cuda.Stream | None], None]:
        """Launch a Zero-SM 3-hop 4-lane ring AllGather on ``stream``.

        Each segment is ``(send_off, recv_off, nbytes, stride)``.
        Returns ``wait(wait_stream=None)`` which blocks ``wait_stream`` in
        hardware (``cuStreamWaitValue64_v2``) with zero GPU SMs.
        """
        return self._enqueue_and_trigger(ROCE_MESH_OP_ALLGATHER_RING, segs, stream)

    def exchange_async(
        self,
        send_off: int,
        recv_off: int,
        peer_bytes: int,
        peer_stride: int,
        stream: torch.cuda.Stream | None = None,
    ) -> Callable[[torch.cuda.Stream | None], None]:
        """Launch a Zero-SM interleaved dual-rail AllToAll exchange on ``stream``."""
        return self._enqueue_and_trigger(
            ROCE_MESH_OP_ALLTOALL,
            ((send_off, recv_off, peer_bytes, peer_stride),),
            stream,
        )

    @property
    def allgather_arena_bytes(self) -> int:
        return self._ag_end

    @property
    def exchange_arena_base(self) -> int:
        return self._ex_base

    @property
    def exchange_arena_bytes(self) -> int:
        return self._ex_bytes

    def _alloc_ag_block(self, nbytes: int) -> int:
        aligned = (int(nbytes) + 4095) & ~4095
        if aligned > self._ag_end:
            raise ValueError(
                f"DirectMesh allgather request {aligned} B exceeds arena {self._ag_end} B"
            )
        if self._ag_cursor + aligned > self._ag_end:
            self._ag_cursor = 0
        off = self._ag_cursor
        self._ag_cursor += aligned
        return off

    def can_allgather_many(
        self, tensors: Sequence[torch.Tensor], padded_rows: Sequence[int] = ()
    ) -> bool:
        if (
            self._closed
            or not tensors
            or len(tensors) > ROCE_MESH_MAX_SEGS
            or self._lib.roce_mesh_worker_active(self._mesh) == 0
        ):
            return False
        total = 0
        for idx, t in enumerate(tensors):
            if not t.is_cuda:
                return False
            local_rows = int(t.shape[0])
            row_bytes = (t.numel() // max(local_rows, 1)) * t.element_size()
            alloc_rows = max(
                self.world_size * local_rows,
                int(padded_rows[idx]) if idx < len(padded_rows) else 0,
            )
            total += (alloc_rows * row_bytes + 4095) & ~4095
        # Keep total <= half the cyclic arena so back-to-back live tensors never alias.
        return total <= self._ag_end // 2

    def allgather_many_async(
        self,
        tensors: Sequence[torch.Tensor],
        *,
        out_rows: Sequence[int] = (),
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], Callable[[torch.cuda.Stream | None], None]]:
        """Stage ``tensors`` into the UMA slab and launch a Zero-SM ring AllGather.

        Returns ``(out_views, wait_fn)`` where each ``out_views[i]`` is a zero-copy
        CUDA tensor view in the UMA slab of shape ``(rows_i, *tensors[i].shape[1:])``.
        """
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        segs: list[tuple[int, int, int, int]] = []
        outs: list[torch.Tensor] = []
        total_alloc = 0
        specs = []
        for idx, t in enumerate(tensors):
            inp = t.contiguous()
            local_rows = int(inp.shape[0])
            tail = inp.shape[1:]
            elem_bytes = inp.element_size()
            row_elems = inp.numel() // max(local_rows, 1)
            local_bytes = local_rows * row_elems * elem_bytes
            world_rows = self.world_size * local_rows
            want_rows = int(out_rows[idx]) if idx < len(out_rows) else world_rows
            alloc_rows = max(world_rows, want_rows)
            alloc_bytes = (alloc_rows * row_elems * elem_bytes + 4095) & ~4095
            specs.append((inp, local_rows, tail, local_bytes, want_rows, alloc_rows, alloc_bytes))
            total_alloc += alloc_bytes
        base_off = self._alloc_ag_block(total_alloc)
        cur = base_off
        with torch.cuda.stream(st):
            for inp, local_rows, tail, local_bytes, want_rows, alloc_rows, alloc_bytes in specs:
                full = self.view(cur, (alloc_rows, *tail), inp.dtype)
                if local_rows > 0:
                    r0 = self.rank * local_rows
                    dst_local = full[r0 : r0 + local_rows]
                    if dst_local.data_ptr() != inp.data_ptr():
                        dst_local.copy_(inp, non_blocking=True)
                segs.append((cur, cur, local_bytes, local_bytes))
                outs.append(full[:want_rows])
                cur += alloc_bytes
        wait = self.allgather_async(segs, stream=st)
        return tuple(outs), wait

    def all_gather_into(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Synchronous-on-stream Zero-SM AllGather from ``src`` into ``dst`` (any size)."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        src_c = src.contiguous()
        local_bytes = src_c.numel() * src_c.element_size()
        if local_bytes == 0:
            return
        max_chunk = (self._ag_end // (2 * self.world_size)) & ~4095
        src_u8 = src_c.view(torch.uint8).reshape(-1)
        dst_is_contig = dst.is_contiguous()
        dst_buf = dst if dst_is_contig else torch.empty_like(dst, memory_format=torch.contiguous_format)
        dst_u8 = dst_buf.view(torch.uint8).reshape(self.world_size, local_bytes)
        off = 0
        while off < local_bytes:
            cbytes = min(max_chunk, local_bytes - off)
            slab_off = self._alloc_ag_block(self.world_size * cbytes)
            slab_u8 = self.view(slab_off, (self.world_size, cbytes), torch.uint8)
            with torch.cuda.stream(st):
                slab_u8[self.rank].copy_(src_u8[off : off + cbytes], non_blocking=True)
            wait = self.allgather_async(((slab_off, slab_off, cbytes, cbytes),), stream=st)
            wait(st)
            with torch.cuda.stream(st):
                dst_u8[:, off : off + cbytes].copy_(slab_u8, non_blocking=True)
            off += cbytes
        if not dst_is_contig:
            with torch.cuda.stream(st):
                dst.copy_(dst_buf, non_blocking=True)

    @property
    def failed(self) -> bool:
        return self._closed or self._mesh is None or bool(self._lib.roce_mesh_failed(self._mesh))

    def error(self) -> str:
        if self._mesh is None:
            return "DirectMesh closed"
        raw = self._lib.roce_mesh_error(self._mesh)
        return raw.decode() if raw else ""

    def reduce_scatter_into(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        dim: int = 0,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Rank-order FP32-accumulated Zero-SM ReduceScatter from ``src`` into ``dst``."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        ndim = src.ndim
        d = dim if dim >= 0 else ndim + dim
        if d != 0:
            src_m = src.movedim(d, 0).contiguous()
            dst_m = torch.empty(
                (src_m.shape[0] // self.world_size, *src_m.shape[1:]),
                dtype=dst.dtype,
                device=dst.device,
            )
            self.reduce_scatter_into(dst_m, src_m, dim=0, stream=st)
            with torch.cuda.stream(st):
                dst.copy_(dst_m.movedim(0, d), non_blocking=True)
            return
        src_c = src.contiguous()
        total_elems = src_c.numel()
        if total_elems == 0:
            return
        if total_elems % self.world_size != 0:
            raise ValueError(
                f"DirectMesh reduce_scatter requires numel divisible by world_size={self.world_size}"
            )
        per_rank_elems = total_elems // self.world_size
        elem_size = src_c.element_size()
        half_bytes = (self._ex_bytes // 2) & ~4095
        max_chunk_bytes = (half_bytes // (2 * self.world_size)) & ~4095
        max_chunk_elems = max(1, max_chunk_bytes // elem_size)
        send_2d = src_c.reshape(self.world_size, per_rank_elems)
        dst_is_contig = dst.is_contiguous()
        dst_buf = dst if dst_is_contig else torch.empty_like(dst, memory_format=torch.contiguous_format)
        dst_1d = dst_buf.reshape(per_rank_elems)
        is_float = src_c.is_floating_point()
        off = 0
        while off < per_rank_elems:
            c = min(max_chunk_elems, per_rank_elems - off)
            cbytes = c * elem_size
            slot_base = self._ex_base + self._ex_parity * half_bytes
            self._ex_parity ^= 1
            s_off = slot_base
            r_off = slot_base + ((self.world_size * cbytes + 4095) & ~4095)
            s_view = self.view(s_off, (self.world_size, c), src_c.dtype)
            r_view = self.view(r_off, (self.world_size, c), src_c.dtype)
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if p == self.rank:
                        r_view[self.rank].copy_(send_2d[p, off : off + c], non_blocking=True)
                    else:
                        s_view[p].copy_(send_2d[p, off : off + c], non_blocking=True)
            wait = self.exchange_async(s_off, r_off, cbytes, cbytes, stream=st)
            wait(st)
            with torch.cuda.stream(st):
                if is_float and src_c.dtype != torch.float64:
                    acc = r_view[0].to(torch.float32)
                    for p in range(1, self.world_size):
                        acc.add_(r_view[p].to(torch.float32))
                    dst_1d[off : off + c].copy_(acc.to(dst_buf.dtype), non_blocking=True)
                else:
                    acc = r_view[0].clone()
                    for p in range(1, self.world_size):
                        acc.add_(r_view[p])
                    dst_1d[off : off + c].copy_(acc, non_blocking=True)
            off += c
        if not dst_is_contig:
            with torch.cuda.stream(st):
                dst.copy_(dst_buf, non_blocking=True)

    def all_reduce_into(
        self,
        tensor: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """In-place rank-order FP32-accumulated Zero-SM AllReduce on ``tensor``."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        numel = tensor.numel()
        if numel == 0:
            return
        nbytes = numel * tensor.element_size()
        if numel % self.world_size == 0 and nbytes >= 65536:
            per_rank = numel // self.world_size
            t_c = tensor if tensor.is_contiguous() else tensor.contiguous()
            reduced = torch.empty((per_rank,), dtype=t_c.dtype, device=t_c.device)
            self.reduce_scatter_into(reduced, t_c.reshape(self.world_size, per_rank), dim=0, stream=st)
            self.all_gather_into(t_c.reshape(self.world_size, per_rank), reduced, stream=st)
            if not tensor.is_contiguous():
                with torch.cuda.stream(st):
                    tensor.copy_(t_c, non_blocking=True)
            return
        t_c = tensor if tensor.is_contiguous() else tensor.contiguous()
        gathered = torch.empty((self.world_size, *t_c.shape), dtype=t_c.dtype, device=t_c.device)
        self.all_gather_into(gathered, t_c, stream=st)
        with torch.cuda.stream(st):
            if t_c.is_floating_point() and t_c.dtype != torch.float64:
                acc = gathered[0].to(torch.float32)
                for p in range(1, self.world_size):
                    acc.add_(gathered[p].to(torch.float32))
                tensor.copy_(acc.to(tensor.dtype), non_blocking=True)
            else:
                acc = gathered[0].clone()
                for p in range(1, self.world_size):
                    acc.add_(gathered[p])
                tensor.copy_(acc, non_blocking=True)

    def broadcast_into(
        self,
        tensor: torch.Tensor,
        src: int = 0,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """In-place Zero-SM Broadcast from ``src`` rank into ``tensor`` on all ranks."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes == 0:
            return
        max_chunk = (self._ag_end // (2 * self.world_size)) & ~4095
        t_is_contig = tensor.is_contiguous()
        t_buf = tensor if t_is_contig else tensor.contiguous()
        t_u8 = t_buf.view(torch.uint8).reshape(-1)
        off = 0
        while off < nbytes:
            cbytes = min(max_chunk, nbytes - off)
            slab_off = self._alloc_ag_block(self.world_size * cbytes)
            slab_u8 = self.view(slab_off, (self.world_size, cbytes), torch.uint8)
            if self.rank == src:
                with torch.cuda.stream(st):
                    slab_u8[self.rank].copy_(t_u8[off : off + cbytes], non_blocking=True)
            wait = self.allgather_async(((slab_off, slab_off, cbytes, cbytes),), stream=st)
            wait(st)
            if self.rank != src:
                with torch.cuda.stream(st):
                    t_u8[off : off + cbytes].copy_(slab_u8[src], non_blocking=True)
            off += cbytes
        if not t_is_contig and self.rank != src:
            with torch.cuda.stream(st):
                tensor.copy_(t_buf, non_blocking=True)

    def exchange_into(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        *,
        copy_self: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Synchronous-on-stream Zero-SM AllToAll exchange ``send[p] -> peer p's recv[rank]``."""
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        assert send.shape[0] == self.world_size and recv.shape[0] == self.world_size
        peer_bytes = (send.numel() // self.world_size) * send.element_size()
        if peer_bytes == 0:
            return
        send_u8 = send.contiguous().view(torch.uint8).reshape(self.world_size, peer_bytes)
        recv_is_contig = recv.is_contiguous()
        recv_buf = recv if recv_is_contig else torch.empty_like(recv, memory_format=torch.contiguous_format)
        recv_u8 = recv_buf.view(torch.uint8).reshape(self.world_size, peer_bytes)
        if copy_self:
            with torch.cuda.stream(st):
                recv_u8[self.rank].copy_(send_u8[self.rank], non_blocking=True)
        # Fast path: if send and recv already live inside our registered slab, zero copies!
        slab_base = self._dev_ptr.value
        s_off = send_u8.data_ptr() - slab_base
        r_off = recv_u8.data_ptr() - slab_base
        total = self.world_size * peer_bytes
        if (
            0 <= s_off
            and s_off + total <= self.usable_bytes
            and 0 <= r_off
            and r_off + total <= self.usable_bytes
        ):
            wait = self.exchange_async(s_off, r_off, peer_bytes, peer_bytes, stream=st)
            wait(st)
            if not recv_is_contig:
                with torch.cuda.stream(st):
                    for p in range(self.world_size):
                        if copy_self or p != self.rank:
                            recv[p].copy_(recv_buf[p], non_blocking=True)
            return
        # Chunked path for arbitrary device tensors; ping-pong halves so a peer
        # cannot overwrite the previous chunk's receive buffer mid-copy.
        half_bytes = (self._ex_bytes // 2) & ~4095
        max_peer = (half_bytes // (2 * self.world_size)) & ~4095
        if max_peer < 4096:
            raise ValueError("DirectMesh exchange arena too small")
        off = 0
        while off < peer_bytes:
            cbytes = min(max_peer, peer_bytes - off)
            slot_base = self._ex_base + self._ex_parity * half_bytes
            self._ex_parity ^= 1
            s_slab_off = slot_base
            r_slab_off = slot_base + ((self.world_size * cbytes + 4095) & ~4095)
            s_view = self.view(s_slab_off, (self.world_size, cbytes), torch.uint8)
            r_view = self.view(r_slab_off, (self.world_size, cbytes), torch.uint8)
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if p != self.rank:
                        s_view[p].copy_(send_u8[p, off : off + cbytes], non_blocking=True)
            wait = self.exchange_async(s_slab_off, r_slab_off, cbytes, cbytes, stream=st)
            wait(st)
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if p != self.rank:
                        recv_u8[p, off : off + cbytes].copy_(r_view[p], non_blocking=True)
            off += cbytes
        if not recv_is_contig:
            with torch.cuda.stream(st):
                for p in range(self.world_size):
                    if copy_self or p != self.rank:
                        recv[p].copy_(recv_buf[p], non_blocking=True)

    def can_banded_exchange(
        self,
        bands: int,
        local_rows: int,
        row_shape: Sequence[int],
        dtype: torch.dtype,
    ) -> bool:
        """Whether a ``bands``-way ping-pong Zero-SM exchange fits the exchange arena."""
        if (
            self._closed
            or self._mesh is None
            or bands < 2
            or local_rows <= 0
            or self._lib.roce_mesh_worker_active(self._mesh) == 0
        ):
            return False
        elems = int(local_rows)
        for d in row_shape:
            elems *= int(d)
        peer_bytes = elems * dtype.itemsize
        if peer_bytes <= 0:
            return False
        band_bytes = self.world_size * peer_bytes
        send_stride = (band_bytes + 4095) & ~4095
        total_need = 2 * send_stride + bands * band_bytes
        return total_need <= self._ex_bytes

    def banded_exchange(
        self,
        bands: int,
        local_rows: int,
        row_shape: Sequence[int],
        dtype: torch.dtype,
    ) -> BandedExchange:
        """Allocate a reusable Zero-SM ping-pong banded exchange in the UMA slab.

        Each band ``b`` writes peer blocks into ``session.send_buf(b)``, launches
        RDMA via ``session.launch(b)``, and writes this rank's own block directly
        into ``session.recv_self_buf(b)``. ``session.finish()`` awaits the final
        bands in hardware (``cuStreamWaitValue64_v2``) and returns the contiguous
        zero-copy ``(bands, world, local_rows, *row_shape)`` slab view.
        """
        if not self.can_banded_exchange(bands, local_rows, row_shape, dtype):
            raise ValueError(
                f"DirectMesh banded_exchange(bands={bands}, local_rows={local_rows}, "
                f"row_shape={tuple(row_shape)}, dtype={dtype}) does not fit exchange arena "
                f"({self._ex_bytes} B)"
            )
        return BandedExchange(self, bands, local_rows, tuple(int(d) for d in row_shape), dtype)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if self._mesh:
            self._lib.roce_mesh_destroy(self._mesh)
            self._mesh = None
        if self._host_ptr and self._host_ptr.value:
            if getattr(self, "_mmap_bytes", 0):
                self._libcudart.cudaHostUnregister(self._host_ptr)
                if self._libc is not None:
                    self._libc.munmap(self._host_ptr, self._mmap_bytes)
                self._mmap_bytes = 0
            else:
                self._libcudart.cudaFreeHost(self._host_ptr)
            self._host_ptr = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class BandedExchange:
    """Double-buffered ping-pong Zero-SM banded AllToAll session on ``DirectMesh``."""

    def __init__(
        self,
        mesh: DirectMesh,
        bands: int,
        local_rows: int,
        row_shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> None:
        self.mesh = mesh
        self.bands = int(bands)
        self.world_size = mesh.world_size
        self.rank = mesh.rank
        self.local_rows = int(local_rows)
        self.row_shape = row_shape
        self.dtype = dtype

        elems = self.local_rows
        for d in row_shape:
            elems *= d
        self.peer_bytes = elems * dtype.itemsize
        self.band_bytes = self.world_size * self.peer_bytes
        send_stride = (self.band_bytes + 4095) & ~4095
        ex_base = mesh.exchange_arena_base
        self._send_offs = (ex_base, ex_base + send_stride)
        self._recv_base = ex_base + 2 * send_stride
        self._send_bufs = (
            mesh.view(self._send_offs[0], (self.world_size, self.local_rows, *row_shape), dtype),
            mesh.view(self._send_offs[1], (self.world_size, self.local_rows, *row_shape), dtype),
        )
        self.recv_buf = mesh.view(
            self._recv_base, (self.bands, self.world_size, self.local_rows, *row_shape), dtype
        )
        self._waits: list[Callable[[torch.cuda.Stream | None], None] | None] = [None] * self.bands

    def send_buf(
        self, band_idx: int, stream: torch.cuda.Stream | None = None
    ) -> torch.Tensor:
        """Return the ``(world, local_rows, *row_shape)`` ping-pong send view for
        ``band_idx``, first awaiting ``band_idx - 2`` in hardware when reusing a slot."""
        if band_idx >= 2:
            prev = self._waits[band_idx - 2]
            if prev is not None:
                prev(stream)
                self._waits[band_idx - 2] = None
        return self._send_bufs[band_idx & 1]

    def recv_self_buf(self, band_idx: int) -> torch.Tensor:
        """Return this rank's ``(local_rows, *row_shape)`` receive slot for ``band_idx``."""
        return self.recv_buf[band_idx, self.rank]

    def launch(
        self, band_idx: int, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Trigger Zero-SM RoCE AllToAll exchange for ``band_idx`` on ``stream``."""
        self._waits[band_idx] = self.mesh.exchange_async(
            self._send_offs[band_idx & 1],
            self._recv_base + band_idx * self.band_bytes,
            self.peer_bytes,
            self.peer_bytes,
            stream=stream,
        )

    def finish(self, stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        """Await any remaining in-flight bands in hardware and return ``recv_buf``."""
        for idx, wait in enumerate(self._waits):
            if wait is not None:
                wait(stream)
                self._waits[idx] = None
        return self.recv_buf
