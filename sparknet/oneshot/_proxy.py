"""Build and bind the RDMA proxy shared library (``_roce_proxy.c``).

The proxy is plain C over libibverbs.  It is compiled once per source hash
with the host C compiler into the sparknet cache directory, so the package stays
pure Python for packaging purposes while the RDMA posting loop runs without
the interpreter on its critical path.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import ipaddress
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, NamedTuple

from sparknet.native import c_sources, include_dir

_SOURCE = Path(__file__).with_name("_roce_proxy.c")
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


class HostBusyCallbacks(NamedTuple):
    """Low-overhead host-proxy busy-lease functions and C callback pointers."""

    enter: Callable[[], None]
    exit: Callable[[], None]
    exit_cb_ptr: ctypes.c_void_p
    poll_enter: Callable[[], None]
    poll_exit: Callable[[], None]
    poll_exit_cb_ptr: ctypes.c_void_p

BLOB_STRUCT_ERR = "roce proxy blob size mismatch"


def _traffic_class() -> int:
    """IP DSCP/ECN byte for every RoCE queue pair, resolved once at setup.

    ``SPARKNET_ROCE_TRAFFIC_CLASS``, else 0; NCCL's ``NCCL_IB_TC`` is not read.
    """
    name = "SPARKNET_ROCE_TRAFFIC_CLASS"
    raw = os.getenv(name)
    if raw is None:
        return 0
    try:
        value = int(raw, 0)
    except ValueError:
        raise ValueError(f"{name} must be an integer from 0 to 255") from None
    if not 0 <= value <= 255:
        raise ValueError(f"{name} must be an integer from 0 to 255")
    return value


def _cache_dir() -> Path:
    """Directory for the compiled proxy library.

    ``SPARKNET_ROCE_CACHE_DIR``, else ``<XDG cache>/sparknet/roce``.
    """
    override = os.getenv("SPARKNET_ROCE_CACHE_DIR")
    if override:
        return Path(override)
    root = os.getenv("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return Path(root) / "sparknet" / "roce"


def _compiler() -> str:
    """Host C compiler used to build the proxy (``CC``, gcc, cc, or clang)."""
    for candidate in (os.getenv("CC"), "gcc", "cc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    raise RuntimeError(
        "sparknet.oneshot needs a C compiler (gcc/cc/clang) and libibverbs headers "
        "to build its RDMA proxy"
    )


def _build() -> Path:
    """Compile the proxy sources into the cache directory keyed by content hash; returns the .so path."""
    inc = include_dir()
    sources = c_sources()
    hasher = hashlib.sha256()
    for path in (*sources, inc / "sparknet_config.h", inc / "sparknet_version.h"):
        if path.is_file():
            hasher.update(path.name.encode())
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
            hasher.update(b"\0")
    digest = hasher.hexdigest()[:16]
    cache = _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"roce_proxy-{digest}.so"
    if target.exists():
        return target
    tmp = cache / f".roce_proxy-{digest}-{os.getpid()}.so"
    cmd = [
        _compiler(),
        "-O2",
        "-std=gnu11",
        "-shared",
        "-fPIC",
        f"-I{inc}",
        "-o",
        str(tmp),
        *(str(p) for p in sources),
        "-libverbs",
        "-lpthread",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "failed to build the one-shot proxy: " + " ".join(cmd) + "\n" + proc.stderr
        )
    os.replace(tmp, target)
    return target


def load() -> ctypes.CDLL:
    """Return the bound proxy library, building it on first use."""

    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        lib = ctypes.CDLL(str(_build()), use_errno=True)
        u64 = ctypes.c_uint64
        p = ctypes.c_void_p
        lib.roce_abi_version.restype = ctypes.c_int
        lib.roce_abi_version.argtypes = []
        lib.roce_layout.restype = ctypes.c_int
        lib.roce_layout.argtypes = [ctypes.c_int, u64, ctypes.POINTER(u64)]
        lib.roce_blob_bytes.restype = u64
        lib.roce_blob_bytes.argtypes = []
        lib.roce_create.restype = p
        lib.roce_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),  # per-HCA GID subnet address (host order)
            ctypes.POINTER(ctypes.c_int),  # per-HCA GID subnet prefix length
            ctypes.c_int,
            ctypes.c_int,  # topology: direct=0, ring4=1, mesh4=2
            p,
            u64,
            u64,
            ctypes.c_char_p,
            u64,
        ]
        lib.roce_local_blob.restype = ctypes.c_int
        lib.roce_local_blob.argtypes = [p, p, u64]
        lib.roce_connect.restype = ctypes.c_int
        lib.roce_connect.argtypes = [p, p, u64]
        lib.roce_start.restype = ctypes.c_int
        lib.roce_start.argtypes = [p]
        lib.roce_stop.restype = None
        lib.roce_stop.argtypes = [p]
        lib.roce_failed.restype = ctypes.c_int
        lib.roce_failed.argtypes = [p]
        lib.roce_error.restype = ctypes.c_char_p
        lib.roce_error.argtypes = [p]
        lib.roce_stat.restype = u64
        lib.roce_stat.argtypes = [p, ctypes.c_int]
        lib.roce_hca_stat.restype = u64
        lib.roce_hca_stat.argtypes = [p, ctypes.c_int, ctypes.c_int]
        lib.roce_proxy_cpus.restype = ctypes.c_int
        lib.roce_proxy_cpus.argtypes = [p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.roce_trace_open.restype = ctypes.c_int
        lib.roce_trace_open.argtypes = [p, ctypes.c_char_p, u64, u64, u64, u64]
        lib.roce_destroy.restype = None
        lib.roce_destroy.argtypes = [p]
        lib.roce_p2p_abi_version.restype = ctypes.c_int
        lib.roce_p2p_abi_version.argtypes = []
        lib.roce_p2p_layout.restype = ctypes.c_int
        lib.roce_p2p_layout.argtypes = [ctypes.c_int, u64, ctypes.POINTER(u64)]
        lib.roce_p2p_blob_bytes.restype = u64
        lib.roce_p2p_blob_bytes.argtypes = []
        lib.roce_p2p_create.restype = p
        lib.roce_p2p_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            p,
            u64,
            u64,
            ctypes.c_char_p,
            u64,
        ]
        lib.roce_p2p_local_blob.restype = ctypes.c_int
        lib.roce_p2p_local_blob.argtypes = [p, p, u64]
        lib.roce_p2p_connect.restype = ctypes.c_int
        lib.roce_p2p_connect.argtypes = [p, p, u64]
        lib.roce_p2p_start.restype = ctypes.c_int
        lib.roce_p2p_start.argtypes = [p]
        lib.roce_p2p_stop.restype = None
        lib.roce_p2p_stop.argtypes = [p]
        lib.roce_p2p_failed.restype = ctypes.c_int
        lib.roce_p2p_failed.argtypes = [p]
        lib.roce_p2p_error.restype = ctypes.c_char_p
        lib.roce_p2p_error.argtypes = [p]
        lib.roce_p2p_stat.restype = u64
        lib.roce_p2p_stat.argtypes = [p, ctypes.c_int]
        lib.roce_p2p_hca_stat.restype = u64
        lib.roce_p2p_hca_stat.argtypes = [p, ctypes.c_int, ctypes.c_int]
        lib.roce_p2p_proxy_cpus.restype = ctypes.c_int
        lib.roce_p2p_proxy_cpus.argtypes = [p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.roce_p2p_destroy.restype = None
        lib.roce_p2p_destroy.argtypes = [p]
        lib.roce_wake_all.restype = None
        lib.roce_wake_all.argtypes = []
        lib.roce_set_host_wake.restype = None
        lib.roce_set_host_wake.argtypes = [ctypes.c_int]
        lib.roce_get_host_wake.restype = ctypes.c_int
        lib.roce_get_host_wake.argtypes = []
        lib.roce_host_busy_enter.restype = None
        lib.roce_host_busy_enter.argtypes = []
        lib.roce_host_busy_exit.restype = None
        lib.roce_host_busy_exit.argtypes = []
        lib.roce_host_busy_exit_cb.restype = None
        lib.roce_host_busy_exit_cb.argtypes = [ctypes.c_void_p]
        lib.roce_get_host_busy.restype = ctypes.c_int
        lib.roce_get_host_busy.argtypes = []
        lib.roce_host_op.restype = ctypes.c_int
        lib.roce_host_op.argtypes = [p, ctypes.c_uint32, ctypes.c_uint32, u64]
        lib.roce_host_poll_busy_enter.restype = None
        lib.roce_host_poll_busy_enter.argtypes = []
        lib.roce_host_poll_busy_exit.restype = None
        lib.roce_host_poll_busy_exit.argtypes = []
        lib.roce_host_poll_busy_exit_cb.restype = None
        lib.roce_host_poll_busy_exit_cb.argtypes = [ctypes.c_void_p]
        lib.roce_get_host_poll_busy.restype = ctypes.c_int
        lib.roce_get_host_poll_busy.argtypes = []
        if lib.roce_abi_version() != 10:
            raise RuntimeError("unexpected one-shot proxy ABI version")
        if lib.roce_p2p_abi_version() != 1:
            raise RuntimeError("unexpected one-shot P2P proxy ABI version")
        _LIB = lib
        return lib


def is_loaded() -> bool:
    """Return True if the native RoCE proxy library is already loaded in this process."""
    return _LIB is not None


def abi_version() -> int:
    """Return the native RoCE proxy ABI version, building/loading the library if needed."""
    return int(load().roce_abi_version())


def wake_all() -> None:
    """Wake any parked RoCE proxy thread (lock-free fast path when awake)."""
    lib = _LIB
    if lib is not None:
        lib.roce_wake_all()


def set_host_wake(enabled: bool = True) -> None:
    """Enable or disable infinite event-driven futex parking for RoCE proxies."""
    load().roce_set_host_wake(1 if enabled else 0)


def get_host_wake() -> bool:
    """Return whether event-driven host wake parking is enabled (False if proxy not loaded)."""
    lib = _LIB
    return bool(lib.roce_get_host_wake()) if lib is not None else False


def host_busy_enter() -> None:
    """Increment the process-wide host-busy refcount (no-op if proxy not loaded)."""
    lib = _LIB
    if lib is not None:
        lib.roce_host_busy_enter()


def host_busy_exit() -> None:
    """Decrement the process-wide host-busy refcount (no-op if proxy not loaded)."""
    lib = _LIB
    if lib is not None:
        lib.roce_host_busy_exit()


def host_busy_exit_cb_addr() -> int | None:
    """Return C function pointer address for ``roce_host_busy_exit_cb`` (for cudaLaunchHostFunc)."""
    lib = _LIB
    if lib is None:
        return None
    return ctypes.cast(lib.roce_host_busy_exit_cb, ctypes.c_void_p).value


def get_host_busy() -> int:
    """Return current host-busy refcount (0 if proxy not loaded)."""
    lib = _LIB
    return int(lib.roce_get_host_busy()) if lib is not None else 0


def host_poll_busy_enter() -> None:
    """Increment the prefill poll-busy refcount (no-op if proxy not loaded)."""
    lib = _LIB
    if lib is not None:
        lib.roce_host_poll_busy_enter()


def host_poll_busy_exit() -> None:
    """Decrement the prefill poll-busy refcount (no-op if proxy not loaded)."""
    lib = _LIB
    if lib is not None:
        lib.roce_host_poll_busy_exit()


def host_poll_busy_exit_cb_addr() -> int | None:
    """Return C function pointer address for ``roce_host_poll_busy_exit_cb``."""
    lib = _LIB
    if lib is None:
        return None
    return ctypes.cast(lib.roce_host_poll_busy_exit_cb, ctypes.c_void_p).value


def get_host_poll_busy() -> int:
    """Return current prefill poll-busy refcount (0 if proxy not loaded)."""
    lib = _LIB
    return int(lib.roce_get_host_poll_busy()) if lib is not None else 0


def get_host_busy_callbacks() -> HostBusyCallbacks | None:
    """Return bound host-busy and poll-busy callables + C callback pointers if proxy is loaded.

    Never triggers native compilation or library loading when no RoCE proxy has
    been initialized in this process.
    """
    lib = _LIB
    if lib is None:
        return None
    return HostBusyCallbacks(
        enter=lib.roce_host_busy_enter,
        exit=lib.roce_host_busy_exit,
        exit_cb_ptr=ctypes.cast(lib.roce_host_busy_exit_cb, ctypes.c_void_p),
        poll_enter=lib.roce_host_poll_busy_enter,
        poll_exit=lib.roce_host_poll_busy_exit,
        poll_exit_cb_ptr=ctypes.cast(lib.roce_host_poll_busy_exit_cb, ctypes.c_void_p),
    )


@contextlib.contextmanager
def host_busy(*, poll: bool = False):
    """Context manager holding the RoCE proxy awake for the enclosed scope."""
    if poll:
        host_poll_busy_enter()
        try:
            yield
        finally:
            host_poll_busy_exit()
    else:
        host_busy_enter()
        try:
            yield
        finally:
            host_busy_exit()


class Layout:
    """Byte offsets of the pinned region shared by the kernel and the proxy."""

    __slots__ = (
        "recv_off",
        "flag_off",
        "send_off",
        "ctrl_off",
        "total_bytes",
        "flag_stride",
        "slots",
    )

    def __init__(self, world_size: int, slot_bytes: int) -> None:
        """Create the proxy context: open the HCAs, register the pinned region, create the queue pairs."""
        out = (ctypes.c_uint64 * 7)()
        if load().roce_layout(int(world_size), int(slot_bytes), out) != 0:
            raise ValueError(
                f"unsupported RoCE geometry: world_size={world_size} slot_bytes={slot_bytes} "
                "(2..16 ranks, slot_bytes a positive multiple of 4096)"
            )
        (
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.ctrl_off,
            self.total_bytes,
            self.flag_stride,
            self.slots,
        ) = (int(v) for v in out)


class Proxy:
    """Owns one RDMA proxy context for one rank."""

    def __init__(
        self,
        *,
        world_size: int,
        rank: int,
        hca_names: tuple[str, ...],
        peer_hca_indices: tuple[tuple[int, ...], ...],
        stripe_count: int,
        gid_networks: tuple[ipaddress.IPv4Network, ...],
        region_ptr: int,
        region_bytes: int,
        slot_bytes: int,
        topology: str = "direct",
    ) -> None:
        """Create the proxy context: open the HCAs, register the pinned region, create the queue pairs.

        ``gid_networks`` holds one IPv4 network per HCA: the proxy takes the
        HCA's source GID from the one IPv4 RoCE v2 entry of its GID table in
        that network (``0.0.0.0/0``: any address) and fails naming the device
        when there is none or more than one.
        """
        if topology not in ("direct", "ring4", "mesh4", "chain3"):
            raise ValueError(f"unknown RoCE topology: {topology}")
        self.topology = topology
        self.traffic_class = _traffic_class()
        self._lib = load()
        names = (ctypes.c_char_p * len(hca_names))(*[n.encode() for n in hca_names])
        if len(peer_hca_indices) != int(world_size):
            raise ValueError("peer HCA routes must cover the entire process group")
        flat_routes = [
            -1 if lane >= len(peer_hca_indices[peer]) else int(peer_hca_indices[peer][lane])
            for peer in range(int(world_size))
            for lane in range(int(stripe_count))
        ]
        routes = (ctypes.c_int * len(flat_routes))(*flat_routes)
        if len(gid_networks) != len(hca_names):
            raise ValueError("one GID subnet per HCA")
        networks = (ctypes.c_uint32 * len(hca_names))(*[int(n.network_address) for n in gid_networks])
        prefixes = (ctypes.c_int * len(hca_names))(*[n.prefixlen for n in gid_networks])
        err = ctypes.create_string_buffer(512)
        self._ctx = self._lib.roce_create(
            int(world_size),
            int(rank),
            names,
            len(hca_names),
            routes,
            int(stripe_count),
            networks,
            prefixes,
            self.traffic_class,
            {"direct": 0, "ring4": 1, "mesh4": 2, "chain3": 3}[topology],
            ctypes.c_void_p(int(region_ptr)),
            int(region_bytes),
            int(slot_bytes),
            err,
            len(err),
        )
        if not self._ctx:
            raise RuntimeError(
                f"RoCE proxy setup failed: {err.value.decode(errors='replace')}"
            )
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.hca_names = tuple(hca_names)
        self.peer_hca_indices = tuple(tuple(route) for route in peer_hca_indices)
        self.stripe_count = int(stripe_count)
        # The GID-table slot each HCA's source GID was found in.
        self.gid_indices = tuple(int(self._lib.roce_hca_stat(self._ctx, h, 2)) for h in range(len(hca_names)))

    def local_blob(self) -> bytes:
        """Serialized connection record (region address, keys, queue-pair numbers) to send to every peer."""
        n = int(self._lib.roce_blob_bytes())
        buf = ctypes.create_string_buffer(n)
        if self._lib.roce_local_blob(self._ctx, buf, n) != 0:
            raise RuntimeError(BLOB_STRUCT_ERR)
        return buf.raw

    def connect(self, blobs: list[bytes]) -> None:
        """Connect the queue pairs from every rank's ``local_blob``, in rank order."""
        n = int(self._lib.roce_blob_bytes())
        if len(blobs) != self.world_size or any(len(b) != n for b in blobs):
            raise RuntimeError(BLOB_STRUCT_ERR)
        joined = b"".join(blobs)
        buf = ctypes.create_string_buffer(joined, len(joined))
        if self._lib.roce_connect(self._ctx, buf, len(joined)) != 0:
            raise RuntimeError(f"RoCE queue-pair connect failed: {self.error()}")

    def trace_open(self, path: str, header_bytes: int, records: int, record_bytes: int, proxy_word: int) -> None:
        """Map a trace file so the proxy thread records its per-op times in it; before ``start``."""
        if self._lib.roce_trace_open(
            self._ctx, os.fsencode(path), int(header_bytes), int(records), int(record_bytes), int(proxy_word)
        ) != 0:
            raise RuntimeError(f"RoCE proxy trace: {self.error()}")

    def start(self) -> None:
        """Start the proxy thread; a restart resumes from the last posted sequence."""
        if self._lib.roce_start(self._ctx) != 0:
            raise RuntimeError(f"RoCE proxy thread failed to start: {self.error()}")

    def stop(self) -> None:
        """Stop the proxy thread; ``start`` resumes from the last posted op."""
        self._lib.roce_stop(self._ctx)

    def host_op(self, seq: int, raw_nbytes: int, timeout_us: int = 10_000_000) -> None:
        """Run one synchronous host-side collective through the proxy."""
        if self._lib.roce_host_op(self._ctx, int(seq), int(raw_nbytes), int(timeout_us)) != 0:
            raise RuntimeError(f"RoCE host collective failed: {self.error()}")

    def failed(self) -> bool:
        """True once the proxy thread has stopped on an error."""
        return bool(self._lib.roce_failed(self._ctx))

    def error(self) -> str:
        """The proxy's last error message, empty when none."""
        raw = self._lib.roce_error(self._ctx)
        return raw.decode(errors="replace") if raw else ""

    def stats(self) -> dict[str, int | list[int]]:
        """Counters: ops posted, RDMA writes completed, last posted sequence."""
        return {
            "ops_posted": int(self._lib.roce_stat(self._ctx, 0)),
            "writes_completed": int(self._lib.roce_stat(self._ctx, 1)),
            "last_seq": int(self._lib.roce_stat(self._ctx, 2)),
            "path_slots": int(self._lib.roce_stat(self._ctx, 3)),
            "mesh_rotate": int(self._lib.roce_stat(self._ctx, 4)),
            # SPARKNET_ROCE_PROXY_CPU: the CPUs the thread may run on (empty = unpinned), and the one it first ran on.
            "proxy_cpus": self._proxy_cpus(),
            "proxy_cpu_observed": int(self._lib.roce_stat(self._ctx, 6)) - 1 if self._lib.roce_stat(self._ctx, 6) else None,
            "writes_completed_per_hca": [
                int(self._lib.roce_hca_stat(self._ctx, hca, 0))
                for hca in range(len(self.hca_names))
            ],
            "bytes_posted_per_hca": [
                int(self._lib.roce_hca_stat(self._ctx, hca, 1))
                for hca in range(len(self.hca_names))
            ],
        }

    def _proxy_cpus(self) -> list[int]:
        count = int(self._lib.roce_stat(self._ctx, 5))
        if count <= 0:
            return []
        out = (ctypes.c_int * count)()
        return [int(v) for v in out[: self._lib.roce_proxy_cpus(self._ctx, out, count)]]

    def close(self) -> None:
        """Stop the thread and release the RDMA resources."""
        ctx, self._ctx = self._ctx, None
        if ctx:
            self._lib.roce_destroy(ctx)

    def __del__(self) -> None:  # pragma: no cover - defensive teardown
        """Release the RDMA resources if ``close`` was never called."""
        with contextlib.suppress(Exception):
            self.close()


class P2PLayout:
    """Byte offsets of the pinned region shared by the P2P kernels and proxy."""

    __slots__ = (
        "recv_off",
        "flag_off",
        "send_off",
        "tx_ctrl_off",
        "ack_ctrl_off",
        "tx_ack_off",
        "ctrl_off",
        "total_bytes",
        "flag_stride",
        "slots",
    )

    def __init__(self, world_size: int, slot_bytes: int) -> None:
        out = (ctypes.c_uint64 * 10)()
        if load().roce_p2p_layout(int(world_size), int(slot_bytes), out) != 0:
            raise ValueError(
                f"unsupported RoCE P2P geometry: world_size={world_size} slot_bytes={slot_bytes} "
                "(2..16 ranks, slot_bytes a positive multiple of 4096)"
            )
        (
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.tx_ctrl_off,
            self.ack_ctrl_off,
            self.tx_ack_off,
            self.ctrl_off,
            self.total_bytes,
            self.flag_stride,
            self.slots,
        ) = (int(v) for v in out)


class P2PProxy:
    """Owns one RDMA P2P proxy context for one rank."""

    def __init__(
        self,
        *,
        world_size: int,
        rank: int,
        hca_names: tuple[str, ...],
        peer_hca_indices: tuple[tuple[int, ...], ...],
        stripe_count: int,
        gid_networks: tuple[ipaddress.IPv4Network, ...],
        region_ptr: int,
        region_bytes: int,
        slot_bytes: int,
    ) -> None:
        self.traffic_class = _traffic_class()
        self._lib = load()
        names = (ctypes.c_char_p * len(hca_names))(*[n.encode() for n in hca_names])
        if len(peer_hca_indices) != int(world_size):
            raise ValueError("peer HCA routes must cover the entire process group")
        flat_routes = [
            -1 if lane >= len(peer_hca_indices[peer]) else int(peer_hca_indices[peer][lane])
            for peer in range(int(world_size))
            for lane in range(int(stripe_count))
        ]
        routes = (ctypes.c_int * len(flat_routes))(*flat_routes)
        if len(gid_networks) != len(hca_names):
            raise ValueError("one GID subnet per HCA")
        networks = (ctypes.c_uint32 * len(hca_names))(*[int(n.network_address) for n in gid_networks])
        prefixes = (ctypes.c_int * len(hca_names))(*[n.prefixlen for n in gid_networks])
        err = ctypes.create_string_buffer(512)
        self._ctx = self._lib.roce_p2p_create(
            int(world_size),
            int(rank),
            names,
            len(hca_names),
            routes,
            int(stripe_count),
            networks,
            prefixes,
            self.traffic_class,
            ctypes.c_void_p(int(region_ptr)),
            int(region_bytes),
            int(slot_bytes),
            err,
            len(err),
        )
        if not self._ctx:
            raise RuntimeError(
                f"RoCE P2P proxy setup failed: {err.value.decode(errors='replace')}"
            )
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.hca_names = tuple(hca_names)
        self.peer_hca_indices = tuple(tuple(route) for route in peer_hca_indices)
        self.stripe_count = int(stripe_count)
        self.gid_indices = tuple(
            int(self._lib.roce_p2p_hca_stat(self._ctx, h, 2)) for h in range(len(hca_names))
        )

    def local_blob(self) -> bytes:
        n = int(self._lib.roce_p2p_blob_bytes())
        buf = ctypes.create_string_buffer(n)
        if self._lib.roce_p2p_local_blob(self._ctx, buf, n) != 0:
            raise RuntimeError(BLOB_STRUCT_ERR)
        return buf.raw

    def connect(self, blobs: list[bytes]) -> None:
        n = int(self._lib.roce_p2p_blob_bytes())
        if len(blobs) != self.world_size or any(len(b) != n for b in blobs):
            raise RuntimeError(BLOB_STRUCT_ERR)
        joined = b"".join(blobs)
        buf = ctypes.create_string_buffer(joined, len(joined))
        if self._lib.roce_p2p_connect(self._ctx, buf, len(joined)) != 0:
            raise RuntimeError(f"RoCE P2P queue-pair connect failed: {self.error()}")

    def start(self) -> None:
        if self._lib.roce_p2p_start(self._ctx) != 0:
            raise RuntimeError(f"RoCE P2P proxy thread failed to start: {self.error()}")

    def stop(self) -> None:
        self._lib.roce_p2p_stop(self._ctx)

    def failed(self) -> bool:
        return bool(self._lib.roce_p2p_failed(self._ctx))

    def error(self) -> str:
        raw = self._lib.roce_p2p_error(self._ctx)
        return raw.decode(errors="replace") if raw else ""

    def stats(self) -> dict[str, int | list[int] | None]:
        return {
            "sends_posted": int(self._lib.roce_p2p_stat(self._ctx, 0)),
            "acks_posted": int(self._lib.roce_p2p_stat(self._ctx, 1)),
            "writes_completed": int(self._lib.roce_p2p_stat(self._ctx, 2)),
            "path_slots": int(self._lib.roce_p2p_stat(self._ctx, 3)),
            "proxy_cpus": self._proxy_cpus(),
            "proxy_cpu_observed": (
                int(self._lib.roce_p2p_stat(self._ctx, 5)) - 1
                if self._lib.roce_p2p_stat(self._ctx, 5)
                else None
            ),
            "writes_completed_per_hca": [
                int(self._lib.roce_p2p_hca_stat(self._ctx, hca, 0))
                for hca in range(len(self.hca_names))
            ],
            "bytes_posted_per_hca": [
                int(self._lib.roce_p2p_hca_stat(self._ctx, hca, 1))
                for hca in range(len(self.hca_names))
            ],
        }

    def _proxy_cpus(self) -> list[int]:
        count = int(self._lib.roce_p2p_stat(self._ctx, 4))
        if count <= 0:
            return []
        out = (ctypes.c_int * count)()
        return [int(v) for v in out[: self._lib.roce_p2p_proxy_cpus(self._ctx, out, count)]]

    def close(self) -> None:
        ctx, self._ctx = self._ctx, None
        if ctx:
            self._lib.roce_p2p_destroy(ctx)

    def __del__(self) -> None:  # pragma: no cover - defensive teardown
        with contextlib.suppress(Exception):
            self.close()


__all__ = ["Layout", "P2PLayout", "P2PProxy", "Proxy", "load"]
