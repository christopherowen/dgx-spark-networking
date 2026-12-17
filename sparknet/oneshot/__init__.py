"""``sparknet.oneshot``: One-shot RDMA collectives for multi-node tensor parallelism on DGX Spark.

Target: Spark nodes joined by their ConnectX-7 200 GbE ports without a switch,
one GPU per node. The GB10's unified memory lets the NIC RDMA-write straight
into pinned host memory that the GPU kernel then reads in place, so the
protocol needs no GPUDirect RDMA (dmabuf or peermem) to run; the transport
boundary in ``sparknet.transport`` is where a GPU-initiated path replaces the
host proxy later.

``AllReduce`` is the runtime (``from_exchange_group``, ``prepare``,
``should_allreduce``, ``all_reduce``, ``should_all_gather``, ``all_gather``,
``capture``, ``check_health``, ``failure``, ``set_timeout_ms``, ``poisoned``,
``stats``, ``close``).
See ``runtime.py`` for the protocol and the contract, and ``docs/oneshot.md``.

Importing this package imports torch. The TileLang kernels are compiled when
launchers are prepared.
"""

from __future__ import annotations

from collections.abc import Callable

from ._freeze import (
    KernelResolutionFrozenError,
    freeze_kernel_resolution,
    kernel_resolution_frozen,
    thaw_kernel_resolution,
)
from ._proxy import (
    HostBusyCallbacks,
    abi_version as proxy_abi_version,
    get_host_busy,
    get_host_busy_callbacks,
    get_host_poll_busy,
    get_host_wake,
    host_busy,
    host_busy_enter,
    host_busy_exit,
    host_busy_exit_cb_addr,
    host_poll_busy_enter,
    host_poll_busy_exit,
    host_poll_busy_exit_cb_addr,
    is_loaded as proxy_loaded,
    set_host_wake,
    wake_all as wake_proxies,
)
from .mesh import (
    ROCE_MESH_MAX_SEGS,
    BandedExchange,
    DirectMesh,
)
from .p2p import (
    DEFAULT_P2P_PACK_BYTES,
    DEFAULT_P2P_SLOT_BYTES,
    DEFAULT_P2P_TIMEOUT_MS,
    RoceOneshotP2P as P2P,
)
from .runtime import (
    API_VERSION,
    DEFAULT_MAX_GATHER_BYTES,
    DEFAULT_MAX_SIZE,
    SUPPORTED_DTYPES,
    SUPPORTED_WORLD_SIZES,
    TOPOLOGIES,
    RoceOneshotAllReduce as AllReduce,
    discover_hcas,
    is_supported,
)


def collective_kernel_builders() -> dict[str, Callable]:
    """Return the four TileLang collective kernel builders keyed by collective name.

    Intended for downstream kernel-inspection and PDL-verification suites so
    they do not need to import private ``_*_tilelang`` modules directly.
    """
    from ._allgather_tilelang import _build as build_allgather
    from ._exchange_tilelang import _build as build_exchange
    from ._oneshot_tilelang import _build as build_allreduce
    from ._reducescatter_tilelang import _build as build_reducescatter

    return {
        "allreduce": build_allreduce,
        "allgather": build_allgather,
        "reducescatter": build_reducescatter,
        "exchange": build_exchange,
    }


__all__ = [
    "API_VERSION",
    "AllReduce",
    "DEFAULT_MAX_GATHER_BYTES",
    "DEFAULT_MAX_SIZE",
    "DEFAULT_P2P_PACK_BYTES",
    "DEFAULT_P2P_SLOT_BYTES",
    "DEFAULT_P2P_TIMEOUT_MS",
    "BandedExchange",
    "DirectMesh",
    "HostBusyCallbacks",
    "KernelResolutionFrozenError",
    "P2P",
    "ROCE_MESH_MAX_SEGS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_WORLD_SIZES",
    "TOPOLOGIES",
    "collective_kernel_builders",
    "discover_hcas",
    "freeze_kernel_resolution",
    "get_host_busy",
    "get_host_busy_callbacks",
    "get_host_poll_busy",
    "get_host_wake",
    "host_busy",
    "host_busy_enter",
    "host_busy_exit",
    "host_busy_exit_cb_addr",
    "host_poll_busy_enter",
    "host_poll_busy_exit",
    "host_poll_busy_exit_cb_addr",
    "is_supported",
    "kernel_resolution_frozen",
    "proxy_abi_version",
    "proxy_loaded",
    "set_host_wake",
    "thaw_kernel_resolution",
    "wake_proxies",
]
