"""Per-node environment for a transport: the one-shot routes or rails, and the NCCL fabric policy."""

from __future__ import annotations

import json

from .nodes import (
    CHAIN_TRANSPORTS,
    RING_TRANSPORTS,
    SWITCHED_TRANSPORTS,
    logical_peer_hcas,
    nccl_hcas,
    node_hcas,
    roce_topology,
    traffic_class,
    uses_oneshot,
)

# NCCL policy for a neighbour ring (four nodes in cable order). These are the
# settings the four-node qualification depends on; channel counts and buffers
# come from the tuning profile (``sparknet.nccl.profiles``). Direct and
# switched fabrics keep NCCL's own topology and algorithm selection.
RING_ENV = {
    "NCCL_ALGO": "Ring",
    # NCCL 2.30.7 init.cc gates runtimeConn on cuMemSupport. Without this,
    # communicator initialization eagerly connects non-neighbour trees/PAT.
    "NCCL_CUMEM_ENABLE": "1",
    "NCCL_CUMEM_HOST_ENABLE": "0",
    "NCCL_RUNTIME_CONNECT": "1",
    "NCCL_PAT_ENABLE": "0",
    "NCCL_NVLS_ENABLE": "0",
    "NCCL_COLLNET_ENABLE": "0",
    "NCCL_MNNVL_ENABLE": "0",
    "NCCL_RMA_DISABLE": "1",
    "NCCL_GIN_ENABLE": "0",
    "NCCL_NET": "IB",
    "NCCL_NET_PLUGIN": "none",
    "NCCL_IB_DISABLE": "0",
    "NCCL_IB_MERGE_NICS": "1",
    "NCCL_IB_SUBNET_AWARE_ROUTING": "1",
    "NCCL_IB_SUBNET_PREFIX_LEN": "24",
    "NCCL_IB_ADDR_FAMILY": "AF_INET",
    "NCCL_IB_ROCE_VERSION_NUM": "2",
    "NCCL_P2P_DISABLE": "1",
    "NCCL_SHM_DISABLE": "1",
}

# Keys that must never be set on a neighbour ring: they would let NCCL build
# routes through ranks that have no cable.
FORBIDDEN_RING_KEYS = ("NCCL_ALGO_PLUGIN", "NCCL_TUNER_PLUGIN", "NCCL_GRAPH_FILE", "NCCL_TOPO_FILE")

# GID_INDEX is retired (the runtime refuses it), so a stale value in ``base`` is dropped too.
_ROCE_KEYS = ("PEER_HCAS", "TOPOLOGY", "HCA", "SUBNETS", "GID_INDEX", "TRAFFIC_CLASS")
# NCCL settings the renderer writes from the node map and the transport.
OWNED_KEYS = ("NCCL_IB_HCA", "NCCL_IB_TC")


def node_environment(
    nodes: dict,
    node: dict,
    *,
    transport: str,
    base: dict[str, str] | None = None,
    mesh_paths: int = 2,
) -> dict[str, str]:
    """The environment one rank needs for ``transport`` on top of ``base``.

    Emits the ``SPARKNET_ROCE_*`` settings, the one-shot HCAs' cable subnets
    among them: the proxy finds each HCA's source GID in its subnet. No GID
    index is rendered for either library; NCCL scans by address family and
    RoCE version. Stale routing keys in ``base`` are replaced, never merged.
    """
    env = {k: str(v) for k, v in (base or {}).items()}
    for key in list(env):
        if any(key == f"SPARKNET_ROCE_{name}" for name in _ROCE_KEYS):
            env.pop(key)

    def put(name: str, value: str) -> None:
        env[f"SPARKNET_ROCE_{name}"] = value

    if uses_oneshot(transport):
        put("TOPOLOGY", roce_topology(transport))
        if transport in SWITCHED_TRANSPORTS:
            # A clique over the switch: the same rails reach every peer.
            put("HCA", ",".join(node_hcas(node, transport)))
        else:
            put("PEER_HCAS", json.dumps(logical_peer_hcas(node, transport, mesh_paths), separators=(",", ":")))
        if not ("roce_gid_index" in node and base and base.get("NCCL_IB_GID_INDEX")):
            declared = node.get("roce_subnets", {})
            subnets = {hca: declared[hca] for hca in node_hcas(node, transport) if hca in declared}
            if subnets:
                put("SUBNETS", json.dumps(subnets, separators=(",", ":")))
    if transport in RING_TRANSPORTS or transport in CHAIN_TRANSPORTS:
        env.update(RING_ENV)
    # '=' makes NCCL match device names exactly rather than by prefix.
    env["NCCL_IB_HCA"] = "=" + ",".join(nccl_hcas(node, transport))
    if "roce_gid_index" in node and base and base.get("NCCL_IB_GID_INDEX"):
        env["NCCL_IB_GID_INDEX"] = str(node["roce_gid_index"])
        if uses_oneshot(transport):
            put("GID_INDEX", str(node["roce_gid_index"]))
    marking = traffic_class(transport)
    if marking is not None:
        env["NCCL_IB_TC"] = str(marking)
        if uses_oneshot(transport):
            put("TRAFFIC_CLASS", str(marking))
    iface = node.get("management_interface")
    if iface:
        # '=' makes NCCL match the interface name exactly rather than by prefix.
        env.update(NCCL_SOCKET_IFNAME="=" + iface, GLOO_SOCKET_IFNAME=iface, TP_SOCKET_IFNAME=iface)
    return env


def base_problems(base: dict[str, str]) -> list[str]:
    """Settings a deployment wrote by hand that the renderer owns: they would duplicate or contradict the node map."""
    owned = set(OWNED_KEYS) | {f"SPARKNET_ROCE_{name}" for name in _ROCE_KEYS if name != "GID_INDEX"}
    return [f"{key} is rendered from the node map and the transport; remove it from the environment"
            for key in sorted(base) if key in owned] + gid_setting_problems(base)


def gid_setting_problems(env: dict[str, str]) -> list[str]:
    """A fixed GID slot for either library: the slot of the IPv4 RoCE v2 GID moves when a link flaps under live RDMA."""
    errors = []
    if env.get("NCCL_IB_GID_INDEX"):
        errors.append("NCCL_IB_GID_INDEX pins NCCL to one GID slot, and the IPv4 RoCE v2 GID moves to another when "
                      "a link flaps under live RDMA; unset it so NCCL finds the GID by NCCL_IB_ADDR_FAMILY and "
                      "NCCL_IB_ROCE_VERSION_NUM, as the one-shot proxy does by subnet")
    if env.get("SPARKNET_ROCE_GID_INDEX"):
        errors.append("SPARKNET_ROCE_GID_INDEX is no longer read: the one-shot proxy finds each HCA's IPv4 RoCE v2 "
                      "GID in its SPARKNET_ROCE_SUBNETS network")
    return errors


def environment_problems(env: dict[str, str], transport: str, node_count: int) -> list[str]:
    """Settings in ``env`` that contradict the transport's fabric policy."""
    errors = gid_setting_problems(env)
    if transport in RING_TRANSPORTS or transport in CHAIN_TRANSPORTS:
        for key, value in RING_ENV.items():
            if str(env.get(key)) != value:
                errors.append(f"{transport} requires {key}={value}")
        channels = [str(env.get(k)) for k in ("NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS")]
        allowed = ("1", "2", "4", "8") if node_count in (3, 4) else ("1",)
        if channels[0] not in allowed or channels[0] != channels[1]:
            errors.append(f"{transport} requires matching NCCL_MIN_NCHANNELS and NCCL_MAX_NCHANNELS in {', '.join(allowed)}")
        for key in FORBIDDEN_RING_KEYS:
            if env.get(key):
                errors.append(f"{transport} cannot override topology/algorithm through {key}")
    topology = roce_topology(transport)
    if "SPARKNET_ROCE_TOPOLOGY" in env and env["SPARKNET_ROCE_TOPOLOGY"] != topology:
        errors.append(f"SPARKNET_ROCE_TOPOLOGY must be {topology} for {transport}")
    if not uses_oneshot(transport):
        for key in ("SPARKNET_ROCE_PEER_HCAS", "SPARKNET_ROCE_HCA"):
            if key in env:
                errors.append(f"{transport} carries every collective on NCCL; {key} must not be set")
    return errors


__all__ = ["FORBIDDEN_RING_KEYS", "OWNED_KEYS", "RING_ENV", "base_problems", "environment_problems",
           "gid_setting_problems", "node_environment"]
