"""Node map schema and validation for the four Spark fabrics.

A node map (``nodes.json``) is the site's description of the fabric, not of a
model. For a cabled fabric (two nodes on one or two cables, three nodes in a
triangle, four nodes in a loop) each node lists which local RDMA devices
reach which peer rank (``roce_peer_hcas``) and the IPv4 ``/24`` of each cable
stripe (``roce_subnets``). For a switched fabric each node lists its rails
(``roce_hcas`` for one-shot, ``nccl_hcas`` for NCCL) and the rail subnets
shared by every node. Every check here runs before a node is contacted or a
queue pair is opened; it reports configuration mistakes, not whether a cable
or a switch actually delivers packets (the collective probe does that).
"""

from __future__ import annotations

import copy
import ipaddress
import json
import re
from pathlib import Path

from .gids import parse_gid_lines, port_gid_problems

SCHEMA_VERSION = 1
TRANSPORTS = (
    "oneshot-direct",   # 2 or 3 nodes, every pair cabled; one-shot direct + NCCL
    "nccl-direct",        # 2 or 3 nodes, every pair cabled; NCCL only
    "oneshot-chain3",   # 3 nodes in an open chain (0-1-2); one-shot rank-1 relay + NCCL/DirectMesh
    "oneshot-ring4",    # 4 nodes in a loop; one-shot host relay + NCCL ring
    "nccl-ring",          # 4 nodes in a loop; NCCL ring only
    "oneshot-mesh4",    # 4 nodes in a loop; one-shot over NIC forwarding + NCCL ring
    "oneshot-switched", # 2..16 nodes through a switch; one-shot direct + NCCL
    "nccl-switched",      # 2..16 nodes through a switch; NCCL only
)
CHAIN_TRANSPORTS = ("oneshot-chain3",)
RING_TRANSPORTS = ("nccl-ring", "oneshot-ring4", "oneshot-mesh4")
DIRECT_TRANSPORTS = ("oneshot-direct", "nccl-direct")
SWITCHED_TRANSPORTS = ("oneshot-switched", "nccl-switched")
CABLED_TRANSPORTS = DIRECT_TRANSPORTS + CHAIN_TRANSPORTS + RING_TRANSPORTS
ONESHOT_TRANSPORTS = ("oneshot-direct", "oneshot-chain3", "oneshot-ring4", "oneshot-mesh4", "oneshot-switched")
MAX_SWITCHED_NODES = 16  # the proxy's ROCE_MAX_PEERS
# DSCP 26 with ECN-capable transport, ECT(0): (26 << 2) | 2. A switch puts it in
# its lossless class; cabled links have no switch and send 0, the default.
SWITCHED_TRAFFIC_CLASS = 106
_NODE_FIELDS = {"name", "rank", "management_ip", "head", "roce_peer_hcas", "roce_subnets", "roce_hcas", "nccl_hcas",
                "management_interface", "mesh_ports", "mesh_hairpin_queue_size"}
_RETIRED_FIELDS = {
    "roce_traffic_class": f"the traffic class follows the fabric ({SWITCHED_TRAFFIC_CLASS} switched, 0 cabled); "
                          "delete the field",
    "roce_gid_index": "sparknet 0.5.0 finds each HCA's IPv4 RoCE v2 GID by address (in its roce_subnets "
                      "network) at setup, and NCCL scans for it with NCCL_IB_GID_INDEX unset; delete the field",
}
REMOVED_NODE_FIELDS = _RETIRED_FIELDS
# A socket interface is one wired device: loopback, container bridges and
# overlays, and wireless devices cannot carry the bootstrap reliably.
VIRTUAL_INTERFACES = ("lo", "docker", "br-", "veth", "virbr", "tailscale", "wl")
_INTERFACE_NAME = re.compile(r"[a-zA-Z0-9_.-]{1,15}")


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def node_by_name(nodes: dict, name: str) -> dict:
    for node in nodes.get("nodes", []):
        if node.get("name") == name:
            return node
    raise KeyError(f"node {name!r} is not in the map")


def node_by_rank(nodes: dict, rank: int) -> dict:
    for node in nodes.get("nodes", []):
        if node.get("rank") == rank:
            return node
    raise KeyError(f"rank {rank} is not in the map")


def head_node(nodes: dict) -> dict:
    heads = [n for n in nodes.get("nodes", []) if n.get("head")]
    if len(heads) != 1:
        raise ValueError("exactly one head node is required")
    return heads[0]


def fabric_kind(transport: str, node_count: int) -> str:
    """``direct2``, ``triangle3``, ``chain3``, ``ring4``, ``mesh4`` or ``switched``."""
    if transport in SWITCHED_TRANSPORTS:
        return "switched"
    if transport in CHAIN_TRANSPORTS:
        return "chain3"
    if transport == "oneshot-mesh4":
        return "mesh4"
    if transport in RING_TRANSPORTS:
        return "ring4"
    return "direct2" if node_count == 2 else "triangle3"


def uses_oneshot(transport: str) -> bool:
    return transport in ONESHOT_TRANSPORTS


def traffic_class(transport: str) -> int | None:
    """The traffic class both backends mark RoCE with: the lossless class behind a switch, else unset (0)."""
    return SWITCHED_TRAFFIC_CLASS if transport in SWITCHED_TRANSPORTS else None


def roce_topology(transport: str) -> str:
    """The runtime routing mode (``SPARKNET_ROCE_TOPOLOGY``) for a transport."""
    return {"oneshot-chain3": "chain3", "oneshot-ring4": "ring4", "oneshot-mesh4": "mesh4"}.get(transport, "direct")


def expected_peers(count: int, rank: int, transport: str) -> set[int]:
    """Ranks a node must have a physical route to under a cabled ``transport``."""
    if transport in CHAIN_TRANSPORTS:
        return {p for p in (rank - 1, rank + 1) if 0 <= p < count}
    if transport in RING_TRANSPORTS:
        return {(rank - 1) % count, (rank + 1) % count}
    return set(range(count)) - {rank}


def node_hcas(node: dict, transport: str) -> list[str]:
    """The local RDMA devices one-shot stripes over (switched: the rails; cabled: every routed device)."""
    if transport in SWITCHED_TRANSPORTS:
        return list(node.get("roce_hcas", []))
    return sorted({h for route in node.get("roce_peer_hcas", {}).values() if isinstance(route, list) for h in route})


def nccl_hcas(node: dict, transport: str) -> list[str]:
    """The devices NCCL may use: ``nccl_hcas`` when given (a second rail or cable), else the one-shot set."""
    return list(node.get("nccl_hcas") or node_hcas(node, transport))


def mesh_path_specs(rank: int, paths: int = 2) -> list[tuple[int, int]]:
    """(interface stripe, intermediate rank) pairs in reciprocal QP path order, four-node mesh."""
    if paths not in (2, 4):
        raise ValueError("mesh_paths must be 2 or 4")
    opposite = (rank + 2) % 4
    via = ((rank + 1) % 4, (rank - 1) % 4) if rank < opposite else ((rank - 1) % 4, (rank + 1) % 4)
    specs = [(0, via[0]), (1, via[1])]
    if paths == 4:
        specs += [(0, via[1]), (1, via[0])]
    return specs


def logical_peer_hcas(node: dict, transport: str, mesh_paths: int = 2) -> dict[str, list[str]]:
    """Physical cable routes stay authoritative; mesh4 adds the derived opposite-rank path."""
    routes = copy.deepcopy(node.get("roce_peer_hcas", {}))
    if transport == "oneshot-mesh4":
        rank = node["rank"]
        specs = mesh_path_specs(rank, mesh_paths)
        routes[str((rank + 2) % 4)] = [routes[str(peer)][lane] for lane, peer in specs]
    return routes


def _hca_list(value, *, minimum: int, maximum: int) -> str | None:
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        return f"needs {minimum} to {maximum} HCA names"
    if any(not isinstance(h, str) or not h for h in value):
        return "contains an empty HCA name"
    if len(set(value)) != len(value):
        return "repeats an HCA name"
    return None


def _subnet(raw) -> ipaddress.IPv4Network | None:
    try:
        net = ipaddress.IPv4Network(raw, strict=True)
        return net if net.prefixlen == 24 else None
    except (ValueError, TypeError, ipaddress.AddressValueError):
        return None


def problems(nodes: dict, transport: str, *, mesh_paths: int = 2) -> list[str]:
    """Every configuration mistake the map and transport selection contain."""
    errors: list[str] = []
    if transport not in TRANSPORTS:
        return [f"unknown fabric transport {transport!r}; choose one of {', '.join(TRANSPORTS)}"]
    if nodes.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    entries = nodes.get("nodes", [])
    count = len(entries)
    ranks = [n.get("rank") for n in entries]
    if transport in SWITCHED_TRANSPORTS:
        if not 2 <= count <= MAX_SWITCHED_NODES:
            errors.append(f"a switched fabric takes 2 to {MAX_SWITCHED_NODES} nodes, got {count}")
    elif transport in CHAIN_TRANSPORTS:
        if count != 3:
            errors.append(f"{transport} requires exactly three nodes in an open chain, got {count}")
    elif transport in RING_TRANSPORTS:
        if count != 4:
            errors.append(f"{transport} requires exactly four nodes in a cable loop, got {count}")
    elif count not in (2, 3):
        errors.append(f"{transport} requires two nodes on a cable or three in a triangle, got {count}"
                      + ("; four nodes without a switch use nccl-ring, oneshot-ring4 or oneshot-mesh4" if count == 4 else ""))
    if any(type(r) is not int for r in ranks) or sorted(ranks) != list(range(count)):
        return errors + [f"node ranks must be contiguous 0..{count - 1}, got {ranks}"]
    by_rank = {n["rank"]: n for n in entries}
    for field in ("name", "management_ip"):
        values = [n.get(field) for n in entries]
        if any(not isinstance(v, str) or not v for v in values) or len(set(values)) != count:
            errors.append(f"nodes must have distinct nonempty {field} values")
    for node in entries:
        for field in sorted(set(node) & set(_RETIRED_FIELDS)):
            errors.append(f"{node.get('name')}: {field} is no longer read: {_RETIRED_FIELDS[field]}")
        unknown = set(node) - _NODE_FIELDS - set(_RETIRED_FIELDS)
        if unknown:
            errors.append(f"{node.get('name')}: unknown fields {sorted(unknown)}")
        iface = node.get("management_interface")
        if iface is not None and (not isinstance(iface, str) or not _INTERFACE_NAME.fullmatch(iface)
                                  or iface.startswith(VIRTUAL_INTERFACES)):
            errors.append(f"{node.get('name')}: management_interface must name one wired interface, not a "
                          "loopback, container, overlay or wireless device")
    heads = [n for n in entries if n.get("head")]
    if len(heads) != 1 or heads[0]["rank"] != 0:
        errors.append("exactly one head node is required, at rank 0")
    if mesh_paths not in (2, 4) or (mesh_paths == 4 and transport != "oneshot-mesh4"):
        errors.append("mesh_paths must be 2, or 4 for oneshot-mesh4")
    if transport in SWITCHED_TRANSPORTS:
        return errors + _switched_problems(entries, transport)
    return errors + _cabled_problems(by_rank, count, transport)


def _switched_problems(entries: list[dict], transport: str) -> list[str]:
    errors: list[str] = []
    rails: dict[int, set[str]] = {}
    widths: set[tuple[int, int]] = set()
    for node in entries:
        name = node.get("name")
        if "roce_peer_hcas" in node:
            errors.append(f"{name}: a switched fabric has no per-peer cables; use roce_hcas and nccl_hcas")
        roce = node.get("roce_hcas")
        problem = _hca_list(roce, minimum=1, maximum=2)
        if problem:
            errors.append(f"{name}: roce_hcas {problem} (one-shot stripes over one or two rails)")
            continue
        nccl = node.get("nccl_hcas", roce)
        problem = _hca_list(nccl, minimum=1, maximum=4)
        if problem:
            errors.append(f"{name}: nccl_hcas {problem}")
            continue
        if not set(roce) <= set(nccl):
            errors.append(f"{name}: nccl_hcas must include every roce_hcas rail")
        subnets = node.get("roce_subnets", {})
        own: set[str] = set()
        for index, hca in enumerate(nccl):
            net = _subnet(subnets.get(hca))
            if net is None:
                errors.append(f"{name}: roce_subnets[{hca}] must name the rail's IPv4 /24 network")
                continue
            if str(net) in own:
                errors.append(f"{name}: each rail needs its own subnet; {net} is on two")
            own.add(str(net))
            rails.setdefault(index, set()).add(str(net))
        widths.add((len(roce), len(nccl)))
    if len(widths) > 1:
        errors.append(f"every node must have the same rail counts, found {sorted(widths)}")
    for index, nets in sorted(rails.items()):
        if len(nets) != 1:
            errors.append(f"rail {index} must use one subnet on every node, found {sorted(nets)}")
    return errors


def _cabled_problems(by_rank: dict[int, dict], count: int, transport: str) -> list[str]:
    errors: list[str] = []
    networks: dict[str, list] = {}
    for rank, node in by_rank.items():
        name = node.get("name")
        if "roce_hcas" in node:
            errors.append(f"{name}: roce_hcas describes a switched rail; cabled fabrics use roce_peer_hcas")
        expected = expected_peers(count, rank, transport)
        routes = node.get("roce_peer_hcas")
        if not isinstance(routes, dict) or set(routes) != {str(p) for p in expected}:
            errors.append(f"{name}: roce_peer_hcas must name peers {sorted(expected)} in cable/rank order")
            continue
        if transport == "oneshot-mesh4" and any(len(v) != 2 for v in routes.values() if isinstance(v, list)):
            errors.append(f"{name}: oneshot-mesh4 requires two stripes per cable")
        all_hcas: list[str] = []
        for peer, hcas in routes.items():
            problem = _hca_list(hcas, minimum=1, maximum=2)
            if problem:
                errors.append(f"{name}: route to rank {peer} {problem} (one cable, one or two stripes)")
                continue
            all_hcas.extend(hcas)
            reverse = by_rank[int(peer)].get("roce_peer_hcas", {})
            back = reverse.get(str(rank)) if isinstance(reverse, dict) else None
            if not isinstance(back, list) or len(back) != len(hcas):
                errors.append(f"{name}: link to rank {peer} must have reciprocal stripe counts")
            if transport in RING_TRANSPORTS or transport in CHAIN_TRANSPORTS or "roce_subnets" in node:
                for lane, hca in enumerate(hcas):
                    net = _subnet(node.get("roce_subnets", {}).get(hca))
                    if net is None:
                        errors.append(f"{name}: roce_subnets[{hca}] must name its cable's IPv4 /24 network")
                        continue
                    networks.setdefault(str(net), []).append((rank, int(peer), hca, lane))
        if len(set(all_hcas)) != len(all_hcas):
            errors.append(f"{name}: switchless links must use distinct local HCAs")
        extra = node.get("nccl_hcas")
        if extra is not None:
            problem = _hca_list(extra, minimum=1, maximum=4)
            if problem:
                errors.append(f"{name}: nccl_hcas {problem}")
            elif not set(all_hcas) <= set(extra):
                errors.append(f"{name}: nccl_hcas must include every routed HCA")
            elif (transport in RING_TRANSPORTS or transport in CHAIN_TRANSPORTS) and set(extra) != set(all_hcas):
                errors.append(f"{name}: a neighbour ring or chain has no spare rail; nccl_hcas must equal the routed HCAs")
            else:
                for hca in set(extra) - set(all_hcas):
                    if _subnet(node.get("roce_subnets", {}).get(hca)) is None:
                        errors.append(f"{name}: roce_subnets[{hca}] must name the second cable's IPv4 /24 network")
        if transport in ONESHOT_TRANSPORTS and len({len(v) for v in routes.values() if isinstance(v, list)}) != 1:
            errors.append(f"{name}: the one-shot runtime requires equal stripe counts for every peer")
    if transport in ONESHOT_TRANSPORTS:
        widths = {len(v) for n in by_rank.values() if isinstance(n.get("roce_peer_hcas"), dict)
                  for v in n["roce_peer_hcas"].values() if isinstance(v, list)}
        if len(widths) > 1:
            errors.append("the one-shot runtime requires one common stripe count across all ranks")
    for net, endpoints in networks.items():
        ranks_on = {r for r, _, _, _ in endpoints}
        if len(endpoints) != 2 or len(ranks_on) != 2:
            errors.append(f"subnet {net} must appear at exactly the two endpoints of one cable stripe, found {sorted(endpoints)}")
            continue
        (r1, p1, _, l1), (r2, p2, _, l2) = endpoints
        if p1 != r2 or p2 != r1:
            errors.append(f"subnet {net} joins ranks {r1} and {r2}, but their routes name other peers")
        if transport in ONESHOT_TRANSPORTS and l1 != l2:
            errors.append(f"subnet {net}: both endpoints must use the same stripe position (lane {l1} vs {l2})")
    return errors


def subset(nodes: dict, names: list[str]) -> dict:
    """A cabled map of just ``names``: a pair, triangle, or 3-node open chain carved out of a larger map.

    Ranks follow the order given (the first name is the head); routes, subnets
    and NCCL devices keep only what reaches the chosen peers. When every pair
    shares a cable (two neighbours of a ring, any two or three nodes of a
    triangle), the result validates as ``oneshot-direct``. When three nodes
    form an open chain (0-1 and 1-2 cabled, 0-2 uncabled — three adjacent nodes
    of a 4-node ring with zero recabling), the result validates as
    ``oneshot-chain3``.
    """
    if len(names) not in (2, 3):
        raise ValueError("a subset has two or three nodes")
    if len(set(names)) != len(names):
        raise ValueError("subset names must be distinct")
    chosen = [node_by_name(nodes, name) for name in names]
    if any(not isinstance(node.get("roce_peer_hcas"), dict) for node in chosen):
        raise ValueError("subset needs a cabled map (roce_peer_hcas); a switched map already reaches every peer")
    old_rank = {node["name"]: int(node["rank"]) for node in chosen}
    new_rank = {name: index for index, name in enumerate(names)}
    # Check whether three chosen nodes form an open chain (0-1, 1-2 cabled; 0-2 uncabled).
    chain3 = False
    if len(names) == 3:
        r0_has_2 = isinstance(chosen[0]["roce_peer_hcas"].get(str(old_rank[names[2]])), list)
        r2_has_0 = isinstance(chosen[2]["roce_peer_hcas"].get(str(old_rank[names[0]])), list)
        if not r0_has_2 and not r2_has_0:
            chain3 = True
    result = []
    for node in chosen:
        routes: dict[str, list[str]] = {}
        subnets: dict[str, str] = {}
        my_new = new_rank[node["name"]]
        for peer_name in names:
            if peer_name == node["name"]:
                continue
            peer_new = new_rank[peer_name]
            if chain3 and abs(my_new - peer_new) > 1:
                continue
            route = node["roce_peer_hcas"].get(str(old_rank[peer_name]))
            if not isinstance(route, list) or not route:
                raise ValueError(f"{node['name']} and {peer_name} share no cable in this map")
            routes[str(peer_new)] = list(route)
            for hca in route:
                if hca in node.get("roce_subnets", {}):
                    subnets[hca] = node["roce_subnets"][hca]
        routed = [hca for route in routes.values() for hca in route]
        # A second cable to a chosen peer stays NCCL's: keep an extra device only
        # when its subnet also appears at a chosen peer.
        peer_subnets = {net for peer in chosen if peer is not node for net in peer.get("roce_subnets", {}).values()}
        extra = [hca for hca in node.get("nccl_hcas", []) if hca not in routed
                 and node.get("roce_subnets", {}).get(hca) in peer_subnets]
        new = {"name": node["name"], "rank": my_new, "management_ip": node["management_ip"],
               "head": my_new == 0}
        for key in ("management_interface",):
            if key in node:
                new[key] = node[key]
        new["roce_peer_hcas"] = dict(sorted(routes.items(), key=lambda item: int(item[0])))
        if extra and not chain3:
            new["nccl_hcas"] = routed + extra
            for hca in extra:
                subnets[hca] = node["roce_subnets"][hca]
        if subnets:
            new["roce_subnets"] = subnets
        result.append(new)
    document = {"schema_version": nodes.get("schema_version", SCHEMA_VERSION), "ssh_user": nodes.get("ssh_user"), "nodes": result}
    target_transport = "oneshot-chain3" if chain3 else "oneshot-direct"
    errors = problems(document, target_transport)
    if errors:
        label = "chain3" if chain3 else "direct"
        raise ValueError(f"the subset is not a {label} fabric: " + "; ".join(errors))
    return document


def gid_subnet_problems(node: dict, *args: object) -> list[str]:
    """Compare live ``show_gids``-style lines with the declared subnets.

    Each line is ``<hca> <index> <RoCE version> <gid or ::ffff:a.b.c.d> <netdev>``.
    Every HCA the map gives a subnet must carry exactly one IPv4 RoCE v2 GID,
    in that subnet, at whatever index (``sparknet.topology.gids``).
    """
    show_gids_output = str(args[-1])
    tables = parse_gid_lines(show_gids_output)
    return [f"{node.get('name')}: {problem}" for hca, subnet in node.get("roce_subnets", {}).items()
            for problem in port_gid_problems(hca, tables.get(hca, []), subnet)]


__all__ = [
    "CABLED_TRANSPORTS", "CHAIN_TRANSPORTS", "DIRECT_TRANSPORTS", "MAX_SWITCHED_NODES", "RING_TRANSPORTS", "ONESHOT_TRANSPORTS",
    "REMOVED_NODE_FIELDS", "SCHEMA_VERSION", "SWITCHED_TRAFFIC_CLASS", "SWITCHED_TRANSPORTS", "TRANSPORTS",
    "VIRTUAL_INTERFACES", "expected_peers", "fabric_kind", "gid_subnet_problems", "head_node", "load",
    "logical_peer_hcas", "mesh_path_specs", "nccl_hcas", "node_by_name", "node_by_rank", "node_hcas",
    "problems", "roce_topology", "subset", "traffic_class", "uses_oneshot",
]
