"""Recognized 0731 decode ports projected by forecast.graph.extract.

Edges are [producer, slot or output, consumer, argument or return index].
All indices are zero based. The CSV digest includes the header and LF after
every row. JSON digests use json.dumps(obj, sort_keys=True).encode().

This summary omits arbitrary uses, aliases and most parameters. It cannot
establish exclusive ownership, memory traffic or actual collective calls.
"""
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import re


SIDES = "AB" * 40 + "ACACA"
SLOT_BYTES = (32768, 16, 64, 8192, 16384, 8192)
CSV_HEADER = ("source", "slot_or_output", "destination", "argument_or_return_index")
# Hash the mapping including rank numbers, not just a set of fingerprints.
# References: global-compatibility/evidence, graph-rematch/evidence and forecast/rematch/evidence.
ARCHIVED_RANKS = {
    "mk_p0_3": "71030398fbb279bb5d987eeb551c200d7f2ee999ad65710a440729ee403b1a59",
    "rkf_r2sub": "b19b3beafb605fb28d03a85cd7c6919b8cc89614b6d99137ba48bcf2459a3d7c",
    "rkf_row2": "b5a5792d7cc883e87554c9fb124c289dd42c232c7e7c739e4dfd4e109d9568e6",
    "rkf_plaina": "8da0ed629569dd050a0bf5d7aee0203c776ec9933c8fddd5ffc92604032ee534",
    "rkf_optb": "4a9a6117ebb18d412f1ed850ae78dfb5cc7c4d83d2de8c4ff28b293a03c8c54c",
}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def successor(bridge):
    """Consumer of slot 0 at argument 1 in the frozen decode topology."""
    _check(type(bridge) is int and 0 <= bridge < len(SIDES), "expected bridge index 0..84")
    return "post" if bridge == len(SIDES) - 1 else f"bridge_{bridge+1}"


def _validate(graph):
    required = {"backbone_sha256", "topology"}
    _check(type(graph) is dict and set(graph) in (required, required | {"namespace"}), "graph fields")
    # The bundled forecast/graph.json omits namespace. Only its exact topology
    # and eight original v21 fingerprints qualify for the legacy form.
    namespace = graph.get("namespace", "mk_p0_3")
    _check(type(namespace) is str and re.fullmatch(r"mk_p0_3|rkf_[a-z0-9]+", namespace), "namespace")
    ranks = graph["backbone_sha256"]
    _check(type(ranks) is dict and set(ranks) == set("01234567"), "expected ranks 0..7")
    _check(all(type(x) is str and re.fullmatch(r"[0-9a-f]{64}", x) for x in ranks.values()),
           "invalid rank SHA-256")
    _check(len(set(ranks.values())) == 8, "repeated rank fingerprint")
    identity = _digest(ranks)
    if namespace in ARCHIVED_RANKS:
        _check(identity == ARCHIVED_RANKS[namespace], "archived rank fingerprint drift")
    else:
        _check(identity not in ARCHIVED_RANKS.values(), "renamed archived graph")
    topology = graph["topology"]
    _check(type(topology) is dict and set(topology) == {"sides", "order", "aux_indices"}, "topology fields")
    _check(type(topology["sides"]) is str and topology["sides"] == SIDES, "decode side sequence")
    aux = topology["aux_indices"]
    _check(type(aux) is list and aux == [81, 83] and all(type(i) is int for i in aux), "auxiliary exports")
    order = topology["order"]
    _check(type(order) is list and len(order) == 301 and all(type(x) is str for x in order), "call order")
    return namespace, identity, topology


def _expand(topology):
    order = ["attention"]
    source, output = "attention_init", "out1"
    edges = []
    for i, side in enumerate(topology["sides"]):
        order.append("bridge")
        bridge, target = f"bridge_{i}", successor(i)
        edges.append([source, output, bridge, 0])
        edges.extend([bridge, slot, target, slot+1] for slot in range(3))
        if side == "A":
            order.extend(("moe", "shared", "add", "tp"))
            moe, shared, add, tp = (f"{op}_{i}" for op in ("moe", "shared", "add", "tp"))
            # Slots 3 and 4 feed different arguments. The second read of 3
            # stays visible in the edge list even though the value is shared.
            edges.extend([bridge, slot, moe, arg] for arg, slot in enumerate((3, 4, 3)))
            edges.extend(([moe, 0, shared, 0], [shared, "value", add, 0],
                          [moe, 1, add, 1], [add, "value", tp, 0]))
            source, output = tp, "value"
        else:
            order.append("attention")
            source, output = f"attention_{i}", "out1"
            edges.append([bridge, 3, source, 0])
            if side == "C":
                edges.append([bridge, 5, "return", 1 + topology["aux_indices"].index(i)])
    order.append("post")
    edges.append([source, output, "post", 0])
    _check(order == topology["order"], "unsupported call order")
    _check(len(edges) == len({(dst, arg) for _, _, dst, arg in edges}) == 686, "consumer port collision")
    return edges


def describe(graph):
    """Validate the record, then derive one canonical recognized port relation per reader."""
    namespace, rank_digest, topology = _validate(graph)
    edges = _expand(topology)
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerow(CSV_HEADER)
    writer.writerows(edges)
    reads = [(src, slot) for src, slot, _, _ in edges if src.startswith("bridge_")]
    distinct = set(reads)
    demand = Counter(slot for _, slot in reads)
    slot0 = [dst for src, slot, dst, arg in edges if src.startswith("bridge_") and slot == 0 and arg == 1]
    _check(slot0 == [successor(i) for i in range(85)], "slot 0 consumers")
    calls = Counter(topology["order"])
    return dict(
        namespace=namespace, graph_sha256=_digest(graph), topology_sha256=_digest(topology),
        rank_table_sha256=rank_digest, rank_count=len(graph["backbone_sha256"]),
        archive_match=namespace in ARCHIVED_RANKS,
        ports_sha256=sha256(csv_text.getvalue().encode()).hexdigest(),
        call_count=len(topology["order"]), calls=dict(calls), site_counts=dict(Counter(SIDES)),
        edge_count=len(edges), edges=edges, slot0_successors=slot0,
        bridge_slot_demands=[demand[i] for i in range(6)], bridge_reads=len(reads),
        distinct_bridge_slots=len(distinct), slot_bytes_per_row=list(SLOT_BYTES),
        bridge_outputs_bytes_per_equal_row=sum(SLOT_BYTES[k] for _, k in distinct),
        bridge_operand_bytes_per_equal_row=sum(SLOT_BYTES[k] for _, k in reads),
        conditional_collective_sites=calls["shared"] + calls["tp"], measured_collectives=None,
        scope="recognized_decode_ports", complete_use_def=False, physical_traffic_bytes=None,
        can_dispatch=False, can_prune=False, authorizes_speed_claim=False,
    )
