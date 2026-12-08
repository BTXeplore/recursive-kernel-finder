"""Bind the reviewed normalization candidate to actual SSA edges and named ABI ports."""
from collections import defaultdict
from .search import RegionSearch


def proposals(g, variants, soc):
    by_port = {p: (i, n) for i, n in enumerate(g.nodes) for p in n.ports()}
    users = defaultdict(list)
    for i, node in enumerate(g.nodes):
        for port, ref in enumerate(node.inputs):
            users[ref].append((i, port))
    table = {(v["adds"], v["smooth"], v["view"]): v for v in variants}
    engine = RegionSearch(g)
    matches = []
    for i, norm in enumerate(g.nodes):
        if norm.op != "rms_add":
            continue
        y, rstd, x = norm.ports()
        routes = [(y, None), *((g.nodes[j].ports()[0], j) for j, port in users[y] if g.nodes[j].op == "view")]
        for feed, view in routes:
            dqs = [j for j, port in users[feed] if port == 0 and g.nodes[j].op == "quant_rows"]
            if not dqs:
                continue
            smooth = sum(len(g.nodes[j].inputs) == 2 for j in dqs)
            adds = []
            acc = norm.inputs[0]
            while acc in by_port and by_port[acc][1].op == "add":
                j, add = by_port[acc]
                adds.append(j)
                acc = add.inputs[0]
            v = table.get((len(adds), smooth, view is not None))
            if not v or len(dqs) != max(1, smooth):
                continue
            group = frozenset([*adds, i, *dqs, *([] if view is None else [view])])
            reasons = []
            if soc not in ("Ascend910B", "Ascend910_93"):
                reasons.append("platform")
            if g.values[x].dtype not in ("f16", "bf16") or not 1 <= len(g.values[x].shape) <= 8:
                reasons.append("descriptor")
            if any(any(g.values[p] != g.values[x] for p in g.nodes[j].inputs) for j in adds):
                reasons.append("broadcast_residual")
            if any(g.nodes[j].inputs[1] in by_port and by_port[g.nodes[j].inputs[1]][1].op == "add" for j in adds):
                reasons.append("noncanonical_add_branch")
            if len(users[feed]) + g.outputs.count(feed) != len(dqs) + 1:
                reasons.append("normalized_fanout")
            if view is not None and (users[y] != [(view, 0)] or y in g.outputs):
                reasons.append("view_fanout")
            if view is not None and g.values[feed].shape != g.values[x].shape:
                reasons.append("replacement_loses_view_shape")
            if norm.attrs["epsilon"] != 1e-6:
                reasons.append("epsilon_transfer_unverified")
            if rstd in g.outputs or users[rstd]:
                reasons.append("missing_rstd")
            abi = {g.nodes[dqs[0]].ports()[0]: 0, x: 2, feed: 3, g.nodes[dqs[0]].ports()[1]: 4}
            if len(dqs) == 2:
                abi.update(zip(g.nodes[dqs[1]].ports(), (1, 5)))
            region = engine.certify(group)
            if region is None or set(region.writes) - abi.keys():
                reasons.append("unexported_live_port_or_cycle")
            if adds:
                reasons.append("addition_order_and_rounding")
            matches.append({"nodes": sorted(group), "variant": [len(adds), smooth, view is not None],
                            "port_map": abi, "abi_order": sorted(abi.values()), "rejections": reasons,
                            "vendor_status": "rejected" if reasons else "unresolved_kernel_equivalence"})
    return matches
