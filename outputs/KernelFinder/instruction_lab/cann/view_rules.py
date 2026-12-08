"""Compose dense trailing-axis rewrites inside any legal region, preserving its real cut."""
from .admission import Body


def sites(g, region, parent, *, include_identity=False):
    found = {}
    selected = set(region.ids)
    for i in region.ids:
        node = g.nodes[i]
        if node.op not in ("add", "bias_add", "quant_rows"):
            continue
        positions = range(2) if node.op == "add" else (0,)
        for j in positions:
            p = node.inputs[j]
            view_id, slot = parent.get(p, (-1, -1))
            if view_id not in selected or slot != 0:
                continue
            view = g.nodes[view_id]
            if view.op != "view":
                continue
            src, dst = g.values[view.inputs[0]], g.values[p]
            if not src.shape or not dst.shape or src.shape[-1] != dst.shape[-1]:
                continue
            if src.shape == dst.shape and not include_identity:
                continue
            if node.op != "quant_rows" and g.values[node.inputs[1-j]].shape != dst.shape[-1:]:
                continue
            found[i] = (j, view)
            break
    return found


def stage_body(g, order, reads, exports, rewrites):
    # Count original view users after rewriting operands. A visible or shared view survives.
    args = {i: list(g.nodes[i].inputs) for i in order}
    for i, (j, view) in rewrites.items():
        args[i][j] = view.inputs[0]
    needed = set(exports).union(*args.values())
    body = Body(g, reads)
    local = {p: p for p in reads}
    for i in order:
        n = g.nodes[i]
        if n.op == "view" and n.ports()[0] not in needed:
            continue
        refs = body.emit(n.op, [local[p] for p in args[i]], n.attrs)
        if i in rewrites:
            refs = [r if body.types[r] == desc else body.emit("view", [r], {"shape": desc.shape})[0]
                    for r, desc in zip(refs, n.outputs, strict=True)]
        local.update(zip(n.ports(), refs, strict=True))
    return body, local


def compose_views(g, region, parent, ports, profiles):
    rewrites, steps, sources = {}, [], {}
    for i, (operand, view) in sites(g, region, parent).items():
        quant = g.nodes[i].op == "quant_rows"
        family = "MultiAddRmsNormDynamicQuant" if quant else "MatMulReshapeBiasAdd"
        if family not in profiles:
            continue
        rewrites[i] = (operand, view)
        steps.append({"node": i, "operand": operand, "rule": "quant_before_view" if quant else "bias_before_view"})
        p = profiles[family]
        sources[family] = {"repo": p["repo"], "commit": p["commit"], "source_sha256": p["sha256"]}
    if not rewrites or not region.writes:
        return None
    body, local = stage_body(g, region.ids, region.reads, region.writes, rewrites)
    name = "RKF/dense-views/" + "-".join(map(str, region.ids))
    patch = {"id": name, "group": [i+1 for i in region.ids], "imports": [ports[p] for p in region.reads],
             "body": body.code, "slots": [[j, local[p]] for j, p in enumerate(region.writes)],
             "bindings": [[ports[p], j] for j, p in enumerate(region.writes)]}
    return patch, {"profile": "RKF", "strategy": "compose_dense_views", "nodes": region.ids,
                   "rewrites": steps, "sources": sources}
