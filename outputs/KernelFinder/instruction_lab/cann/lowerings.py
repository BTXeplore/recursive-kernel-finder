"""Match pinned port DAGs inside the existing search budget and emit explicit RKF stage programs."""
from collections import defaultdict
from itertools import combinations

from .admission import check, wire_graph
from .records import DATA, digest, encoded, read, write_json
from .view_rules import compose_views, sites, stage_body


def ref(text):
    node, slot = text.split(".")
    return int(node), int(slot)


def template_sinks(template):
    used = {ref(p)[0] for n in template for p in n["inputs"] if "." in p}
    return [i for i in range(len(template)) if i not in used]


def match_sinks(g, template, sinks, roots, parent):
    """Bind backwards from sinks. Input positions fix all predecessors, even on variadic sums."""
    if len(roots) != len(sinks):
        return None
    # The only multi-sink profile has interchangeable quantizer roles. Order them by source ordinal.
    pending = list(zip(sinks, roots))
    mapped, inverse, inputs = {}, {}, {}
    while pending:
        t, i = pending.pop()
        if t in mapped or i in inverse:
            if mapped.get(t) != i:
                return None
            continue
        spec, node = template[t], g.nodes[i]
        if spec["op"] != node.op or spec["arity"] != len(node.outputs):
            return None
        args = spec["inputs"]
        if node.op == "view" and args[-1] in ("shape", "const_shape"):
            args = args[:-1]  # Static IR carries the shape as an attribute.
        if len(args) != len(node.inputs):
            return None
        mapped[t], inverse[i] = i, t
        for name, port in zip(args, node.inputs):
            src = parent.get(port)
            if "." in name:
                j, k = ref(name)
                if not src or k != src[1]:
                    return None
                pending.append((j, src[0]))
            elif inputs.setdefault(name, port) != port:
                return None
    if len(mapped) != len(template) or any(p in parent and parent[p][0] in inverse for p in inputs.values()):
        return None
    return tuple(mapped[i] for i in range(len(template)))


def bind(g, ids, template, parent):
    selected = set(ids)
    internal = {parent[p][0] for i in ids for p in g.nodes[i].inputs if p in parent and parent[p][0] in selected}
    roots = [i for i in ids if i not in internal]
    mapped = match_sinks(g, template, template_sinks(template), roots, parent)
    return [g.nodes[i] for i in mapped] if mapped and set(mapped) == selected else None


def propose_regions(g, profiles, max_nodes, probe_budget):
    """Try the largest source DAGs first. Bound failed anchor probes as well as nominated groups."""
    at_op, shared = defaultdict(list), defaultdict(list)
    parent = {p: (i, j) for i, n in enumerate(g.nodes) for j, p in enumerate(n.ports())}
    for i, n in enumerate(g.nodes):
        at_op[n.op].append(i)
        if n.op == "quant_rows":
            shared[n.inputs[0]].append(i)
    patterns = sorted((v["nodes"] for profile in profiles.values() for v in profile["variants"]
                       if len(v["nodes"]) <= max_nodes), key=len, reverse=True)
    found = {}
    probes = 0
    for pattern in patterns:
        sinks = template_sinks(pattern)
        if len(sinks) == 1:
            anchors = ((i,) for i in at_op[pattern[sinks[0]]["op"]])
        elif len(sinks) == 2 and all(pattern[i]["op"] == "quant_rows" for i in sinks):
            anchors = (pair for peers in shared.values() for pair in combinations(peers, 2))
        else:
            continue
        for roots in anchors:
            if probes == probe_budget:
                return list(found), {"probes": probes, "complete": False, "unique_groups": len(found)}
            probes += 1
            mapped = match_sinks(g, pattern, sinks, roots, parent)
            if mapped:
                found[tuple(sorted(mapped))] = None
    return list(found), {"probes": probes, "complete": True, "unique_groups": len(found)}


def output_slots(bound, family):
    if family == "MultiAddRmsNormDynamicQuant":
        norm = next(n for n in bound if n.op == "rms_add")
        view = next((n for n in bound if n.op == "view"), None)
        quant = [n.ports() for n in bound if n.op == "quant_rows"]
        slots = {0: quant[0][0], 2: norm.ports()[2], 3: (view or norm).ports()[0], 4: quant[0][1]}
        if len(quant) == 2:
            slots.update({1: quant[1][0], 5: quant[1][1]})
        return slots
    if family == "AddLayerNorm":
        return dict(enumerate([*bound[-1].ports(), bound[0].ports()[0]]))
    return {0: bound[-1].ports()[0]}


def emit_stage(g, region, bound, family, strategy, ports, parent, binding):
    slots = output_slots(bound, family)
    rewrites = {} if strategy == "ordered" else sites(g, region, parent, include_identity=True)
    if strategy != "ordered" and not rewrites:
        raise ValueError("view does not preserve the trailing-axis contract")
    order = [parent[n.ports()[0]][0] for n in bound]
    body, local = stage_body(g, order, region.reads, slots.values(), rewrites)
    return {"group": [i+1 for i in region.ids], "imports": [ports[p] for p in region.reads], "body": body.code,
            "slots": [[slot, local[p]] for slot, p in sorted(slots.items())], "bindings": binding}


def nominations(g, regions, profiles, capacity=None):
    groups = defaultdict(list)
    for family, profile in profiles.items():
        for v in profile["variants"]:
            key = tuple(sorted(n["op"] for n in v["nodes"]))
            groups[key].append((family, profile, v))
    graph, ports = wire_graph(g)
    parent = {p: (i, j) for i, n in enumerate(g.nodes) for j, p in enumerate(n.ports())}
    patches, provenance, unavailable = [], {}, []
    for ids, region in regions.items():
        general = compose_views(g, region, parent, ports, profiles)
        if general:
            program, origin = general
            patches.append(program)
            provenance[program["id"]] = origin
        key = tuple(sorted(g.nodes[i].op for i in ids))
        for family, profile, v in groups.get(key, ()):
            bound = bind(g, ids, v["nodes"], parent)
            if not bound:
                continue
            # Only name backend slots documented for this template. Missing consumers must reach Lean.
            binding = []
            for source, output in v["source_to_replacement"].items():
                i, j = ref(source)
                slot = output if isinstance(output, int) else ref(output)[1]
                binding.append([ports[bound[i].ports()[j]], slot])
            strategies = ["ordered"]
            if family == "MatMulReshapeBiasAdd":
                strategies.append("bias_before_view")
            if family == "MultiAddRmsNormDynamicQuant" and v["view"]:
                strategies.append("quant_before_view")
            variant = v.get("id") or f"a{v['adds']}s{v['smooth']}v{int(v['view'])}"
            for strategy in strategies:
                name = f"{family}/{variant}/{'-'.join(str(i) for i in ids)}/{strategy}"
                try:
                    candidate = emit_stage(g, region, bound, family, strategy, ports, parent, binding)
                except ValueError as exc:
                    # Incompatible concrete shapes can make a suggested reordered body ill-typed.
                    unavailable.append({"id": name, "status": "rejected", "reason": str(exc)})
                    continue
                candidate["id"] = name
                patches.append(candidate)
                provenance[name] = {"profile": family, "variant": variant, "strategy": strategy, "nodes": ids,
                                    "repo": profile["repo"], "commit": profile["commit"], "source_sha256": profile["sha256"]}
    return {"version": 1, "capacityBytes": capacity, "graph": graph, "patches": patches}, provenance, unavailable


def certified_search(g, regions, profiles=None, emit=None, capacity=None):
    if profiles is None:
        profiles = read(DATA / "profiles.json")
    request, origins, refused = nominations(g, regions, profiles, capacity)
    if emit is not None:
        write_json(emit, request)
    result = {"status": "no_match", "admitted": [], "other": refused}
    if not request["patches"]:
        return result
    try:
        checked = check(request)
    except FileNotFoundError:
        result.update(status="checker_unavailable", pending=len(request["patches"]))
        return result
    except (OSError, ValueError, RuntimeError) as exc:
        result.update(status="checker_error", reason=str(exc), pending=len(request["patches"]))
        return result
    result.update(status="checked", request_sha256=checked["request_sha256"])
    for p, verdict in zip(request["patches"], checked["results"], strict=True):
        entry = {**origins[p["id"]], **verdict}
        if verdict["status"] == "admitted":
            entry.update(program=p, program_sha256=digest(encoded(p)))
            result["admitted"].append(entry)
        else:
            result["other"].append(entry)
    return result
