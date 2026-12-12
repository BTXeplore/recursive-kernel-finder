"""Match pinned port DAGs inside the existing search budget and emit explicit RKF stage programs."""
from collections import defaultdict
from itertools import combinations
from math import prod

from . import device_model
from .admission import check, wire_graph
from .ir import WIDTH
from .records import DATA, digest, encoded, read, write_json
from .view_rules import compose_views, sites, stage_body


# Route-A math primitives have no pinned vendor template yet. Until a replacement family covers
# them, any region that contains one gets a single order-preserving stage: Lean's flat port
# semantics admit it by construction, so search stops publishing "no_match" for the new operator.
ROUTE_A_OPS = frozenset(("sigmoid", "exp", "softmax_rows", "normalize_rows", "normalize_cols"))

# First replacement family: the p0_3 projection/Sinkhorn chain in executed order. Attributes
# (HF32 truncation width, normalization epsilon) are copied from the matched source nodes by
# stage_body, so the template fixes only the op DAG and the source-to-slot ABI map.
P03_FAMILY = "P03ProjectionSinkhorn"
P03_VARIANT = {
    "id": "linear5",
    "nodes": [
        {"op": "matmul", "inputs": ["x", "w"], "arity": 1},
        {"op": "sigmoid", "inputs": ["0.0"], "arity": 1},
        {"op": "exp", "inputs": ["1.0"], "arity": 1},
        {"op": "normalize_rows", "inputs": ["2.0"], "arity": 1},
        {"op": "normalize_cols", "inputs": ["3.0"], "arity": 1},
    ],
    "source_to_replacement": {"4.0": 0},
}
P03_PROFILE = {"repo": "rkf", "commit": "local", "sha256": digest(encoded(P03_VARIANT["nodes"]))}

# Full Route-A bridge: matmul(HF32) -> sigmoid -> exp -> (normalize_rows -> normalize_cols)^rounds.
# Round counts are exact template variants instead of a fuzzy "any length chain" match, so the
# search still chooses among concrete chain sizes; an unsupported count nominates no bridge.
P03_BRIDGE = "P03FullBridge"
P03_BRIDGE_ROUNDS = tuple(range(2, 21))


def sinkhorn_bridge(rounds):
    """Exact stage template for the projection/Sinkhorn chain with `rounds` row/column pairs."""
    nodes = [{"op": "matmul", "inputs": ["x", "w"], "arity": 1},
             {"op": "sigmoid", "inputs": ["0.0"], "arity": 1},
             {"op": "exp", "inputs": ["1.0"], "arity": 1}]
    source = 2
    for _ in range(rounds):
        row = len(nodes)
        nodes.append({"op": "normalize_rows", "inputs": [f"{source}.0"], "arity": 1})
        col = len(nodes)
        nodes.append({"op": "normalize_cols", "inputs": [f"{row}.0"], "arity": 1})
        source = col
    return {"id": f"rounds{rounds:02d}", "nodes": nodes,
            "source_to_replacement": {f"{source}.0": 0}}


def _rkf_templates():
    yield P03_FAMILY, P03_PROFILE, P03_VARIANT
    for rounds in P03_BRIDGE_ROUNDS:
        variant = sinkhorn_bridge(rounds)
        yield (P03_BRIDGE, {"repo": "rkf", "commit": "local",
                            "sha256": digest(encoded(variant["nodes"]))}, variant)


RKF_TEMPLATES = tuple(_rkf_templates())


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


def route_a_region(g, region):
    """True when the region carries a Route-A primitive that has no pinned template."""
    return any(g.nodes[i].op in ROUTE_A_OPS or
               (g.nodes[i].op == "matmul" and "hf32_bits" in g.nodes[i].attrs)
               for i in region.ids)


def ordered_region_stage(g, region, ports):
    """Order-preserving stage for a Route-A region; None for legacy or dead regions."""
    if not region.writes or not route_a_region(g, region):
        return None
    slots = list(region.writes)
    body, local = stage_body(g, list(region.ids), region.reads, slots, {})
    name = "RKF/ordered/" + "-".join(str(i) for i in region.ids)
    patch = {"id": name, "group": [i + 1 for i in region.ids],
             "imports": [ports[p] for p in region.reads], "body": body.code,
             "slots": [[k, local[p]] for k, p in enumerate(slots)],
             "bindings": [[ports[p], k] for k, p in enumerate(slots)]}
    origin = {"profile": "RKF", "variant": "ordered", "strategy": "ordered",
              "nodes": region.ids, "rewrites": []}
    return patch, origin


def edge_crossings(g, region):
    """Annotated producer/consumer boundary edges this region starts or ends on."""
    notes = getattr(g, "edge_notes", {})
    crossings = []
    for name in sorted(notes):
        note = notes[name]
        if note.get("producer") is not None and name in region.reads:
            boundary = g.inputs[name]
            role = "producer"
        elif note.get("consumer") is not None and name in region.writes:
            boundary = g.values[name]
            role = "consumer"
        else:
            continue
        rows = boundary.shape[0] if boundary.shape else 1
        crossings.append({"edge": name, "role": role, "fusible": note["fusible"],
                          "device_ns": note["device_ns"],
                          "saved_bytes": note["fusion_saves_bytes_per_row"] * rows})
    return crossings


def annotate_origin(origin, crossings, launches):
    """Attach boundary-fusion accounting and the launch count the device model needs."""
    origin["boundary_edges"] = crossings
    origin["fusion_saved_bytes"] = sum(edge["saved_bytes"] for edge in crossings if edge["fusible"])
    origin["launches"] = launches
    if any(edge["fusible"] and edge["device_ns"] is None for edge in crossings):
        # Lean cannot rule on a boundary whose device cost was never measured.
        origin["unproven"] = "unmeasured_boundary"
    return origin


def stage_bytes(g, patch):
    """Bytes held by one stage program: cut imports plus every body result (Lean's accounting)."""
    _, ports = wire_graph(g)
    incoming = {wire: ref for ref, wire in ports.items()}
    total = sum(g.values[incoming[tuple(port)]].nbytes for port in patch["imports"])
    for node in patch["body"]:
        total += sum(prod(desc["shape"]) * WIDTH[desc["dtype"]] for desc in node["outputs"])
    return total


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
    for family, profile, v in RKF_TEMPLATES:
        key = tuple(sorted(n["op"] for n in v["nodes"]))
        groups[key].append((family, profile, v))
    graph, ports = wire_graph(g)
    parent = {p: (i, j) for i, n in enumerate(g.nodes) for j, p in enumerate(n.ports())}
    patches, provenance, unavailable = [], {}, []
    for ids, region in regions.items():
        crossings = edge_crossings(g, region)
        general = compose_views(g, region, parent, ports, profiles)
        if general:
            program, origin = general
            patches.append(program)
            provenance[program["id"]] = annotate_origin(origin, crossings, 1)
        ordered = ordered_region_stage(g, region, ports)
        if ordered:
            program, origin = ordered
            patches.append(program)
            provenance[program["id"]] = annotate_origin(origin, crossings, len(ids))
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
                provenance[name] = annotate_origin(
                    {"profile": family, "variant": variant, "strategy": strategy, "nodes": ids,
                     "repo": profile["repo"], "commit": profile["commit"], "source_sha256": profile["sha256"]},
                    crossings, 1)
    return {"version": 1, "capacityBytes": capacity, "graph": graph, "patches": patches}, provenance, unavailable


def certified_search(g, regions, profiles=None, emit=None, capacity=None, model=None):
    if profiles is None:
        profiles = read(DATA / "profiles.json")
    parameters = device_model.resolve(model)
    request, origins, refused = nominations(g, regions, profiles, capacity)

    def score(patch):
        origin = origins[patch["id"]]
        moved = max(0, stage_bytes(g, patch) - origin.get("fusion_saved_bytes", 0))
        launches = origin.get("launches", 1)
        return {"bytes_moved": moved, "launches": launches,
                "predicted_us": device_model.predict_us(
                    moved, launches, parameters["bandwidth_gbps"], parameters["launch_us"],
                    parameters["efficiency"])}

    provable = [patch for patch in request["patches"] if not origins[patch["id"]].get("unproven")]
    result = {"status": "no_match", "admitted": [], "other": refused, "unproven": [],
              "model": parameters}
    for patch in request["patches"]:
        if not origins[patch["id"]].get("unproven"):
            continue
        origin = origins[patch["id"]]
        result["unproven"].append({**origin, **score(patch), "id": patch["id"], "status": "unproven",
                                   "reason": origin["unproven"]})
    result["unproven"].sort(key=lambda entry: entry["predicted_us"])
    request["patches"] = provable
    if emit is not None:
        write_json(emit, request)
    if not provable:
        result["status"] = "unproven" if result["unproven"] else "no_match"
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
        entry = {**origins[p["id"]], **verdict, **score(p)}
        if verdict["status"] == "admitted":
            entry.update(program=p, program_sha256=digest(encoded(p)))
            result["admitted"].append(entry)
        else:
            result["other"].append(entry)
    result["admitted"].sort(key=lambda entry: entry["predicted_us"])
    return result
