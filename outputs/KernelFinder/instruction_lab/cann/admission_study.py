"""Reproducible CPU challenge for the native Lean checker and the knowledge-guided search."""
import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .admission import Body, FORMAL, checker, replay
from .decoder import probe_graph
from .fixtures import layer, matrix, products, residual
from .ir import Graph, Tensor
from .lowerings import nominations, propose_regions
from .records import DATA, digest, encoded, read, rows, write_json, write_rows
from .search import RegionSearch


def geometries():
    for adds in range(5):
        for smooth in range(3):
            for view in (None, (1, 2, 4)):
                yield residual(adds, smooth, view)
    for with_view in (False, True):
        for op, swap in (("bias_add", False), ("add", False), ("add", True)):
            record = matrix(with_view).record()
            last = record["nodes"][-1]
            last["op"] = op
            if swap:
                last["inputs"] = last["inputs"][::-1]
            yield Graph.from_record(record)
    yield layer()
    for n in range(2, 17):
        yield products(n)


def composition():
    d, w = Tensor((2, 4), "f16"), Tensor((4,), "f16")
    g = Graph({"x": d, "factor": w, "b": w, "smooth": w})
    a, = g.emit("a", "mul", "x", "factor")
    v, = g.emit("v", "view", a, shape=(1, 2, 4))
    h, = g.emit("h", "add", "b", v)
    t, = g.emit("t", "view", h, shape=(2, 1, 4))
    q, s = g.emit("q", "quant_rows", t, "smooth")
    u, = g.emit("consumer", "cast", v, dtype="f32")
    return g.observe(q, s, h, u)


def region_request(g, profiles, ids=None):
    if ids is None:
        ids = tuple(range(len(g.nodes)))
    region = RegionSearch(g).certify(set(ids))
    request, origins, failed = nominations(g, {region.ids: region}, profiles)
    if failed:
        raise ValueError(f"could not lower fixture: {failed}")
    return request, origins


def only_strategy(request, name):
    matches = [p for p in request["patches"] if p["id"].endswith("/" + name)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {name} patch")
    return deepcopy(matches[0])


def controls(profiles):
    base, _ = region_request(residual(1, 1, None), profiles)
    original = only_strategy(base, "ordered")
    def changed(label, req, patch, status, reason):
        patch["id"] = label
        return label, {**req, "patches": [patch]}, status, reason

    p = deepcopy(original)
    first, norm = p["body"][:2]
    first["inputs"][1], norm["inputs"][1] = norm["inputs"][1], first["inputs"][1]
    yield changed("residual-rounding-order", base, p, "unproved", "ordered_semantics_unproved")

    p = deepcopy(original)
    p["body"][1]["epsilonBits"] += 1
    yield changed("epsilon-one-ulp", base, p, "unproved", "ordered_semantics_unproved")
    p = deepcopy(original)
    p["body"][1]["op"] = "opaque_vendor_kernel"
    p["body"][1]["epsilonBits"] = None
    yield changed("opaque-backend-kernel", base, p, "unproved", "unsupported_operation_or_arity")
    p = deepcopy(original)
    p["body"][0]["inputs"][0] = [2, 0]
    yield changed("target-forward-reference", base, p, "rejected", "unknown_producer")
    p = deepcopy(original)
    p["imports"] = p["imports"][:-1]
    yield changed("dropped-input", base, p, "rejected", "wrong_imports")
    p = deepcopy(original)
    p["body"][0]["outputs"][0]["layout"] = "strided"
    yield changed("non-dense-output", base, p, "rejected", "unsupported_output_descriptor")
    p = deepcopy(original)
    p["body"][1]["epsilonBits"] = None
    yield changed("missing-epsilon", base, p, "rejected", "missing_epsilon")

    req, _ = region_request(layer(), profiles)
    p = only_strategy(req, "ordered")
    p["slots"][1][1], p["slots"][2][1] = p["slots"][2][1], p["slots"][1][1]
    yield changed("swap-identically-typed-layer-statistics", req, p, "unproved", "ordered_semantics_unproved")

    g = residual(1, 1, None)
    count = len(g.nodes)
    extra, = g.emit("side", "cast", "r.1", dtype="f16")
    g.observe(*g.outputs, extra)
    req, _ = region_request(g, profiles, tuple(range(count)))
    yield changed("live-rstd-without-slot", req, only_strategy(req, "ordered"), "rejected", "missing_live_export")

    g = matrix(False, dtype="f16")
    req, _ = region_request(g, profiles)
    p = only_strategy(req, "ordered")
    b = Body(g, list(g.inputs))
    x, w, bias = [b.emit("cast", [i], {"dtype": "f32"})[0] for i in g.inputs]
    accum, = b.emit("matmul", [x, w], {})
    y, = b.emit("bias_add", [accum, bias], {})
    out, = b.emit("cast", [y], {"dtype": "f16"})
    p.update(body=b.code, slots=[[0, out]])
    yield changed("widen-matmul-and-delay-rounding", req, p, "unproved", "ordered_semantics_unproved")

    g = residual(0, 1, (1, 2, 4))
    req, _ = region_request(g, profiles)
    p = only_strategy(req, "ordered")
    next(k for k in p["slots"] if k[0] == 3)[1] = [1, 0]
    yield changed("flatten-visible-view", req, p, "rejected", "observable_descriptor_changed")
    capacity = RegionSearch(g).certify(set(range(len(g.nodes)))).bytes_no_reuse
    for label, strategy, limit, stop in [
        ("capacity-exact-ordered", "ordered", capacity, False),
        ("capacity-ordered-minus-one", "ordered", capacity-1, True),
        ("capacity-reordered-extra-materializations", "quant_before_view", capacity, True),
    ]:
        yield changed(label, {**req, "capacityBytes": limit}, only_strategy(req, strategy),
                      "rejected" if stop else "admitted", "candidate_capacity" if stop else "exact_flat_port_semantics")

    # Moving quantization across a view with a new row width loses per-row scale boundaries.
    # Both target results must still validate with their own shapes.
    g = Graph({"x": Tensor((2, 4), "f16")})
    v, = g.emit("v", "view", "x", shape=(4, 2))
    q, s = g.emit("q", "quant_rows", v)
    g.observe(q, s)
    req, _ = region_request(g, profiles)
    b = Body(g, ["x"])
    q, s = b.emit("quant_rows", ["x"], {})
    q, = b.emit("view", [q], {"shape": (4, 2)})
    p = {"group": [1, 2], "imports": [(0, 0)], "body": b.code,
         "slots": [[0, q], [1, s]], "bindings": [[(2, 0), 0], [(2, 1), 1]]}
    yield changed("changed-quant-row-width", req, p, "rejected", "observable_descriptor_changed")

    # With scale unobserved, both q tensors have identical shape, layout and dtype.
    # Only the row-width component of the ordered expression distinguishes the two.
    q_only = deepcopy(req)
    q_only["graph"]["outputs"] = [(2, 0)]
    q_patch = {**p, "slots": p["slots"][:1], "bindings": p["bindings"][:1]}
    yield changed("row-width-hidden-scale", q_only, q_patch, "unproved", "ordered_semantics_unproved")
    nonrow = deepcopy(original)
    nonrow["body"][-1]["op"] = "quant_tensor"
    yield changed("whole-tensor-quantizer", base, nonrow, "unproved", "unsupported_operation_or_arity")

    # A path that exits and re-enters the proposed stage cannot be scheduled atomically.
    g = Graph({"x": Tensor((4,), "f16"), "z": Tensor((4,), "f16")})
    a, = g.emit("a", "add", "x", "z")
    m, = g.emit("m", "mul", a, "z")
    y, = g.emit("y", "add", a, m)
    req, _ = region_request(g.observe(y), profiles)
    p = deepcopy(original)
    p["group"] = [1, 3]
    yield changed("outside-path-reenters", req, p, "rejected", "contraction_cycle")

    g = Graph({"x": Tensor((4,), "f32")})
    y = "x"
    for i in range(17):
        y, = g.emit(f"a{i}", "add", y, y)
    req, _ = region_request(g.observe(y), profiles)
    p = {"group": list(range(1, 18)), "imports": [(0, 0)], "body": req["graph"]["nodes"],
         "slots": [[0, (17, 0)]], "bindings": [[(17, 0), 0]]}
    yield changed("bounded-diamond-comparison", req, p, "unproved", "comparison_budget")


def row_width_witness():
    values = [1, 3, 101, 201, 101, 201, 1, 3]
    def quantize(width):
        q = []
        for i in range(0, len(values), width):
            row = values[i:i+width]
            q.extend(round(Fraction(127*x, max(row))) for x in row)
        return q
    after_view, before_view = quantize(2), quantize(4)
    return {"input_shape": [2, 4], "view_shape": [4, 2], "flat_input": values, "observed": "q only",
            "q_after_view": after_view, "q_before_view_then_reshape": before_view,
            "different_lanes": sum(x != y for x, y in zip(after_view, before_view, strict=True))}


def study():
    binary = checker()
    profiles = read(DATA / "profiles.json")
    records, ordered, moved = [], Counter(), Counter()
    def run(label, q):
        verdict = replay(q, binary)
        records.append({"case": label, "request": q, **verdict})
        return verdict["results"]

    variants = set()
    for graph in geometries():
        req, origins = region_request(graph, profiles)
        req["patches"] = [p for p in req["patches"] if origins[p["id"]]["profile"] != "RKF"]
        ids = [p["id"] for p in req["patches"] if origins[p["id"]]["strategy"] == "ordered"]
        if len(ids) != 1 or ids[0] in variants:
            raise ValueError("ambiguous or absent family in independent geometry fixtures")
        variants.add(ids[0])
        for v in run(ids[0], req):
            if v["status"] != "admitted":
                raise ValueError(v)
            src = origins[v["id"]]
            (ordered if src["strategy"] == "ordered" else moved)[src["profile"]] += 1

    g = composition()
    req, origins = region_request(g, profiles, tuple(range(5)))
    found = run("unseen-mul-view-add-view-quant", req)
    if len(found) != 1 or found[0]["status"] != "admitted":
        raise ValueError(found)
    program = req["patches"][0]
    combined = {"nodes": [n.op for n in g.nodes], "region": program["group"], "rewrites": origins[found[0]["id"]]["rewrites"],
                "live_bindings": program["bindings"], "materialized_bytes": found[0]["materialized_bytes"]}

    external = read(DATA / "decoder-probe.json")
    slices = []
    for sample in external["cases"]:
        req, _ = region_request(probe_graph(sample), profiles)
        label = "/".join(["reference-decoder", sample["dtype"], *sample["source_nodes"]])
        v, = run(label, req)
        if v["status"] != "admitted":
            raise ValueError(v)
        slices.append({"edge": label, "capture_sha256": digest(encoded(sample)),
                       "request_sha256": records[-1]["request_sha256"]})

    results = {}
    for label, req, status, reason in controls(profiles):
        v, = run(label, req)
        if (v["status"], v["reason"]) != (status, reason):
            raise ValueError((label, v, status, reason))
        results[label] = [status, reason]

    g = products(16)
    full = tuple(range(len(g.nodes)))
    budget = 32
    seeds, hints = propose_regions(g, profiles, len(full), budget)
    engine = RegionSearch(g)
    base, baseline = engine.enumerate(max_nodes=len(full), budget=budget)
    guided, prioritized = engine.enumerate(max_nodes=len(full), budget=budget, preferred=seeds)
    if full in base or full not in guided:
        raise ValueError("guided-search comparison changed")
    comparison = {"node_count": len(full), "budget": budget, "plain": {**baseline, "whole_found": full in base},
                  "guided": {**prioritized, "whole_found": full in guided}, "anchor_attempts": hints}
    return {"protocol": 1, "ordered": dict(ordered), "view_reordered": dict(moved),
            "composition": combined, "controls": results, "budget_trial": comparison,
            "row_width_counterexample": row_width_witness(),
            "reference_decoder": {"source_commit": external["torch_source_commit"], "slices": slices,
                                  "distinct_requests": len({s["request_sha256"] for s in slices})}}, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--kernel-check", action="store_true",
                        help="recheck each actual verdict with Lean kernel reduction")
    args = parser.parse_args()
    summary, cases = study()
    report = DATA / "lean-admission.json"
    raw = DATA / "lean-admission-cases.jsonl.gz"
    if args.check:
        # JSON turns tuples into arrays. Use the canonical wire representation for comparison.
        if encoded(read(report)) != encoded(summary) or encoded(list(rows(raw))) != encoded(cases):
            raise SystemExit("Lean admission receipts changed")
    else:
        write_json(report, summary)
        write_rows(raw, cases)
    print(f"{len(cases)} Lean requests, {sum(summary['ordered'].values())} ordered variants, "
          f"{sum(summary['view_reordered'].values())} reordered variants, {len(summary['controls'])} controls")
    if args.kernel_check:
        from .lean_replay import emit
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "Replay.lean"
            for row in cases:
                emit(path, row["request"], row)
                done = subprocess.run(["lake", "env", "lean", "-M", "1536", str(path)], cwd=FORMAL)
                if done.returncode:
                    raise SystemExit(f"Lean kernel replay failed for {row['case']}")
        print(f"Lean kernel checked {sum(len(row['results']) for row in cases)} concrete verdicts")


if __name__ == "__main__":
    main()
