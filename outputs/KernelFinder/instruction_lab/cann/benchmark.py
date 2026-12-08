"""Offline benchmark. Freeze generator families; the search consumes only typed SSA and limits."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .fixtures import SPLITS, layer, matrix, mixed, products, residual
from .ir import Graph, Tensor
from .multi import proposals
from .oracle import all_regions
from .records import DATA, digest, encoded, read, write_json, write_rows
from .search import RegionSearch


def accepts_projection(region, proposed):
    return region is not None and len(set(proposed)) == len(proposed) and set(region.writes) <= set(proposed)


def cases():
    for adds in range(5):
        for smooth in range(3):
            for view in (False, True):
                yield ("MultiAddRmsNormDynamicQuant", "residual_normalization", f"a{adds}s{smooth}v{int(view)}",
                       residual(adds, smooth, (2, 4) if view else None), (adds, smooth, view))
    for shape, dtype in [((1, 1), "f16"), ((3, 17), "bf16"), ((4, 8), "f16")]:
        yield "AddLayerNorm", "residual_normalization", str((shape, dtype)), layer(shape, dtype), None
    for view in (False, True):
        for dtype in ("f16", "bf16", "f32"):
            for shape in [(1, 2, 1), (4, 3, 9)]:
                yield ("MatMulReshapeBiasAdd" if view else "MatMulBiasAdd", "matrix_epilogue",
                       str((shape, dtype)), matrix(view, shape, dtype), None)
    for count in (2, 3, 4, 6):
        for dtype in ("f16", "bf16", "f32"):
            yield "MulAddN", "variadic_product_sum", str((count, dtype)), products(count, 9, dtype), None
    for seed in range(12):
        yield "unseen-composition", "cross_family", str(seed), mixed(seed), None


def model_counterexample():
    import numpy as np
    # Each input value is representable in binary16. Parentheses and cast points are explicit.
    a, b, r = (np.float16(v) for v in (2048, 1, -2048))
    staged = np.float32(np.float16(a + b)) + np.float32(r)
    reordered = (np.float32(a) + np.float32(r)) + np.float32(b)
    # Second witness isolates the order even when both sides accumulate in binary32.
    x, y, z = (np.float32(np.float16(v)) for v in (32768, 2**-10, -32768))
    left, right = (x + y) + z, (x + z) + y
    return {"dtype": "binary16 inputs", "graph_x": float(staged), "kernel_order_x": float(reordered),
            "input": [2048, 1, -2048], "observable": "AddRmsNorm.x -> fused slot 2",
            "same_fp32_additions": {"input": [32768, 2**-10, -32768],
                                    "source_order": float(left), "normal_kernel_order": float(right)}}


def run(out=DATA):
    profiles = read(out / "profiles.json")
    variants = profiles["MultiAddRmsNormDynamicQuant"]["variants"]
    variant_index = {(v["adds"], v["smooth"], v["view"]): v for v in variants}
    ledger, negatives, totals, splits = [], [], Counter(), Counter()
    times = {"indexed": [], "exhaustive": []}
    for label, family, case, g, key in cases():
        split = SPLITS[family]
        def fail(reason, detail=None):
            sample = {"profile": label, "case": case, "graph": g.record(), "failure": reason, "detail": detail}
            write_json(out / "failures" / (digest(encoded(sample)) + ".json"), sample)
            raise AssertionError((case, reason))
        engine = RegionSearch(g)
        answers = {}
        for mode in ("indexed", "exhaustive"):
            ns = []
            for _ in range(3):
                start = perf_counter_ns()
                plans, work = engine.enumerate(mode, max_nodes=9, budget=10000)
                ns.append(perf_counter_ns() - start)
            if not work["complete"]:
                fail("search budget exhausted", work)
            times[mode].append(median(ns))
            answers[mode] = plans
            totals[mode + "_candidates"] += work["candidates"]
        if answers["indexed"] != answers["exhaustive"]:
            fail("indexed and exhaustive results differ")
        oracle = all_regions(g)
        found = {ids: (set(r.reads), set(r.writes), r.bytes_no_reuse) for ids, r in answers["indexed"].items()}
        if oracle != found:
            fail("independent quotient-graph and live-port oracle differs")
        if split == "unseen":
            totals["unseen_legal_regions"] += len(oracle)
            totals["unseen_discovered_regions"] += len(found)
        full = tuple(range(len(g.nodes)))
        region = answers["indexed"][full]
        expected = set(g.outputs) - g.inputs.keys()
        recovered = set(region.writes) == expected
        if not recovered:
            fail("full region failed independent output oracle")
        splits[split] += 1
        record = {"family": family, "profile": label, "split": split, "case": case,
                  "graph": g.record(), "target": asdict(region), "rediscovered": recovered, "controls": []}
        if key:
            v = variant_index[key]
            candidate, = proposals(g, variants, "Ascend910B")
            # Compare actual op DAGs, ordered operands, and source-to-target port mappings,
            # modulo SSA names and the static view operand encoded as an attribute.
            refs = {"res": "x2", "w": "gamma", **{f"a{i}": f"x1_{i}" for i in range(key[0]+1)},
                    "s0": "s1", "s1": "s2"}
            for i, (node, target) in enumerate(zip(g.nodes, v["nodes"], strict=True)):
                norm_args = [refs[p] for p in node.inputs]
                if node.op == "view":
                    norm_args.append("const_shape")
                if (node.op, norm_args, len(node.outputs)) != (target["op"], target["inputs"], target["arity"]):
                    fail("source topology mismatch", target)
                refs.update({p: f"{i}.{j}" for j, p in enumerate(node.ports())})
            if {refs[p]: slot for p, slot in candidate["port_map"].items()} != v["source_to_replacement"]:
                fail("replacement projection mismatch", candidate)
            record["source_proposal"] = candidate
            totals["bound_multi_abis"] += 1
        # Cross-test the actual capacity boundary under the explicit no-reuse materialization schedule.
        within = engine.certify(set(full), capacity=region.bytes_no_reuse)
        below = engine.certify(set(full), capacity=region.bytes_no_reuse - 1)
        mutated = g.record()
        mutated["nodes"][0]["outputs"][0] = {**mutated["nodes"][0]["outputs"][0], "dtype": "i8"}
        def rejects_record(example):
            try:
                Graph.from_record(example)
            except ValueError:
                return True
            return False
        bad_shape = g.record()
        bad_shape["nodes"][0]["outputs"][0]["shape"] = (0,)
        bad_layout = g.record()
        bad_layout["nodes"][0]["outputs"][0]["layout"] = "unknown"
        checks = {"capacity_exact": within is not None, "capacity_short": below is None,
                  "lost_output": not accepts_projection(region, region.writes[:-1]),
                  "dtype_corruption": rejects_record(mutated), "shape_corruption": rejects_record(bad_shape),
                  "layout_corruption": rejects_record(bad_layout)}
        # An additional user of an intermediate output adds a required export.
        intermediates = [p for n in g.nodes[:-1] for p in n.ports() if g.values[p].dtype != "i8"]
        extra = next((p for p in intermediates if p not in g.outputs), intermediates[0])
        fanout = Graph.from_record(g.record())
        observer, = fanout.emit("extra_consumer", "cast", extra, dtype=g.values[extra].dtype)
        fanout.observe(*fanout.outputs, observer)
        exposed = RegionSearch(fanout).certify(set(full))
        visible = tuple(p for p in region.writes if p != extra)
        checks["unforwarded_fanout"] = not accepts_projection(exposed, visible)
        checks["forwarded_fanout"] = accepts_projection(exposed, (*visible, extra))
        record["controls"] = checks
        record["mutations"] = {"omitted": region.writes[-1], "fanout": extra,
                               "capacity_less": region.bytes_no_reuse - 1}
        for kind, graph, contract in [
            ("capacity_short", g.record(), {"bytes": region.bytes_no_reuse - 1}),
            ("lost_output", g.record(), {"exports": region.writes[:-1]}),
            ("dtype_corruption", mutated, {}), ("shape_corruption", bad_shape, {}), ("layout_corruption", bad_layout, {}),
            ("unforwarded_fanout", fanout.record(), {"exports": visible, "region": full}),
        ]:
            negatives.append({"case": case, "profile": label, "kind": kind, "graph": graph,
                              "contract": contract, "accepted": not checks[kind]})
        for name in ("capacity_short", "lost_output", "dtype_corruption", "shape_corruption", "layout_corruption", "unforwarded_fanout"):
            totals["illegal_tests"] += 1
            totals["illegal_accepted"] += int(not checks[name])
        if not all(checks.values()):
            fail("admission control mismatch", checks)
        ledger.append(record)
    writes = {"cases": len(ledger), "by_family_split": dict(splits), **totals,
              "structural_rediscovery": {"found": sum(r["rediscovered"] for r in ledger if r["split"] != "unseen"),
                                         "tested": sum(r["split"] != "unseen" for r in ledger)},
              "unseen_compositions": {"found": sum(r["rediscovered"] for r in ledger if r["split"] == "unseen"),
                                      "tested": splits["unseen"],
                                      "distinct_topologies": len({digest(encoded([(n["op"], n["inputs"]) for n in r["graph"]["nodes"]]))
                                                                  for r in ledger if r["split"] == "unseen"})},
              "candidate_reduction_fraction": 1 - totals["indexed_candidates"]/totals["exhaustive_candidates"],
              "sum_per_case_median_ms": {k: sum(v)/1e6 for k, v in times.items()},
              "vendor_math_equivalence": {"proved": 0, "reviewed": len(profiles)},
              "soc_benchmark": None, "numeric_counterexample": model_counterexample(),
              "corpus_digest": digest(encoded([(r["case"], r["graph"]) for r in ledger]))}
    write_rows(out / "benchmark-cases.jsonl.gz", ledger)
    write_rows(out / "negative-cases.jsonl.gz", negatives)
    write_json(out / "benchmark.json", writes)
    return writes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    print(run(args.out))
