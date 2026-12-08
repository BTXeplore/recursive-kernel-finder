"""Offline ablation of terminal Pareto lookup against RKF's existing exact pipeline A*."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
from time import perf_counter_ns

from .combinatorial_solver import branch_and_bound_pipeline, pipeline_budget_sweep, solve_contraction_tiling
from .pipeline_certificates import ATLAS_LAYER, ATLAS_TARGETS
from .suffix_frontier import SuffixFrontier
from .whole_model_benders import _build_layer_frontier_options

HERE = Path(__file__).resolve().parent
DATA = HERE / "evidence" / "suffix-frontier"
WINDOWS = (0, 1, 2, 4)


def fingerprint(x):
    return sha256(json.dumps(x, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def atlas_blocks(target):
    blocks = []
    for op in ATLAS_LAYER:
        rows = solve_contraction_tiling(op, target)["frontier"]
        blocks.append([{"cost": r["traffic_bytes"], "err": r["err"], "label": f"{op.name}/{r['dtype_a']}/{r['dtype_b']}"}
                       for r in rows])
    return blocks


def exact_errors(blocks):
    """Independent multiple-choice DP. Keep a minimum at each exact error. No Pareto cuts or dual."""
    costs = {0: 0}
    for block in blocks:
        layer = {}
        for o in block:
            for e, c in costs.items():
                err, cost = e + o["err"], c + o["cost"]
                old = layer.get(err)
                if old is None or cost < old:
                    layer[err] = cost
        costs = layer
    return costs


def workloads():
    for target in ATLAS_TARGETS:
        atlas = atlas_blocks(target)
        for repeat in (1, 2, 4):
            yield "atlas" if repeat == 1 else "repeated-atlas", target, atlas * repeat, (0, 5, 18, 50, 90, 100)
        # Four leading layers from RKF's separate 80-layer model. Check the regenerated tables
        # against their frozen Lean literals. Optimality is over the exported options.
        held = {m: _build_layer_frontier_options(target, m) for m in (4, 2)}
        text = (HERE / "lean" / "WholeModel80LCerts.lean").read_text(encoding="utf-8")
        section = text.split("namespace " + target + "\n", 1)[1].split("\nend " + target, 1)[0]
        for m, opts in held.items():
            line = next(s for s in section.splitlines() if s.startswith(f"def tier_{m} :"))
            scores = [(int(c), int(e)) for c, e in re.findall(r"⟨(\d+), (\d+)⟩", line)]
            if scores != [(o["cost"], o["err"]) for o in opts]:
                raise ValueError("80-layer fixture differs from its Lean table")
        yield "held-out-four-layer", target, [held[m] for m in (4, 2, 2, 2)], (5, 22, 90)


def check_witness(r, blocks, budget, oracle):
    selected = r["selected"]
    if (len(selected) != len(blocks) or any(o not in block for o, block in zip(selected, blocks))
            or sum(o["err"] for o in selected) != r["optimal_err"] or r["optimal_err"] > budget
            or sum(o["cost"] for o in selected) != oracle or r["optimal_cost"] != oracle
            or r["status"] != "optimal" or not r["proved_optimal"]):
        raise ValueError((budget, oracle, r))


def checked_result(r, blocks, budget, oracle):
    check_witness(r, blocks, budget, oracle)
    return {k: r["stats"][k] for k in ("nodes_expanded", "option_tests", "tail_pairs", "tail_queries",
                                        "tail_points", "tail_stages")}


def batch_budgets(costs):
    lo, hi = min(costs), max(costs)
    budgets = [lo + (hi-lo)*((73*j + 23) % 128)//127 for j in range(128)]
    if len(set(budgets)) != len(budgets):
        raise ValueError("expected distinct batch queries")
    return budgets


def batch_trial(blocks, costs, repeats):
    budgets = batch_budgets(costs)
    expected = [min(c for e, c in costs.items() if e <= b) for b in budgets]
    def one(mode, bs):
        if mode == "astar":
            rs = [branch_and_bound_pipeline(blocks, b) for b in bs]
            return rs, sum(r["stats"]["option_tests"] for r in rs), 0
        if mode == "binary":
            r = pipeline_budget_sweep(blocks, bs)
            if r["method"] != "table":
                raise ValueError("batch exceeded declared construction budget")
            return r["results"], r["pairs_scored"], r["points"]
        # Same Pareto fold and witness reconstruction, with a linear scan for each budget.
        f = SuffixFrontier.build(blocks, len(blocks), 65536)
        rs = []
        for b in bs:
            c, e, ids = next(pt for pt in reversed(f.points) if pt[1] <= b)
            rs.append({"status": "optimal", "proved_optimal": True, "optimal_cost": c, "optimal_err": e,
                       "selected": [options[j] for options, j in zip(blocks, ids, strict=True)]})
        return rs, f.pairs_scored, len(f.points)
    records = []
    modes = ("astar", "linear", "binary")
    for size in (1, 8, 32, 128):
        bs = budgets[:size]
        timings = {name: [] for name in modes}
        work = {}
        for turn in range(-1, repeats):
            order = modes[turn % 3:] + modes[:turn % 3]
            for name in (reversed(order) if turn % 2 else order):
                tic = perf_counter_ns()
                rs, scored, pts = one(name, bs)
                ns = perf_counter_ns() - tic
                for r, b, oracle in zip(rs, bs, expected[:size], strict=True):
                    check_witness(r, blocks, b, oracle)
                work[name] = {"scored": scored, "points": pts}
                if turn >= 0:
                    timings[name].append(ns)
        records.append({"queries": size, "ns": timings, "work": work})
    return {"budgets": budgets, "optima": expected, "sizes": records}


def ablation(repeats):
    cases, batches = [], []
    corpus = []
    for group, target, blocks, pcts in workloads():
        inputs = [[(o["cost"], o["err"]) for o in stage] for stage in blocks]
        source_id = fingerprint(inputs)
        expected = exact_errors(blocks)
        low, high = min(expected), max(expected)
        corpus.append({"group": group, "target": target, "stages": len(blocks), "id": source_id, "scores": inputs})
        for pct in pcts:
            budget = low + pct * (high-low) // 100
            oracle = min(c for e, c in expected.items() if e <= budget)
            runs = {}
            for k in WINDOWS:
                warm = branch_and_bound_pipeline(blocks, budget, tail_stages=k)
                runs[k] = {"counters": checked_result(warm, blocks, budget, oracle), "ns": []}
            for turn in range(repeats):
                # Paired rotations and reversals. Every timed solve builds its own table.
                order = WINDOWS[turn % len(WINDOWS):] + WINDOWS[:turn % len(WINDOWS)]
                for k in (reversed(order) if (turn // len(WINDOWS)) % 2 else order):
                    start = perf_counter_ns()
                    result = branch_and_bound_pipeline(blocks, budget, tail_stages=k)
                    elapsed = perf_counter_ns() - start
                    if checked_result(result, blocks, budget, oracle) != runs[k]["counters"]:
                        raise ValueError("non-deterministic search counters")
                    runs[k]["ns"].append(elapsed)
            cases.append({"source": source_id, "group": group, "target": target, "stages": len(blocks),
                          "pct": pct, "budget": budget, "optimum": oracle, "runs": runs})
        if group != "repeated-atlas":
            batches.append({"source": source_id, "target": target, "group": group,
                            **batch_trial(blocks, expected, 6)})
    return {"base_commit": "46ac4d8de8914c4fbf9ed12c07a3172b03fd6d52",
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.machine()), "os": platform.platform(),
            "python": platform.python_version(), "repetitions": repeats, "tail_pair_budget": 4096,
            "max_expansions": 50000, "corpus": corpus, "cases": cases, "summary": summarize(cases),
            "batches": batches}


def summarize(cases):
    out = {}
    for label in ("all", "atlas", "repeated-atlas", "held-out-four-layer"):
        rows = [x for x in cases if label == "all" or x["group"] == label]
        out[label] = {}
        for k in WINDOWS:
            counts = Counter()
            medians, faster = [], 0
            for case in rows:
                run = case["runs"][k]
                counts.update(run["counters"])
                ns = median(run["ns"])
                medians.append(ns)
                faster += ns < median(case["runs"][0]["ns"])
            out[label][k] = {"cases": len(rows), "expanded": counts["nodes_expanded"],
                             "tested": counts["option_tests"], "precompute": counts["tail_pairs"],
                             "lookups": counts["tail_queries"], "sum_case_median_ms": sum(medians)/1e6,
                             "faster_cases": faster}
    return out


def replay(data):
    models = [(group, target, len(blocks), fingerprint([[(o["cost"], o["err"]) for o in stage] for stage in blocks]),
               tuple(pcts)) for group, target, blocks, pcts in workloads()]
    actual = [(m["group"], m["target"], m["stages"], m["id"]) for m in data["corpus"]]
    if actual != [m[:4] for m in models]:
        raise ValueError("receipt differs from the current RKF fixtures")
    expected_cases = [(s, p) for _, _, _, s, pcts in models for p in pcts]
    if [(r["source"], r["pct"]) for r in data["cases"]] != expected_cases:
        raise ValueError("case coverage differs from the declared workload")
    if [b["source"] for b in data["batches"]] != [s for g, _, _, s, _ in models if g != "repeated-atlas"]:
        raise ValueError("missing batch workload")
    for model in data["corpus"]:
        blocks = [[{"cost": c, "err": e} for c, e in block] for block in model["scores"]]
        if fingerprint(model["scores"]) != model["id"]:
            raise ValueError("corpus fingerprint")
        expected = exact_errors(blocks)
        for batch in (x for x in data["batches"] if x["source"] == model["id"]):
            if batch["budgets"] != batch_budgets(expected) or [r["queries"] for r in batch["sizes"]] != [1, 8, 32, 128]:
                raise ValueError("unexpected batch size")
            result = pipeline_budget_sweep(blocks, batch["budgets"])
            if result["method"] != "table":
                raise ValueError("recorded batch no longer fits the table construction budget")
            prefix_tests = [0]
            for found, budget, claimed in zip(result["results"], batch["budgets"], batch["optima"], strict=True):
                oracle = min(c for e, c in expected.items() if e <= budget)
                if claimed != oracle:
                    raise ValueError("batch optimum mismatch")
                check_witness(found, blocks, budget, oracle)
                baseline = branch_and_bound_pipeline(blocks, budget)
                check_witness(baseline, blocks, budget, oracle)
                prefix_tests.append(prefix_tests[-1] + baseline["stats"]["option_tests"])
            table_work = {"scored": result["pairs_scored"], "points": result["points"]}
            for size in batch["sizes"]:
                astar_work = {"scored": prefix_tests[size["queries"]], "points": 0}
                if size["work"] != {"astar": astar_work, "binary": table_work, "linear": table_work}:
                    raise ValueError("batch operation counts differ from the published evidence")
        for row in (x for x in data["cases"] if x["source"] == model["id"]):
            budget = row["budget"]
            oracle = min(c for e, c in expected.items() if e <= budget)
            if row["optimum"] != oracle or budget != min(expected) + (max(expected)-min(expected))*row["pct"]//100:
                raise ValueError("incorrect stored optimum")
            for k in WINDOWS:
                real = branch_and_bound_pipeline(blocks, budget, tail_stages=k)
                if checked_result(real, blocks, budget, oracle) != row["runs"][str(k)]["counters"]:
                    raise ValueError("search replay disagrees")
    cooked = [{**r, "runs": {int(k): v for k, v in r["runs"].items()}} for r in data["cases"]]
    if json.loads(json.dumps(summarize(cooked))) != data["summary"]:
        raise ValueError("summary not reproduced by the raw observations")
    print(f"{len(data['cases'])} budgets x {len(WINDOWS)} variants and {len(data['batches'])} x 128 batch answers reproduced")


def audit_archive(archive):
    import tarfile
    pin = "8320c39d8c43ba74d4ba5d3b2e3bb87a6340764d1c2e5d923d3f99f848636796"
    if sha256(archive.read_bytes()).hexdigest() != pin:
        raise ValueError("archive hash differs from reviewed release")
    files = {}
    with tarfile.open(archive) as tar:
        for item in tar:
            if not item.isfile():
                continue
            raw = tar.extractfile(item).read()
            source = raw.decode("utf-8")
            main = re.search(r"(?m)^theorem statement : Statement := sorry\s*$", source)
            if not main or len(re.findall(r"\bsorry\b", source)) != 1:
                raise ValueError(item.name)
            files[item.name] = {"bytes": len(raw), "sha256": sha256(raw).hexdigest(),
                                "main_statement_line": 1 + source.count("\n", 0, main.start())}
    if len(files) != 41:
        raise ValueError("expected 41 source files")
    return {"url": "https://alpo.ge/statements_only.tar.gz", "sha256": pin, "files": dict(sorted(files.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--audit-archive", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        return replay(json.loads((DATA / "ablation.json").read_bytes()))
    if args.repeats < 1:
        parser.error("repeats must be positive")
    data = audit_archive(args.audit_archive) if args.audit_archive else ablation(args.repeats)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        formatting = {"indent": 2} if args.audit_archive else {"separators": (",", ":")}
        args.out.write_text(json.dumps(data, ensure_ascii=False, **formatting) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(data.get("summary", {"source_files": len(data.get("files", {}))}), indent=2))


if __name__ == "__main__":
    main()
