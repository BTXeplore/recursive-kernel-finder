"""Replay frozen row measurements under the current selection policy on CPU."""
from hashlib import sha256
from math import comb
import json
from pathlib import Path
from statistics import median

from plan_selection import select
from .planner import plan_auto

HERE = Path(__file__).resolve().parent
PRESSURE = HERE / "evidence/sm89-pressure-20261212/report.json"


def replay(record, recipe, budgets=(1, 2, 4, 8, 16)):
    """For each budget, generate the shortlist before consulting its timing samples."""
    decision = select(record)
    candidates = record["candidates"]
    seeds = record["validation"]["seeds"]
    if len(seeds) < 2:
        raise ValueError("held-out timing is required")
    times = {k: median(median(t["samples_us"]) for t in c["trials"] if t["seed"] != seeds[0])
             for k, c in candidates.items()}
    ordered = sorted(times.values())
    n = len(times)
    if ordered[0] <= 0:
        raise ValueError("invalid reference time")

    def regret(us):
        return round(100 * (us / ordered[0] - 1), 3)

    comparisons = []
    for limit in budgets:
        _, _, plans, _, mode = plan_auto(recipe, record["shape"], max_plans=limit)
        if not plans.keys() <= candidates.keys() or any(
                [list(s.equations) for s in chain] != candidates[k]["segments"] for k, chain in plans.items()):
            raise ValueError("catalog mismatch")
        subset = {k: candidates[k] for k in plans}
        picked = select({**record, "candidates": subset})
        m = len(subset)
        # For uniform subsets of size m, count subsets whose fastest plan has rank i.
        random_best = sum(t * comb(n - i - 1, m - 1) / comb(n, m) for i, t in enumerate(ordered[:n-m+1]))
        comparisons.append({"budget": limit, "measured": m, "mode": mode,
                            "best_in_subset_gap_pct": regret(min(times[k] for k in subset)),
                            "uniform_expected_best_gap_pct": regret(random_best),
                            "selected_gap_pct": regret(times[picked["selected"]]),
                            "selected": picked["selected"], "status": picked["status"]})

    return {"selected": decision["selected"], "status": decision["status"],
            "control": decision["baseline"], "confirmation": decision["confirmation"],
            "selected_vs_split": decision["selected_vs_split"],
            "heldout_oracle": min(times, key=times.get), "budgets": comparisons}


def check_cuda_protocol(previous, current):
    """Do not compare unmatched numerical domains, source or timing boundaries."""
    keys = ("recipe", "shape", "block", "outputs", "rounds", "timing", "validation",
            "compile_options", "launch", "cuda_source_sha256")
    for key in keys:
        if previous[key] != current[key]:
            raise ValueError(f"different CUDA protocol: {key}")
    source = (HERE.parent / "state/generated-cuts-gemma.cu").read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != current["cuda_source_sha256"]:
        raise ValueError("archived CUDA source differs")
    if previous["candidates"].keys() != current["candidates"].keys():
        raise ValueError("different CUDA plan catalogs")


def audit():
    recipe = json.loads((HERE.parent / "norm_formula.json").read_text(encoding="utf-8"))
    reports = {}
    cuda = json.loads((HERE.parent / "state/generated-cuts-gemma.json").read_text(encoding="utf-8"))
    reports["4070ti_cuda"] = replay(cuda, recipe)
    for label, path in (("4060_cuda", PRESSURE.with_name("gemma4060cuda.json")),
                        ("4060_ptx_x16", HERE / "evidence-3840-gemma/report.json"),
                        ("4060_ptx_x1", PRESSURE)):
        data = json.loads(path.read_text(encoding="utf-8"))
        if label == "4060_cuda":
            check_cuda_protocol(cuda, data)
            if data["decision"] != select(data):
                raise ValueError("CUDA decision differs from replay")
        reports[label] = replay(data, recipe)
        if label == "4060_ptx_x1":
            arm = data["cache_pressure"]
            for item in (data, arm):
                if item["selection"] != select({**data, "candidates": item["candidates"]}):
                    raise ValueError("archived selection differs from replay")
            reports[label + "_pressure"] = replay({**data, "candidates": arm["candidates"]}, recipe)
    return reports


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
