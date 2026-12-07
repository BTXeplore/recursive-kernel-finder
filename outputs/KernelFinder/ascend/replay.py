"""Recompute the Ascend search decision from raw, paired timing samples."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median


def samples(trial, outputs):
    errors = trial["max_abs_error"]
    times = trial["samples_us"]
    if set(errors) != set(outputs) or any(not isfinite(v) or v < 0 for v in errors.values()):
        raise ValueError("a validated finite error is required for each output")
    if not times or any(not isfinite(v) or v <= 0 for v in times):
        raise ValueError("timings must be finite and positive")
    return times


def p95(times):
    return sorted(times)[(95 * len(times) + 99) // 100 - 1]


def replay_case(case, seed_roles, budget=None):
    """Re-screen a saved case and require two independent paired confirmations."""
    screen = seed_roles["screen"]
    confirm = seed_roles["confirm"]
    if len(confirm) != 2 or len(set([screen, *confirm])) != 3:
        raise ValueError("expected distinct screening and confirmation seeds")
    if budget is not None and budget < 1:
        raise ValueError("the screening budget must be positive")

    baseline = case["baseline"]
    outputs = case["recipe"]["outputs"]
    planned = case["scheduled_plans"][:budget]
    first = case["trials"][str(screen)]
    control = samples(first[baseline], outputs)
    screened = {}
    for plan in planned:
        if plan != baseline and plan in first:
            times = samples(first[plan], outputs)
            if len(times) != len(control):
                raise ValueError("screening sample counts differ")
            screened[plan] = median(times)
    base_p50 = median(control)
    best = min(screened, key=screened.get) if screened else None
    nominee = best if best is not None and screened[best] < base_p50 else baseline

    checks = []
    if nominee != baseline:
        for seed in confirm:
            trial = case["trials"].get(str(seed), {})
            if nominee not in trial:
                continue
            a = samples(trial[baseline], outputs)
            b = samples(trial[nominee], outputs)
            if len(a) != len(b):
                raise ValueError("confirmation samples must be paired")
            gains = [(x - y) / x for x, y in zip(a, b)]
            checks.append({
                "seed": seed,
                "median_gain": median(gains),
                "faster_fraction": sum(g > 0 for g in gains) / len(gains),
                "p95_ratio": p95(b) / p95(a),
            })
    promoted = len(checks) == len(confirm) and all(
        c["median_gain"] >= 0.05 and c["faster_fraction"] >= 0.8 and c["p95_ratio"] <= 1.0
        for c in checks
    )
    return {
        "rows": case["rows"],
        "status": case["status"],
        "timing": case["timing"],
        "attempted_generated": len(set(planned) - {baseline}),
        "screened_generated": len(screened),
        "baseline_p50_us": base_p50,
        "best_generated": best,
        "best_generated_p50_us": screened.get(best),
        "nominee": nominee,
        "selected": nominee if promoted else baseline,
        "promoted": promoted,
        "awaiting_confirmation": nominee != baseline and len(checks) != len(confirm),
        "confirmation": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--budget", type=int, help="replay only the first N scheduled candidates")
    args = parser.parse_args()
    if args.budget is not None and args.budget < 1:
        parser.error("--budget must be positive")
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        for case in report["cases"]:
            if case["status"] in {"measured_device", "measured_control"}:
                print(json.dumps({"report": path.name, **replay_case(case, report["seed_roles"], args.budget)}))


if __name__ == "__main__":
    main()
