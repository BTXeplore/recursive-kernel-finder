"""Lock the challenger and comparator on one seed before reading held-out gains."""
from math import isfinite
from statistics import median


def select(record):
    candidates = record["candidates"]
    seeds = record["validation"]["seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("independent screening and confirmation require distinct seed IDs")
    if not candidates:
        raise ValueError("expected at least one measured plan")

    groups = {}
    lengths = {}
    for key, candidate in candidates.items():
        if not candidate["segments"] or not all(candidate["segments"]):
            raise ValueError("empty stage")
        groups[key] = {}
        for trial in candidate["trials"]:
            seed, times = trial["seed"], trial["samples_us"]
            if seed in groups[key] or seed not in seeds:
                raise ValueError("duplicate or unexpected trial seed")
            if (not times or len(times) != lengths.setdefault(seed, len(times))
                    or any(type(t) not in (int, float) or not isfinite(t) or t <= 0 for t in times)):
                raise ValueError("paired timings must have equal nonzero lengths and finite positive durations")
            groups[key][seed] = times
        if set(groups[key]) != set(seeds):
            raise ValueError("missing paired trial seed")

    def depth(key):
        return len(candidates[key]["segments"])

    def screen(key):
        return median(groups[key][seeds[0]]), depth(key), key

    def check(key, control):
        checks = []
        for seed in seeds[1:]:
            gains = [(b - a) / b for a, b in zip(groups[key][seed], groups[control][seed])]
            checks.append({"seed": seed, "median_gain_pct": 100 * median(gains),
                           "faster_fraction": sum(v > 0 for v in gains) / len(gains)})
        return checks

    nominated = min(candidates, key=screen)
    split = next((k for k in candidates if all(len(s) == 1 for s in candidates[k]["segments"])), None)
    two = min((k for k in candidates if depth(k) == 2), key=screen, default=None)
    # Restricted catalogs can exclude either anchor. Never fabricate a comparison.
    controls = [k for k in (two, split) if k is not None]
    baseline = min(controls or [k for k in candidates if depth(k) > 1] or [nominated], key=screen)
    checks = check(nominated, baseline) if nominated != baseline else []
    confirmed = bool(checks) and all(c["median_gain_pct"] >= 5 and c["faster_fraction"] >= .8 for c in checks)
    status = ("uncontested" if len(candidates) == 1 else "baseline_selected" if nominated == baseline
              else "confirmed_against_baseline" if confirmed else "awaiting_independent_seed" if not checks
              else "retained_baseline")
    selected = nominated if confirmed else baseline
    commands = []
    for symbol in selected.split("/"):
        stage = record["stages"][symbol]
        commands.append({"symbol": symbol, "grid": [record["shape"]["row"], 1, 1],
                         "block": [record["block"], 1, 1], "read_arguments": stage["reads"],
                         "write_arguments": stage["writes"]})
    return {"status": status, "screening_seed": seeds[0], "baseline": baseline, "nominated": nominated,
            "selected": selected, "confirmation": checks, "launch_order": commands,
            "best_two_stage": two, "fully_split": split,
            "selected_vs_split": check(selected, split) if split and selected != split else [],
            "rule": "Screen on first seed. Control = faster of best available two-stage and fully split, "
                    "falling back to best available multi-stage. Require >=5% paired median gain and "
                    ">=80% faster rounds on every held-out seed. No self-comparisons."}
