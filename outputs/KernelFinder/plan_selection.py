"""Select a runnable measured plan with separate screening and confirmation seeds."""
from statistics import median


def select(record):
    candidates = record["candidates"]
    seeds = record["validation"]["seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("independent screening and confirmation require distinct seed IDs")
    depth = lambda key: len(candidates[key]["segments"])
    groups = {key: {t["seed"]: t for t in c["trials"]} for key, c in candidates.items()}
    exact_split = [key for key, c in candidates.items() if all(len(s) == 1 for s in c["segments"])]
    baseline = exact_split[0] if exact_split else next(key for key in candidates if depth(key) == 1)
    nominated = min(candidates, key=lambda k: (median(groups[k][seeds[0]]["samples_us"]), depth(k), k))
    checks = []
    for seed in seeds[1:]:
        trial = groups[nominated][seed]["samples_us"]
        control = groups[baseline][seed]["samples_us"]
        if len(trial) != len(control) or not control or min(control) <= 0 or min(trial) <= 0:
            raise ValueError("paired timings must have equal nonzero lengths and positive durations")
        gains = [(b - a) / b for a, b in zip(trial, control)]
        checks.append({"seed": seed, "median_gain_pct": 100 * median(gains),
                       "faster_fraction": sum(v > 0 for v in gains) / len(gains)})
    confirmed = bool(checks) and all(c["median_gain_pct"] >= 5 and c["faster_fraction"] >= .8 for c in checks)
    status = ("baseline_selected" if nominated == baseline else "confirmed_against_baseline" if confirmed
              else "awaiting_independent_seed" if not checks else "retained_baseline")
    selected = nominated if confirmed else baseline
    commands = []
    for symbol in selected.split("/"):
        stage = record["stages"][symbol]
        commands.append({"symbol": symbol, "grid": [record["shape"]["row"], 1, 1],
                         "block": [record["block"], 1, 1], "read_arguments": stage["reads"],
                         "write_arguments": stage["writes"]})
    return {"status": status, "screening_seed": seeds[0], "baseline": baseline, "nominated": nominated,
            "selected": selected, "confirmation": checks, "launch_order": commands,
            "rule": "Screen by first-seed median. Against the fully split baseline (fused if excluded), require >=5% paired median gain and >=80% faster rounds on each remaining seed."}
