"""Generate a pinned ACLNN benchmark from exact RKF stage interfaces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from math import ceil, isfinite
from statistics import median

from instruction_lab.planner import plan_auto

HERE = Path(__file__).resolve().parent
OP = {"stage_0_5": "FUSED", "stage_0_2": "RMS_1", "stage_2_3": "ADD", "stage_3_5": "RMS_2", "stage_2_5": "ADD_RMS"}
SIZES = (1, 128, 724)
SEEDS = (1009, 3011, 5011)


def catalog(rows):
    source = (HERE.parents[1] / "norm_formula.json").read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != "43ff2d916f1369565024d54145678111cea535f83731fe7f67a56e22be0e32fd":
        raise ValueError("ACLNN lowering requires the original double RMSNorm and both outputs")
    _, _, all_plans, _, _ = plan_auto(json.loads(source), {"row": rows, "feature": 3840})
    return {key: stages for key, stages in all_plans.items() if all(s.name in OP for s in stages)}


def generate():
    plans = catalog(724)
    if len(plans) != 3 or any(catalog(n) != plans for n in SIZES):
        raise ValueError("unexpected ACLNN catalog")
    names = ", ".join(json.dumps(k) for k in plans)
    chains = ["{" + ", ".join(OP[s.name] for s in chain) + "}" for chain in plans.values()]
    header = f"""enum Op {{ FUSED, RMS_1, ADD, RMS_2, ADD_RMS }};
constexpr int arms = {len(plans)};
const char *names[arms] = {{{names}}};
const std::vector<int> plans[arms] = {{{", ".join(chains)}}};"""
    return (HERE / "bench.cpp").read_text(encoding="utf-8").replace('#include "plans.inc"', header)


EVIDENCE = HERE / "evidence"
HOLDOUT = (7013, 9011)
FUSED = "stage_0_5"


def read_records(root=EVIDENCE):
    records = {}
    for filename, seeds, inner in (("screening.jsonl", SEEDS, 8), ("audit.jsonl", HOLDOUT, 1)):
        for line in (root / filename).read_text(encoding="utf-8").splitlines():
            sample = json.loads(line)
            key = (sample["rows"], sample["seed"], sample["plan"])
            if (any(type(sample[f]) is not int for f in ("rows", "seed", "inner"))
                    or not isinstance(key[2], str)
                    or key in records or sample["device"] != "Ascend910_9382" or sample["inner"] != inner
                    or key[0] not in SIZES or key[1] not in seeds or key[2] not in catalog(key[0])):
                raise ValueError("duplicate or unmatched measurement")
            times = sample["samples_us"]
            if not isinstance(times, list) or len(times) != 31 or any(
                    type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in times):
                raise ValueError("expected 31 finite positive timings")
            # CPU replay has only the maxima. Require a conservative absolute bound.
            if any(type(sample[field]) not in (int, float) or not 0 <= sample[field] <= 2e-5
                   for field in ("max_abs_r", "max_abs_y")):
                raise ValueError("output error exceeds replay bound")
            records[key] = sample
    if len(records) != len(SIZES) * (len(SEEDS) + len(HOLDOUT)) * len(catalog(724)):
        raise ValueError("incomplete evidence")
    return records


def compare(trial, control):
    gains = [1 - t/c for t, c in zip(trial, control, strict=True)]
    i = ceil(.95 * len(trial)) - 1
    p95_ratio = sorted(trial)[i] / sorted(control)[i]
    wins = sum(g > 0 for g in gains)
    return {"median_gain_pct": round(100 * median(gains), 3), "wins": wins,
            "p95_ratio": round(p95_ratio, 4),
            "pass": median(gains) >= .05 and wins >= .8 * len(gains) and p95_ratio <= 1}


def replay(root=EVIDENCE):
    records = read_records(root)
    results = {}
    for n in SIZES:
        keys = list(catalog(n))
        controls = [k for k in keys if k != FUSED]
        measurements = {}
        for seed in SEEDS + HOLDOUT:
            samples = {k: records[n, seed, k]["samples_us"] for k in keys}
            measurements[str(seed)] = {
                "inner": records[n, seed, FUSED]["inner"],
                "median_us": {k: round(median(t), 5) for k, t in samples.items()},
                "vs_vendor": {k: compare(samples[FUSED], samples[k]) for k in controls},
            }
        screening = measurements[str(SEEDS[0])]["median_us"]
        fallback = min(controls, key=screening.get)
        nominated = min(keys, key=screening.get)
        passed = nominated == FUSED and all(
            measurements[str(seed)]["vs_vendor"][k]["pass"]
            for seed in SEEDS[1:] + HOLDOUT for k in controls
        )
        results[str(n)] = {"nominated": nominated, "fallback": fallback,
                           "selected": FUSED if passed else fallback, "measurements": measurements}
    return {"device": "Ascend910_9382", "width": 3840, "dtype": "fp32",
            "probe_sha256": sha256(generate().encode()).hexdigest(),
            "kernel_lf_sha256": sha256((HERE / "fused.asc").read_text(encoding="utf-8").encode()).hexdigest(),
            "max_abs_error": max(r[k] for r in records.values() for k in ("max_abs_r", "max_abs_y")),
            "shapes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--emit", type=Path)
    group.add_argument("--replay", type=Path, nargs="?", const=EVIDENCE)
    args = parser.parse_args()
    if args.emit:
        args.emit.write_bytes(generate().encode())
    else:
        print(json.dumps(replay(args.replay), indent=2, allow_nan=False))
