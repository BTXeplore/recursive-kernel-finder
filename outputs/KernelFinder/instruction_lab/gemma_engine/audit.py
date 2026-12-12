"""Audit paired native, fully fused and two-stage runs of the instrumented engine."""
import argparse
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median


NAMES = ("native", "stage_0_5", "stage_0_4/stage_4_5")
ORDERS = list(permutations(range(3)))
SHAPES = (128, 724)
PROMPTS = (0, 1, 2)


def audit(samples):
    groups = {}
    if len({s["gpu_layers"] for s in samples}) != 1:
        raise ValueError("one offload configuration is required")
    for s in samples:
        key = s["rows"], s["prompt"], s["round"]
        if (any(type(s[k]) is not int for k in ("rows", "prompt", "round", "mode", "hits", "gpu_layers"))
                or s["rows"] not in SHAPES or s["prompt"] not in PROMPTS
                or s["round"] < 0 or s["mode"] not in range(3) or s["hits"] < 1):
            raise ValueError("missing dispatch or invalid workload")
        if (not all(math.isfinite(s[k]) for k in ("prefill_ms", "ttft_ms", "max_abs_logit"))
                or not 0 < s["prefill_ms"] <= s["ttft_ms"] or s["max_abs_logit"] < 0
                or len(s["tokens"]) != (16 if s["round"] == 0 else 1)
                or any(type(t) is not int or t < 0 for t in s["tokens"])
                or type(s["match"]) is not bool):
            raise ValueError("invalid timing or parity record")
        group = groups.setdefault(key, {})
        if s["mode"] in group:
            raise ValueError("duplicate trial")
        group[s["mode"]] = s
    rounds = 1 + max(k[2] for k in groups)
    if rounds % 6 or len(groups) != len(SHAPES) * len(PROMPTS) * rounds:
        raise ValueError("expected complete cycles for all prompts")
    for (_, _, idx), group in groups.items():
        if tuple(group) != ORDERS[idx % 6] or len({s["hits"] for s in group.values()}) != 1:
            raise ValueError("unbalanced order or unequal eligible boundaries")

    result = {"rounds_per_prompt": rounds, "trials": len(samples), "shapes": {},
              "requested_gpu_layers": samples[0]["gpu_layers"]}
    for n in SHAPES:
        paired = [groups[n, prompt, r] for prompt in PROMPTS for r in range(rounds)]
        stats = {}
        for mode, label in enumerate(NAMES):
            rows = [p[mode] for p in paired]
            metrics = {"eligible_per_call": sorted({s["hits"] for s in rows}),
                       "max_abs_logit": max(s["max_abs_logit"] for s in rows),
                       "matching_runs": sum(s["match"] for s in rows),
                       "runs": len(rows)}
            # An exact greedy check and an absolute cap on first-step logit drift.
            # Keep the native repeat as a separate noise diagnostic.
            metrics["output_pass"] = (all(s["match"] for s in rows)
                                      and metrics["max_abs_logit"] <= .05
                                      and all(p[mode]["tokens"] == p[0]["tokens"] for p in paired))
            passes = []
            for name in ("prefill_ms", "ttft_ms"):
                values = [s[name] for s in rows]
                metrics[name] = {"median": round(median(values), 4),
                                 "p95": round(sorted(values)[math.ceil(.95 * len(values)) - 1], 4)}
                if mode:
                    gains = [100 * (1 - p[mode][name] / p[0][name]) for p in paired]
                    passes.extend(median(gains[i:i+rounds]) >= 5 and
                                  sum(g > 0 for g in gains[i:i+rounds]) >= .8 * rounds
                                  for i in range(0, len(gains), rounds))
                    metrics[name].update({
                        "paired_gain_pct": round(median(gains), 3),
                        "faster_fraction": round(sum(g > 0 for g in gains) / len(gains), 4),
                        "per_prompt_gain_pct": [round(median(gains[i:i+rounds]), 3)
                                                for i in range(0, len(gains), rounds)],
                    })
            if mode:
                metrics["passes_vs_native"] = (metrics["output_pass"] and stats["native"]["output_pass"]
                                               and all(passes))
            stats[label] = metrics
        result["shapes"][str(n)] = stats
    result["qualified_on_all_shapes"] = [
        mode for mode in NAMES[1:] if all(s[mode]["passes_vs_native"] for s in result["shapes"].values())
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines()]
    print(json.dumps(audit(samples), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
