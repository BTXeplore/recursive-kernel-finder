"""How often does the weighted single-bridge ranking hold on the recorded 85-bridge proxy?"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compat_0731 import CANDIDATES, EDGE_TAGS, WEIGHTS, load, replay, require, rows, ticks
from global_check import probe, SEEDS
sys.path.pop(0)


def sensitivity(edges, mode):
    """Delete one paired round per interface, all 5^3 patterns. Twice the four-point median is integral."""
    selected = {r["side"]: r[mode] for r in edges if r["m"] == 96 and r["side"] in WEIGHTS}
    require(set(selected) == set(WEIGHTS), "missing interface")
    doubled = {}
    for side, arms in selected.items():
        for tag in CANDIDATES:
            samples = [ticks(v) for v in arms[tag]]
            require(len(samples) == 5, "sensitivity requires five paired samples")
            for i in range(5):
                kept = sorted(samples[:i]+samples[i+1:])
                doubled[side, tag, i] = kept[1]+kept[2]
    counts = Counter()
    for removed in product(range(5), repeat=3):
        choices = list(zip(WEIGHTS.items(), removed, strict=True))
        cost = {tag: sum(w*doubled[s, tag, i] for (s, w), i in choices) for tag in CANDIDATES}
        best = min(cost.values())
        counts[",".join(t for t in CANDIDATES if cost[t] == best)] += 1
    return dict(counts)


def diagnose(folder):
    records = [load((folder/f"direct3/p{seed}.json").read_bytes()) for seed in SEEDS]
    decisions = probe(records)
    frozen = decisions["frozen"]
    nominee = frozen["nominee"]
    chain = []
    for seed, record, scores in zip(SEEDS, records, frozen["scores"], strict=True):
        sample = [{k: ticks(v) for k, v in row["us"].items()} for row in record["samples"]]
        chain.append(dict(seed=seed, gold_median=median(t["gold"] for t in sample),
                          best_among_six=min(CANDIDATES, key=lambda t: Fraction(scores[t]["ratio"])),
                          paired_median_minus_gold={t: median(r[t]-r["gold"] for r in sample)
                                                    for t in EDGE_TAGS},
                          nominee_ratio=scores[nominee]["ratio"],
                          nominee_over_mirror=scores[nominee]["over_mirror"]))
    edges = rows(folder/"edge3/edge.jsonl")
    by_mode = {}
    for mode in ("cold", "hot"):
        six = replay(folder, mode)
        all_tags = replay(folder, mode, EDGE_TAGS)
        winner = six["shared_winners"][0]
        costs = all_tags["medians"]
        contribution = {s: w*(costs[s][nominee]-costs[s][winner]) for s, w in WEIGHTS.items()}
        pairs = []
        for seed, record in zip(SEEDS, records, strict=True):
            diff = [ticks(r["us"][nominee])-ticks(r["us"][winner]) for r in record["samples"]]
            pairs.append(dict(seed=seed, paired_median=median(diff), nominee_wins=sum(x < 0 for x in diff),
                              nominee_ties=diff.count(0)))
        by_mode[mode] = dict(single_bridge_winner=winner, gold_weighted=all_tags["totals"]["gold"],
                             ranking=sorted(CANDIDATES, key=six["totals"].get),
                             weighted_nominee_minus_winner=sum(contribution.values()),
                             by_interface=contribution, chain_nominee_minus_winner=pairs,
                             deleted_round_winners=sensitivity(edges, mode))
    return dict(unit="0.1 ns", nominee=nominee, proxy=chain, tables=by_mode, can_dispatch=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs="?", type=Path, default=Path(__file__).resolve().parents[1]/"screen")
    args = parser.parse_args()
    print(json.dumps(diagnose(args.evidence), indent=2))
