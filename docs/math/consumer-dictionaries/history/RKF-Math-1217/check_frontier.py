"""Independent checks for RKF PR 34, head 7526301.

Run from this directory with Python 3.10+:
    python -B -S check_frontier.py
Use --depth 10 to verify 1,024 Pareto points. The default stops at depth 7.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "frontier"))
from convex_frontier import (
    build_multilayer_1214,
    discover_convex_regions,
    minimize_state_quotient,
)
from pareto_bellman import pareto_optimize


def check_quotient():
    states = [
        dict(id=m, done=[i for i in range(2) if m >> i & 1], terminal=m == 3)
        for m in range(4)
    ]
    steps = [
        dict(src=m, dst=m | 1 << i, cost=1, action=str(i))
        for m in range(4) for i in range(2) if not m >> i & 1
    ]
    q = minimize_state_quotient(states, steps)
    print("Two independent equal-cost tasks", q["equivalence_classes"])
    assert q["quotient_state_count"] == 3 and q["downset_is_sufficient"]
    assert q["state_to_class"]["1"] == q["state_to_class"]["2"]

    states = [
        dict(id="a", done=[], terminal=False),
        dict(id="b", done=[], terminal=False),
        dict(id="T", done=[0], terminal=True),
    ]
    steps = [
        dict(src=s, dst="T", cost=c)
        for s, costs in [("a", [1]), ("b", [1, 2])] for c in costs
    ]
    q = minimize_state_quotient(states, steps)
    print("Same optimum, different transitions", q["equivalence_classes"])
    assert q["quotient_state_count"] == 3 and not q["downset_is_sufficient"]


def check_terminal():
    args = ([[]], [0], [], {(0,): [{"cost": 1}]})
    r = pareto_optimize(*args)
    print("Single node, expected width 1, reported", r["max_antichain_width"])
    try:
        r = pareto_optimize(*args, max_states=1)
    except ValueError:
        print("State cap enforced on terminal layer")
    else:
        print("State cap 1, reported explored states", r["explored_states"])


def check_layers(depth):
    for layers in range(1, depth + 1):
        g = build_multilayer_1214(layers)
        args = g["deps"], g["outputs"], g["barriers"]
        regions = discover_convex_regions(*args)
        weights = {layer["router"]: 1 << i for i, layer in enumerate(g["layer_nodes"])}
        variants = {}
        for region in regions:
            nodes = tuple(region["nodes"])
            w = [weights[i] for i in nodes if i in weights]
            assert len(w) <= 1
            variants[nodes] = [
                dict(id="exec", cost=(w[0], 0, 0, 0, 0)),
                dict(id="setup", cost=(0, w[0], 0, 0, 0)),
            ] if w else [dict(id="free", cost=0)]
        r = pareto_optimize(*args, variants)
        costs = [(p["cost"]["exec_ns"], p["cost"]["setup_ns"]) for p in r["frontier"]]
        assert costs == [(x, 2**layers - 1 - x) for x in range(2**layers)]
        assert len(regions) == 66 * layers - 30
        assert r["explored_states"] == 24 * layers + 5
        assert r["max_antichain_width"] == 3
        print(f"L={layers}  regions={len(regions)}  ideals={r['explored_states']}  "
              f"width={r['max_antichain_width']}  Pareto={len(costs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=range(1, 11), default=7)
    args = parser.parse_args()
    check_quotient()
    check_terminal()
    check_layers(args.depth)
