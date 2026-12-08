"""CPU audit of CANN physical schedule identity across single and batched budget queries."""

import argparse
import json
import os
from hashlib import sha256
from statistics import median

from .budget_replay import Ledger, require
from .budget_search import FactoredScheduleDAG, Model, ScheduleDAG
from .budget_study import FOCUS, LIMIT, budgets, graphs, paired, prepare
from .records import DATA, encoded, read


def single_timings(graph, regions, admitted, maximum, reps):
    # Each query pays for a fresh model, physical DAG and witness reconstruction.
    caps = budgets(maximum)

    def run(method):
        scores = []
        for cap in caps:
            dag = ScheduleDAG(Model(graph, regions, admitted, "persistent"), LIMIT)
            row, _ = method(dag, cap)
            scores.append((row["status"], row.get("traffic_bytes"), row.get("peak_bytes")))
        return scores

    reference = None
    for _, scores, samples in paired((ScheduleDAG.forward_reference, ScheduleDAG.single), reps, run):
        if reference is None:
            reference = scores
        require(scores == reference, "single-budget timing scores differ")
    return {"queries_per_sample": len(caps),
            "median_ms_per_query": {method.__name__: median(ns) / 1e6 / len(caps)
                                    for method, ns in samples.items()}}


def audit(timing_reps):
    profiles = read(DATA / "profiles.json")
    witness_digest = sha256()
    result = {"graphs": 0, "capacity_classes": 0, "boundary_queries": 0, "feasible": 0,
              "old_witness_differences": 0, "changed_classes": 0, "forward_edge_tests": 0,
              "suffix_edge_tests": 0, "timings": {}}
    for name, graph in graphs():
        regions, admitted, _ = prepare(graph, profiles)
        ledger = Ledger(graph, admitted)
        result["graphs"] += 1
        for mode in ("materialized", "persistent"):
            dag = ScheduleDAG(Model(graph, regions, admitted, mode), LIMIT)
            raw = dag.frontiers()[0][dag.start]
            reordered = Model(graph, dict(reversed(regions.items())), list(reversed(admitted)), mode)
            alternate = (FactoredScheduleDAG if mode == "persistent" else ScheduleDAG)(reordered, LIMIT)
            index = alternate.frontiers()[0][alternate.start]

            # Feasible edges change only when capacity reaches an edge's peak.
            thresholds = {0, *(move.peak for move in dag.moves)}
            probes = sorted({t + d for t in thresholds for d in (-1, 0, 1) if t + d >= 0})
            result["capacity_classes"] += len(thresholds)
            result["boundary_queries"] += len(probes)
            for cap in probes:
                single, suffix_work = dag.single(cap)
                previous, forward_work = dag.forward_reference(cap)
                result["suffix_edge_tests"] += suffix_work
                result["forward_edge_tests"] += forward_work
                require(single == dag.plan(raw.best(cap)) == alternate.plan(index.best(cap)),
                        f"{name} {mode} {cap}: physical witnesses differ")
                for key in ("status", "traffic_bytes", "peak_bytes"):
                    require(single.get(key) == previous.get(key), f"{name} {mode} {cap}: changed {key}")
                if single["status"] == "optimal":
                    ledger.path(single, cap)
                    result["feasible"] += 1
                if previous != single:
                    result["old_witness_differences"] += 1
                    result["changed_classes"] += cap in thresholds
                witness_digest.update(encoded([name, mode, cap, single]))
            if timing_reps and name in FOCUS and mode == "persistent":
                result["timings"][name] = single_timings(graph, regions, admitted, max(thresholds), timing_reps)
    return {**result, "witness_sha256": witness_digest.hexdigest(),
            "hash_seed": os.environ.get("PYTHONHASHSEED"), "paired_repetitions": timing_reps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-reps", type=int, default=0, help="paired timing rounds, excluding one warmup")
    args = parser.parse_args()
    if args.timing_reps < 0:
        parser.error("expected nonnegative timing repetitions")
    print(json.dumps(audit(args.timing_reps), indent=2))
