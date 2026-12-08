"""CPU comparison of the MultiAdd cut optimization and the original physical-interface search."""

import argparse
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import ModuleType

from .budget_replay import Ledger, numeric, require
from .budget_search import Model, ScheduleDAG, budget_sweep
from .budget_study import FOCUS, LIMIT, budgets, erased, graphs, inputs_for, prepare, schedules
from .records import DATA, read, write_json


MODES = ("original", "optimized")
BASE_COMMIT = "725691a5d1726af67eb2aa9eacbb0538a631d3e5"
BASE_SOURCE = "outputs/KernelFinder/instruction_lab/cann/budget_search.py"


def baseline_module(checkout):
    """Execute the original budget_search.py in its package with the same Python runtime."""
    descriptor = f"{BASE_COMMIT}:{BASE_SOURCE}"
    contents = subprocess.check_output(["git", "show", descriptor], cwd=checkout)
    name = f"{__package__}._pr7_cut_reference"
    reference = ModuleType(name)
    reference.__package__ = __package__
    sys.modules[name] = reference   # dataclasses resolve their defining module
    exec(compile(contents, descriptor, "exec"), reference.__dict__)
    return reference


def frontier(cost_by_peak):
    """Extract a step function from the independent enumeration of complete paths."""
    points = []
    for peak, traffic in sorted(cost_by_peak.items()):
        if not points or traffic < points[-1][1]:
            points.append((peak, traffic))
    return tuple(points)


def value(points, budget):
    return next(((c, p) for p, c in reversed(points) if p <= budget), None)


def suffix_values(dag):
    """Enumerate all paths starting at each interface; no memoization or dominance."""
    out = {}
    for state in dag.outgoing:
        best = {}

        def visit(s, cost, peak):
            if s == dag.end:
                best[peak] = min(cost, best.get(peak, cost))
                return
            for i in dag.outgoing[s]:
                move = dag.moves[i]
                visit(move.target, cost + move.traffic, max(peak, move.peak))

        visit(state, 0, 0)
        out[state] = frontier(best)
    return out


def observe(dag, focus):
    by_state = suffix_values(dag)
    all_classes = {(state[0], points) for state, points in by_state.items()}
    out = {"interfaces": len(by_state), "all_budget_value_classes": len(all_classes)}
    if focus:
        # A fixed-budget value observes only minimum traffic, including infeasibility.
        # Neither this value nor a complete value curve describes which concrete paths are legal.
        per_budget = {}
        for cap in (0, 351, 352, 448, 544, 733, 734, 10000):
            classes = set()
            for state, points in by_state.items():
                result = value(points, cap)
                classes.add((state[0], None if result is None else result[0]))
            per_budget[str(cap)] = len(classes)
        out["fixed_budget_value_classes"] = per_budget
        out["interfaces_and_peak_traffic_curves"] = [
            {"cut": cut, "resident": held, "curve": points}
            for (cut, held), points in by_state.items()
        ]
        controls = []
        for cap, omit_layout in ((352, False), (734, True)):
            wrong = erased(dag, cap, omit_layout)
            controls.append({"capacity": cap, "omitted": "layout" if omit_layout else "resident_map",
                             "unsafe": wrong["traffic_bytes"], "optimal": value(by_state[dag.start], cap)[0]})
        out["negative_controls"] = controls
    return out


def solve(g, regions, admitted, caps, implementation):
    return implementation(g, regions, admitted, caps, complete=True, mode="persistent")


def counters(result):
    return {k: v for k, v in result.items() if type(v) is int}


def verify(name, g, regions, admitted, fingerprint, solvers, baseline):
    dag = baseline.ScheduleDAG(baseline.Model(g, regions, admitted, "persistent"), LIMIT)
    cost_by_peak, paths = schedules(dag)
    points = frontier(cost_by_peak)
    probes = sorted(set(budgets(max(m.peak for m in dag.moves))) |
                    {max(0, p + k) for p in cost_by_peak for k in (-1, 0, 1)})
    ledger = Ledger(g, admitted)
    plans = {}
    counts = {}
    for mode, solver in solvers.items():
        result = solve(g, regions, admitted, probes, solver)
        require(result["status"] == "complete" and len(result["results"]) == len(probes), "incomplete sweep")
        plans[mode] = result["results"]
        counts[mode] = counters(result)
    numeric_checks = 0
    seen = set()
    for cap, before, after in zip(probes, plans["original"], plans["optimized"], strict=True):
        expect = value(points, cap)
        require(before == after, f"{name} {cap}: original witness or returned budget differs")
        for row in (before, after):
            require(row["capacity_bytes"] == cap, "query order changed")
            if expect is None:
                require(row["status"] == "infeasible", "infeasibility mismatch")
                continue
            require(row["status"] == "optimal" and (row["traffic_bytes"], row["peak_bytes"]) == expect,
                    f"{name} {cap}: objective or peak differs")
            ledger.path(row, cap)
            path = repr(row["stages"])
            if path not in seen:
                seen.add(path)
                for cancel in (False, True):
                    numeric(ledger, row, inputs_for(g, cancel))
                    numeric_checks += 1
    return {"id": name, "admission": fingerprint, "paths": paths, "queries": len(probes),
            "feasible": sum(value(points, cap) is not None for cap in probes),
            "different_witnesses": 0, "numeric_checks": numeric_checks,
            "observations": observe(dag, name == "a2s2v1"), "counts": counts}


def measure(g, regions, admitted, profiles, reps, solvers, planning_calls):
    dag = ScheduleDAG(Model(g, regions, admitted, "persistent"), LIMIT)
    caps = budgets(max(m.peak for m in dag.moves))
    timings = []
    for query in ([734], [351, 734], caps):
        for boundary in ("planning", "discovery_admission_planning"):
            calls = planning_calls if boundary == "planning" else 1
            samples = {mode: [] for mode in MODES}
            reference = None
            for round_number in range(-1, reps):
                for mode in MODES if round_number % 2 else reversed(MODES):
                    start = perf_counter_ns()
                    for _ in range(calls):
                        r, a = regions, admitted
                        if boundary == "discovery_admission_planning":
                            r, a, _ = prepare(g, profiles)
                        result = solve(g, r, a, query, solvers[mode])
                    elapsed = perf_counter_ns() - start
                    scores = [(row["status"], row.get("traffic_bytes"), row.get("peak_bytes"))
                              for row in result["results"]]
                    require(result["status"] == "complete" and len(scores) == len(query), "incomplete timing")
                    if reference is None:
                        reference = scores
                    require(scores == reference, "benchmark optimum differs")
                    if round_number >= 0:
                        samples[mode].append(elapsed)
            timings.append({"queries": len(query), "boundary": boundary, "calls_per_sample": calls,
                            "ns": samples, "median_ms": {m: median(xs)/calls/1e6 for m, xs in samples.items()}})
    return timings


def run(output, reps, baseline_checkout, planning_calls, timing_only):
    profiles = read(DATA / "profiles.json")
    baseline = baseline_module(baseline_checkout)
    solvers = {"original": baseline.budget_sweep, "optimized": budget_sweep}
    cases, timed = [], {}
    for name, graph in graphs():
        if timing_only and name not in FOCUS:
            continue
        regions, admitted, fingerprint = prepare(graph, profiles)
        if not timing_only:
            cases.append(verify(name, graph, regions, admitted, fingerprint, solvers, baseline))
        if name in FOCUS and reps:
            timed[name] = measure(graph, regions, admitted, profiles, reps, solvers, planning_calls)
    write_json(output, {"python": platform.python_version(), "platform": platform.system(),
                        "baseline_commit": BASE_COMMIT, "baseline_solver_blob": BASE_SOURCE,
                        "repetitions": reps, "planning_calls_per_sample": planning_calls,
                        "cases": cases, "timings": timed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=7, help="paired timing rounds; zero runs only validation")
    parser.add_argument("--baseline-checkout", type=Path, default=Path(__file__).resolve().parent,
                        help="Git checkout containing the pinned PR #7 commit")
    parser.add_argument("--planning-calls", type=int, default=16,
                        help="independent fresh solves per planning timing sample, excluding admission")
    parser.add_argument("--timing-only", action="store_true", help="repeat timing on the three fixed workloads")
    args = parser.parse_args()
    if args.reps < 0 or args.planning_calls < 1 or (args.timing_only and not args.reps):
        parser.error("expected nonnegative reps and positive planning-calls; timing-only needs positive reps")
    run(args.out, args.reps, args.baseline_checkout, args.planning_calls, args.timing_only)
