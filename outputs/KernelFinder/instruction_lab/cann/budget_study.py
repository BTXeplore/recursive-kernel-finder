"""MultiAddRmsNormDynamicQuant CPU study. Timings include fresh planning and witness recovery."""

import argparse
import platform
from bisect import bisect_right
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .budget_replay import Ledger, numeric, require
from .budget_search import Model, ScheduleDAG
from .fixtures import residual
from .lowerings import certified_search, propose_regions
from .partition import partition
from .records import DATA, digest, encoded, read, write_json
from .search import RegionSearch

LIMIT = 250000
FOCUS = ("a2s2v1", "a4s2v1", "reference256x512")
SIZES = (1, 8, 32, 128)


def graphs():
    for a in range(5):
        for s in range(3):
            for v in (0, 1):
                yield f"a{a}s{s}v{v}", residual(a, s, (1, 5, 17) if v else None, shape=(5, 17))
    yield "reference256x512", residual(1, 1, None, shape=(256, 512))
    g = residual(1, 2, (1, 5, 17), shape=(5, 17))
    old = g.outputs
    (extra,) = g.emit("outside", "cast", "r.1", dtype="f32")
    yield "rstd_consumer", g.observe(*old, extra)


def prepare(g, profiles):
    pref, _ = propose_regions(g, profiles, 8, 10000)
    regions, info = RegionSearch(g).enumerate(max_nodes=8, budget=10000, preferred=pref)
    checks = certified_search(g, regions, profiles)
    require(info["complete"] and checks["status"] == "checked", "incomplete search/admission")
    return regions, checks["admitted"], checks["request_sha256"]


def schedules(dag):
    """Visit every path separately, even when it has already reached an identical interface."""
    best, count = {}, 0

    def visit(state, cost, peak):
        nonlocal count
        if state == dag.end:
            count += 1
            best[peak] = min(cost, best.get(peak, cost))
            return
        for i in dag.outgoing[state]:
            m = dag.moves[i]
            visit(m.target, cost + m.traffic, max(peak, m.peak))

    visit(dag.start, 0, 0)
    return best, count


def erased(dag, cap, layout_only):
    """Deliberately unsafe forward control. Keep a concrete prefix but compare incomplete keys."""
    by_cut = [{} for _ in range(dag.model.n + 1)]
    by_cut[0][()] = ((0, 0, ()), dag.start)
    for pos in range(dag.model.n):
        for (c, p, path), state in by_cut[pos].values():
            for i in dag.outgoing[state]:
                m = dag.moves[i]
                if m.peak > cap:
                    continue
                stop, held = m.target
                key = tuple(x for x, _ in held) if layout_only else ()
                new = c + m.traffic, max(p, m.peak), (*path, i)
                if key not in by_cut[stop] or new < by_cut[stop][key][0]:
                    by_cut[stop][key] = new, m.target
    best = by_cut[-1].get(())
    return dag.plan(best[0] if best else None)


def budgets(maximum):
    return [max(128, maximum) * ((j * 73 + 61) % 128) // 127 for j in range(128)]


def inputs_for(g, cancellation=False):
    rng = np.random.default_rng(1208 if not cancellation else 1209)
    xs = {p: rng.uniform(-2, 2, size=t.shape).astype(np.float16) for p, t in g.inputs.items()}
    if cancellation and "a1" in xs:
        xs["a0"].flat[0], xs["a1"].flat[0], xs["res"].flat[0] = 2048, 1, -2048
    return xs


def check_case(name, g, regions, admitted, evidence_hash):
    domain = Model(g, regions, admitted, "persistent")
    dag = ScheduleDAG(domain, LIMIT)
    tables, work = dag.frontiers()
    root = tables[dag.start]
    ledger = Ledger(g, admitted)
    require(set(ledger.cuts) == set(regions), "region oracle")
    for state, ids in dag.outgoing.items():
        options = {}
        for i in ids:
            m = dag.moves[i]
            step = dag.plan((m.traffic, m.peak, (i,)))["stages"][0]
            require(ledger.check(state, step) == m.target, "transition replay")
            options.setdefault(m.stage, set()).add((m.keep, m.target[1]))
        if state != dag.end:
            for stage in domain.stages[state[0]]:
                require(
                    options.get(stage, set()) == ledger.interfaces(state, stage, True),
                    "missing physical choices",
                )
    costs, paths = schedules(dag)
    ceilings = budgets(max(m.peak for m in dag.moves))
    # A path peak is one of the transition peaks. Adjacent budgets test both sides of every change.
    probes = set(ceilings) | {max(0, p + k) for p in costs for k in (-1, 0, 1)}
    for cap in sorted(probes):
        opt = min((c for p, c in costs.items() if p <= cap), default=None)
        result = dag.plan(root.best(cap))
        base, _ = dag.forward_reference(cap)
        require(base.get("traffic_bytes") == result.get("traffic_bytes") == opt, "minimum differs")
        if opt is not None:
            ledger.path(result, cap)
            ledger.path(base, cap)
    for point in root.points:
        plan = dag.plan(point)
        for cancel in (False, True):
            numeric(ledger, plan, inputs_for(g, cancel))
    controls = []
    if name == "a2s2v1":
        for cap, kind in ((352, "cut_only"), (734, "without_layout")):
            full = dag.plan(root.best(cap))
            bad = erased(dag, cap, kind == "without_layout")
            ledger.path(bad, cap)
            require(bad["traffic_bytes"] > full["traffic_bytes"], "expected lost optimum")
            controls.append({"omitted": kind, "capacity": cap, "reference": full, "unsafe": bad})
    return {
        "id": name,
        "graph": digest(encoded(g.record())),
        "admission": evidence_hash,
        "admitted": len(admitted),
        "states": len(tables),
        "moves": len(dag.moves),
        "pairs": work,
        "paths": paths,
        "budgets": len(probes),
        "feasible_budgets": sum(root.best(b) is not None for b in probes),
        "root_cost_peak": [[c, p] for c, p, _ in root.points],
        "negative_controls": controls,
    }


def solve_batch(g, reg, admitted, bs, mode):
    dag = ScheduleDAG(Model(g, reg, admitted, "persistent"), LIMIT)
    if mode == "frontier":
        tables, work = dag.frontiers()
        root = tables[dag.start]
        return [dag.plan(root.best(b)) for b in bs], work
    if mode == "single":
        rs = [dag.forward_reference(b) for b in bs]
        return [r for r, _ in rs], sum(c for _, c in rs)
    # Stronger baseline. Identical sets of eligible transitions give identical scalar DP problems.
    peaks = sorted({m.peak for m in dag.moves})
    cache = {}
    out, work = [], 0
    for b in bs:
        key = bisect_right(peaks, b)
        if key not in cache:
            cache[key], w = dag.forward_reference(b)
            work += w
        out.append(cache[key])
    return out, work


def original(g, regions, bs):
    out = []
    for b in bs:
        plans = partition(g, {ids: r for ids, r in regions.items() if r.bytes_no_reuse <= b})
        best = min(plans.values(), key=lambda x: x["logical_io_bytes"], default=None)
        out.append(None if best is None else best["logical_io_bytes"])
    return out


def materialized(g, regions, bs):
    dag = ScheduleDAG(Model(g, regions, [], "materialized"), LIMIT)
    root = dag.frontiers()[0][dag.start]
    return [dag.plan(root.best(b)).get("traffic_bytes") for b in bs]


def paired(names, repeat, run):
    data = {m: [] for m in names}
    for turn in range(-1, repeat):
        shift = turn % len(names)
        order = names[shift:] + names[:shift]
        for mode in reversed(order) if turn % 2 else order:
            t = perf_counter_ns()
            out = run(mode)
            elapsed = perf_counter_ns() - t
            if turn >= 0:
                data[mode].append(elapsed)
            yield mode, out, data


def timing(g, regions, admitted, receipt, profiles, reps):
    limits = budgets(max(m.peak for m in ScheduleDAG(Model(g, regions, admitted, "persistent"), LIMIT).moves))
    frontier = receipt["root_cost_peak"]
    out = []
    for size in SIZES:
        bs = limits[:size]
        expect = [min((c for c, p in frontier if p <= b), default=None) for b in bs]
        work = {}
        for mode, (rows, count), times in paired(
            ("single", "threshold_cache", "frontier"),
            reps,
            lambda m, limits=bs: solve_batch(g, regions, admitted, limits, m),
        ):
            require([r.get("traffic_bytes") for r in rows] == expect, "timed optimum")
            work[mode] = count
        out.append({"size": size, "ns": times, "work": work})
    legacy = []
    for size in (1, 128):
        bs = limits[:size]
        expected = materialized(g, regions, bs)
        for _, rows, times in paired(
            ("original", "dense_frontier"),
            reps,
            lambda m, limits=bs: (
                original(g, regions, limits) if m == "original" else materialized(g, regions, limits)
            ),
        ):
            require(rows == expected, "untouched CANN partition differs on materialized source programs")
        legacy.append({"size": size, "ns": times})
    e2e = []
    for size in (1, 128):
        bs = limits[:size]

        def end_to_end(mode, limits=bs):
            # Fresh region discovery & native Lean admission once per batch for both solvers.
            r, a, _ = prepare(g, profiles)
            return solve_batch(g, r, a, limits, mode)[0]

        expect = [min((c for c, p in frontier if p <= b), default=None) for b in bs]
        for _, rows, times in paired(("single", "threshold_cache", "frontier"), reps, end_to_end):
            require([r.get("traffic_bytes") for r in rows] == expect, "end-to-end optimum")
        e2e.append({"size": size, "ns": times})
    return {"id": receipt["id"], "capacities": limits, "planning": out, "legacy": legacy, "end_to_end": e2e}


def run(timed, reps):
    profiles = read(DATA / "profiles.json")
    cases, timings = [], []
    for name, g in graphs():
        r, a, h = prepare(g, profiles)
        receipt = check_case(name, g, r, a, h)
        cases.append(receipt)
        if timed and name in FOCUS:
            timings.append(timing(g, r, a, receipt, profiles, reps))
    return {
        "cases": cases,
        "timings": timings,
        "repetitions": reps,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }


def repeat_timing(frozen, reps, verify=None):
    profiles = read(DATA / "profiles.json")
    cases = {c["id"]: c for c in frozen["cases"]}
    output = []
    for name, g in graphs():
        if name not in FOCUS:
            continue
        r, a, h = prepare(g, profiles)
        require(h == cases[name]["admission"], "timing input changed")
        if verify is None:
            output.append(timing(g, r, a, cases[name], profiles, reps))
            continue
        row = next(x for x in verify["timings"] if x["id"] == name)
        dag = ScheduleDAG(Model(g, r, a, "persistent"), LIMIT)
        bs = budgets(max(m.peak for m in dag.moves))
        require(bs == row["capacities"] and len(set(bs)) == 128, "batch coverage")
        for group, sizes in (("planning", SIZES), ("legacy", (1, 128)), ("end_to_end", (1, 128))):
            require(tuple(s["size"] for s in row[group]) == sizes, "timing sizes")
            for s in row[group]:
                modes = (
                    {"original", "dense_frontier"}
                    if group == "legacy"
                    else {"single", "threshold_cache", "frontier"}
                )
                require(
                    set(s["ns"]) == modes
                    and all(len(v) == verify["repetitions"] and min(v) > 0 for v in s["ns"].values()),
                    "raw samples",
                )
                if group == "planning":
                    for m in modes:
                        _, count = solve_batch(g, r, a, bs[: s["size"]], m)
                        require(count == s["work"][m], "timed work count")
                if group == "legacy":
                    require(
                        original(g, r, bs[: s["size"]]) == materialized(g, r, bs[: s["size"]]),
                        "legacy replay",
                    )
    return {
        "timings": output,
        "repetitions": reps,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--repeat-timing", action="store_true")
    parser.add_argument("--reps", type=int, default=7)
    a = parser.parse_args()
    if a.replay:
        frozen = read(DATA / "budget-search.json")
        require(encoded(run(False, 0)["cases"]) == encoded(frozen["cases"]), "receipt drift")
        for trial in (frozen, read(DATA / "budget-repeat.json")):
            require(tuple(x["id"] for x in trial["timings"]) == FOCUS, "missing timed graph")
            repeat_timing(frozen, 0, verify=trial)
        print("All candidate graphs, exact minima, byte ledgers and numerical witnesses reproduced.")
    else:
        if not a.out or a.reps < 1:
            parser.error("provide --out and a positive sample count")
        data = (
            repeat_timing(read(DATA / "budget-search.json"), a.reps) if a.repeat_timing else run(True, a.reps)
        )
        write_json(a.out, data)
        for group in ("planning", "legacy", "end_to_end"):
            for idx, row in enumerate(data["timings"][0][group]):
                print(
                    group,
                    row["size"],
                    {
                        m: round(sum(median(x[group][idx]["ns"][m]) for x in data["timings"]) / 1e6, 3)
                        for m in row["ns"]
                    },
                )


if __name__ == "__main__":
    main()
