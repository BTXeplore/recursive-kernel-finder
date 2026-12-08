"""Rank contiguous, admitted whole-node regions with RKF's existing Bellman planner."""
from instruction_lab.planner import pareto_from_catalog, stage_catalog


def partition(g, regions, implementations=()):
    # Each stored output gets one SSA equation. A physical invocation is indivisible.
    def axes(t):
        return tuple(f"extent_{d}" for d in t.shape)
    recipe = {"inputs": {k: axes(t) for k, t in g.inputs.items()}, "outputs": g.outputs}
    steps, cuts = [], [0]
    for node in g.nodes:
        for ref in node.ports():
            steps.append({"name": ref, "axes": axes(g.values[ref]), "uses": node.inputs})
        cuts.append(len(steps))
    report = {"steps": steps, "axis_sizes": {f"extent_{d}": d for t in g.values.values() for d in t.shape}}
    catalog, metrics = stage_catalog(recipe, report)
    allowed = {}
    for ids, r in regions.items():
        if ids != tuple(range(ids[0], ids[-1] + 1)):
            continue
        key = cuts[ids[0]], cuts[ids[-1] + 1]
        s = catalog[key]
        if set(s.reads) != set(r.reads) or set(s.writes) != set(r.writes):
            raise ValueError("legacy stage catalog and port SSA disagree on a cut")
        allowed[key] = s
        metrics[key]["logical_io_bytes"] = sum(g.values[p].nbytes for p in (*s.reads, *s.writes))
    if not set(range(len(g.nodes))).issubset(i for ids in regions for i in ids):
        return {}
    try:
        plans = pareto_from_catalog(recipe, report, allowed, metrics, io_metric="logical_io_bytes")[3]
    except ValueError as exc:
        if str(exc) != "no legal partition satisfies the stage resource constraint":
            raise
        return {}
    alternatives = {}
    for entry in implementations:
        if entry.get("status") != "admitted":
            continue
        ids = tuple(entry["nodes"])
        if ids in regions and ids == tuple(range(ids[0], ids[-1] + 1)):
            alternatives.setdefault((cuts[ids[0]], cuts[ids[-1]+1]), []).append(entry["id"])
    if alternatives:
        for plan in plans.values():
            plan["verified_alternatives_per_stage"] = [alternatives.get(tuple(iv), []) for iv in plan["intervals"]]
    return plans
