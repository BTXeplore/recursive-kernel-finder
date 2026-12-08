"""Exact traffic/peak-memory planning on ordered CANN SSA cuts and their physical interfaces."""

from dataclasses import dataclass
from itertools import combinations
from math import prod

from ..joint_planner import _prune_2d_entries
from ..suffix_frontier import SuffixFrontier


class WorkLimit(Exception):
    """The requested model has not been fully searched."""


def subsets(ports):
    for k in range(len(ports) + 1):
        yield from combinations(ports, k)


def row_geometry(g):
    """Flat rows and payload bytes. A quantizer's scale is one scalar per activation row."""
    scales = {n.ports()[1] for n in g.nodes if n.op == "quant_rows"}
    geom = {}
    for p, t in g.values.items():
        rows = prod(t.shape) if p in scales else prod(t.shape[:-1])
        payload = t.nbytes // rows
        geom[p] = (rows, ((payload + 31) // 32) * 32)
    return geom


def row_separable(g, ids, geom):
    """An ordered row loop can flatten leading axes, but cannot change the reduction axis."""
    shapes = [g.values[g.nodes[i].inputs[0]].shape for i in ids]
    if any(len(s) < 2 for s in shapes):
        return False
    geometry = {(prod(s[:-1]), s[-1]) for s in shapes}
    if len(geometry) != 1 or next(iter(geometry))[0] <= 1:
        return False
    rows, _ = next(iter(geometry))
    for i in ids:
        node = g.nodes[i]
        if node.op not in ("add", "rms_add", "quant_rows", "view"):
            return False
        shape = g.values[node.inputs[0]].shape
        if node.op == "add" and g.values[node.inputs[1]].shape != shape:
            return False
        if node.op == "view" and (not node.outputs[0].shape or node.outputs[0].shape[-1] != shape[-1]):
            return False
        row_args = 2 if node.op in ("add", "rms_add") else 1
        if any(geom[p][0] != rows for p in (*node.inputs[:row_args], *node.ports())) or any(
            geom[p][0] != 1 for p in node.inputs[row_args:]
        ):
            return False
    return True


@dataclass(frozen=True)
class Stage:
    start: int
    stop: int
    layout: str
    impl: str
    reads: frozenset
    writes: tuple
    local_bytes: int


@dataclass(frozen=True)
class Move:
    stage: Stage
    keep: tuple
    target: tuple
    traffic: int
    peak: int


class Model:
    """One graph/shape/admission set and one owner. GM always stores canonical dense ND."""

    def __init__(self, g, regions, admitted, mode):
        if mode not in ("materialized", "persistent"):
            raise ValueError("unknown memory model")
        self.g, self.mode = g, mode
        self.n = len(g.nodes)
        self.stages = [[] for _ in g.nodes]
        self.outputs = frozenset(g.outputs)
        self.sizes = {p: t.nbytes for p, t in g.values.items()}
        self.geom = row_geometry(g)
        self.future = [frozenset() for _ in range(self.n + 1)]
        for i in reversed(range(self.n)):
            self.future[i] = self.future[i + 1].union(g.nodes[i].inputs)
        choices = {}
        for item in admitted:
            if item["status"] == "admitted":
                choices.setdefault(tuple(item["nodes"]), []).append((item["materialized_bytes"], item["id"]))
        for ids, r in sorted(regions.items()):
            first, stop = ids[0], ids[-1] + 1
            if len(ids) != stop - first:
                continue
            # All admitted dense bodies have the same typed imports/exports. Equal or larger
            # no-reuse workspace cannot improve their modeled external traffic at this interface.
            size, impl = min(
                [*choices.get(ids, []), (r.bytes_no_reuse, "source/ordered")],
                key=lambda x: (x[0], x[1] == "source/ordered", x[1]),
            )
            reads = frozenset(r.reads)
            self.stages[first].append(Stage(first, stop, "dense", impl, reads, r.writes, size))
            if mode == "persistent" and row_separable(g, ids, self.geom):
                produced = [p for i in ids for p in g.nodes[i].ports()]
                scratch = sum(self.geom[p][1] for p in (*r.reads, *produced))
                self.stages[first].append(
                    Stage(first, stop, "rows32", "source/ordered-rows", reads, r.writes, scratch)
                )

    def full_size(self, p, layout):
        rows, pitch = self.geom[p]
        return self.sizes[p] if layout == "dense" else rows * pitch

    def moves(self, state):
        pos, incoming = state
        for stage in self.stages[pos]:
            live = self.future[stage.stop]
            keepable = tuple(p for p in stage.writes if p in live) if self.mode == "persistent" else ()
            # Evict to global before execution, retain compatible inputs, drop dead ports after use.
            compatible = tuple(
                (p, layout) for p, layout in incoming if p not in stage.reads or layout == stage.layout
            )
            for keep in subsets(compatible):
                held = dict(keep)
                spilled = sum(self.sizes[p] for p, _ in incoming if p not in held and p not in self.outputs)
                loaded = sum(self.sizes[p] for p in stage.reads if p not in held)
                carry = tuple((p, layout) for p, layout in keep if p in live)
                work = stage.local_bytes + sum(self.full_size(p, layout) for p, layout in keep)
                for p, _ in keep:
                    if p in stage.reads:
                        work -= self.sizes[p] if stage.layout == "dense" else self.geom[p][1]
                for newly in subsets(keepable):
                    written = sum(self.sizes[p] for p in stage.writes if p in self.outputs or p not in newly)
                    peak = work
                    if stage.layout == "rows32":
                        peak += sum(self.full_size(p, "rows32") - self.geom[p][1] for p in newly)
                    after = tuple(sorted((*carry, *((p, stage.layout) for p in newly))))
                    yield Move(stage, keep, (stage.stop, after), spilled + loaded + written, peak)


class ScheduleDAG:
    """Reachable states only. IDs in witnesses refer to immutable transitions of this graph."""

    def __init__(self, model, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("work_limit must be positive")
        self.limit = limit
        self.model = model
        layers = [{()}] + [set() for _ in range(model.n)]
        self.outgoing, self.moves = {}, []
        for pos in range(model.n):
            for held in sorted(layers[pos]):
                state = (pos, held)
                ids = []
                for move in model.moves(state):
                    if len(self.moves) >= limit:
                        raise WorkLimit("transition_limit")
                    ids.append(len(self.moves))
                    self.moves.append(move)
                    stop, after = move.target
                    layers[stop].add(after)
                self.outgoing[state] = ids
        self.end = (model.n, ())
        self.start = (0, ())
        self.outgoing[self.end] = []

    def plan(self, point):
        if point is None:
            return {"status": "infeasible"}
        cost, peak, path = point
        selected = []
        for i in path:
            m = self.moves[i]
            s = m.stage
            selected.append(
                {
                    "nodes": [s.start, s.stop],
                    "implementation": s.impl,
                    "layout": s.layout,
                    "keep_at_entry": m.keep,
                    "resident_at_exit": m.target[1],
                    "traffic_bytes": m.traffic,
                    "peak_bytes": m.peak,
                }
            )
        return {
            "status": "optimal",
            "traffic_bytes": cost,
            "peak_bytes": peak,
            "certified_error": 0,
            "stages": selected,
        }

    def single(self, cap):
        """Original forward Bellman recurrence, lifted to the same interface and one hard capacity."""
        scores = {self.start: (0, 0, ())}
        tests = 0
        for state, edges in self.outgoing.items():
            if state not in scores:
                continue
            c, peak, path = scores[state]
            for i in edges:
                tests += 1
                m = self.moves[i]
                if m.peak <= cap:
                    new = (c + m.traffic, max(peak, m.peak), (*path, i))
                    if m.target not in scores or new < scores[m.target]:
                        scores[m.target] = new
        return self.plan(scores.get(self.end)), tests

    def frontiers(self):
        """Pareto reduce only at identical cuts and resident maps. Memory peaks compose by max."""
        tables = {self.end: SuffixFrontier(((0, 0, ()),), (0,), 0, 0)}
        work = 0
        for state in reversed(self.outgoing):
            if state == self.end:
                continue
            candidates = []
            for i in self.outgoing[state]:
                m = self.moves[i]
                child = tables[m.target].points
                work += len(child)
                if work > self.limit:
                    raise WorkLimit("frontier_pair_limit")
                candidates.extend((m.traffic + c, max(m.peak, p), (i, *path)) for c, p, path in child)
            kept, _ = _prune_2d_entries(candidates, record_pruned=False)
            points = tuple(reversed(kept))
            # The shared suffix index orders the constrained coordinate. Here its units are peak bytes.
            tables[state] = SuffixFrontier(
                points, tuple(p for _, p, _ in points), self.model.n - state[0], len(candidates)
            )
        return tables, work


def budget_sweep(
    g, regions, admitted, capacities, *, complete, errors=(0,), mode="materialized", work_limit=250000
):
    capacities, errors = tuple(capacities), tuple(errors)
    if not capacities or not errors or any(type(x) is not int or x < 0 for x in (*capacities, *errors)):
        raise ValueError("capacity and error budgets must be nonempty sequences of nonnegative integers")
    result = {
        "memory_model": mode,
        "candidate_set_complete": complete,
        "error_model": "exact_port_semantics",
        "capacity_metric": "peak_bytes_of_modeled_port_buffers",
        "objective": "logical_global_transfer_bytes",
    }
    try:
        dag = ScheduleDAG(Model(g, regions, admitted, mode), work_limit)
        if len(set(capacities)) == 1:
            plan, work = dag.single(capacities[0])
            plans = {capacities[0]: plan}
            method, n_points = "single_capacity_bellman", None
        else:
            tables, work = dag.frontiers()
            root = tables[dag.start]
            plans = {cap: dag.plan(root.best(cap)) for cap in dict.fromkeys(capacities)}
            method, n_points = "suffix_frontier", len(root.points)
    except WorkLimit as reason:
        return {**result, "status": "work_limit", "reason": str(reason), "results": []}
    rows = []
    for cap in capacities:
        plan = plans[cap]
        if not complete:
            plan = {**plan, "status": "feasible_incomplete" if plan["status"] == "optimal" else "unknown"}
        for e in errors:
            rows.append({"capacity_bytes": cap, "error_budget": e, **plan})
    return {
        **result,
        "status": "complete" if complete else "incomplete",
        "states": len(dag.outgoing),
        "transitions": len(dag.moves),
        "method": method,
        "score_extensions": work,
        "breakpoints": n_points,
        "results": rows,
    }
