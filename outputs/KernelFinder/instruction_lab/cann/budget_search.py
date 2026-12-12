"""Exact traffic/peak-memory planning on ordered CANN SSA cuts and their physical interfaces."""

from dataclasses import dataclass
from itertools import combinations
from math import prod

from ..joint_planner import _prune_2d_entries
from ..suffix_frontier import SuffixFrontier

DEFAULT_TILE_ROWS = 64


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

    def __init__(self, g, regions, admitted, mode, tile_rows=None):
        if mode not in ("materialized", "persistent", "streaming"):
            raise ValueError("unknown memory model")
        if mode == "streaming":
            tile_rows = DEFAULT_TILE_ROWS if tile_rows is None else tile_rows
            if type(tile_rows) is not int or tile_rows < 1:
                raise ValueError("tile_rows must be a positive integer")
        else:
            tile_rows = None
        self.g, self.mode, self.tile_rows = g, mode, tile_rows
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

    def stage_work(self, stage, keep):
        """Bytes that must be resident while the stage runs."""
        if self.mode != "streaming":
            work = stage.local_bytes + sum(self.full_size(p, layout) for p, layout in keep)
            for p, _ in keep:
                if p in stage.reads:
                    work -= self.sizes[p] if stage.layout == "dense" else self.geom[p][1]
            return work
        # Streaming model: graph inputs are read once and never occupy resident capacity. The
        # stage holds one tile of each stage-internal tensor plus the values it must keep at exit.
        produced = [p for i in range(stage.start, stage.stop) for p in self.g.nodes[i].ports()]
        writes = set(stage.writes)
        tiled = sum(min(self.tile_rows, self.geom[p][0]) * self.geom[p][1]
                    for p in produced if p not in writes)
        resident = sum(self.sizes[p] for p in stage.writes)
        carried = sum(self.full_size(p, layout) for p, layout in keep)
        return tiled + resident + carried

    def direct_moves(self, stage, keep, spilled=0):
        """All output choices after the entry evictions; keep is compatible with this stage."""
        live = self.future[stage.stop]
        keepable = tuple(p for p in stage.writes if p in live) if self.mode == "persistent" else ()
        held = dict(keep)
        loaded = sum(self.sizes[p] for p in stage.reads if p not in held)
        carry = tuple(item for item in keep if item[0] in live)
        work = self.stage_work(stage, keep)
        for newly in subsets(keepable):
            written = sum(self.sizes[p] for p in stage.writes if p in self.outputs or p not in newly)
            peak = work
            if stage.layout == "rows32":
                peak += sum(self.full_size(p, "rows32") - self.geom[p][1] for p in newly)
            after = tuple(sorted((*carry, *((p, stage.layout) for p in newly))))
            yield Move(stage, keep, (stage.stop, after), spilled + loaded + written, peak)

    def dirty_bytes(self, held):
        return sum(self.sizes[p] for p, _ in held if p not in self.outputs)

    def moves(self, state):
        pos, incoming = state
        for stage in self.stages[pos]:
            # Evict to global before execution, retain compatible inputs, drop dead ports after use.
            compatible = tuple(
                (p, layout) for p, layout in incoming if p not in stage.reads or layout == stage.layout
            )
            for keep in subsets(compatible):
                spilled = sum(
                    self.sizes[p] for p, layout in incoming if p not in self.outputs and (p, layout) not in keep
                )
                yield from self.direct_moves(stage, keep, spilled)


class _PlanWitness:
    """Decode a path into the ordinary physical stages, including entry evictions."""

    def plan(self, point, state=None):
        if point is None:
            return {"status": "infeasible"}
        cost, peak, path = point
        selected = []
        state = self.start if state is None else state
        for i in path:
            m = self.moves[i]
            s = m.stage
            step = {
                "nodes": [s.start, s.stop],
                "implementation": s.impl,
                "layout": s.layout,
                "keep_at_entry": m.keep,
                "resident_at_exit": m.target[1],
                "traffic_bytes": self.stage_traffic(state, m),
                "peak_bytes": m.peak,
            }
            if self.model.mode == "streaming":
                step["working_set_bytes"] = m.peak
            selected.append(step)
            state = m.target
        return {
            "status": "optimal",
            "traffic_bytes": cost,
            "peak_bytes": peak,
            "certified_error": 0,
            "stages": selected,
        }

    def stage_traffic(self, state, move):
        return move.traffic


class ScheduleDAG(_PlanWitness):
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

    def single(self, cap):
        """One budget with the same suffix-local witness tie breaks as frontiers()."""
        scores = {self.end: (0, 0, None)}
        tests = 0
        for state in reversed(self.outgoing):
            if state == self.end:
                continue
            best = None
            for i in self.outgoing[state]:
                tests += 1
                move = self.moves[i]
                suffix = scores.get(move.target)
                if move.peak <= cap and suffix is not None:
                    cost, peak, _ = suffix
                    # Distinct first moves have distinct IDs. A tied child's path
                    # is already fixed, so one backpointer per cut is sufficient.
                    score = (move.traffic + cost, max(move.peak, peak), i)
                    if best is None or score < best:
                        best = score
            if best is not None:
                scores[state] = best
        if self.start not in scores:
            return self.plan(None), tests
        state, path = self.start, []
        while state != self.end:
            i = scores[state][2]
            path.append(i)
            state = self.moves[i].target
        cost, peak, _ = scores[self.start]
        return self.plan((cost, peak, path)), tests

    def forward_reference(self, cap):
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


class FactoredScheduleDAG(_PlanWitness):
    """Share the continuation after eviction, while retaining complete cut interfaces."""

    def __init__(self, model, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("work_limit must be positive")
        self.model, self.limit = model, limit
        self.start, self.end = (0, ()), (model.n, ())
        self.outgoing, self.choices, self.dirty = {}, {}, {}
        self.moves, self.cuts = [], []
        layers = [{()}] + [set() for _ in range(model.n)]
        choice_count = 0
        for pos in range(model.n):
            # A state may discard any subset immediately before executing a stage.
            # Unlike a physical boundary this intermediate choice carries no peak.
            kept_sets = set()
            states = [(pos, held) for held in sorted(layers[pos])]
            self.cuts.append(states)
            if not model.stages[pos]:
                for state in states:
                    self.choices[state] = []
                    self.outgoing[state] = []
                continue
            for state in states:
                incoming = state[1]
                dirty = model.dirty_bytes(incoming)
                choices = []
                for kept in subsets(incoming):
                    choice_count += 1
                    if choice_count > limit:
                        raise WorkLimit("interface_subset_limit")
                    after_evict = (pos, kept)
                    if kept not in kept_sets:
                        kept_sets.add(kept)
                        self.dirty[after_evict] = model.dirty_bytes(kept)
                        self.outgoing[after_evict] = []
                    choices.append((after_evict, dirty - self.dirty[after_evict]))
                self.choices[state] = choices
            # IDs respect the same relative ordering as Model.moves for each
            # incoming interface: stage, subset cardinality/order, then outputs.
            ordered = sorted(kept_sets, key=lambda k: (len(k), k))
            for stage in model.stages[pos]:
                for keep in ordered:
                    if any(p in stage.reads and layout != stage.layout for p, layout in keep):
                        continue
                    direct = self.outgoing[pos, keep]
                    for move in model.direct_moves(stage, keep):
                        if len(self.moves) >= limit:
                            raise WorkLimit("transition_limit")
                        direct.append(len(self.moves))
                        self.moves.append(move)
                        stop, after = move.target
                        layers[stop].add(after)
        self.choices[self.end] = []
        self.outgoing[self.end] = []
        self.choice_count = choice_count

    def stage_traffic(self, state, move):
        return move.traffic + self.dirty[state] - self.dirty[move.stage.start, move.keep]

    def frontiers(self):
        terminal = SuffixFrontier(((0, 0, ()),), (0,), 0, 0)
        tables = {self.end: terminal}
        direct_work = eviction_work = 0
        for states in reversed(self.cuts):
            direct = {}
            for state in states:
                for kept, _ in self.choices[state]:
                    if kept in direct:
                        continue
                    candidates = []
                    for i in self.outgoing[kept]:
                        move = self.moves[i]
                        suffix = tables[move.target].points
                        direct_work += len(suffix)
                        if direct_work + eviction_work > self.limit:
                            raise WorkLimit("frontier_pair_limit")
                        candidates.extend(
                            (move.traffic + c, max(move.peak, p), (i, *path)) for c, p, path in suffix
                        )
                    direct[kept] = (_prune_2d_entries(candidates, record_pruned=False)[0], len(candidates))
            for state in states:
                choices = self.choices[state]
                if len(choices) == 1:
                    kept, extended = direct[state]
                else:
                    candidates = []
                    for after_evict, spill in choices:
                        front, _ = direct[after_evict]
                        eviction_work += len(front)
                        if direct_work + eviction_work > self.limit:
                            raise WorkLimit("frontier_pair_limit")
                        candidates.extend((c + spill, p, path) for c, p, path in front)
                    kept = _prune_2d_entries(candidates, record_pruned=False)[0]
                    extended = len(candidates)
                points = tuple(reversed(kept))
                tables[state] = SuffixFrontier(
                    points, tuple(p for _, p, _ in points), self.model.n - state[0], extended
                )
        self.direct_extensions, self.eviction_extensions = direct_work, eviction_work
        return tables, direct_work + eviction_work


def budget_sweep(
    g, regions, admitted, capacities, *, complete, errors=(0,), mode="materialized", work_limit=250000,
    factor_evictions=True, tile_rows=None,
):
    capacities, errors = tuple(capacities), tuple(errors)
    if not capacities or not errors or any(type(x) is not int or x < 0 for x in (*capacities, *errors)):
        raise ValueError("capacity and error budgets must be nonempty sequences of nonnegative integers")
    if mode not in ("materialized", "persistent", "streaming"):
        raise ValueError("unknown memory model")
    if tile_rows is not None and (type(tile_rows) is not int or tile_rows < 1):
        raise ValueError("tile_rows must be a positive integer")
    if mode == "streaming":
        tile_rows = DEFAULT_TILE_ROWS if tile_rows is None else tile_rows
        result = {
            "memory_model": mode,
            "candidate_set_complete": complete,
            "error_model": "exact_port_semantics",
            "capacity_metric": "stage_tile_working_set_bytes",
            "objective": "logical_global_transfer_bytes",
            "tile_rows": tile_rows,
            "capacity_note": ("capacity is a per-stage working set: one tile of stage-internal "
                              "tensors plus resident_at_exit; graph inputs stream once and are not resident"),
        }
    else:
        result = {
            "memory_model": mode,
            "candidate_set_complete": complete,
            "error_model": "exact_port_semantics",
            "capacity_metric": "peak_bytes_of_modeled_port_buffers",
            "objective": "logical_global_transfer_bytes",
        }
    try:
        single = len(set(capacities)) == 1
        factored = factor_evictions and mode == "persistent" and not single
        model = Model(g, regions, admitted, mode, tile_rows)
        dag = FactoredScheduleDAG(model, work_limit) if factored else ScheduleDAG(model, work_limit)
        if single:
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
    # Keep #states and #transitions comparable with the unfactored logical graph.
    # Counting the implied edges uses outdegrees, without constructing the moves.
    if factored:
        states = len(dag.choices)
        transitions = sum(len(dag.outgoing[k]) for options in dag.choices.values() for k, _ in options)
        details = {
            "stored_stage_templates": len(dag.moves),
            "eviction_choices": dag.choice_count,
            "direct_score_extensions": dag.direct_extensions,
            "eviction_score_extensions": dag.eviction_extensions,
        }
    else:
        states, transitions = len(dag.outgoing), len(dag.moves)
        details = {}
    return {
        **result,
        "status": "complete" if complete else "incomplete",
        "states": states,
        "transitions": transitions,
        "method": method,
        "score_extensions": work,
        "factored_evictions": factored,
        **details,
        "breakpoints": n_points,
        "results": rows,
    }
