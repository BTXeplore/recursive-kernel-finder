"""One barrier-delimited batch, with separate data and exclusive-resource edges."""

import re
from dataclasses import dataclass

from ascend.p03.forecast.graph import check

KINDS = ("compute", "communication", "host")
STATE = "@state"
MAX_UNITS = (1 << 63) - 1


def natural(value, lo=0, hi=MAX_UNITS):
    check(type(value) is int and lo <= value <= hi, "invalid integer or range")
    return value


def symbol(value):
    check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,80}", value), "invalid symbol")
    return value


def names(items):
    check(isinstance(items, list), "name list required")
    result = tuple(map(symbol, items))
    check(len(result) == len(set(result)), "duplicate name")
    return result


def weighted(terms):
    """Unknown inputs with nonzero weight invalidate a bound. Never silently truncate."""
    total = 0
    for gain, value in terms:
        if gain:
            if value is None:
                return None
            total += gain * value
            if total > MAX_UNITS:
                return None
    return total


@dataclass(frozen=True)
class Op:
    name: str
    kind: str
    edges: tuple
    fixed: int
    linear: int
    state_gain: int | None
    injection: int | None


def compile_batch(operators):
    """The list is a topological order, including each resource's local order.

    Nonnegative integer gains are uniform upper bounds against a common ideal.
    A node's error is bounded by state_gain * incoming_error + injection.
    Ordering-only edges never carry numerical error.
    """
    check(type(operators) is list and 1 <= len(operators) <= 256, "expected 1..256 operators")
    fields = {"id", "kind", "uses", "ns", "per_active_ns", "after", "inputs", "error_units"}
    index, resources, bounds = {}, {}, {STATE: (1, 0)}
    ops, data_edges = [], []
    for row in operators:
        check(
            type(row) is dict and {"id", "kind", "uses", "ns", "inputs"} <= row.keys() <= fields,
            "operator fields",
        )
        name, kind = symbol(row["id"]), row["kind"]
        check(name not in index and kind in KINDS, "duplicate or invalid operator")
        uses = names(row["uses"])
        check(1 <= len(uses) <= 64, "explicit resource order required")
        after = names(row.get("after", []))
        inputs = row["inputs"]
        check(
            type(inputs) is dict and inputs.keys() <= bounds.keys() and set(after) <= index.keys(),
            "unknown, cyclic or forward edge",
        )
        for gain in inputs.values():
            natural(gain)
        local = row.get("error_units")
        if local is not None:
            natural(local)
        # Unknown is different from a certified zero, including on collective reductions.
        slope, residual = (weighted((g, bounds[k][i]) for k, g in inputs.items()) for i in (0, 1))
        bias = weighted(((1, local), (1, residual)))
        bounds[name] = (slope, bias)
        data_edges.append({index[p] for p in inputs.keys() - {STATE}})
        pred = data_edges[-1] | {index[p] for p in after}
        pred.update(resources[u] for u in uses if u in resources)
        for u in uses:
            resources[u] = len(ops)
        index[name] = len(ops)
        ops.append(
            Op(
                name,
                kind,
                tuple(sorted(pred)),
                natural(row["ns"]),
                natural(row.get("per_active_ns", 0)),
                slope,
                bias,
            )
        )
    # A single joined sink fixes the definition of committed output.
    needed = {len(ops) - 1}
    values = needed.copy()
    for i in reversed(range(len(ops))):
        check(i in needed, "every operation must reach the last (commit) event")
        needed.update(ops[i].edges)
        # Timing-only host work may be unrelated to output. For any other
        # operation require a value edge, even when its gain is explicitly zero.
        check(i in values or ops[i].kind == "host", "unaccounted value path")
        if i in values:
            values.update(data_edges[i])
    return tuple(ops)


def trace(ops, active, free_communication=False):
    natural(active, 1, 4096)
    end, rows, path = [], [], []
    for op in ops:
        first = max((end[i] for i in op.edges), default=0)
        duration = op.fixed + active * op.linear
        if free_communication and op.kind == "communication":
            duration = 0
        end.append(first + duration)
        rows.append((first, end[-1]))
    at = len(ops) - 1
    while at is not None:
        path.append(at)
        at = max(ops[at].edges, key=end.__getitem__, default=None)
    path.reverse()
    verify_trace(ops, active, rows, path, free_communication)
    return rows, path


def verify_trace(ops, active, times, path, free_communication=False):
    """A feasible timetable gives an upper bound, one unbroken path a lower bound."""
    natural(active, 1, 4096)
    check(len(times) == len(ops) and path and path[-1] == len(ops) - 1, "missing events or sink")
    for op, (start, end) in zip(ops, times, strict=True):
        duration = op.fixed + active * op.linear
        if free_communication and op.kind == "communication":
            duration = 0
        check(
            type(start) is int and type(end) is int and start >= 0 and end - start == duration,
            "wrong event cost",
        )
        check(all(times[p][1] <= start for p in op.edges), "precedence violation")
    last = None
    for i in path:
        natural(i, 0, len(ops) - 1)
        check(last is None or last in ops[i].edges, "disconnected path")
        check(times[i][0] == (0 if last is None else times[last][1]), "slack on path")
        last = i


def analyze_batch(ops, active):
    times, path = trace(ops, active)
    zero, _ = trace(ops, active, True)
    # Sweep interval endpoints. A nanosecond covered by k collectives counts once.
    changes = {}
    for op, (a, b) in zip(ops, times, strict=True):
        for t, sign in ((a, 1), (b, -1)):
            changes.setdefault(t, [0, 0, 0])[KINDS.index(op.kind)] += sign
    live = [0, 0, 0]
    comm = compute = overlap = last = 0
    for t, delta in sorted(changes.items()):
        elapsed = t - last
        if live[0]:
            compute += elapsed
        if live[1]:
            comm += elapsed
        if live[0] and live[1]:
            overlap += elapsed
        live = [a + b for a, b in zip(live, delta, strict=True)]
        last = t
    wall = times[-1][1]
    saving = wall - zero[-1][1]
    check(0 <= saving <= comm and compute + comm - overlap <= wall, "inconsistent timeline")
    return dict(
        active=active,
        wall_ns=wall,
        compute_union_ns=compute,
        communication_union_ns=comm,
        simultaneous_ns=overlap,
        zero_communication_ns=zero[-1][1],
        fixed_order_comm_saving_ns=saving,
        critical_path=[ops[i].name for i in path],
        events_ns={op.name: list(t) for op, t in zip(ops, times, strict=True)},
    )
