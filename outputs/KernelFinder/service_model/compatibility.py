"""Exact finite joins of local choices, with shared decisions and additive limits.

A state remembers every still-visible decision and all charged resources.
Costs and charges are integers in caller-defined, consistent units. A row is
one alternative for one consumer. Absence from a table means only absence
from this finite search. No inference of kernel legality or device speed.
"""
from dataclasses import dataclass, replace
from itertools import chain


@dataclass(frozen=True)
class _Choice:
    name: str
    cost: int
    bindings: tuple
    usage: tuple
    interval: tuple


def _label(x):
    if type(x) is not str or not x.strip() or len(x) > 128:
        raise ValueError("expected a nonempty label of at most 128 characters")
    return x


def _integer(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer")
    return x


def _fields(row, required, allowed):
    if type(row) is not dict or not required <= row.keys() <= allowed:
        raise ValueError("invalid or missing fields")


def _items(row, convert):
    if type(row) is not dict or len(row) > 64:
        raise ValueError("expected a mapping with at most 64 names")
    return {_label(k): convert(v) for k, v in row.items()}


def _read(consumers, capacities):
    bounds = _items(capacities, _integer)
    if type(consumers) is not list or not 1 <= len(consumers) <= 512:
        raise ValueError("expected 1..512 consumers")
    tables = {}
    total = 0
    for table in consumers:
        _fields(table, {"id", "rows"}, {"id", "rows"})
        name = _label(table["id"])
        rows = table["rows"]
        if name in tables or type(rows) is not list:
            raise ValueError("each consumer needs a unique id and a list of rows")
        total += len(rows)
        if total > 16384:
            raise ValueError("at most 16384 alternatives in one request")
        parsed = {}
        for row in rows:
            keys = {"id", "cost", "bind"}
            _fields(row, keys, keys | {"use", "interval"})
            key = _label(row["id"])
            usage = _items(row.get("use", {}), _integer)
            if key in parsed or usage.keys() - bounds.keys():
                raise ValueError("duplicate alternative or unbudgeted resource")
            cost = _integer(row["cost"])
            interval = row.get("interval", [cost, cost])
            if type(interval) is not list or len(interval) != 2:
                raise ValueError("expected [low, high]")
            lo, hi = map(_integer, interval)
            if not lo <= cost <= hi:
                raise ValueError("interval must include cost")
            parsed[key] = _Choice(key, cost,
                                  tuple(sorted(_items(row["bind"], _label).items())),
                                  tuple(usage.get(k, 0) for k in bounds), (lo, hi))
        tables[name] = parsed
    return tables, bounds


class _Limit(Exception):
    pass


def _solve(tables, limits, budget):
    last = {k: i for i, rows in enumerate(tables.values())
            for option in rows.values() for k, _ in option.bindings}
    # Key = (surviving decisions, used resource vector).
    # Value = (optimal prefix cost, number of optimal choices, first witness).
    states = {((), (0,)*len(limits)): (0, 1, ())}
    peak = 1
    for i, rows in enumerate(tables.values()):
        new = {}
        cells = 0
        budget[0] -= len(states)*len(rows)
        if budget[0] < 0:
            raise _Limit
        for (bindings, used), (score, count, path) in states.items():
            live = dict(bindings)
            for opt in rows.values():
                if any(k in live and live[k] != v for k, v in opt.bindings):
                    continue
                usage = tuple(x+y for x, y in zip(used, opt.usage))
                if any(x > y for x, y in zip(usage, limits)):
                    continue
                keep = live.copy()
                keep.update(opt.bindings)
                key = tuple(sorted((k, v) for k, v in keep.items() if last[k] > i)), usage
                value = score + opt.cost
                prefix = path + (opt.name,)
                old = new.get(key)
                if old is None:
                    cells += len(prefix) + 8*len(key[0]) + len(usage)
                if old is None or value < old[0]:
                    new[key] = value, count, prefix
                elif value == old[0]:
                    new[key] = value, count + old[1], min(prefix, old[2])
                if len(new) > 32768 or cells > 2_000_000:
                    raise _Limit
        peak = max(peak, len(new))
        if not new:
            return None
        states = new
    best = min(s for s, _, _ in states.values())
    winners = [(count, p) for s, count, p in states.values() if s == best]
    return best, sum(cnt for cnt, _ in winners), min(p for _, p in winners), peak


def _stability(tables, limits, witness, budget):
    """Maximum additive regret of one fixed plan under a row-wise cost box."""
    # Simultaneously maximize every difference against this plan. Common
    # rows cancel, so a single corner suffices even for exponentially many rivals.
    corner = {k: {j: replace(opt, cost=opt.interval[int(witness[k] == j)])
                  for j, opt in rows.items()} for k, rows in tables.items()}
    reference = sum(corner[k][v].cost for k, v in witness.items())
    try:
        other = _solve(corner, limits, budget)
    except _Limit:
        return dict(status="unknown", reason="search_limit")
    if other is None or other[0] > reference:
        raise ArithmeticError("corner lost the feasible reference")
    cost, _, path, _ = other
    return dict(status="exact", always_optimal=cost == reference,
                worst_regret=reference-cost, selected_cost=reference,
                rival_cost=cost, rival_choices=dict(zip(tables, path)))


def solve(consumers, capacities):
    """Minimize total row cost, certify infeasibility, or report a search limit.

    Bindings are partial assignments. Repeated names enforce equality. Use
    separate capacity keys for separate intervals and charge a shared buffer
    once at its owner. Counts distinguish selected row IDs, not unused names.
    """
    tables, bounds = _read(consumers, capacities)
    relaxed = (sum(min(o.cost for o in t.values()) for t in tables.values())
               if all(tables.values()) else None)
    result = dict(scope="supplied_rows", independent_cost=relaxed,
                  can_dispatch=False, authorizes_speed_claim=False)
    limits = tuple(bounds.values())
    budget = [2_000_000]
    try:
        plan = _solve(tables, limits, budget)
    except _Limit:
        return dict(result, status="unknown", reason="search_limit")
    if plan is None:
        # Deleting a consumer can only relax the problem. A failed deletion
        # remains necessary under subsequent deletions.
        core = tables.copy()
        minimal = True
        try:
            for name in tables:
                trial = {k: v for k, v in core.items() if k != name}
                if _solve(trial, limits, budget) is None:
                    core = trial
        except _Limit:
            minimal = False
        return dict(result, status="incompatible", conflict=list(core),
                    inclusion_minimal=minimal)
    best, count, path, peak = plan
    witness = dict(zip(tables, path))
    chosen = [tables[k][v] for k, v in witness.items()]
    assignments = {}
    for k, v in chain.from_iterable(opt.bindings for opt in chosen):
        if assignments.setdefault(k, v) != v:
            raise ArithmeticError("inconsistent reconstructed bindings")
    used = {k: sum(o.usage[i] for o in chosen) for i, k in enumerate(bounds)}
    if any(used[k] > bounds[k] for k in bounds) or sum(o.cost for o in chosen) != best:
        raise ArithmeticError("invalid reconstructed totals")
    if any(o.interval[0] != o.interval[1] for t in tables.values() for o in t.values()):
        result["stability"] = _stability(tables, limits, witness, budget)
    return dict(result, status="optimal", cost=best, gap=best-relaxed,
                choices=witness, bindings=assignments, usage=used,
                optimal_count=count, peak_states=peak)
