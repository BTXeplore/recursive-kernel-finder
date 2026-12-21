"""Exact price inversion for nonnegative integer coverage functions.

A nonempty bit mask names a consumer set. Equal sets have one aggregate
weight. See inversion.zh.md and low-order.zh.md for the observation contract.
"""
from fractions import Fraction


def _natural(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer")
    return x


def _all(n):
    if not _natural(n):
        raise ValueError("at least one consumer is required")
    return (1 << n) - 1


def price(weights, request):
    """Joint quote, with zero baseline."""
    return sum(w for mask, w in weights.items() if mask & request)


def from_table(n, values):
    """Recognize coverage exactly and recover it from all 2**n quotes."""
    full = _all(n)
    values = tuple(map(_natural, values))
    if len(values) != full+1 or values[0] != 0:
        raise ValueError("one price per mask and a zero empty quote are required")
    weights = [values[full] - values[full ^ s] for s in range(full+1)]
    for i in range(n):
        bit = 1 << i
        for s in range(full+1):
            if s & bit:
                weights[s] -= weights[s ^ bit]
    for s, w in enumerate(weights):
        if w < 0:
            raise ValueError(f"negative recovered weight {w} for mask {s}")
    return {s: w for s, w in enumerate(weights) if w}


def from_increments(n, observations):
    """Integrate (retained_mask, requested_mask, incremental_cost) then invert.

    Disconnection means no uniform guarantee. Some particular data on a
    disconnected design may still be identifiable under extra constraints.
    """
    full = _all(n)
    graph = [[] for _ in range(full+1)]
    for a, c, value in observations:
        if _natural(a) > full or _natural(c) > full:
            raise ValueError("unknown consumer")
        b = a | c
        graph[a].append((b, _natural(value)))
        graph[b].append((a, -value))
    values = [None] * (full+1)
    components = 0
    for start in range(full+1):
        if values[start] is not None:
            continue
        components += 1
        values[start] = 0
        stack = [start]
        while stack:
            u = stack.pop()
            for v, d in graph[u]:
                expected = values[u] + d
                if values[v] is None:
                    values[v] = expected
                    stack.append(v)
                elif values[v] != expected:
                    raise ValueError("inconsistent increments on a closed walk")
    if components > 1:
        raise ValueError(f"{components} components: design lacks uniform identification")
    return from_table(n, values)


def _row(columns, mask):
    return tuple(int(not (a & mask)) for a in columns)


def _probes(columns, i):
    """Basis of avoidance rows. At each degree expand only previous pivots."""
    pivots = {}
    masks = []
    candidates = [0]
    while candidates:
        chosen = []
        for mask in candidates:
            v = list(map(Fraction, _row(columns, mask)))
            for pos, basis in pivots.items():
                if v[pos]:
                    v = [x - v[pos]*y for x, y in zip(v, basis)]
            pos = next((j for j, x in enumerate(v) if x), None)
            if pos is None:
                continue
            pivots[pos] = tuple(x/v[pos] for x in v)
            masks.append(mask)
            chosen.append(mask)
            if len(masks) == len(columns):
                return masks
        candidates = sorted({m | (1 << j) for m in chosen for j in range(i)
                             if not m & (1 << j)})
    raise AssertionError("distinct subsets must give independent columns")


def _solve(rows, rhs):
    """Exact elimination of the small full-rank integer system."""
    a = [list(map(Fraction, (*row, b))) for row, b in zip(rows, rhs)]
    for j in range(len(a)):
        k = next(k for k in range(j, len(a)) if a[k][j])
        a[k], a[j] = a[j], a[k]
        a[j] = [x/a[j][j] for x in a[j]]
        for k in range(len(a)):
            if j != k and a[k][j]:
                a[k] = [x - a[k][j]*y for x, y in zip(a[k], a[j])]
    if any(row[-1].denominator != 1 for row in a):
        raise ValueError("nonintegral split")
    return [int(row[-1]) for row in a]


def recover(n, quote, *, max_terms=None, read_total=False):
    """Sparse adaptive inversion. Only the integer-mask oracle is queried.

    The oracle must be a coverage function with nonnegative integer weights.
    max_terms, when supplied, is a promised bound on distinct nonempty masks.
    Reading the grand total may lower the required order of all other queries.
    This is not a membership test. Use from_table for exhaustive certification.
    """
    full = _all(n)
    if max_terms is not None:
        _natural(max_terms)
    answers = {0: 0}

    def ask(mask):
        if mask not in answers:
            answers[mask] = _natural(quote(mask))
        return answers[mask]

    total = ask(full) if read_total else None
    weights = {}
    for i in range(n):
        mass = sum(weights.values())
        saturated = (max_terms is not None and len(weights) == max_terms)
        columns = sorted(weights)
        if not saturated and (total is None or mass < total):
            columns.append(0)
        if not columns:
            break
        masks = _probes(columns, i)
        rhs = [ask(m | (1 << i)) - price(weights, m) for m in masks]
        parts = _solve([_row(columns, m) for m in masks], rhs)
        updated = {}
        for a, y in zip(columns, parts):
            if y < 0 or (a and y > weights[a]):
                raise ValueError("negative mass in a split")
            if a and weights[a] > y:
                updated[a] = weights[a] - y
            if y:
                updated[a | (1 << i)] = y
        weights = updated
        if max_terms is not None and len(weights) > max_terms:
            raise ValueError("observed support exceeds promised bound")
        if total is not None and sum(weights.values()) > total:
            raise ValueError("observed mass exceeds grand total")
    if any(price(weights, m) != value for m, value in answers.items()):
        raise ValueError("reconstructed weights do not fit queried prices")
    return weights


def peel(n, quote):
    """Recover nonnegative coverage by deleting vertices of residual supports."""
    full = _all(n)
    total = _natural(quote(full))
    cache = {full: total, 0: 0}
    found = {}

    def residual(t):
        if full ^ t not in cache:
            cache[full ^ t] = _natural(quote(full ^ t))
        return total - cache[full ^ t] - sum(w for b, w in found.items() if b & t == b)

    while residual(full) > 0:
        t = full
        for i in range(n):
            smaller = t ^ (1 << i)
            if residual(smaller) > 0:
                t = smaller
        weight = residual(t)
        if not t or t in found or weight <= 0:
            raise ValueError("inconsistent residual coverage")
        found[t] = weight
    if any(price(found, m) != v for m, v in cache.items()):
        raise ValueError("not consistent with the requested prices")
    return found


def remaining(n, incremental, levels):
    """Recover counts of trees below each requested level from fresh snapshots.

    incremental(depth_tuple) evaluates the cost from the SAME original library.
    No snapshot may be changed during the experiment.
    """
    _all(n)
    result = []
    for j in range(1, _natural(levels)+1):
        def ask(mask):
            a = tuple(j if mask & (1 << i) else 0 for i in range(n))
            b = tuple(max(0, x-1) for x in a)
            change = _natural(incremental(a)) - _natural(incremental(b))
            quotient, rest = divmod(change, 1 << (j-1))
            if rest:
                raise ValueError("not an integral layer count")
            return quotient
        row = recover(n, ask)
        if result and any(row.get(b, 0) < count for b, count in result[-1].items()):
            raise ValueError("decreasing count of trees missing a layer")
        result.append(row)
    return result
