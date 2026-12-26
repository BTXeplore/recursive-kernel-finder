"""Exact fixed probe sets for a finite table, two actions and one unknown shift.

Row i predicts reading centers[i][j] + shift + error_j, |error_j| <= errors[j].
The shift is arbitrary and shared within one observation batch. gaps[i] is the
price of A minus the price of B. A loss of exactly tau is allowed. Use integer
ticks throughout, with costs specifying the additive price of reading probes.
The table and error bounds are assumptions. No function authorizes dispatch.
"""
from itertools import combinations


MAX_ROWS = 128
MAX_PROBES = 18


def _vector(values, n, *, signed=False):
    if (type(values) is not list or len(values) != n
            or any(type(x) is not int or (not signed and x < 0) for x in values)):
        raise ValueError("expected an integer list of the required length and sign")


def _validate(centers, gaps, errors, tau):
    if type(tau) is not int or tau < 0:
        raise ValueError("tau must be a nonnegative integer")
    if type(centers) is not list or not 1 <= len(centers) <= MAX_ROWS:
        raise ValueError(f"expected 1 to {MAX_ROWS} rows")
    if type(errors) is not list or len(errors) > MAX_PROBES:
        raise ValueError(f"expected at most {MAX_PROBES} probe errors")
    _vector(errors, len(errors))
    _vector(gaps, len(centers), signed=True)
    for row in centers:
        _vector(row, len(errors))


def _conflicts(gaps, tau):
    # For two actions a family has empty intersection iff it has a disjoint pair.
    a = [i for i, gap in enumerate(gaps) if gap < -tau]
    b = [i for i, gap in enumerate(gaps) if gap > tau]
    return [(i, j) for i in a for j in b]


def _bounds(centers, errors, i, j, selected):
    """Common readings exist iff shift_j - shift_i lies in every closed band."""
    if not selected:
        return None, None, None, None
    diff = [a - b for a, b in zip(centers[i], centers[j])]
    lower, high = max((diff[p] - 2 * errors[p], p) for p in selected)
    upper, low = min((diff[p] + 2 * errors[p], p) for p in selected)
    return lower, upper, high, low


def _certificate(centers, errors, tau, costs, pairs, selected):
    """One strict separating contrast per conflict or one full-menu obstruction."""
    witnesses = []
    cert = dict(tau=tau, errors=errors[:], conflicts=len(pairs), dispatch=False)
    for i, j in pairs:
        lower, upper, high, low = _bounds(centers, errors, i, j, selected)
        if lower is None or lower <= upper:
            obstruction = dict(row_a=i, row_b=j, shift_b_minus_a=[lower, upper])
            return dict(cert, status="infeasible", selected=[], cost=None,
                        witnesses=[], obstruction=obstruction)
        witnesses.append(dict(row_a=i, row_b=j, high=high, low=low, margin=lower-upper))
    return dict(cert, status="optimal", selected=selected, cost=sum(costs[p] for p in selected),
                witnesses=witnesses, obstruction=None)


def _edge_masks(centers, errors, pairs):
    """Bit r on edge (p,q) means reading both probes separates conflict r."""
    n = len(errors)
    edges = [[0] * n for _ in range(n)]
    for p, q in combinations(range(n), 2):
        contrasts = [row[p] - row[q] for row in centers]
        threshold = 2 * (errors[p] + errors[q])
        mask = 0
        for r, (i, j) in enumerate(pairs):
            if abs(contrasts[i] - contrasts[j]) > threshold:
                mask |= 1 << r
        edges[p][q] = mask
    return edges


def solve(centers, gaps, costs, errors, tau):
    """Minimize (total cost, number of probes, sorted zero-based indices).

    Enumerate subsets of at most MAX_PROBES columns, pruning by nonnegative
    costs. Input errors raise ValueError. An impossible problem returns no cost.
    """
    _validate(centers, gaps, errors, tau)
    n = len(errors)
    _vector(costs, n)
    pairs = _conflicts(gaps, tau)
    if not pairs:
        return _certificate(centers, errors, tau, costs, pairs, [])
    full = _certificate(centers, errors, tau, costs, pairs, list(range(n)))
    if full["status"] == "infeasible":
        return full
    edges = _edge_masks(centers, errors, pairs)
    target = (1 << len(pairs)) - 1
    best = (full["cost"], n, full["selected"])

    def visit(start, selected, cost, covered):
        nonlocal best
        if covered == target:
            best = min(best, (cost, len(selected), selected))
            return
        if (cost, len(selected)) >= best[:2]:
            return
        for q in range(start, n):
            next_cost = cost + costs[q]
            if next_cost <= best[0]:
                mask = covered
                for p in selected:
                    mask |= edges[p][q]
                visit(q + 1, selected + [q], next_cost, mask)

    visit(0, [], 0, 0)
    return _certificate(centers, errors, tau, costs, pairs, best[2])


def _same(a, b):
    # JSON booleans and numbers are distinct even when Python compares them equal.
    if type(a) is not type(b):
        return False
    if type(b) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in b)
    if type(b) is list:
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _indices(selected, n):
    if type(selected) is not list or len(selected) > n:
        raise ValueError("expected probe indices")
    _vector(selected, len(selected))
    if any(p >= n for p in selected) or len(set(selected)) != len(selected):
        raise ValueError("probe indices must be distinct and in range")


def verify(centers, gaps, costs, errors, tau, cert):
    """Replay interval witnesses and exhaust every better subset without solve."""
    try:
        _validate(centers, gaps, errors, tau)
        n = len(errors)
        _vector(costs, n)
        if type(cert) is not dict:
            return False
        selected = cert.get("selected")
        _indices(selected, n)
    except ValueError:
        return False
    pairs = _conflicts(gaps, tau)
    if cert.get("status") == "infeasible":
        full = _certificate(centers, errors, tau, costs, pairs, list(range(n)))
        return _same(cert, full)
    if cert.get("status") != "optimal" or selected != sorted(selected):
        return False
    expected = _certificate(centers, errors, tau, costs, pairs, selected)
    if not _same(cert, expected):
        return False
    key = (expected["cost"], len(selected), tuple(selected))
    edges = _edge_masks(centers, errors, pairs)
    target = (1 << len(pairs)) - 1
    for size in range(n + 1):
        for subset in combinations(range(n), size):
            if (sum(costs[p] for p in subset), size, subset) >= key:
                continue
            mask = 0
            for p, q in combinations(subset, 2):
                mask |= edges[p][q]
            if mask == target:
                return False
    return True


def infer(centers, gaps, errors, tau, selected, readings):
    """Intersect closed shift intervals for measurements in selected order.

    Partial sets are allowed. The two None endpoints denote an unbounded shift.
    Return no allowed action on a model miss or a remaining conflict.
    """
    _validate(centers, gaps, errors, tau)
    _indices(selected, len(errors))
    _vector(readings, len(selected), signed=True)
    rows, shifts = [], []
    for i, row in enumerate(centers):
        lower = max((y - row[p] - errors[p] for p, y in zip(selected, readings)), default=None)
        upper = min((y - row[p] + errors[p] for p, y in zip(selected, readings)), default=None)
        if lower is None or lower <= upper:
            rows.append(i)
            shifts.append([lower, upper])
    allowed = []
    if rows and all(gaps[i] <= tau for i in rows):
        allowed.append("A")
    if rows and all(gaps[i] >= -tau for i in rows):
        allowed.append("B")
    status = "compatible" if allowed else ("conflict" if rows else "unknown")
    return dict(status=status, possible_rows=rows, shift_intervals=shifts,
                allowed=allowed, dispatch=False)
