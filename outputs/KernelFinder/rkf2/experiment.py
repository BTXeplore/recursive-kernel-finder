"""Offline experiment design for a fixed finite set of deterministic hypotheses.

An exact answer table and a one-sided bound on price differences are distinct
observation models. Never turn a small price difference into a color equality.
"""
from functools import lru_cache
from itertools import combinations


def design(rows, costs=None, observed=None):
    """Exact worst-case policy for small menus. Re-run with observed column IDs.

    Equal rows are one state. Each entry is an exact integer answer, each cost
    is a positive integer. The exponential search is over reachable subsets.
    """
    if not rows or not rows[0]:
        raise ValueError("need hypotheses and experiments")
    width = len(rows[0])
    if any(len(row) != width or any(type(x) is not int for x in row) for row in rows):
        raise ValueError("expected a rectangular integer answer table")
    fees = [1] * width if costs is None else costs
    if len(fees) != width or any(type(c) is not int or c < 1 for c in fees):
        raise ValueError("need a positive integer per experiment")
    seen = {} if observed is None else observed
    if not isinstance(seen, dict) or any(
            str(j) not in {str(i) for i in range(width)} or type(x) is not int
            for j, x in seen.items()):
        raise ValueError("observed must map column IDs to integer answers")
    compatible = [tuple(row) for row in rows if all(row[int(j)] == x for j, x in seen.items())]
    states = sorted(set(compatible))
    info = dict(hypotheses=len(compatible), states=len(states))
    if not states:
        return dict(**info, status="model_miss", worst_cost=None, first=[])
    # Partitions differing only by the names of outcomes admit the same policy.
    menus = {}
    for j, col in enumerate(zip(*states)):
        blocks = {}
        for i, x in enumerate(col):
            blocks[x] = blocks.get(x, 0) | (1 << i)
        if len(blocks) > 1:
            menus.setdefault(tuple(sorted(blocks.values())), []).append(j)
    actions = [(blocks, min(fees[j] for j in cols), cols) for blocks, cols in menus.items()]

    def choices(s):
        for blocks, fee, cols in actions:
            pieces = [x for mask in blocks if (x := s & mask)]
            if len(pieces) > 1:
                yield fee + max(value(x) for x in pieces), cols

    @lru_cache(None)
    def value(s):
        if s & (s - 1) == 0:
            return 0
        return min(v for v, _ in choices(s))

    root = (1 << len(states)) - 1
    v = value(root)
    first = sorted(j for score, cols in choices(root) if score == v
                   for j in cols if fees[j] == min(fees[k] for k in cols))
    return dict(**info, status="probe" if first else "identified", worst_cost=v,
                first=first, subproblems=value.cache_info().currsize)


def two_rounds(table, costs):
    """Minimum worst total fee with at most two exact probes, fixed and adaptive.

    Dense NumPy fast path. Answer IDs within a column are nonnegative integers.
    The returned second map omits first answers that already identify a state.
    """
    import numpy as np
    x = np.asarray(table)
    if x.ndim != 2 or not x.size or x.dtype.kind not in "iu" or x.min() < 0:
        raise ValueError("expected a nonempty nonnegative integer matrix")
    if len(costs) != x.shape[1] or any(type(c) is not int or c < 1 for c in costs):
        raise ValueError("need one positive integer fee per column")
    x = np.unique(x, axis=0)
    n, m = x.shape
    if n == 1:
        return dict(states=1, fixed=[], adaptive=[], fixed_cost=0, adaptive_cost=0)
    order = sorted(range(m), key=lambda j: (costs[j], j))
    # Rank-compress IDs to avoid any dependence on the magnitude of the names.
    x = np.stack([np.unique(x[:, j], return_inverse=True)[1].reshape(-1)
                  for j in order], axis=1)
    prices = [costs[j] for j in order]
    size = x.max(axis=0) + 1
    fixed, trees = [], []
    fcost = tcost = None
    for j, col in enumerate(x.T):
        if size[j] == n:
            if fcost is None or prices[j] <= fcost:
                if fcost != prices[j]:
                    fixed = []
                fcost = prices[j]
                fixed.append([order[j]])
            if tcost is None or prices[j] <= tcost:
                if tcost != prices[j]:
                    trees = []
                tcost = prices[j]
                trees.append(dict(first=order[j], second={}))
            continue
        if size[j] == 1:
            continue
        ceiling = max(fcost, tcost) if fcost is not None and tcost is not None else None
        if ceiling is not None and prices[j] + prices[0] > ceiling:
            continue
        counts = np.bincount(col)
        groups = np.split(col.argsort(), np.cumsum(counts)[:-1])
        possible = (size > 1)
        if ceiling is not None:
            possible &= np.array([prices[j] + c <= ceiling for c in prices])
        idx = np.flatnonzero(possible)
        # A second probe need only separate its own cell. For a fixed pair
        # the SAME column must work in every cell.
        fixed_ok = np.ones(len(idx), dtype=bool)
        policy = {}
        for answer in np.argsort(-counts):
            if counts[answer] == 1:
                break
            block = x[np.ix_(groups[answer], idx)]
            ok = (np.diff(np.sort(block, axis=0), axis=0) != 0).all(axis=0)
            if not ok.any():
                policy = None
                break
            fixed_ok &= ok
            policy[int(answer)] = int(idx[ok.argmax()])
        if policy is None:
            continue
        v = prices[j] + max(prices[k] for k in policy.values())
        if tcost is None or v <= tcost:
            if v != tcost:
                trees = []
            tcost = v
            names = np.unique(np.asarray(table)[:, order[j]])
            trees.append(dict(first=order[j], second={int(names[a]): order[k]
                                                     for a, k in sorted(policy.items())}))
        for k in idx[fixed_ok]:
            if k <= j:
                continue
            v = prices[j] + prices[k]
            if fcost is None or v <= fcost:
                if v != fcost:
                    fixed = []
                fcost = v
                fixed.append([order[j], order[int(k)]])
    return dict(states=n, fixed=fixed, adaptive=trees, fixed_cost=fcost, adaptive_cost=tcost)

def gap_bound(partitions):
    """Exact worst survivor count conditional on a sorted price gap above tau.

    Each row is one possible state, columns are comparable positions. Colors
    are local IDs in 0..7. Use numpy for up to 16 positions. A witness is a
    possible high-price side, chosen to exclude position zero by symmetry.
    """
    import numpy as np
    h = np.asarray(partitions)
    if (h.ndim != 2 or not len(h) or not 2 <= h.shape[1] <= 16
            or h.dtype.kind not in "iu" or h.min() < 0 or h.max() > 7):
        raise ValueError("need 2..16 positions with integer colors in 0..7")
    # After translating the first color to zero, every admissible split is
    # a nonempty union of observed colors 1..7. Skip absent colors.
    h = h ^ h[:, :1]
    groups = np.zeros((len(h), 8), dtype=np.int32)
    idx = np.arange(len(h))
    for j in range(1, h.shape[1]):
        groups[idx, h[:, j]] |= 1 << j
    counts = np.zeros(1 << h.shape[1], dtype=np.int64)
    for start in range(0, len(h), 4096):
        block = groups[start:start+4096, 1:]
        masks = np.zeros((len(block), 1), dtype=np.int32)
        for col in block.T:
            extra = np.where(col[:, None] != 0, masks | col[:, None], -1)
            masks = np.hstack((masks, extra))
        counts += np.bincount(masks[masks > 0], minlength=len(counts))
    if not counts.max():
        return dict(worst=None, witness=None)
    side = int(counts.argmax())
    return dict(worst=int(counts.max()),
                witness=[j for j in range(h.shape[1]) if side & (1 << j)])


def _pairs(partitions):
    if not partitions or not partitions[0] or any(
            len(row) != len(partitions[0]) for row in partitions):
        raise ValueError("expected a nonempty rectangular partition table")
    return combinations(range(len(partitions[0])), 2)


def filter_quotes(partitions, batches, tau):
    """Retain compatible models. Use one batch per comparable series, None for missing.

    For uncertainty intervals use precomputed conservative gaps instead. This
    interface takes exact integer quotes in the same units as tau.
    """
    if type(tau) is not int or tau < 0:
        raise ValueError("tau must be a nonnegative integer")
    pairs = _pairs(partitions)
    batches = list(batches)
    if any(len(b) != len(partitions[0]) or any(
            x is not None and (type(x) is not int or x < 0) for x in b) for b in batches):
        raise ValueError("expected nonnegative integer quotes or None")
    far = [(i, j) for i, j in pairs if any(
        b[i] is not None and b[j] is not None and abs(b[i] - b[j]) > tau for b in batches)]
    live = [k for k, row in enumerate(partitions) if all(row[i] != row[j] for i, j in far)]
    return dict(conflicts=far, survivors=live, status="compatible" if live else "model_miss")


def certificate(partitions, target):
    """Fewest positive gap tests with the power of ALL target-allowed gaps.

    A conditional certificate, not a guarantee any gap will actually be seen.
    A rival with no such test is returned in unavoidable, including the target.
    """
    pairs = _pairs(partitions)
    if type(target) is not int or not 0 <= target < len(partitions):
        raise ValueError("invalid target index")
    wanted = partitions[target]
    edges = [(i, j) for i, j in pairs if wanted[i] != wanted[j]]
    unavoidable, constraints = [], set()
    for k, row in enumerate(partitions):
        clause = frozenset(e for e in edges if row[e[0]] == row[e[1]])
        if clause:
            constraints.add(clause)
        else:
            unavoidable.append(k)
    # Hitting a subset automatically hits its supersets.
    minimal = sorted((s for s in constraints if not any(t < s for t in constraints)),
                     key=lambda s: (len(s), sorted(s)))

    @lru_cache(None)
    def hit(ids):
        if not ids:
            return ()
        return min(((e,) + hit(tuple(j for j in ids if e not in minimal[j]))
                    for e in sorted(minimal[ids[0]])), key=lambda x: (len(x), x))

    chosen = hit(tuple(range(len(minimal))))
    return dict(unavoidable=unavoidable, comparisons=sorted(chosen),
                clauses=[sorted(s) for s in minimal])
