"""Find minimum sets or online trees of observations on an immutable trace.

Each column is available once, in chronological order. Looking at an entry costs
one unit. Skipping it costs nothing and cannot change later answers. A real
controller must validate these assumptions before using the result.
"""
from functools import lru_cache
from itertools import combinations


def _inputs(rows):
    seq = [tuple(row) for row in rows]
    if not seq or any(len(row) != len(seq[0]) or any(type(x) is not int for x in row)
                      for row in seq):
        raise ValueError("need a nonempty rectangular integer table")
    if len(set(seq)) != len(seq):
        raise ValueError("indistinguishable hypotheses")
    return seq


def adaptive(rows):
    """Return an optimal ordered minimax tree. Leaves index the input rows."""
    seq = _inputs(rows)
    width = len(seq[0])
    split = []
    for column in zip(*seq):
        groups = {}
        for i, x in enumerate(column):
            groups[x] = groups.get(x, 0) | (1 << i)
        split.append(groups)
    arity = max(map(len, split), default=1)
    limit = [1]
    for _ in range(width):
        limit.append(min(len(seq), limit[-1] * arity))

    @lru_cache(maxsize=65536)
    def first(states, start, budget):
        n = states.bit_count()
        if n <= 1:
            return width
        if n > limit[min(width-start, budget)]:
            return -1
        for j in range(start, width):
            parts = [states & mask for mask in split[j].values()]
            if states in parts:
                continue
            if all(first(part, j+1, budget-1) >= 0
                   for part in sorted(parts, key=int.bit_count, reverse=True) if part):
                return j
        return -1

    def build(states, start, budget):
        if states.bit_count() == 1:
            return {"row": states.bit_length()-1}
        j = first(states, start, budget)
        return {"column": j,
                "next": {x: build(states & mask, j+1, budget-1)
                         for x, mask in split[j].items() if states & mask}}

    root = (1 << len(seq)) - 1
    size = next(b for b in range(width+1) if first(root, 0, b) >= 0)
    result = dict(worst=size, tree=build(root, 0, size))
    first.cache_clear()
    return result


def _cover(clauses, width, lower):
    """Exact hitting set for the current lower-bound problem."""
    # A hit on a subset also hits a superset.
    mandatory = []
    for mask in sorted(clauses, key=lambda x: (x.bit_count(), x)):
        if not any(x & mask == x for x in mandatory):
            mandatory.append(mask)
    covers = [sum(1 << i for i, m in enumerate(mandatory) if (m >> j) & 1)
              for j in range(width)]

    def search(need, available, budget):
        if not need:
            return ()
        if not budget:
            return None
        # Disjoint constraints require distinct observations.
        used = bound = 0
        pending = need
        while pending:
            bit = pending & -pending
            pending -= bit
            candidates = mandatory[bit.bit_length()-1] & available
            if not candidates:
                return None
            if not candidates & used:
                used |= candidates
                bound += 1
                if bound > budget:
                    return None
        pick = mandatory[(need & -need).bit_length()-1] & available
        choices = [j for j in range(width) if (pick >> j) & 1]
        choices.sort(key=lambda j: -(need & covers[j]).bit_count())
        for j in choices:
            # Branch on the first selected member of this clause.
            available ^= 1 << j
            tail = search(need & ~covers[j], available, budget-1)
            if tail is not None:
                return (j,) + tail
        return None

    for k in range(lower, width+1):
        solution = search((1 << len(mandatory))-1, (1 << width)-1, k)
        if solution is not None:
            return tuple(sorted(solution))
    raise RuntimeError("inconsistent pair constraints")


def fixed(rows):
    """Return a smallest common set. Add missed row pairs as counterexamples."""
    seq = _inputs(rows)
    width = len(seq[0])
    # Short clauses speed up the first solve. They do not affect exactness.
    clauses = set()
    alphabet = sorted({x for row in seq for x in row})
    if 1 < len(alphabet) <= 4:
        encoded = [tuple(sum(1 << j for j, x in enumerate(row) if x == label)
                         for label in alphabet[:-1]) for row in seq]
        for a, b in combinations(encoded, 2):
            mask = 0
            for u, v in zip(a, b):
                mask |= u ^ v
            if mask.bit_count() <= 9:
                clauses.add(mask)
    lower = 0
    while True:
        positions = _cover(clauses, width, lower)
        previous = {}
        for row in seq:
            key = tuple(row[j] for j in positions)
            if key in previous:
                clauses.add(sum(1 << i for i, (a, b) in enumerate(zip(previous[key], row))
                                if a != b))
            previous[key] = row
        if len(previous) == len(seq):
            return positions
        lower = len(positions)


def refine(free, extra):
    """Price additional time-local answers when a free stream is always visible.

    The current free answer arrives before the decision to read the current
    extra answer. Future free answers are unavailable until their time comes.
    Return the smallest fixed set and one optimal adaptive tree.
    """
    f, e = [tuple(row) for row in free], [tuple(row) for row in extra]
    if not f or len(f) != len(e):
        raise ValueError("need two nonempty tables with the same row count")
    width = len(f[0])
    if any(len(row) != width for row in f+e):
        raise ValueError("tables must be rectangular and have the same width")
    _inputs([a+b for a,b in zip(f,e)])
    groups = {}
    for a,b in zip(f,e):
        groups.setdefault(a, []).append(b)
    clauses = {sum(1 << j for j,(u,v) in enumerate(zip(a,b)) if u != v)
               for group in groups.values() for a,b in combinations(group,2)}
    positions = _cover(clauses, width, 0)

    def partition(indices, table, j):
        parts = {}
        for i in indices:
            parts.setdefault(table[i][j], []).append(i)
        return {key:tuple(values) for key,values in parts.items()}

    @lru_cache(maxsize=None)
    def solve(indices, j):
        if len(indices) == 1:
            return 0, {"row":indices[0]}
        if j == width:
            return width+1, None
        branch, worst = {}, 0
        for key, group in partition(indices, f, j).items():
            cost, node = solve(group, j+1)
            if cost:
                parts = partition(group, e, j)
                if len(parts) > 1:
                    paid = {x:solve(g, j+1) for x,g in parts.items()}
                    price = 1 + max(pair[0] for pair in paid.values())
                    if price < cost:
                        cost = price
                        node = {"read":j, "next":{x:p[1] for x,p in paid.items()}}
            worst = max(worst, cost)
            branch[key] = node
        return worst, {"free":j, "next":branch}

    worst, tree = solve(tuple(range(len(f))), 0)
    solve.cache_clear()
    return {"fixed":positions, "worst":worst, "tree":tree}
