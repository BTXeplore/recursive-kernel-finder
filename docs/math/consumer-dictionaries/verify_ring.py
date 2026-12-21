"""Exact small-instance checks for G_r. Run with python -B verify_ring.py.

The graph and canonical dictionary are constructed in homogeneous dual
coordinates. The Bellman search itself may choose ANY dictionary entry,
including on its last step. Deletion tests concern these specific dictionaries,
not a lower bound over all dictionaries.
"""

from fractions import Fraction as Q
from functools import cache
from math import ceil, floor
from operator import add


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


@cache
def basis(rows):
    """Unique reduced row basis of a subspace of Q^4."""
    matrix = [list(map(Q, row)) for row in rows]
    k = 0
    for col in range(4):
        pivot = next((j for j in range(k, len(matrix)) if matrix[j][col]), None)
        if pivot is None:
            continue
        matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
        matrix[k] = [x / matrix[k][col] for x in matrix[k]]
        for j, row in enumerate(matrix):
            if j != k and row[col]:
                matrix[j] = [x - row[col] * y for x, y in zip(row, matrix[k])]
        k += 1
    return tuple(tuple(row) for row in matrix[:k])


@cache
def perp(space):
    pivots = [next(i for i, x in enumerate(row) if x) for row in space]
    rows = []
    for free in range(4):
        if free not in pivots:
            row = [0] * 4
            row[free] = 1
            for p, equation in zip(pivots, space):
                row[p] = -equation[free]
            rows.append(tuple(row))
    return basis(tuple(rows))


@cache
def meet(left, right):
    return perp(basis(perp(left) + perp(right)))


def point(x, y, z):
    return basis(((x, y, z, 1),))


def instance(depths):
    graph, dictionary = {}, set()
    for i, depth in enumerate(depths):
        j = (i + 1) % len(depths)
        u, v = point(2, 0, i), point(3, 0, i)
        entry = basis(u + v)
        dictionary.add(entry)
        successors = ((i, "C", 0), (i, "C", 1), (i, "A", 0), (i, "A", 1))
        for b, request in enumerate((u, v)):
            graph[i, "C", b] = request, successors
        for side, other in (("A", "B"), ("B", "A")):
            for b in range(2):
                x, px = (b, 6) if side == "A" else (5 - b, -1)
                request = basis(point(x, 0, i) + point(x, 1, i))
                guard = i, "G" + side, b
                graph[i, side, b] = request, ((i, other, 0), (i, other, 1), guard)
                p = point(px, b, i)
                graph[guard] = p, (guard, (j, "C", 0))
                dictionary.add(basis(p + point(2, 0, j)))

        # Enumerate every main word by intersecting and joining subspaces.
        frontier = {entry}
        for k in range(depth):
            side = "AB"[k % 2]
            exits = set()
            for line in frontier:
                for b in range(2):
                    request, _ = graph[i, side, b]
                    guard, _ = graph[i, "G" + side, b]
                    hit = meet(line, request)
                    require(len(hit) == 1, "main intersection is not a point")
                    exits.add(basis(hit + guard))
            require(len(exits) == 2 ** (k + 1), (i, k, "word collision"))
            dictionary.update(exits)
            frontier = exits
    require(len(graph) == 10 * len(depths), "graph size")
    require(all(len(t) == 2 for t in dictionary), "cache dimension")
    return graph, tuple(sorted(dictionary))


def cost_rows(request, dictionary):
    # c = dim(S^perp) - dim(S^perp intersect R^perp intersect T^perp).
    # The stored subspaces are already dual. The empty input comes last.
    hits = [meet(request, t) for t in dictionary]
    rows = [tuple(2 - len(meet(a, b)) for b in hits) for a in hits]
    return rows + [tuple(4 - len(b) for b in hits)]


def orbit(graph, dictionary):
    index = {v: i for i, v in enumerate(graph)}
    root = index[0, "C", 0]
    kernel = [(tuple(index[u] for u in edges), cost_rows(req, dictionary))
              for req, edges in graph.values()]
    values = [(0,) * (len(dictionary) + 1)] * len(graph)
    seen, prices = {}, []
    for h in range(1000):  # Fail loudly if a sample exceeds the test budget.
        price = values[root][-1]
        prices.append(price)
        shape = tuple(x - price for row in values for x in row)
        if shape in seen:
            return prices, seen[shape]
        seen[shape] = h
        updated = []
        for successors, rows in kernel:
            # Max over successors AFTER committing to each common exit.
            future = tuple(map(max, *(values[u][:-1] for u in successors)))
            updated.append(tuple(min(map(add, row, future)) for row in rows))
        values = updated
    raise AssertionError("no repeated normalized table within the test budget")


def violation(prices, start, q):
    """Return the first violating horizon, or None for an all-horizon pass."""
    # The full Bellman operator commutes with adding a scalar. Repeating a
    # normalized table therefore repeats every future price with the same gain.
    period = len(prices) - 1 - start
    gain = prices[-1] - prices[start]
    drift = q * gain - (q + 1) * period
    later = []
    for h in range(1, len(prices)):
        slack = (q + 1) * (h + 2) - q * prices[h]
        if slack < 0:
            return h
        if h > start and drift > 0:
            later.append(h + (slack // drift + 1) * period)
    return min(later, default=None)


def main():
    # All samples have 5 <= q <= 6. Test each interior r-division as well.
    above = Q(17, 3) + Q(1, 300)
    samples = {Q(5), Q(16, 3), Q(17, 3), above, Q(6)}
    for r in (2, 3, 4):
        checked = {}
        for q in sorted(samples | {5 + Q(k, r) for k in range(1, r)}):
            ceiling = ceil(q)
            a = floor(r * (ceiling - q))
            depths = tuple(ceiling - 3 - ((i + 1) * a // r - i * a // r)
                           for i in range(r))
            if depths not in checked:
                graph, dictionary = instance(depths)
                checked[depths] = len(dictionary), orbit(graph, dictionary)
            size, (prices, start) = checked[depths]
            require(size == 3 * (2 * r - a) * 2 ** (ceiling - 5) + 3 * r,
                    (r, q, "dictionary size", size))
            bad = violation(prices, start, q)
            require(bad is None, (r, q, "violating horizon", bad))
            print(f"r={r} q={q} depths={depths} size={size} start={start} "
                  f"period={len(prices) - 1 - start} gain={prices[-1] - prices[start]} PASS")
            if r == 3 and q == Q(17, 3):
                bad = violation(prices, start, above)
                require(bad is not None, "old dictionary passed above the threshold")
                print(f"r=3 q={above} same size={size} rejected at h={bad}")

    for depths, q in (((2, 2), Q(5)), ((3, 3, 2), Q(17, 3))):
        graph, dictionary = instance(depths)
        witnesses = []
        for i in range(len(dictionary)):
            reduced = dictionary[:i] + dictionary[i + 1:]
            bad = violation(*orbit(graph, reduced), q)
            require(bad is not None, (depths, "unexpected passing deletion", i))
            witnesses.append(bad)
        print(f"r={len(depths)} q={q} single deletions rejected={len(witnesses)} "
              f"witness horizons={min(witnesses)}..{max(witnesses)}")


if __name__ == "__main__":
    main()
