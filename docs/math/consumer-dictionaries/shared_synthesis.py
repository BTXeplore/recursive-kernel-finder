"""Exact synthesis for the shared-tree family. See synthesis.zh.md."""
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import ceil


@dataclass(frozen=True)
class Plan:
    depths: tuple
    credit: tuple
    coefficient: int
    shift: int
    constant: int
    backend: str
    explored: int

    def size(self):
        """Materialize the integer only when its output length is affordable."""
        return (self.coefficient << self.shift) + self.constant


def _normalize(successors, groups, q, root):
    if type(q) not in (int, Fraction) or q <= 1:
        raise ValueError("q must be an integer or Fraction greater than one")
    adj = tuple(tuple(sorted(set(row))) for row in successors)
    n = len(adj)
    bags = tuple(frozenset(row) for row in groups)

    def valid(i):
        return type(i) is int and 0 <= i < n

    if not valid(root) or any(not valid(j) for row in adj for j in row):
        raise ValueError("invalid vertex")
    if any(not bag for bag in bags) or set().union(*bags) != set(range(n)):
        raise ValueError("nonempty groups must cover exactly the vertex set")
    if any(not valid(i) for bag in bags for i in bag):
        raise ValueError("invalid group member")
    dist = [None] * n
    dist[root] = 0
    queue = deque([root])
    while queue:
        i = queue.popleft()
        for j in adj[i]:
            if dist[j] is None:
                dist[j] = dist[i] + 1
                queue.append(j)
    if None in dist:
        raise ValueError("remove unreachable vertices first")
    return adj, Counter(bags), tuple(3 + 4 * d for d in dist)


def _credit(adj, q, root, depths):
    """Least potential or a set of depths at least one of which must rise."""
    v = [max(0, q - s - 2) for s in depths]
    support = [1 << i for i in range(len(adj))]
    for _ in adj:
        if v[root] > 3:
            return None, support[root]
        new, labels = v.copy(), support.copy()
        witness = 0
        for i, row in enumerate(adj):
            w = max(-4, q - depths[i] - 4)
            for j in row:
                if new[i] < v[j] + w:
                    new[i] = v[j] + w
                    witness = labels[i] = (1 << i) | support[j]
        if not witness:
            return tuple(v), 0
        v, support = new, labels
    # A strict improvement on round n contains a positive cycle.
    return None, witness


def _score(groups, depths):
    return sum(count << max(depths[i] for i in bag) for bag, count in groups.items())


def _close(groups, depths):
    # Every covered vertex may use all prefixes already paid for.
    closed = [max(depths)] * len(depths)
    for bag in groups:
        height = max(depths[i] for i in bag)
        for i in bag:
            closed[i] = min(closed[i], height)
    return tuple(closed)


def _frontier(adj, groups, q, root, upper):
    """Best-first conflict search over closed vectors."""
    top = ceil(q)
    initial = tuple(max(0, ceil(q - 2 - cap), ceil(q - 4) if i in adj[i] else 0)
                    for i, cap in enumerate(upper))
    heap, seen = [], set()

    def offer(lo):
        key = _close(groups, lo)
        if key not in seen:
            seen.add(key)
            heappush(heap, (_score(groups, key), key))

    offer(initial)
    explored = 0
    optimum = None
    while heap:
        score, depths = heappop(heap)
        if optimum is not None and score > optimum:
            return
        explored += 1
        p, mask = _credit(adj, q, root, depths)
        if p is not None:
            optimum = score
            yield depths, explored
            continue
        for i, s in enumerate(depths):
            if mask & (1 << i) and s < top:
                offer(depths[:i] + (s + 1,) + depths[i + 1:])
    if optimum is None:
        raise AssertionError("full depth must be feasible")


class _Cut:
    """Directed capacities with source 0 and sink 1."""
    def __init__(self):
        self.res = [{}, {}]

    def arc(self, u, v, cap):
        if cap and u != v:
            self.res[u][v] = self.res[u].get(v, 0) + cap
            self.res[v].setdefault(u, 0)

    def side(self):
        # Shortest augmenting paths. No recursion or floating point capacities.
        original = [row.copy() for row in self.res]
        value = 0
        while True:
            parent = {0: None}
            queue = deque([0])
            while queue and 1 not in parent:
                u = queue.popleft()
                for v, cap in self.res[u].items():
                    if cap > 0 and v not in parent:
                        parent[v] = u
                        queue.append(v)
            if 1 not in parent:
                break
            path, v = [], 1
            while v:
                u = parent[v]
                path.append((u, v))
                v = u
            f = min(self.res[u][v] for u, v in path)
            value += f
            for u, v in path:
                self.res[u][v] -= f
                self.res[v][u] += f
        if value != sum(c for u in parent for v, c in original[u].items() if v not in parent):
            raise AssertionError("flow/cut mismatch")
        return set(parent), value


def _relax(adj, groups, q, upper, box):
    """Minimize a separable lower bound within a box of shared heights."""
    cut = _Cut()
    hard = []
    floors = [Counter() for _ in adj]
    cap = [q] * len(adj)
    for bag, count in groups.items():
        low, high = box.get(bag, (0, q))
        # Charge one member. At a fixed shared height the bound is exact.
        owner = min(bag, key=lambda i: (upper[i], i))
        floors[owner][low] += count
        for i in bag:
            cap[i] = min(cap[i], high)

    def chain(m):
        ids = [0] + list(range(len(cut.res), len(cut.res) + m))
        cut.res.extend({} for _ in range(m))
        hard.extend((ids[k], ids[k-1]) for k in range(2, m+1))
        return ids

    p = [chain(u) for u in upper]
    constant = 0
    for i, row in enumerate(adj):
        U = upper[i]
        V = max([2] + [upper[j] for j in row])
        z = chain(V)
        hard.append((0, z[2]))
        for j in row:
            for t in range(1, upper[j] + 1):
                hard.append((p[j][t], z[t]))
        # z_i - p_i <= cap_i - (q-4) <= 4 covers the uncharged edges too.
        for t in range(V + 1):
            need = t + q - 4 - cap[i]
            if need > 0:
                hard.append((z[t], p[i][need] if need <= U else 1))

        def f(d):
            return sum(c << max(lo, q - 4 + d) for lo, c in floors[i].items())

        cost = {d: f(d) for d in range(-U, V + 1)}
        constant += cost[-U]
        for a in range(1, U + 1):
            cut.arc(0, p[i][a], cost[1-a] - cost[-a])
        for b in range(1, V + 1):
            cut.arc(z[b], 1, cost[b-U] - cost[b-1-U])
            for a in range(1, U + 1):
                d = b - a
                cut.arc(z[b], p[i][a], cost[d+1] + cost[d-1] - 2*cost[d])

    inf = 1 + sum(sum(row.values()) for row in cut.res)
    for u, v in hard:
        cut.arc(u, v, inf)
    side, value = cut.side()
    if value >= inf:
        return None
    credit = [sum(k in side for k in chain_ids[1:]) for chain_ids in p]
    depths = tuple(max(0, q-4 + max([2] + [credit[j] for j in row]) - credit[i])
                   for i, row in enumerate(adj))
    if any(s > c for s, c in zip(depths, cap)):
        raise AssertionError("invalid cut decoding")
    return value + constant, depths


def _boxes(adj, groups, q, upper):
    """For g distinct overlapping groups, at most (q+1)^g leaves."""
    shared = {bag: (0, q) for bag in groups if len(bag) > 1}
    best = (q,) * len(adj)
    value = _score(groups, best)
    pending, explored = [shared], 0
    while pending:
        box = pending.pop()
        result = _relax(adj, groups, q, upper, box)
        explored += 1
        if result is None or result[0] >= value:
            continue
        bound, depths = result
        exact = _score(groups, depths)
        if exact < value:
            best, value = depths, exact
        if bound >= value:
            continue
        for bag, (lo, hi) in box.items():
            h = max(depths[i] for i in bag)
            owner = min(bag, key=lambda i: (upper[i], i))
            if h > max(lo, depths[owner]):
                pending.append({**box, bag: (h, hi)})
                pending.append({**box, bag: (lo, h-1)})
                break
        else:
            raise AssertionError("non-tight lower bound with no shared gap")
    return best, explored


def synthesize(successors, groups, q, root=0, *, search=False):
    """Compile the minimum all-horizon dictionary for a rooted shared-tree graph.

    Each group is an iterable of vertices. Repeated groups are distinct trees.
    The default uses cuts for integer q. search=True forces conflict search.
    """
    adj, counts, upper = _normalize(successors, groups, q, root)
    # Remove a compulsory depth to avoid building huge integer capacities.
    shift = max(0, ceil(q) - 2 - max(upper))
    small = q - shift
    if q <= 4:
        base, steps, backend = (0,) * len(adj), 0, "zero"
    elif not search and q.denominator == 1:
        base, steps = _boxes(adj, counts, int(small), upper)
        backend = "cut" if all(len(b) == 1 for b in counts) else "shared-cut"
    else:
        base, steps = next(_frontier(adj, counts, small, root, upper))
        backend = "conflict"
    return _make_plan(adj, counts, q, root, base, shift, backend, steps)


def minimum_plans(successors, groups, q, root=0):
    """Enumerate all distinct minimum dictionaries using conflict search."""
    adj, counts, upper = _normalize(successors, groups, q, root)
    shift = max(0, ceil(q) - 2 - max(upper))
    for base, steps in _frontier(adj, counts, q-shift, root, upper):
        yield _make_plan(adj, counts, q, root, base, shift, "conflict", steps)


def _make_plan(adj, counts, q, root, base, shift, backend, steps):
    base = _close(counts, base)
    depths = tuple(s + shift for s in base)
    p, _ = _credit(adj, q, root, depths)
    if p is None:
        raise AssertionError("invalid synthesized strategy")
    constant = 1 + 5*len(adj) + sum((len(bag)-1)*c for bag, c in counts.items())
    return Plan(depths, p, _score(counts, base), shift, constant, backend, steps)


def worst_price(successors, depths, h, root=0):
    """Exact h-step minimax with full canonical trees of actual depths.

    Each min-plus edge accounts for one extra payment, including any leading
    skips. The extra absorbing index can be reached on the final payment only.
    """
    adj = tuple(tuple(row) for row in successors)
    n = len(adj)
    if (type(h) is not int or h < 0 or type(root) is not int or not 0 <= root < n
            or len(depths) != n or any(type(d) is not int or d < 0 for d in depths)
            or any(type(j) is not int or not 0 <= j < n for row in adj for j in row)):
        raise ValueError("invalid horizon, vertex or depth")
    if not h:
        return 0

    inf = h + 2
    nodes = range(n + 1)
    matrix = [[inf] * (n + 1) for _ in nodes]
    for i in range(n):
        dist = {i: 0}
        queue = deque([i])
        while queue:
            j = queue.popleft()
            length = 4 * dist[j] + depths[j] + 4
            matrix[i][n] = min(matrix[i][n], length)
            for k in adj[j]:
                matrix[i][k] = min(matrix[i][k], length)
                if k not in dist:
                    dist[k] = dist[j] + 1
                    queue.append(k)

    def advance(row, m):
        return [min(inf, min(row[i]+m[i][j] for i in nodes)) for j in nodes]

    powers = [matrix]
    for _ in range(h.bit_length()-1):
        prev = powers[-1]
        powers.append([advance(row, prev) for row in prev])
    dist = [inf] * (n + 1)
    dist[root] = 0
    paid = 0
    for k in reversed(range(len(powers))):
        trial = advance(dist, powers[k])
        if trial[n] <= h + 1:
            dist = trial
            paid += 1 << k
    return h + 2 + paid


def best_for_horizon(successors, groups, q, h, root=0):
    """First minimize all-horizon size, then price at the specified horizon."""
    adj = tuple(tuple(row) for row in successors)
    return min(minimum_plans(adj, groups, q, root),
               key=lambda plan: worst_price(adj, plan.depths, h, root))
