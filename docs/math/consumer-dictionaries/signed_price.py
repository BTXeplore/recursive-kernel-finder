"""Recover a signed simple graph up to vertex switches. See signed.zh.md."""
from collections import deque
from fractions import Fraction


def _graph(n, weights):
    if type(n) is not int or n < 0:
        raise ValueError("invalid graph order")
    adj = [set() for _ in range(n)]
    for (i, j), w in weights.items():
        if not (type(i) is type(j) is int and 0 <= i < j < n):
            raise ValueError("use simple undirected edges (i, j) with i < j")
        if type(w) not in (int, Fraction) or w <= 0:
            raise ValueError("expected positive exact weights")
        adj[i].add(j)
        adj[j].add(i)
    return adj


def _edge(i, j):
    return (i, j) if i < j else (j, i)


def _forest(adj):
    """A reproducible spanning forest, including isolated vertices."""
    parent = [None] * len(adj)
    for root in range(len(adj)):
        if parent[root] is not None:
            continue
        parent[root] = root
        todo = deque([root])
        while todo:
            i = todo.popleft()
            for j in sorted(adj[i]):
                if parent[j] is None:
                    parent[j] = i
                    todo.append(j)
    return parent


def _path(parent, i, j):
    """Simple forest path for endpoints of a nonforest edge."""
    left, right = [i], []
    while parent[left[-1]] != left[-1]:
        left.append(parent[left[-1]])
    pos = {v: a for a, v in enumerate(left)}
    while j not in pos:
        right.append(j)
        j = parent[j]
    return left[:pos[j] + 1] + right[::-1]


def _split(adj, cycle):
    """Split on one chord at a time, producing at most len(cycle)-2 leaves."""
    pending = [cycle]
    while pending:
        p = pending.pop()
        chord = next(((a, b) for a in range(len(p) - 2)
                      for b in range(a + 2, len(p) - (a == 0))
                      if p[b] in adj[p[a]]), None)
        if chord is None:
            yield p
        else:
            a, b = chord
            pending.extend((p[a:b+1], p[b:] + p[:a+1]))


def recover_signs(n, weights, quote):
    """Query residual optimum Phi on induced vertex sets (frozensets).

    Return the representative with zero signs on a BFS forest. The input
    weights map sorted pairs to positive integers or Fractions. The oracle
    must implement the model, as only a cycle basis is queried.
    """
    adj = _graph(n, weights)
    parent = _forest(adj)
    tree = {_edge(i, p) for i, p in enumerate(parent) if i != p}
    extra = sorted(set(weights) - tree)
    coord = {e: 1 << a for a, e in enumerate(extra)}
    rows = {}
    for i, j in extra:
        for p in _split(adj, _path(parent, i, j)):
            edges = [_edge(u, v) for u, v in zip(p, p[1:] + p[:1])]
            mask = sum(coord.get(e, 0) for e in edges)
            offset = 0
            while mask:
                pivot = mask.bit_length() - 1
                if pivot not in rows:
                    # Only ask the oracle once independence has been proved.
                    value = quote(frozenset(p))
                    if type(value) not in (int, Fraction) or value not in (
                            0, min(weights[e] for e in edges)):
                        raise ValueError("invalid induced cycle price")
                    rows[pivot] = mask, offset ^ int(value != 0)
                    break
                other, rhs = rows[pivot]
                mask ^= other
                offset ^= rhs
    if len(rows) != len(extra):
        raise AssertionError("incomplete cycle basis")
    result = dict.fromkeys(weights, 0)
    solution = 0
    for a, e in enumerate(extra):
        mask, rhs = rows[a]
        result[e] = rhs ^ ((mask & solution).bit_count() & 1)
        solution |= result[e] << a
    return result


def gadget(n, weights, signs, copies=None):
    """Build the integer-weight instance of shared_synthesis.synthesize.

    Each vertex has entrances C, X, Y, A, B, in that order. Edges with
    sign 0 prefer equal states, those with sign 1 prefer opposite states.
    """
    _graph(n, weights)
    if set(signs) != set(weights) or any(type(s) is not int or s not in (0, 1)
                                        for s in signs.values()):
        raise ValueError("one sign bit is required for each edge")
    degree = [0] * n
    for (i, j), w in weights.items():
        if type(w) is not int:
            raise ValueError("tree multiplicities must be integers")
        degree[i] += w
        degree[j] += w
    if copies is None:
        copies = max(1, (max(degree, default=0) + 1) // 2)
    if type(copies) is not int or copies < 1:
        raise ValueError("invalid number of private copies")
    adj = [[0]]
    for _ in range(n):
        c = len(adj)
        adj[0].append(c)
        adj.extend([[0, c+1, c+3, c+4], [c+2], [c], [c], [c]])
    groups = [(i,) for i in range(len(adj)) for _ in range(copies)]
    for (i, j), w in weights.items():
        s = signs[i, j]
        groups.extend([(5*i+2, 5*j+2+s), (5*i+3, 5*j+3-s)] * w)
    return adj, groups


def residual(total, n, weight_sum, q, copies):
    """Remove the known baseline of a freshly built induced instance."""
    if (any(type(x) is not int for x in (total, n, weight_sum, q, copies))
            or q < 5 or copies < 1 or min(n, weight_sum) < 0):
        raise ValueError("invalid integer reduction parameters")
    constant = 1 + 5*(5*n + 1) + 2*weight_sum
    coeff, rem = divmod(total - constant, 1 << (q-5))
    penalty = coeff - copies*(2 + 9*n) - 3*weight_sum
    if rem or not 0 <= penalty <= weight_sum:
        raise ValueError("inconsistent dictionary price")
    return penalty


def read_pair(total00, total01, q):
    """Decode fixed-label optima on one induced pair with a shared baseline."""
    if any(type(x) is not int for x in (total00, total01, q)) or q < 5:
        raise ValueError("expected integer prices and q >= 5")
    delta = total00 - total01
    weight, rem = divmod(abs(delta), 1 << (q-5))
    if rem:
        raise ValueError("invalid pair price difference")
    return (int(delta > 0), weight) if weight else None
