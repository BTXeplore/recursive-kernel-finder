"""Exact binary check for paired exterior rows. Standard library only.

Run python -I -B -Werror check_pairs.py.
The two modes use all columns (edge,T), or only T avoiding the edge.
Rank is checked from the actual columns, and products from independent row masks.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb, prod
from random import Random


def bits(x):
    while x:
        v = x & -x
        yield v
        x ^= v


def make_graph(k, edges):
    vertices = [1 << i for i in range(k)]
    edges = sorted({tuple(sorted((1 << x, 1 << y))) for x, y in edges})
    graph = {x: set() for x in vertices}
    z = dict.fromkeys(vertices, 0)
    for j, (x, y) in enumerate(edges):
        assert x != y
        graph[x].add(y)
        graph[y].add(x)
        z[x] |= 1 << j
        z[y] |= 1 << j
    owners, parts, mate = {}, [], {}
    for x in vertices:
        if x in owners:
            continue
        todo, seen = [x], {x}
        for u in todo:
            for v in graph[u] - seen:
                todo.append(v)
                seen.add(v)
        cc = sorted(todo)
        for u in cc:
            owners[u] = len(parts)
        for u, v in zip(cc[::2], cc[1::2]):
            mate[u], mate[v] = v, u
        parts.append(cc)
    return vertices, edges, z, owners, parts, mate


def pair_rows(blocks, mate, d, avoid):
    """Return actual J rows, each either evaluated or obtained from other rows."""
    rows, recover, roots = [], {}, {False: [], True: []}
    regular = set()
    counts = Counter()
    for support, block in blocks.items():
        constrained = avoid or len(set(support)) == d
        counts[constrained, len(block) % 2] += 1
        internal, fixed = [], []
        for s in block:
            # Flip the first point-pair occupied exactly once. The precedence
            # order is fixed by pair ID; other pairs may be occupied twice.
            v = min((v for v in bits(s) if v in mate and not mate[v] & s),
                    key=lambda u: min(u, mate[u]), default=0)
            if not v:
                fixed.append(s)
            elif v < mate[v]:
                regular.add(len(rows))
                internal.append(len(rows))
                rows.append((s, s ^ v ^ mate[v]))
        for s, t in zip(fixed[::2], fixed[1::2]):
            internal.append(len(rows))
            rows.append((s, t))
        assert 2*len(internal) + len(fixed) % 2 == len(block)
        if len(fixed) % 2:
            roots[constrained].append((fixed[-1], internal))
        elif constrained:
            # Replace the reference row by the sum of the others.
            recover[internal[-1]] = internal[:-1]
    stray = []
    for constrained, items in roots.items():
        for (s, left), (t, right) in zip(items[::2], items[1::2]):
            if constrained:
                recover[len(rows)] = left + right
            rows.append((s, t))
        if len(items) % 2:
            stray.append(items[-1][0])
    if len(stray) == 2:
        rows.append(tuple(stray))
    index = {s: j for j, pair in enumerate(rows) for s in pair}
    volume = sum(map(len, blocks.values()))
    assert len(index) == 2*len(rows) == volume-volume % 2
    assert len(recover) == counts[True, 0] + counts[True, 1]//2
    return rows, index, regular, recover, counts


def rank_by_columns(edges, inputs, index, avoid, nrows):
    """A column has zero, one or two ones. Forest rank includes a zero vertex."""
    parent = list(range(nrows+1))
    def find(u):
        while u != parent[u]:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    rank = 0
    basis = {}
    for t in inputs:
        for x, y in edges:
            if avoid and t & (x | y):
                continue
            a = index.get(t | x, nrows) if not t & x else nrows
            b = index.get(t | y, nrows) if not t & y else nrows
            if a == b:
                continue
            if nrows <= 2500:
                # Independent Gaussian elimination on small samples.
                col = (0 if a == nrows else 1 << a) ^ (0 if b == nrows else 1 << b)
                while col:
                    pivot = col.bit_length()-1
                    if pivot not in basis:
                        basis[pivot] = col
                        break
                    col ^= basis[pivot]
            a, b = find(a), find(b)
            if a != b:
                parent[a] = b
                rank += 1
    assert nrows > 2500 or rank == len(basis)
    return rank


def verify_products(rows, regular, recover, z, mate, inputs, avoid):
    """Each mask is the vector of coefficients for all graph-edge labels."""
    def zsum(s):
        out = 0
        for x in bits(s):
            out ^= z[x]
        return out
    def direct(pair):
        # Directly expand z wedge e_T. No paired-product identities here.
        out = {}
        for s in pair:
            for v in bits(s):
                t = s ^ v
                out[t] = out.get(t, 0) ^ z[v]
        return out
    def visible(t, mask):
        if not avoid:
            return mask
        for v in bits(t):
            mask &= ~z[v]
        return mask
    # Reused scalar products are identified by (T, linear form on labels).
    corrections = defaultdict(set)
    singles = main = 0
    for j, (s, u) in enumerate(rows):
        if j in recover:
            continue
        target = direct((s, u))
        actual = {}
        if j in regular:
            main += 1
            common = s & u
            v, w = s ^ common, u ^ common
            assert mate[v] == w
            ell = zsum(s | u)
            # One product ell * (Y_common + sum_x (Y_{s-x}+Y_{u-x})).
            for t in {a ^ x for a in (s, u) for x in bits(a)}:
                excess = zsum(t)
                if t != common:
                    excess ^= z[mate[t & (v | w)]]
                if excess:
                    corrections[t].add(excess)
                actual[t] = ell ^ excess
        else:
            # Rare pairs made from fixed points, or an unmatched pair of roots.
            for a in (s, u):
                for x in bits(a):
                    actual[a ^ x] = actual.get(a ^ x, 0) ^ z[x]
                    singles += bool(z[x])
        assert actual == target
    for j, sources in recover.items():
        delta = direct(rows[j])
        for source in sources:
            assert source not in recover
            # Every source was evaluated and checked above.
            for t, mask in direct(rows[source]).items():
                delta[t] = delta.get(t, 0) ^ mask
        assert not any(visible(t, mask) for t, mask in delta.items())
    assert all(t in inputs and len(forms) <= 1 + t.bit_count()
               for t, forms in corrections.items())
    return main, singles, sum(map(len, corrections.values()))


def check(name, k, edges, d, supports=None, verbose=True):
    vertices, edges, z, owners, parts, mate = make_graph(k, edges)
    blocks = defaultdict(list)
    if supports is None:
        for seq in combinations(vertices, d):
            blocks[tuple(sorted(owners[x] for x in seq))].append(sum(seq))
    else:
        # All vertices of selected distinct-component blocks, without
        # enumerating the other C(k,d) rows.
        for ids in supports:
            assert len(set(ids)) == d
            blocks[ids] = [sum(seq) for seq in product(*(parts[i] for i in ids))]
    for key, block in blocks.items():
        assert len(block) == prod(comb(len(parts[i]), r) for i, r in Counter(key).items())
    source = {s for block in blocks.values() for s in block}
    assert supports is not None or len(source) == comb(k, d)
    inputs = {s ^ v for s in source for v in bits(s)}
    results = []
    for avoid in (False, True):
        rows, index, regular, recover, counts = pair_rows(blocks, mate, d, avoid)
        assert set(index) <= source
        rank = rank_by_columns(edges, inputs, index, avoid, len(rows))
        assert rank == len(rows)-len(recover)
        work = verify_products(rows, regular, recover, z, mate, inputs, avoid)
        results.append((rank, work))
        if not avoid and supports is None:
            o = sum(len(cc) % 2 for cc in parts)
            assert counts[True, 1] == comb(o, d)
            assert counts[True, 0] + counts[True, 1] == comb(len(parts), d)
    if verbose:
        rank, work = results[0]
        print(f"{name:16s} k={k:2} d={d} rows={len(source):5} "
              f"rank={rank:5}/{results[1][0]:5} main/rare/shared={work} PASS", flush=True)


def cliques(sizes):
    edges, start = [], 0
    for size in sizes:
        edges.extend(combinations(range(start, start+size), 2))
        start += size
    return edges


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for d in (1, 3, 5, 9):
        check("path", 11, [(i, i+1) for i in range(10)], d)
        check("odd+isolated", 13, cliques([3, 3]+[1]*7), d)
        check("even+odd", 13, cliques([2, 2, 3]+[1]*6), d)
    check("empty graph", 11, [], 9)
    check("complete graph", 13, cliques([13]), 9)
    check("matching", 18, cliques([2]*9), 9)
    check("odd+isolated", 18, cliques([3]*3+[1]*9), 9)
    check("nine triangles", 30, cliques([3]*10), 9,
          [tuple(range(9)), tuple(range(1, 10))])
    rng = Random(20261220)
    for trial in range(40):
        k = rng.randrange(9, 14)
        p = (trial % 8)/10
        edges = [edge for edge in combinations(range(k), 2) if rng.random() < p]
        check("random", k, edges, (1, 3, 5, 9)[(trial//8+trial) % 4], verbose=False)
    print("40 seeded random graphs PASS")


if __name__ == "__main__":
    main()
