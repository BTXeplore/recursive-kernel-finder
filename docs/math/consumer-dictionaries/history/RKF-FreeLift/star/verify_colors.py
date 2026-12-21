"""Check the 64 colors and full ten-layer star formulas without third-party packages."""
from collections import Counter
from itertools import combinations, permutations, product
from random import Random


def rank2(rows):
    basis = {}
    for row in rows:
        while row:
            key = row.bit_length()
            if key not in basis:
                basis[key] = row
                break
            row ^= basis[key]
    return len(basis)


def check_colors():
    table = Counter()
    directions = list(permutations(range(3), 2))
    for bits in product(range(2), repeat=6):
        color = dict(zip(directions, bits))
        r1 = r2 = 0
        for a, b, d in permutations(range(3)):
            x, y, z, w, v = (color[e] for e in ((a, d), (b, d), (d, a), (b, a), (d, b)))
            row_y = (1 ^ y ^ z) + 2 * (1 ^ y ^ w)
            row_x = (1 ^ x ^ z) + 2 * (1 ^ x ^ w)
            q1 = rank2([row_y, row_x])
            q2 = rank2([row_y + 4 * (y ^ v)])
            assert q1 == 1 + (x != y and z != w) - (x == y == 1 - z == 1 - w)
            assert q2 == 1 - (y == v == 1 - z == 1 - w)
            r1 += q1
            r2 += q2
        p = sum(color[u, v] != color[v, u] for u, v in combinations(range(3), 2))
        table[r1, r2, p] += 1
        assert r1 + r2 >= 6
        if p in (0, 3):
            assert r1 + 2 * r2 >= 16
    assert table == {
        (2,4,2):6, (4,2,1):6, (4,6,3):6, (6,6,0):2, (6,6,1):12,
        (8,4,0):6, (8,6,2):18, (12,6,1):6, (12,6,3):2,
    }
    print("64 colors", sorted(table.items()))


def check_stars(k=13):
    rng = Random(423)
    pts = range(k)
    nine = [frozenset(s) for s in combinations(pts, 9)]
    ten = [frozenset(t) for t in combinations(pts, 10)]
    edges = list(combinations(pts, 2))
    i, j = 0, 1
    A = {(e, s): rng.getrandbits(6) for e in edges for s in nine}
    # Build only the nonzero entries of each L_e, adding the contributions
    # of every edge to the aggregate L_z, Q_z and the two parts of E_z.
    bits = {s: 1 << a for a, s in enumerate(nine)}
    eps = {t: sum(bits[t - {u}] for u in t) for t in ten}
    L, Q, F = {}, {}, {}
    for a, t in product((i, j), ten):
        l, q, f = 0, 0, [0] * 6
        for e in edges:
            if a not in e or not t.issuperset(e):
                continue
            q ^= 1
            for u in e:
                s = t - {u}
                l ^= bits[s]
                for d in range(6):
                    if (A[e, s] >> d) & 1:
                        f[d] ^= bits[s]
        L[a, t] = l
        Q[a, t] = q
        F[a, t] = f

    def dot(u, v):
        return (u & v).bit_count() & 1

    def E(a, d, t, v):
        return dot(F[a,t][d], eps[v]) ^ dot(eps[t], F[a,v][d ^ 1])

    def c(a, d, s):
        return sum((A[tuple(sorted((a, u))), s] >> d) & 1 for u in s) & 1

    tests = 0
    for t, v in product(ten, repeat=2):
        good = i in t and j not in t and j in v and i not in v
        off_i = i not in t and i not in v
        off_j = j not in t and j not in v
        if not (good or off_i or off_j):
            continue
        base = dot(L[i,t], L[j,v]) ^ dot(L[j,t], L[i,v])
        for d, e in product((0, 2), (2, 4)):
            obs = base ^ ((Q[i,t] ^ Q[i,v]) * E(j,e,t,v)) ^ ((Q[j,t] ^ Q[j,v]) * E(i,d,t,v))
            skew = E(i,d,t,v) ^ E(i,d,v,t)
            want = want_skew = 0
            if good and t - {i} == v - {j}:
                s = t - {i}
                want = 1 ^ c(i,d,s) ^ c(j,e ^ 1,s)
                want_skew = c(i,d,s) ^ c(i,d ^ 1,s)
            assert obs == want
            if good or off_i:
                assert skew == want_skew
            tests += 1
    print("ten-layer star checks", tests)


if __name__ == "__main__":
    check_colors()
    check_stars()
