"""Deterministic checks of matching.md. Run python -I -B -S verify_matching.py.

Python 3.10+. No project imports, data files, network or external packages.
Finite tests of the identities and counts do not prove the general rank bound.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb, factorial, prod
from random import Random


Q, H, LAM = -8, -6, 1 << 32
MOD = 8 * LAM


def mm(a, b, mod):
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) % mod for col in cols] for row in a]


def difference(a, b, mod):
    return [[(x - y) % mod for x, y in zip(u, v)] for u, v in zip(a, b)]


def comm(a, b):
    return difference(mm(a, b, 8), mm(b, a, 8), 8)


def inverse(a):
    """The argument is I mod 4, so each pivot is an odd unit mod 8*LAM."""
    n = len(a)
    aug = [row + [int(i == j) for j in range(n)] for i, row in enumerate(a)]
    for j in range(n):
        inv = pow(aug[j][j], -1, MOD)
        aug[j] = [v * inv % MOD for v in aug[j]]
        for i in range(n):
            if i != j:
                c = aug[i][j]
                aug[i] = [(x - c * y) % MOD for x, y in zip(aug[i], aug[j])]
    return [row[n:] for row in aug]


def normalized(matrix, diagonal):
    assert all(x % d == 0 for row, d in zip(matrix, diagonal) for x in row)
    return [[x // d % MOD for x in row] for row, d in zip(matrix, diagonal)]


def restrict(matrix, ids):
    return [[matrix[i][j] for j in ids] for i in ids]


def check_mod8(k, cap, seed, wide=False):
    """Keep 10-cap frozen ones and k active coordinates in the original model.

    Only active labels are used. Their unperturbed slices preserve the frozen
    bits, and the arbitrary nonsymmetric perturbations extend by zero outside.
    """
    rng = Random(seed)
    frozen = 10 - cap
    cells = [x for x in range(1 << k) if x.bit_count() <= cap]
    n = len(cells)
    top = [i for i, x in enumerate(cells) if x.bit_count() == cap]
    singles = {1 << i: rng.randrange(-5, 6) for i in range(k)}
    edges = {3 << (2 * i): 1 for i in range(k // 2)}
    if wide:
        edges = {e: rng.choice((-3, -1, 1, 2, 3)) for e in range(1, 1 << k) if e.bit_count() >= 2}
    valid = [i for i in top if all(cells[i] & e != e for e in edges)]
    keep = [top.index(i) for i in valid]
    diagonal = [Q**(frozen + x.bit_count()) for x in cells]

    def noise():
        return rng.randrange(-4, 5) if seed else 0

    def slice_entry(x, y, z):
        # Direct entries of the transformed tensor, prior to division by D.
        if (x ^ y) & ~z:
            return 0
        return Q**frozen * prod((1, 0, Q, Q * H)[sum(bool(v & b) for v in (x, y, z))]
                                for b in singles)

    def perturbed(weights):
        g = [[sum(w * noise() for w in weights.values()) for _ in cells] for _ in cells]
        m = [[sum(w * slice_entry(x, y, z) for z, w in weights.items()) + LAM * g[i][j]
              for j, y in enumerate(cells)] for i, x in enumerate(cells)]
        return m, restrict(g, top)

    dp = [[int(i == j) * d + LAM * noise() for j in range(n)] for i, d in enumerate(diagonal)]
    ma, ga = perturbed(singles)
    mz, gz = perturbed(edges)
    inv = inverse(normalized(dp, diagonal))
    # Directly compute M'_a (D')^-1 M'_Z and the reverse. No Taylor expansion.
    az = mm(ma, mm(inv, normalized(mz, diagonal), MOD), MOD)
    za = mm(mz, mm(inv, normalized(ma, diagonal), MOD), MOD)
    if wide:
        # coverage.md uses the original, unscaled 9-layer.
        raw = difference(az, za, MOD)
        low = [i for i, x in enumerate(cells) if x.bit_count() == cap-1]
        for i in top + low:
            for j in top + low:
                assert raw[i][j] % LAM == 0
                if i in top and j in top:
                    assert raw[i][j] // LAM % 2 == 0
                elif i in top or j in top:
                    value = 0
                    for b, a in singles.items():
                        if i in top and not cells[j] & b:
                            value += a * gz[top.index(i)][top.index(cells.index(cells[j] | b))]
                        elif j in top and not cells[i] & b:
                            value -= a * gz[top.index(cells.index(cells[i] | b))][top.index(j)]
                    assert (raw[i][j] // LAM - value) % 2 == 0
        # dense.md discards the lower rows and columns of the output
        # at a separately budgeted rank cost. Keep the full inverse here.
        cut = [[int(i in top and j in top)*mz[i][j] for j in range(n)] for i in range(n)]
        az = mm(ma, mm(inv, normalized(cut, diagonal), MOD), MOD)
        za = mm(cut, mm(inv, normalized(ma, diagonal), MOD), MOD)
        got = restrict(difference(az, za, MOD), top)
        assert all(x % LAM == 0 for row in got for x in row)
        def ph(i):
            return sum(w for b, w in singles.items() if cells[i] & b)
        op = [[4 * ga[i][j] + int(i == j) * H * ph(r) for j in range(len(top))]
              for i, r in enumerate(top)]
        sub = [[cut[r][c] // LAM for c in top] for r in top]
        assert all(cut[r][c] % LAM == 0 for c in top for r in top)
        assert [[x // LAM for x in row] for row in got] == comm(op, sub)
        for i, r in enumerate(top):
            internal = sum(w for e, w in edges.items() if e.bit_count() == 2 and cells[r] & e == e)
            for j, c in enumerate(top):
                switch = cells[r] ^ cells[c]
                move = edges[switch] if switch.bit_count() == 2 else 0
                pair_slice = sum(w*slice_entry(cells[r], cells[c], e)
                                 for e, w in edges.items() if e.bit_count() == 2)
                assert pair_slice == LAM * (9*int(i == j)*internal - 2*move)
                assert (sub[i][j]-gz[i][j]-pair_slice//LAM) % 2 == 0
        return len(top)**2 + 2*len(top)*len(low), len(top)**2
    observed = restrict(difference(az, za, MOD), valid)
    assert all(v % LAM == 0 for row in observed for v in row)
    observed = [[v // LAM for v in row] for row in observed]

    p = [sum(w for b, w in singles.items() if cells[i] & b) for i in top]
    t = [[int((cells[i] ^ cells[j]) in edges) for j in valid] for i in valid]
    for j, c in enumerate(valid):
        for i, x in enumerate(cells):
            expected = Q * int(i in valid and (x ^ cells[c]) in edges)
            assert sum(slice_entry(x, cells[c], e) for e in edges) == diagonal[i] * expected
    main = [[4 * (p[i] - p[j]) * t[r][c] % 8
             for c, j in enumerate(keep)] for r, i in enumerate(keep)]
    op = [[4 * v + int(i == j) * H * p[i] for j, v in enumerate(row)]
          for i, row in enumerate(ga)]
    representative = [[x + 4 * rng.randrange(-2, 3) for x in row] for row in gz]
    correction = restrict(comm(op, representative), keep)
    assert correction == restrict(comm(op, gz), keep)
    assert difference(observed, correction, 8) == main
    premature = comm(restrict(op, keep), restrict(gz, keep))
    return len(valid)**2, int(premature != correction)


def binary_rank(rows):
    basis = {}
    for row in rows:
        while row:
            pivot = row.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = row
                break
            row ^= basis[pivot]
    return len(basis)


def check_cubes():
    checked = 0
    for dim in range(1, 11):
        n = 1 << dim
        flips = [1 << j for j in range(dim)]
        rows = []
        for x in range(n):
            # Square sum w_j X_j symbolically over F2[w_1,...,w_dim].
            # Each entry is a set of surviving degree-two monomials.
            square = set()
            for i in flips:
                for j in flips:
                    square ^= {(x ^ i ^ j, min(i, j), max(i, j))}
            assert square == {(x, i, i) for i in flips}
            rows.append(sum(1 << (x ^ i) for i in flips) ^ ((dim % 2) << x))
            checked += 1
        # The unweighted operator T + dim*I has square zero and half rank.
        for x in range(n):
            y = rows[x] if dim % 2 else 0
            for i in flips:
                y ^= rows[x ^ i]
            assert y == 0
        assert binary_rank(rows) == n // 2
    return checked


def mask(indices):
    return sum(1 << i for i in indices)


def check_counts():
    cases = 0
    for k in range(10, 21):
        sets = [mask(c) for c in combinations(range(k), 10)]
        for t in sorted({0, 1, k // 4, k // 2}):
            ends = (1 << (2 * t)) - 1
            left = mask(range(0, 2 * t, 2))
            counts = Counter((s & ends).bit_count() for s in sets if not s & (s >> 1) & left)
            for u in range(11):
                assert counts[u] == 2**u * comb(t, u) * comb(k - 2 * t, 10 - u)
            assert len(sets) - sum(counts.values()) <= t * comb(k - 2, 8)
            cases += 1
    return cases


def pairings(items):
    if not items:
        yield ()
        return
    for j in range(1, len(items)):
        for tail in pairings(items[1:j] + items[j + 1:]):
            yield ((items[0], items[j]),) + tail


def check_pivots(k, t):
    """Enumerate every t-matching. Compare its pivot hits to the exact mean."""
    rng = Random(k + 10 * t)
    pivots = {mask(c) for c in combinations(range(k), 10) if rng.randrange(5) < 3}
    extensions = Counter()
    for s in pivots:
        for i in range(k):
            if s >> i & 1:
                extensions[s ^ (1 << i)] += 1
    d, m = len(pivots), comb(k, 9)
    assert sum(extensions.values()) == 10 * d
    moment = sum(r * (r - 1) for r in extensions.values())
    assert m * (moment + 10 * d) >= 100 * d**2
    target = Fraction(2 * t * comb(k - 2 * t, 9), k * (k - 1) * comb(k - 2, 9)) * moment
    total = hits = 0
    for ends in combinations(range(k), 2 * t):
        free = [i for i in range(k) if i not in ends]
        backgrounds = [mask(u) for u in combinations(free, 9)]
        for pairs in pairings(ends):
            total += 1
            # A set with exactly one matched endpoint has exactly one flip.
            hits += 2 * sum((u | (1 << a)) in pivots and (u | (1 << b)) in pivots
                            for u in backgrounds for a, b in pairs)
    assert total == comb(k, 2 * t) * factorial(2 * t) // (2**t * factorial(t))
    assert Fraction(hits, total) == target and hits > 0
    return total


def check_joint_kernel():
    """Check the pivot reduction J_0 T[:,P] for arbitrary free columns of J_0."""
    rng = Random(119)
    # Fix a nontrivial graph with valid rows, invalid rows and isolated vertices.
    k, edges = 14, (3, 12)
    sets = [mask(c) for c in combinations(range(k), 10)]
    pivots = rng.sample(sets, 480)
    idx = {s: i for i, s in enumerate(pivots)}
    j0 = {s: (1 << idx[s] if s in idx else rng.getrandbits(len(idx))) for s in sets}
    hits = {}
    for i, s in enumerate(pivots):
        active = [e for e in edges if s & e]
        if len(active) == 1 and (s ^ active[0]) in idx:
            hits[i] = idx[s ^ active[0]]
    assert hits and all(hits[j] == i != j for i, j in hits.items())
    for value in range(4):
        columns = []
        for i in hits:
            col = 0
            for e in edges:
                if (pivots[i] & e).bit_count() == 1:
                    col ^= j0[pivots[i] ^ e]
            assert col == 1 << hits[i]
            columns.append(col ^ (((value >> (i < hits[i])) & 1) << i))
        assert 2 * binary_rank(columns) >= len(hits)
    return len(hits)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertion checks")
    tests = [check_mod8(k, cap, seed) for k, cap in ((5, 2), (6, 2), (6, 3), (7, 3))
             for seed in (0, 1, 17, 81)]
    caught = sum(c for _, c in tests)
    assert caught
    print("Width-32 exact comparisons", len(tests), "cases,", sum(n for n, _ in tests), "entries")
    print("Cases where compressing before the commutator fails", caught)
    print("Symbolic cube rows", check_cubes(), "for dimensions 1..10")
    print("Occupancy and invalid-set counts", check_counts())
    print("Pivot hits in the joint kernel test", check_joint_kernel())
    for k, t in ((13, 2), (14, 2), (15, 3)):
        print(f"k={k}, t={t}, exact mean verified over {check_pivots(k, t)} matchings")

    wide = [check_mod8(k, cap, seed, True) for k, cap in ((4, 2), (5, 3), (6, 3))
            for seed in (0, 17, 81)]
    print("Mixed higher outputs", len(wide), "cases, unscaled parity entries",
          sum(a for a, _ in wide), "and full-inverse mod 8 entries", sum(b for _, b in wide))
