"""Standalone checks for lower.md. Run python -B -S verify_limit.py (Python 3.10+).

The rational enclosure optimizes the single-clique bound only. It does not
determine the limit of the original sequence or prove that this limit exists.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb
from random import Random


Q, H, LAM = -8, -6, 1 << 32
I, J = 1, 2


def apply_slice(bit, vector):
    """A_bit on a sparse vector indexed by subsets of cardinality at most 10."""
    result = Counter()
    for mask, value in vector.items():
        if mask & bit:
            result[mask ^ bit] += Q * value
            result[mask] += H * value
        elif mask.bit_count() < 10:
            result[mask | bit] += value
    return result


def symbolic(left, right):
    """Return the exact constant and surviving perturbations after scaling.

    Keys (label, row, col) are ordered. Label 0 denotes F and other labels G.
    """
    const, coeff = 0, Counter()
    for a, b, sign in ((I, J, 1), (J, I, -1)):
        x, y = apply_slice(a, left), apply_slice(b, right)
        const += sign * sum(v * Q**r.bit_count() * y[r] for r, v in x.items())
        for label, rows, cols, factor in ((a, left, y, sign), (b, x, right, sign),
                                          (0, x, y, -sign)):
            for r, v in rows.items():
                for c, w in cols.items():
                    coeff[label, r, c] += factor * v * w
    assert const % (2 * LAM) == 0 and all(t % 2 == 0 for t in coeff.values())
    return const, {key for key, t in coeff.items() if t % 4}


def check_blocks():
    assert Q**11 == -2 * LAM and LAM % (4 * abs(Q)**10) == 0
    # Simultaneous permutations of the remaining bits preserve each identity.
    # All relative positions of two outside sets reduce to their overlap.
    for overlap in range(10):
        u, v = 511 << 2, 511 << (11 - overlap)
        z = 1023 << (11 - overlap)
        assert (u & v).bit_count() == (u & z).bit_count() == overlap
        p, q, p2, q2 = u | I, u | J, v | I, v | J
        x, y = {p: 1, u: 2}, {q: 1, u: 2}
        x2, y2 = {p2: 1, v: 2}, {q2: 1, v: 2}
        core = {(I, q, q2), (J, p, p2)}
        const = Q**11 if u == v else 0
        assert symbolic(x, y2) == (const, core)
        assert symbolic(y, x2) == (-const, core)
        assert symbolic(x, {z: 1}) == (0, {(I, q, z)})
        assert symbolic(y, {z: 1}) == (0, {(J, p, z)})
        assert symbolic({p: 1}, {z: 1}) == (0, {(J, p, z)})
        assert symbolic({z: 1}, x) == (0, {(I, z, q)})
        assert symbolic({z: 1}, y) == (0, {(J, z, p)})
        # Also check both diagonal blocks, which need not vanish after scaling.
        assert symbolic(x, x2) == (0, {(I, p, q2), (I, q, p2)})
        assert symbolic(y, y2) == (0, {(J, p, q2), (J, q, p2)})
    for overlap in range(11):
        assert symbolic({1023 << 2: 1}, {1023 << (12 - overlap): 1}) == (0, set())


def rank(rows):
    """Binary row rank by elimination on packed integers."""
    pivots = {}
    for row in rows:
        while row:
            j = row.bit_length() - 1
            if j not in pivots:
                pivots[j] = row
                break
            row ^= pivots[j]
    return len(pivots)


def pack(matrix):
    return [sum(v << j for j, v in enumerate(row)) for row in matrix]


def check_joint(n, width, h_rank, v_rank):
    """Eliminate the rank factors by using all rows and columns of N.

    For N=ST a rank factorization, [N_X N_Y]=[S_X S_Y] diag(T,T)
    has the same rank as [S_X S_Y]. Likewise stack the X,Y column blocks.
    Each of X,Y has size two. Z has size width-4.
    """
    joined = rank(n[i] | (n[i + 2] << width) for i in (0, 1))
    stacked = rank((row >> offset) & 3 for row in n for offset in (0, 2))
    assert h_rank <= joined and v_rank <= stacked
    assert joined + stacked <= 2 * rank(n)


def inverse(matrix):
    """Gauss-Jordan over Q, deliberately independent of the first-order formula."""
    basis = range(len(matrix))
    rows = [list(map(Fraction, row)) + [Fraction(i == j) for j in basis]
            for i, row in enumerate(matrix)]
    for j in basis:
        i = next(i for i in range(j, len(rows)) if rows[i][j])
        rows[i], rows[j] = rows[j], rows[i]
        rows[j] = [v / rows[j][j] for v in rows[j]]
        for i in basis:
            if i != j:
                rows[i] = [a - rows[i][j] * b for a, b in zip(rows[i], rows[j])]
    return [row[len(rows):] for row in rows]


def mm(left, right):
    columns = list(zip(*right))
    return [[sum(x * y for x, y in zip(row, col)) for col in columns] for row in left]


def check_rational(seed):
    # Use an invariant subspace with two disjoint triples (P,Q,R) and two Zs.
    # Extend all perturbations by zero on the unused coordinates.
    rng = Random(seed)
    p, q, r, z = [0, 1], [2, 3], [4, 5], [6, 7]
    indices = range(8)
    f, gi, gj = ([[rng.randrange(-3, 4) for _ in indices] for _ in indices]
                 for _ in range(3))
    for matrix in (f, gi, gj):
        assert matrix != list(map(list, zip(*matrix)))
    diagonal = [[LAM * f[i][j] + (Q**(9 if i in r else 10) if i == j else 0)
                 for j in indices] for i in indices]
    inv = inverse(diagonal)
    assert all((x * (1 << 30)).denominator % 2 for row in inv for x in row)
    mi, mj = ([[LAM * g[i][j] for j in indices] for i in indices] for g in (gi, gj))
    for matrix, top in ((mi, p), (mj, q)):
        for a, b in zip(top, r):
            matrix[a][a] += H * Q**10
            matrix[a][b] += Q**10
            matrix[b][a] += Q**10
    a, b = mm(mm(mi, inv), mj), mm(mm(mj, inv), mi)
    comm = [[a[i][j] - b[i][j] for j in indices] for i in indices]
    bt = [[int(i == j) + 2 * int(i in p + q and j == r[i % 2])
           for j in indices] for i in p + q + z]
    reduced = mm(mm(bt, comm), list(zip(*bt)))
    for row in reduced:
        for j, x in enumerate(row):
            scaled = x / (2 * LAM)
            assert scaled.denominator % 2
            row[j] = scaled.numerator % 2
    # H and H' are computed from the original perturbations, never by transpose.
    core = [[(int(i == j) + gi[q[i]][q[j]] + gj[p[i]][p[j]]) % 2
             for j in range(2)] for i in range(2)]
    horizontal, vertical = [row[:] for row in core], [row[:] for row in core]
    for g, top, offset in ((gi, q, 0), (gj, p, 2)):
        for i in range(2):
            assert reduced[offset + i][2 - offset:4 - offset] == core[i]
            right = [g[top[i]][j] % 2 for j in z]
            bottom = [g[z[i]][j] % 2 for j in top]
            assert reduced[offset + i][4:] == right
            assert reduced[4 + i][offset:offset + 2] == bottom
            horizontal[i].extend(right)
            vertical.append(bottom)
    check_joint(pack(reduced), 6, rank(pack(horizontal)), rank(pack(vertical)))
    return core[0][1] != core[1][0]


def check_rank_inequality():
    # All binary 4-by-4 matrices with 2-by-2 blocks XY = YX, without Z.
    for a, b, c in product(range(16), repeat=3):
        n = [(a & 3) | ((b & 3) << 2), (a >> 2) | ((b >> 2) << 2),
             (b & 3) | ((c & 3) << 2), (b >> 2) | ((c >> 2) << 2)]
        core_rank = rank([b & 3, b >> 2])
        check_joint(n, 4, core_rank, core_rank)


def check_cover(k=13):
    """Test row and column recovery from triangles for every clique size."""
    sets = list(combinations(range(k), 11))
    rng = Random(173)
    masks = [sum(1 << j for j, subset in enumerate(sets) if i in subset)
             for i in range(k)]
    # E_i has arbitrary binary entries on its allowed rows and columns.
    errors = [[rng.getrandbits(len(sets)) & mask if mask >> i & 1 else 0
               for i in range(len(sets))] for mask in masks]
    for t in range(3, k + 1):
        chosen = {pair: 0 for pair in combinations(range(t), 2)}
        expected = [0] * len(sets)
        for i, subset in enumerate(sets):
            if subset[2] < t:
                expected[i] = 1 << i
                for pair in combinations(subset[:3], 2):
                    chosen[pair] |= 1 << i
        count = sum(comb(t, j) * comb(k - t, 11 - j) for j in range(3, 12))
        assert rank(expected) == count
        rows, cols, total = [0] * len(sets), [0] * len(sets), 0
        for (a, b), mask in chosen.items():
            d = masks[a] & masks[b]
            matrix = [(1 << i) ^ x ^ y for i, (x, y) in enumerate(zip(errors[a], errors[b]))]
            total += rank(v for i, v in enumerate(matrix) if d >> i & 1)
            total += rank(v & d for v in matrix)
            assert mask & ~d == 0
            for i, v in enumerate(matrix):
                if mask >> i & 1:
                    rows[i] ^= v
                cols[i] ^= v & mask
        assert rows == cols == expected and 2 * count <= total


def tail(a):
    return sum(comb(11, j) * a**j * (1 - a)**(11 - j) for j in range(3, 12))


def derivative_sign(a):
    # a * tail'(a) - 2 * tail(a), for the ratio tail(a)/(110*a**2).
    return 495 * a**3 * (1 - a)**8 - 2 * tail(a)


def check_optimum():
    """Isolate the unique maximum using only integers and rational numbers."""
    # Coefficients in increasing degree. Verify both derivative factorizations.
    p = [sum(comb(11, j) * comb(11 - j, d - j) * (-1)**(d - j)
             for j in range(3, d + 1)) for d in range(12)]
    dp = [d * p[d] for d in range(1, 12)]
    assert dp == [0, 0] + [495 * comb(8, j) * (-1)**j for j in range(9)]
    dh = [d * (d - 2) * p[d] for d in range(1, 12)]
    base = [0, 0] + [495 * comb(7, j) * (-1)**j for j in range(8)]
    assert dh == [a - 9 * b for a, b in zip(base + [0], [0] + base)]
    # H' = 495*a**2*(1-a)**7*(1-9*a). H(0)=0, so H first increases,
    # then strictly decreases from a=1/9 to a=1. There is one interior root.
    assert derivative_sign(0) == 0 < derivative_sign(Fraction(1, 9))
    assert derivative_sign(1) == -2
    a = Fraction(4, 25)
    assert tail(a) / (110 * a**2) == Fraction(3756419290258, 41961669921875)
    digits = 30
    scale = 10**digits
    lo, hi = scale // 9 + 1, scale
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if derivative_sign(Fraction(mid, scale)) > 0:
            lo = mid
        else:
            hi = mid
    left, right = Fraction(lo, scale), Fraction(hi, scale)
    assert Fraction(1, 9) < left < right < 1
    assert derivative_sign(left) > 0 > derivative_sign(right)
    # At the root the ratio is (9/4)*a*(1-a)**8, decreasing for a>1/9.
    low = Fraction(9, 4) * right * (1 - right)**8
    high = Fraction(9, 4) * left * (1 - left)**8
    lower = int(low * scale)
    assert Fraction(lower, scale) < low < high < Fraction(lower + 1, scale)
    assert Fraction(lower, scale) > Fraction(89522, 10**6)
    print(f"Optimal clique fraction in (0.{lo:0{digits}d}, 0.{hi:0{digits}d})")
    print(f"Maximum clique bound in (0.{lower:0{digits}d}, 0.{lower + 1:0{digits}d})")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertion checks")
    check_blocks()
    print("Verified 70 directed block identities and 31 diagonal cases")
    nonsymmetric = sum(check_rational(seed) for seed in range(24))
    assert nonsymmetric > 0
    print(f"Verified 24 exact rational perturbations, {nonsymmetric} nonsymmetric cores")
    check_rank_inequality()
    print("Verified 4096 binary rank cases")
    check_cover()
    print("Verified triangle recovery at k=13 for every clique size 3..13")
    check_optimum()
