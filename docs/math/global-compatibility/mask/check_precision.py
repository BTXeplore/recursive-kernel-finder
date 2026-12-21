"""Exact checks of the integral right inverses and batched precision estimates."""

from fractions import Fraction as Q
from itertools import combinations, product


def val(x):
    if not x:
        return float("inf")
    n, d = x.numerator, x.denominator
    return (n & -n).bit_length() - (d & -d).bit_length()


def order_of_inverse(cols):
    """Second Smith exponent for an integer two-row matrix."""
    smallest = min(val(x) for col in cols for x in col)
    if smallest == float("inf"):
        return smallest
    return min(val(a*d - b*c)
               for (a, b), (c, d) in combinations(cols, 2)) - smallest


def check_local():
    # Matrices scaled by 2^k. Their unscaled quotient columns are
    # 2^a X, 2^b Y. The I,J components can have even denominators.
    count = 0
    forced = set()
    for k in range(3):
        for a, b in product(range(3), repeat=2):
            for u, v, x, y in product(range(-2, 3), repeat=4):
                left = [(u + (1 << (a+k)), v), (v, u+v),
                        (x, y), (y + (1 << (b+k)), x+y)]
                right = [(u + (1 << (a+k)), v), (v, u+v),
                         (x, y + (1 << (b+k))), (y, x+y)]
                orders = [order_of_inverse(cols) - k for cols in (left, right)]
                assert min(orders) <= max(a, b)
                if max(orders) == float("inf"):
                    forced.add(orders.index(min(orders)))
                count += 1
    assert forced == {0, 1}
    return count


def check_loss():
    # A=(2^e), U=(2^-e), W=(2^(d+e)), Z=(1), W'=(1).
    # A discarded entry of size 2^a then creates error 2^(a-d-e).
    count = 0
    for d, e in product(range(5), repeat=2):
        a = 20
        C = Q(1, 1 << (d+e))
        assert C * (1 << (d+e)) == 1
        assert val(C * (1 << a)) == a - d - e
        count += 1
    return count


def transpose(A):
    return [list(row) for row in zip(*A)]


def inverse(A):
    n = len(A)
    mat = [[Q(x) for x in row] + [Q(i == j) for j in range(n)]
           for i, row in enumerate(A)]
    for j in range(n):
        i = next(i for i in range(j, n) if mat[i][j])
        mat[j], mat[i] = mat[i], mat[j]
        coeff = mat[j][j]
        mat[j] = [x / coeff for x in mat[j]]
        for i in range(n):
            if i != j:
                coeff = mat[i][j]
                mat[i] = [x-coeff*y for x, y in zip(mat[i], mat[j])]
    return [row[n:] for row in mat]


def batch(matrices, blocks, side, d, h, precision):
    # Each block is specified by its first still-present row. Take the local
    # two-column inverse of least denominator, then combine all chosen columns.
    assert precision > h
    mats = [transpose(M) for M in matrices] if side else matrices
    n = len(mats[0])
    rows = [i+j for i in blocks for j in range(2)]
    keep = [i for i in range(n) if i not in rows]
    chosen = []
    for i in blocks:
        cols = [(k, j) for k in range(len(mats)) for j in (i, i+1)]
        def score(pair):
            (a, b), (c, d0) = pair
            return val(mats[a][i][b] * mats[c][i+1][d0]
                       - mats[a][i+1][b] * mats[c][i][d0])
        chosen.extend(min(combinations(cols, 2), key=score))
    square = [[mats[k][i][j] for k, j in chosen] for i in rows]
    U = inverse(square)
    assert min(val(x) for row in U for x in row) >= -h
    # Stress the error estimate with allowed worst-case coefficients. These
    # arbitrary operations do not assert the existence of a low-rank solution.
    new = []
    for M in mats:
        current = []
        for i in keep:
            row = []
            for j in keep:
                change = sum(Q(1 + (i + a) % 3, 1 << (d+h)) * M[a][j]
                             for a in rows)
                assert val(change) >= precision - d - h
                row.append(M[i][j] - change)
            current.append(row)
        new.append(transpose(current) if side else current)
    return new


def check_batches(d, e1, e2):
    # Four tail blocks followed by four basic coordinates. The first and
    # third blocks have different forced input sides. Blocks 2 and 4 carry
    # J-cI with an integral and a nonintegral c, respectively.
    w = 3*d + e1 + e2 + 1
    n = 12
    matrices = [[[Q(0) for _ in range(n)] for _ in range(n)] for _ in range(5)]
    for i in (0, 4):
        matrices[0][i][i] = 1
    matrices[1][1][0] = -(1 << e1)
    matrices[1][0][0] = 1 << e1
    matrices[1][4][5] = 1 << e2
    for k, i, c in ((2, 2, 3), (3, 6, Q(1, 1 << d))):
        matrices[k][i][i] = -c
        matrices[k][i][i+1] = matrices[k][i+1][i] = 1
        matrices[k][i+1][i+1] = 1-c
    for i in range(8, n):
        matrices[4][i][i] = 1
    # Precision just after the output elimination step.
    for k, M in enumerate(matrices):
        for i, j in product(range(n), repeat=2):
            M[i][j] += (1 + (i*3 + j*2 + k) % 5) << (w-d)
    mats = batch(matrices, (0, 2), 0, d, e1, w-d)
    mats = batch(mats, (0, 2), 1, d, e2, w-2*d-e1)
    assert len(mats[4]) == 4
    for i, j in product(range(4), repeat=2):
        assert val(mats[4][i][j] - int(i == j)) >= 1


if __name__ == "__main__":
    print("PASS local inverse tests", check_local())
    print("PASS denominator losses", check_loss())
    cases = [(0, 0, 0), (1, 0, 1), (3, 2, 4), (7, 4, 5), (10, 0, 0)]
    for args in cases:
        check_batches(*args)
    print("PASS mixed-side batches", len(cases))
