"""Sparse symbolic checks for the shared-product lower bounds at word width 32.

Run with Python 3.10+ using python -B -S verify_gap.py [11 12 16 32 64].
Each key (z, row, col) represents a separate perturbation coefficient.
The script verifies the local congruences, not the general rank argument.
"""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from math import ceil, comb, prod


Q, H = -8, -6
LAM = 1 << 32
CAP = 10
I, J = 1, 2


def column(z, s):
    """Column s of D^{-1} M_z, formed directly from the local tensor.

    Off z, row and column bits must coincide. On z, a column zero
    forces a row one. A column one allows either row bit.
    """
    terms = {s & ~z: 1}
    while z:
        bit = z & -z
        z ^= bit
        choices = ((0, Q), (bit, H)) if s & bit else ((bit, 1),)
        terms = {r | b: x * y for r, x in terms.items() for b, y in choices}
    return {r: x for r, x in terms.items() if r.bit_count() <= CAP}


def check_basis():
    basis = ((1, 0), (-3, 1))
    for dst in product(range(2), repeat=3):
        value = sum((1, 3)[x ^ y ^ z] * prod(basis[a][b] for a, b in
                    zip(dst, (x, y, z))) for x, y, z in product(range(2), repeat=3))
        assert value == (1, 0, Q, Q * H)[sum(dst)]
    for z, s, r in product(range(4), repeat=3):
        value = prod((1, 0, Q, Q * H)[sum(bool(t & b) for t in (r, s, z))]
                     for b in (1, 2))
        assert Q ** r.bit_count() * column(z, s).get(r, 0) == value
    # D' inverse loses at most 30 bits. The quadratic error vanishes modulo 4*LAM.
    assert LAM % (4 * abs(Q) ** CAP) == 0
    assert Q ** (CAP + 1) % (4 * LAM) == 2 * LAM


def check_sum(blocks, expected, linear=()):
    """Compare the constant exactly and every linear coefficient modulo four."""
    coeff = Counter()
    constant = 0
    for scale, a, b, row, col in blocks:
        for sign, u, v in ((scale, a, b), (-scale, b, a)):
            left, right = column(u, row), column(v, col)
            for r, x in left.items():
                constant += sign * x * Q ** r.bit_count() * right.get(r, 0)
                coeff[v, r, col] += sign * x
                for c, y in right.items():
                    coeff[0, r, c] -= sign * x * y
            for c, y in right.items():
                coeff[u, row, c] += sign * y
    assert constant == expected, (blocks, constant, expected)
    for z, r, c, coefficient in linear:
        coeff[z, r, c] -= coefficient
    bad = {key: val % 4 for key, val in coeff.items() if val % 4}
    assert not bad, (blocks, bad)


def outside_pair(size, overlap, offset):
    u = ((1 << size) - 1) << offset
    return u, u << (size - overlap)


def check_singletons():
    """All overlaps of two 9-sets, both orientations and all marker choices."""
    count = 0
    for overlap in range(10):
        u, v = outside_pair(9, overlap, 2)
        for a, b, p, q in product((I, J), (I, J), range(9), range(9)):
            x, y = u | a, v | b
            ell, ell2 = 1 << (p + 2), 1 << (q + 11 - overlap)
            assert ell & u and ell2 & v
            expected = (b - a) * Q ** 11 if u == v else 0
            main = (1, I, J, x, y)
            row = (2, a, ell, x ^ ell, y)
            col = (2, b, ell2, x, y ^ ell2)
            check_sum([main], expected, [(a, x, y, H), (b, x, y, -H)])
            check_sum([row], 0, [(a, x, y, -2)])
            check_sum([col], 0, [(b, x, y, 2)])
            check_sum([main, row, col], expected)
            count += 1
    return count


def check_doubletons():
    """Two disjoint two-bit outputs, all four blocks and all 7-set overlaps."""
    i, j = 3, 12
    count = 0
    for overlap in range(8):
        u, v = outside_pair(7, overlap, 4)
        for a, b in product((i, j), repeat=2):
            sign = int(a == i) - int(b == i)
            expected = sign * Q ** 11 if u == v else 0
            check_sum([(1, i, j, u | a, v | b)], expected)
            count += 1
    return count


def bounds(k):
    if k < 11:
        raise ValueError("k must be at least 11")
    n = sum(comb(k, j) for j in range(11))
    original = ceil(Fraction(comb(k - 3, 8), 6))
    m = comb(k - 2, 9)
    # Each independent row in the quotient uses nine marker coordinates.
    # Thus m <= 2*s + floor((k-2)*s/9), where s = rank - n.
    single = ceil(Fraction(9 * m, k + 16))
    assert m <= 2 * single + (k - 2) * single // 9
    assert m > 2 * (single - 1) + (k - 2) * (single - 1) // 9
    pair = comb(k - 4, 7)
    lower = n + max(single, pair)
    assert original <= single and lower <= 2 ** k
    return n, original, single, pair, lower


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertion checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", nargs="*", type=int, default=[11, 12, 16, 32, 64])
    args = parser.parse_args()
    check_basis()
    print("Verified symbolic entries", check_singletons(), "singleton and",
          check_doubletons(), "doubleton")
    print("k  n  original_gap  singleton_gap  doubleton_gap  lower")
    for k in args.k:
        print(k, *bounds(k))
