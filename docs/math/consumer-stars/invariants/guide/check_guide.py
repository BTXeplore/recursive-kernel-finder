"""Exact checks for guide.md. Python standard library, no input files.

Run: python -I -B -Werror check_guide.py
"""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import inf


def transpose(a):
    return tuple(zip(*a))


def multiply(a, b):
    assert len(a[0]) == len(b)
    columns = transpose(b)
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in columns)
                 for row in a)


def diagonal(values):
    return tuple(tuple(x if i == j else 0 for j in range(len(values)))
                 for i, x in enumerate(values))


def subtract(a, b):
    return tuple(tuple(x - y for x, y in zip(row, other)) for row, other in zip(a, b))


def outer(u, v):
    return tuple(tuple(x * y for y in v) for x in u)


E = diagonal((1, 1, 1))
ONES = (1, 1, 1)
J = outer(ONES, ONES)
SLICES = (diagonal(E[0]), diagonal(E[1]), J)
PAIRS = ((0, 1), (0, 2), (1, 2))


def check_pivot(t):
    """Build the actual common extension and the three alternating residuals."""
    d = subtract(E, outer((-t,) * 3, ONES))
    inverse = subtract(E, outer((F(t, 1 + 3*t),) * 3, ONES))
    assert multiply(d, inverse) == E

    # For t=0 use two copies of J with opposite nonzero pivot weights.
    extra = (t,) if t else (1, -1)
    r = 3 + len(extra)
    ident = diagonal((1,) * r)
    vectors = E + (ONES,) * len(extra)
    pivot_weights = ONES + extra
    x = multiply(transpose(vectors), diagonal(pivot_weights))
    y = multiply(vectors, inverse)
    assert multiply(x, y) == E

    # P=[Y K], with the bottom block of K equal to the identity.
    kernel = tuple((-w,) * 3 + diagonal((1,) * len(extra))[j]
                   for j, w in enumerate(extra))
    p = transpose(transpose(y) + kernel)
    projection = subtract(ident, multiply(y, x))
    pinv = x + projection[3:]
    assert multiply(pinv, p) == multiply(p, pinv) == ident
    weights = (pivot_weights, ident[0], ident[1], ident[3])
    for matrix, coeff in zip((d,) + SLICES, weights):
        lam = diagonal(tuple(F(a, b) for a, b in zip(coeff, pivot_weights)))
        extension = multiply(multiply(pinv, lam), p)
        normalized = multiply(matrix, inverse)
        assert tuple(row[:3] for row in extension[:3]) == normalized
        error = subtract(multiply(lam, y), multiply(y, normalized))
        assert not any(any(row) for row in multiply(x, error))
        if matrix == d:
            assert extension == ident
    residuals = []
    for i, j in PAIRS:
        a, b = SLICES[i], SLICES[j]
        residuals.append(subtract(multiply(multiply(a, inverse), b),
                                  multiply(multiply(b, inverse), a)))
    if t:
        u = (E[0], E[1], (F(-1, t),) * 3)
        v = tuple(tuple(F(-t, 1 + 3*t) * xij for xij in ui) for ui in u)
        for (i, j), c in zip(PAIRS, residuals):
            assert subtract(outer(u[i], v[j]), outer(u[j], v[i])) == c
        if t == 2:
            assert u[2][0].denominator == 2
    else:
        zero = (0, 0, 0)
        u = (transpose((E[0], zero)), transpose((E[1], zero)), transpose((zero, ONES)))
        v = ((zero, E[0]), (zero, E[1]), (ONES, zero))
        for (i, j), c in zip(PAIRS, residuals):
            assert subtract(multiply(u[i], v[j]), multiply(u[j], v[i])) == c
    print(f"pivot t={t}, common extension size={r}, residual witness width={r-3} PASS")
    return residuals


def pack_mod_two(blocks):
    """Pack the three 3-by-3 matrices into a single 27-bit integer."""
    word = 0
    for index, block in enumerate(blocks):
        for row, values in enumerate(block):
            for col, value in enumerate(values):
                a = F(value)
                assert a.denominator % 2 == 1
                word |= (a.numerator % 2) << (9*index + 3*row + col)
    return word


def check_binary_width(target):
    # No symmetry assumption on the three U_i or three V_i.
    # Each vector is a 3-bit word. An outer product has nine bits.
    products = [[sum(v << (3*i) for i in range(3) if u & (1 << i))
                 for v in range(8)] for u in range(8)]
    counts = Counter()
    for a, b, c, x, y, z in product(range(8), repeat=6):
        block12 = products[a][y] ^ products[b][x]
        block13 = products[a][z] ^ products[c][x]
        block23 = products[b][z] ^ products[c][y]
        counts[block12 | (block13 << 9) | (block23 << 18)] += 1
    assert sum(counts.values()) == 2**18
    # Every width-two factorization splits uniquely into two ordered slots.
    # Count all their sums by looking up the required second 27-bit word.
    doubles = sum(n * counts[word ^ target] for word, n in counts.items())
    assert counts[target] == 0 and doubles > 0
    print(f"F2 width 1: {counts[target]} of {2**18}; width 2: {doubles} of {2**36} PASS")


def valuation(a):
    return (a & -a).bit_length() - 1 if a else inf


def check_smith():
    # A Smith row is sigma*x == 2^d*b (mod 2^(bits+d)).
    tested = 0
    for bits in (1, 2, 3):
        base = 1 << bits
        for shift in range(4):
            modulus = base << shift
            for sigma, b in product(range(2*base + 1), range(base + 1)):
                direct = any((sigma*x - (b << shift)) % modulus == 0
                             for x in range(modulus))
                predicted = valuation(b) >= bits or valuation(sigma) <= valuation(b) + shift
                dual = all(h*sigma % modulus != 0 or h*b % base == 0
                           for h in range(modulus))
                assert direct == predicted == dual
                tested += 1
    print(f"Smith rows and dual tests: {tested} cases PASS")


def check_mask():
    numerator = outer((2, 1), (2, 1))
    assert numerator == ((4, 2), (2, 1))
    assert F(numerator[1][1], 2) == F(1, 2)
    # Modulo two any integral completion has nonzero determinant.
    for last in range(2):
        assert (2 * last - 1 * 1) % 2 == 1
    print("three-entry mask: shift 1 works, no integral rank-one completion PASS")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    c0 = check_pivot(0)
    c2 = check_pivot(2)
    assert pack_mod_two(c0) == pack_mod_two(c2)
    check_binary_width(pack_mod_two(c2))
    check_smith()
    check_mask()
