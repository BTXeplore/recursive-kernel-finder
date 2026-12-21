"""Check the rank-two formal expansion in series.md with the standard library.

Run python -B -S verify_series.py [11 16 32 64].
series_upper(k) counts products in the ordinary 32-bit construction.
guarded_upper(k) separately counts products with a common 328-bit shift.
"""

import argparse
from fractions import Fraction
from itertools import product
from math import comb, factorial, prod


CAP, MOD, GUARD = 10, 1 << 32, 328
Q, H, C = -8, -6, Fraction(-2, 9)
ZERO = (0,) * (CAP + 1)
ONE = (1,) + ZERO[1:]
DELTA = (0, 1) + ZERO[2:]


def count(k, cost):
    if type(k) is not int or k < 1:
        raise ValueError("Expected a positive integer k")
    return sum(comb(k, m) * cost(CAP - m) for m in range(min(k, CAP) + 1))


def series_upper(k):
    """Unshifted series construction only. The independent 2**k bound also holds."""
    return count(k, lambda degree: comb(degree + 2, 2))


def guarded_upper(k):
    """Interpolation with a common shift GUARD, separate from series_upper."""
    return count(k, lambda degree: degree + 1)


def add(*terms):
    return tuple(map(sum, zip(*terms)))


def scale(a, f):
    return tuple(a * x for x in f)


def mul(*factors):
    """Truncated multiplication in Z[delta] / (delta**11)."""
    result = ONE
    for f in factors:
        out = list(ZERO)
        for i, a in enumerate(result):
            if a:
                for j, b in enumerate(f[:CAP + 1 - i]):
                    out[i + j] += a * b
        result = tuple(out)
    return result


def equations(d, a, s, b):
    return (
        add(d, mul(DELTA, b, s, s, s), scale(-1, ONE), scale(-2, DELTA)),
        add(mul(d, a), mul(b, s, s), ONE),
        add(mul(DELTA, d, a, a), mul(b, s)),
        add(mul(DELTA, DELTA, d, a, a, a), b, scale(-1, ONE)),
    )


def solve():
    d, a, s, b = map(list, (ONE, scale(-1, ONE), ZERO, ONE))
    for j in range(1, CAP + 1):
        f, g, h, t = (p[j] for p in equations(d, a, s, b))
        d[j] = -f
        a[j] = d[j] - g
        s[j] = -h
        b[j] = -t
    assert equations(d, a, s, b) == (ZERO,) * 4
    return d, a, s, b


def check_local():
    d, a, s, b = solve()
    u, v = (1, H), (1, 0)
    left = [add(scale(v[i], ONE), scale(u[i], mul(DELTA, a))) for i in (0, 1)]
    right = [add(scale(u[i], ONE), scale(v[i], s)) for i in (0, 1)]
    for bits in product((0, 1), repeat=3):
        value = add(mul(d, *(left[i] for i in bits)),
                    mul(DELTA, b, *(right[i] for i in bits)))
        # Substitute delta = C*z only after checking all formal coefficients.
        expected = ((1, 0, 0, 0)[sum(bits)], (0, 0, Q, Q * H)[sum(bits)])
        assert tuple(x * C**j for j, x in enumerate(value)) == expected + ZERO[2:]
    assert Q**CAP % MOD and not Q**(CAP + 1) % MOD
    return (d, b), (left, right)


def check_products(weights, vectors):
    """Every entry for k=1,2,3, with all allocations of the two local terms."""
    checked = 0
    for k in range(1, 4):
        words = list(product((0, 1), repeat=k))
        # A rank-one factor on the full k-bit axis, before coefficient extraction.
        factors = []
        for choice in words:
            m = sum(choice)
            weight = mul(*(weights[i] for i in choice))
            axis = [mul(*(vectors[i][bit] for i, bit in zip(choice, word))) for word in words]
            factors.append((m, axis, [mul(weight, x) for x in axis]))
        for x, y, z in product(range(len(words)), repeat=3):
            target = prod((1, 0, Q, Q * H)[sum(t)]
                          for t in zip(words[x], words[y], words[z]))
            got = list(ZERO)
            for m, axis, out in factors:
                for p, xp in enumerate(axis[x][:CAP - m + 1]):
                    if not xp:
                        continue
                    for q, yq in enumerate(axis[y][:CAP - m - p + 1]):
                        if not yq:
                            continue
                        start = m + p + q
                        for j in range(start, CAP + 1):
                            got[j] += xp * yq * out[z][j - start]
            assert sum(x * C**j for j, x in enumerate(got)) == target
            checked += 1
    return checked


def check_interpolation():
    """Every monomial through 3D, the product degree of three truncated axes."""
    def v2(n):
        return (n & -n).bit_length() - 1

    assert GUARD == 32 * CAP + v2(factorial(CAP))
    modulus = MOD << GUARD
    checked = 0
    for degree in range(CAP + 1):
        nodes = [i * MOD for i in range(degree + 1)]
        weights = []
        for x in nodes:
            w = C**(CAP - degree) * prod((C - y) / (x - y) for y in nodes if y != x)
            scaled = w * (1 << GUARD)
            assert scaled.denominator % 2 == 1
            weights.append(scaled.numerator * pow(scaled.denominator, -1, modulus) % modulus)
        for t in range(3 * degree + 1):
            numerator = sum(w * x**t for w, x in zip(weights, nodes)) % modulus
            word, remainder = divmod(numerator, 1 << GUARD)
            expected = C**(CAP - degree + t) if t <= degree else Fraction(0)
            assert not remainder
            assert word == expected.numerator * pow(expected.denominator, -1, MOD) % MOD
            checked += 1
    return checked


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertion checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", nargs="*", type=int, default=[11, 16, 32, 64])
    args = parser.parse_args()
    print("Verified local coefficients 0..10 and", check_products(*check_local()),
          "tensor entries")
    print("Verified", check_interpolation(), "guarded interpolation cases")
    print("k  n  series_no_shift  interpolation_shift_328")
    for k in args.k:
        print(k, count(k, lambda _: 1), series_upper(k), guarded_upper(k))
