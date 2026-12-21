"""Integer checks for RKF shared-product constructions at width 32.

Run with python -B -S verify_upper.py [11 12 32 40 42 64] [--guard 0].
"""

import argparse
from collections import Counter
from itertools import combinations, product
from math import comb, prod


W, Q, H = 32, -8, -6
CAP = (W - 1) // 3
E0, E1 = (1, 0), (0, 1)
BITS = tuple(product(range(2), repeat=3))


def differences(j, guard):
    return min(j, (3 * j + guard) // (W - 3 * j))


def counts(k, guard=0):
    """Return the original truncated count and the mixed count."""
    if type(k) is not int or k < 1 or type(guard) is not int or guard < 0:
        raise ValueError("Expected integers k >= 1 and guard >= 0")
    original = sum(comb(k, j) for j in range(min(k, W - 1) + 1))
    mixed = 0
    for j in range(min(k, CAP) + 1):
        m = differences(j, guard)
        mixed += comb(k, j) * 2**m * 3**(j - m)
    return original, mixed


def telescope(k):
    """Pure word construction using a telescoping sum on the top layer."""
    if type(k) is not int or k < 1:
        raise ValueError("Expected integer k >= 1")
    low = sum(comb(k, j) * 3**j for j in range(CAP))
    cost = sum(3**t for t in range(1, CAP + 1))
    return low + comb(k, CAP) + cost * comb(k - 1, CAP - 1)


def upper(k, guard=0):
    """Upper bound on the shared product count, with at most guard extra bits."""
    return min(*counts(k, guard), telescope(k))


def entry(terms, bits):
    i, j, t = bits
    return sum(c * x[i] * y[j] * z[t] for c, x, y, z in terms)


def check_basis():
    u, v = (1, 1), (1, -1)
    basis = (E0, (-3, 1))
    original = {b: (1, 3)[sum(b) % 2] for b in BITS}
    direct = [(1, (1, H), E1, E1), (1, E1, E0, E1), (1, E1, E1, E0)]
    for b in BITS:
        assert entry([(2, u, u, u), (-1, v, v, v)], b) == original[b]
        transformed = sum(t * prod(basis[i][j] for i, j in zip(b, a))
                          for a, t in original.items())
        assert transformed == int(b == (0, 0, 0)) + Q * entry(direct, b)
    assert Q**CAP % (1 << W) and Q**(CAP + 1) % (1 << W) == 0
    return direct


def check_groups(direct):
    """Check every (j,m) at the smallest feasible guard, including m=0.

    Coalesce equal (target, numerator) pairs after each tensor product.
    The multiplicities count all 8**j coordinates of the active factors.
    """
    checked = 0
    for j in range(CAP + 1):
        delta = 1 << (W - 3 * j)
        x = (delta, 1)
        diff = [(1, x, x, x), (H * delta - 1, E1, E1, E1)]
        for m in range(j + 1):
            guard = max(0, m * (W - 3 * j) - 3 * j)
            scale, rem = divmod((1 << guard) * Q**j, delta**m)
            assert rem == 0
            pairs = Counter({(1, 1): 1})
            for i in range(j):
                terms = diff if i < m else direct
                local = [(entry(direct, b), entry(terms, b)) for b in BITS]
                updated = Counter()
                for (a, b), count in pairs.items():
                    for x0, y0 in local:
                        updated[a * x0, b * y0] += count
                pairs = updated
            assert sum(pairs.values()) == 8**j
            for target, numerator in pairs:
                word = (scale * numerator) % (1 << (W + guard))
                quotient, remainder = divmod(word, 1 << guard)
                assert remainder == 0 and quotient == Q**j * target % (1 << W)
            checked += 1
        for guard in range(72):
            feasible = [m for m in range(j + 1)
                        if ((1 << guard) * Q**j) % delta**m == 0]
            assert differences(j, guard) == max(feasible)
    return checked


def check_original():
    """Truncate the product of local polynomials 2t +/- 1 below degree 32."""
    for k in (31, 32, 33, 64):
        for odd in range(k + 1):
            coeff = [1] + [0] * (W - 1)
            for i in range(k):
                sign = 1 if i < odd else -1
                coeff = [sign * a + 2 * b for a, b in zip(coeff, [0] + coeff)]
            assert (sum(coeff) - 3**odd) % (1 << W) == 0


def check_telescope(direct):
    mod = 1 << W
    c = -2 * pow(9, -1, mod)
    for b in BITS:
        actual = Q * entry(direct, b) - c * H**sum(b)
        assert (actual + c * (1, H, 0, 0)[sum(b)]) % mod == 0

    # Test all coordinates on gaps of lengths one through four.
    for size in range(1, 5):
        zero = [int(i == 0) for i in range(1 << size)]
        linear = [H * int(i.bit_count() == 1) for i in range(1 << size)]
        first = [a * size + b for a, b in zip(zero, linear)]
        terms = [(-c, first, zero, zero), (-c, zero, linear, zero),
                 (-c, zero, zero, linear)]
        for b in product(range(1 << size), repeat=3):
            weight = sum(i.bit_count() for i in b)
            expected = -c * (size if weight == 0 else H if weight == 1 else 0)
            assert entry(terms, b) == expected

    # Each marked ten-set occurs once. Count nonempty gaps per marker.
    for k in range(10, 16):
        for t in range(CAP):
            seen = Counter()
            blocks = 0
            for u in combinations(range(k), CAP - 1):
                edges = (-1,) + u + (k,)
                gap = range(edges[t] + 1, edges[t + 1])
                blocks += bool(gap)
                for i in gap:
                    seen[u[:t] + (i,) + u[t:]] += 1
            assert seen == Counter(combinations(range(k), CAP))
            assert blocks == comb(k - 1, CAP - 1)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, nargs="*", default=[11, 12, 32, 40, 42, 64])
    parser.add_argument("--guard", type=int, action="append")
    args = parser.parse_args()
    check_original()
    direct = check_basis()
    check_telescope(direct)
    print("Verified local identities, gap counts and", check_groups(direct), "groups")
    print("k  guard  original  mixed  telescope  upper")
    for k in args.k:
        for g in args.guard or [0, 70]:
            print(k, g, *counts(k, g), telescope(k), upper(k, g))
