"""Independent finite checks for the two-group compression and the Gram lemma.
Ordered perturbation variables in symbolic() are shared with verify_limit.py.
Use python -B -S verify_markers.py. No accelerator or external data required.
"""
from collections import Counter
from itertools import combinations, product
from math import comb
from random import Random
from verify_limit import symbolic, LAM


def basis(vectors):
    pivots = {}
    for v in vectors:
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return pivots


def mask(c):
    return sum(1 << x for x in c)


def check_symbolic():
    # Reorder any pair i,j to positions 0 and 1. Check their entire
    # coefficient in the indeterminates p_i q_j for many distinct markers.
    base = list(combinations(range(8, 19), 9))
    count = 0
    for a, b in product(range(1, 5), repeat=2):
        left = [1] + [1 << i for i in range(2, a+1)]
        right = [2] + [1 << i for i in range(5, b+4)]
        for n, s in enumerate(base):
            for offset in (0, 1, 17):
                t = base[(n + offset) % len(base)]
                u, v = mask(s), mask(t)
                X, Y = Counter({u: 2}), Counter({v: 2})
                for i in left:
                    X[u | i] = 1
                for j in right:
                    Y[v | j] = 1
                # Add independent unmarked ten-set corrections.
                X[mask(range(8, 18))] = 1
                Y[mask(range(9, 19))] = 1
                Y[mask(range(10, 20))] = 1
                const, terms = symbolic(X, Y)
                assert const == -2 * LAM * (u == v)
                expect = {(1, u | 2, t) for t in Y if Y[t] % 2}
                expect |= {(2, s, v | 1) for s in X if X[s] % 2}
                assert terms == expect
                count += 1
    print("Ordered coefficients of marker pairs:", count)


def check_elimination():
    # Coordinate rows of W. A correction uses only rows indexed by free sets.
    # Residual row rank = dimension of W intersecting the masked coordinates.
    rng = Random(2901)
    k, d = 8, 4
    sets = [mask(c) for c in combinations(range(k), d)]
    cases = 0
    for r in (0, 1, 10, 26, 37, 61, 70):
        for _ in range(6):
            data = [rng.getrandbits(r) for _ in sets]
            size = len(basis(data))
            for m in (1, 2, 3):
                loss_sum = 0
                for subset in combinations(range(k), m):
                    marked = mask(subset)
                    free = basis(v for s, v in zip(sets, data) if not s & marked)
                    remainders = []
                    for s, v in zip(sets, data):
                        if s & marked:
                            for p in sorted(free, reverse=True):
                                if v >> p & 1:
                                    v ^= free[p]
                            remainders.append(v)
                    deficit = size - len(free)
                    assert len(basis(remainders)) == deficit
                    loss_sum += deficit
                    cases += 1
                assert loss_sum * k <= comb(k, m) * d * m * size
    print("Correction and average rank deficits:", cases)


def check_colour():
    counts = []
    for colouring in range(1 << 11):
        count = sum(((colouring >> i) ^ (colouring >> j)) & 1 == 0
                    for i, j in combinations(range(11), 2))
        counts.append(count)
    assert min(counts) == 25
    print("11-set colourings:", len(counts), "minimum equal-colour pairs:", min(counts))


def check_gram():
    for k in range(10, 16):
        ids = {mask(c): i for i, c in enumerate(combinations(range(k), 10))}
        def gram_rows():
            # Two distinct ten-sets have inner product one iff they share nine.
            # The diagonal has even weight.
            for v in ids:
                row = 0
                for i in range(k):
                    if v >> i & 1:
                        for j in range(k):
                            if not v >> j & 1:
                                row |= 1 << ids[v ^ (1 << i) ^ (1 << j)]
                yield row
        rank = len(basis(gram_rows()))
        assert rank == comb(k - (1 if k % 2 else 2), 9)
        print("Gram k, rank:", k, rank)


def check_sampling():
    from fractions import Fraction
    # Count extremal minimal choices. Extra good edges can only help coverage.
    count = 0
    for n in (3, 4, 5):
        events = list(combinations(range(n), 3))
        options = [[(x, mask(set(triple)-{x})) for x in triple] for triple in events]
        for choices in product(*options):
            active = [0]*n
            for x, edge in choices:
                active[x] |= edge
            degrees = [d.bit_count() for d in active]
            for t in range(n):
                a = sum(d <= t for d in degrees)
                assert comb(a, 3) <= a * comb(t, 2)
            count += 1
    print("Minimal triangle assignments:", count)
    assert count == 59133
    for n, m in ((4,1), (6,2), (7,3)):
        universe = set(range(n))
        probs = Counter()
        for marked in combinations(range(n), m):
            rest = universe - set(marked)
            for labels in product(range(2), repeat=m):
                left = {p for p, colour in zip(marked, labels) if colour == 0}
                right = set(marked) - left
                ways = comb(n-m, len(right)) * comb(n-m-len(right), len(left))
                unit = Fraction(1, comb(n, m) * (1 << m) * ways)
                for a in combinations(rest, len(right)):
                    for b in combinations(rest - set(a), len(left)):
                        probs[mask(left | set(a)), mask(right | set(b))] += unit
        total = comb(n, m) * comb(n-m, m)
        assert len(probs) == total and set(probs.values()) == {Fraction(1, total)}
    print("Balanced sampling distributions: 3 exact checks")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions disabled")
    check_symbolic()
    check_elimination()
    check_colour()
    check_gram()
    check_sampling()
