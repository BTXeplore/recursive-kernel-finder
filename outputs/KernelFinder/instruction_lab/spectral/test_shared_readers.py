"""Sparse checks for SHARED.md. The proof for arbitrary perturbations is on paper."""
from collections import Counter
from itertools import permutations, product
from math import gcd, prod
import unittest


K = 11
WIDTH = 32
MODULUS = 1 << WIDTH
FULL = (1 << K) - 1
BITS = tuple(1 << i for i in range(K))
Q, H = -8, -6


def column(i, s):
    """Column s of A_i. Both i and the elements of BITS are singleton masks."""
    if s & i:
        return {s ^ i: Q, s: H}
    return {} if s | i == FULL else {s | i: 1}


def diagonal(s):
    return Q**s.bit_count()


def expansion(i, j, r, c):
    """Constant and symbolic first-order terms of (2) at row r, column c."""
    left, right = column(i, r), column(j, c)
    constant = sum(u * diagonal(t) * right.get(t, 0) for t, u in left.items())
    coeff = Counter()
    # Keys (i, r, c) denote G_i[r, c]. The zero mask denotes F.
    for t, u in right.items():
        coeff[i, r, t] += u
    for s, v in left.items():
        coeff[j, s, c] += v
        for t, u in right.items():
            coeff[0, s, t] -= u * v
    return constant, coeff


def difference(i, j, r, c, modulus):
    x, first = expansion(i, j, r, c)
    y, other = expansion(j, i, r, c)
    first.subtract(other)
    return x-y, {key: t % modulus for key, t in first.items() if t % modulus}


class SharedReadersTests(unittest.TestCase):
    def test_same_information(self):
        # Right basis probes determine the full row of any bilinear readout.
        # Enumerate all left words in two smaller rings, including collisions.
        for k, width in ((1, 4), (2, 2)):
            indices = range(1 << k)
            modulus = 1 << width
            classes = set()
            for a in product(range(modulus), repeat=len(indices)):
                def probe(j, z):
                    return sum(a[i] * 3**(i ^ j ^ z).bit_count() for i in indices) % modulus

                single = tuple(probe(j, 0) for j in indices)
                classes.add(single)
                for j, z in product(indices, repeat=2):
                    self.assertEqual(probe(j, z), single[j ^ z])
            size = prod(modulus // gcd(modulus, diagonal(s)) for s in indices)
            self.assertEqual(len(classes), size)

        factors = [MODULUS // gcd(MODULUS, diagonal(s)) for s in range(FULL + 1)]
        self.assertEqual(prod(factors), 1 << 31745)
        self.assertEqual(sum(f > 1 for f in factors), 2047)

    def test_basis_and_decomposition(self):
        basis = ((1, 0), (-3, 1))
        entries = {(x, y, z): (1, 3)[x ^ y ^ z] for x, y, z in product(range(2), repeat=3)}
        for idx, value in entries.items():
            self.assertEqual(value, 2 - (-1)**sum(idx))
            transformed = sum(v * prod(basis[x][y] for x, y in zip(idx, src))
                              for src, v in entries.items())
            self.assertEqual(transformed, (1, 0, Q, Q*H)[sum(idx)])

    def test_restricted_slices(self):
        # Outside these two possible rows at least one unchanged bit disagrees.
        for i, s in product(BITS, range(FULL)):
            col = column(i, s)
            for row in (s, s ^ i):
                if row == FULL:
                    continue
                entry = prod((1, 0, Q, Q*H)[bool(s & b) + bool(row & b) + (b == i)] for b in BITS)
                self.assertEqual(col.get(row, 0) * diagonal(row), entry)
        self.assertEqual(WIDTH - 3*(K-1), 2)
        self.assertEqual(2*WIDTH - 3*(K-1), WIDTH+2)

    def test_obstruction(self):
        # Both orientations are needed. The perturbations need not be symmetric.
        even = set()
        for i, b, ell in permutations(BITS, 3):
            wi, wb, v = FULL ^ i, FULL ^ b, FULL ^ b ^ ell
            for r, c, key in ((wi, v, (i, wi, wb)), (v, wi, (i, wb, wi))):
                const, terms = difference(i, ell, r, c, 2)
                self.assertEqual((const, terms), (0, {key: 1}))
                even.add(key)
        self.assertEqual(len(even), 220)
        for i, j in permutations(BITS, 2):
            r, c = FULL ^ j, FULL ^ i
            const, terms = difference(i, j, r, c, 4)
            self.assertEqual(const, Q**K)
            self.assertEqual(const % (4*MODULUS), 2*MODULUS)
            self.assertEqual(terms, {(i, r, c): 2, (j, r, c): 2})
            self.assertTrue(terms.keys() <= even)

