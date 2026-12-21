"""Exhaustive and seeded price-only reconstruction checks."""
from collections import Counter
from itertools import product
from random import Random
import unittest

from inverse import from_increments, from_table, peel, price, recover, remaining


class InversionTests(unittest.TestCase):
    def check(self, n, weights):
        k = len(weights)
        full = (1 << n) - 1
        table = [price(weights, s) for s in range(full+1)]
        self.assertEqual(from_table(n, table), weights)
        self.assertEqual(peel(n, table.__getitem__), weights)
        for known, total in ((False, False), (True, False), (False, True)):
            asked = []

            def oracle(mask):
                asked.append(mask)
                return table[mask]

            est = recover(n, oracle, max_terms=k if known else None, read_total=total)
            self.assertEqual(est, weights)
            self.assertEqual(len(set(asked)), len(asked))
            width = k if known or total else k+1
            self.assertLessEqual(len(asked), n * width + int(total))
            for s in asked:
                if not total or s != full:
                    self.assertLessEqual(s.bit_count(), width.bit_length())

    def test_exhaustive_three(self):
        for coeff in product((0, 1, 2), repeat=7):
            self.check(3, {s: w for s, w in enumerate(coeff, 1) if w})

    def test_sparse(self):
        rng = Random(43)
        for _ in range(120):
            n = rng.randint(1, 9)
            weights = {rng.randrange(1, 1 << n): rng.randint(1, 10**40)
                       for _ in range(rng.randrange(13))}
            self.check(n, weights)
        big = {(1 << 63) + (1 << i): (1 << 101)+i for i in range(7)}
        self.assertEqual(recover(64, lambda a: price(big, a)), big)
        self.assertEqual(peel(64, lambda a: price(big, a)), big)

    def test_observation_graph(self):
        w = {1: 2, 5: 4, 6: 1, 7: 3}
        # A spanning tree of single additions. Reverse traversal is necessary.
        edges = [(0, 1), (1, 2), (2, 1), (1, 4), (4, 1), (5, 2), (6, 1)]
        experiments = [(a, b, price(w, a | b) - price(w, a)) for a, b in edges]
        self.assertEqual(from_increments(3, experiments), w)
        with self.assertRaisesRegex(ValueError, "components"):
            from_increments(3, experiments[:-1])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            from_increments(3, experiments + [(0, 3, 100)])
        # Rank of a two-dimensional uniform matroid, submodular but not coverage.
        with self.assertRaisesRegex(ValueError, "negative"):
            from_table(3, [min(2, s.bit_count()) for s in range(8)])
        with self.assertRaises(ValueError):
            recover(2, lambda mask: 1.0)

    def test_identical_pairs(self):
        private = [1, 2, 4, 8, 16]
        a = Counter(private + [7, 25, 10, 20])
        b = Counter(private + [11, 21, 6, 24])
        for s in range(32):
            if s.bit_count() <= 2:
                self.assertEqual(price(a, s), price(b, s))
        self.assertEqual((price(a, 7), price(b, 7)), (7, 6))

    def test_parity_boundary(self):
        for r in range(1, 7):
            anchor = 1 << (r+1)
            left = {anchor | t: 1 for t in range(anchor) if t.bit_count() % 2 == 0}
            right = {anchor | t: 1 for t in range(anchor) if t.bit_count() % 2}
            self.assertEqual(len(left), 1 << r)
            for s in range(2*anchor):
                if s.bit_count() <= r or s == 2*anchor-1:
                    self.assertEqual(price(left, s), price(right, s))
            self.assertNotEqual(price(left, anchor-1), price(right, anchor-1))

    def test_persistent_library(self):
        # Pairs (support, built depth). The first two support masks coincide.
        library = [(3, 1), (3, 3), (4, 0), (7, 1)]

        def incremental(depths):
            return sum(max(0, 2**max(d for i, d in enumerate(depths) if b & (1 << i))
                           - 2**h) for b, h in library)

        rows = remaining(3, incremental, 6)
        for j, row in enumerate(rows, 1):
            self.assertEqual(row, Counter(b for b, h in library if h < j))
        target = (2, 0, 4)
        after = [(b, max([h] + [d for i, d in enumerate(target) if b & (1 << i)]))
                 for b, h in library]
        for j, row in enumerate(rows, 1):
            active = sum(1 << i for i, d in enumerate(target) if d >= j)
            self.assertEqual({b: w for b, w in row.items() if not b & active},
                             Counter(b for b, h in after if h < j))


if __name__ == "__main__":
    unittest.main()
