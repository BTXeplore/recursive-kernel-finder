"""Independent group enumeration, construction checks and scope regressions."""
from itertools import product
from random import Random
import unittest

from .block_price import _socle, price


def elements(rows, modulus):
    s = {tuple([0]*len(rows[0]))}
    for row in rows:
        s = {tuple((x+k*y) % modulus for x, y in zip(u, row))
             for u in s for k in range(modulus)}
    return s


class TestBlockPrice(unittest.TestCase):
    def test_directions(self):
        base = [[[1, 0]]*31, [[0, 1]]*31]
        for bits in (None, 1, 32):
            self.assertEqual(price(base, bits)["lower"], 124)
            for x, y in product(range(-3, 4), repeat=2):
                self.assertEqual(price([[[x, y]]*31], bits)["upper"], 93)
        inputs = [[[1, 0], [1, 2]], [[3, 1], [2, 4]]]
        self.assertEqual(price(inputs)["upper"], 7)
        self.assertEqual(price(inputs, 1)["lower"], 7)

    def test_valuation(self):
        self.assertEqual(price([[[2, 0]], [[0, 2]]], 2)["lower"], 4)
        r = price([[[2, 0], [2, 0]], [[0, 2], [0, 2]]], 2)
        self.assertTrue(r["exact"])
        self.assertEqual((r["lower"], r["upper"]), (8, 8))
        self.assertEqual(price([[[1, 0]], [[1, 1 << 31]]], 32)["use_four_in_construction"], [0])
        self.assertEqual(price([[[1, 0]], [[1, 1 << 31]]], 31)["upper"], 3)

    def test_saturated_projection(self):
        # The third projection is full even though dependent on the first two.
        data = [[[2, 0], [0, 0], [2, 0]], [[0, 2], [0, 0], [0, 2]],
                [[0, 0], [2, 0], [2, 0]], [[0, 0], [0, 2], [0, 2]]]
        r = price(data, 2)
        self.assertEqual(r["use_four_in_construction"], [0, 1, 2])
        self.assertEqual((r["lower"], r["upper"]), (12, 12))

    def test_socle_enumeration_and_lines(self):
        rng = Random(735)
        for _ in range(200):
            bits = rng.randint(1, 3)
            m = 1 << bits
            rows = [[rng.randrange(-9, 9) for i in range(4)] for j in range(3)]
            actual = _socle(rows, bits)
            expected = {tuple(2*x//m for x in r) for r in elements(rows, m)
                        if all(2*x % m == 0 for x in r)}
            self.assertEqual(expected, elements(actual or [[0]*4], 2))
            self.assertEqual(len(expected), 1 << len(actual))
            coords = [[r[:2], r[2:]] for r in rows]
            r = price(coords, bits)
            for line, pairs in zip(r["three_term_lines"], zip(*coords)):
                possible = any(all((a*y-b*x) % m == 0 for x, y in pairs)
                               for a, b in product(range(m), repeat=2) if (a|b) & 1)
                self.assertEqual(line is not None, possible)
                if line:
                    a, b = line
                    self.assertTrue((a|b) & 1)
                    self.assertTrue(all((a*y-b*x) % m == 0 for x, y in pairs))

    def test_shift_and_lifted_flattening(self):
        coupled = [[[1, 0]]*8, [[0, 1]]*8]
        self.assertEqual(price(coupled, 32, 15)["lower"], 32)
        self.assertEqual(price(coupled, 32, 16)["lower"], 25)
        self.assertFalse(price(coupled, 32, 16)["exact"])
        self.assertEqual(price(coupled, 32, 32)["lower"], 18)
        # Single block exposes four independent outputs even with a large shift.
        self.assertEqual(price([[[4, 0]], [[0, 2]]], 3, 400)["lower"], 4)
        two = [[[2, 0], [32, 0]], [[0, 16], [0, 4]]]
        self.assertEqual(price(two, 32, 11)["lower"], 8)
        self.assertEqual(price(two, 32, 12)["lower"], 7)
        self.assertEqual(price(two, 32, 11)["second_exponents"], [4, 5])

    def test_bad(self):
        for inp in (None, [], [[]], [[[1, 1]], []], [[[1, 2, 3]]], [[[True, 0]]]):
            with self.assertRaises(ValueError):
                price(inp)
        for bits in (False, 0, 65):
            with self.assertRaises(ValueError):
                price([[[1, 2]]], bits)
        for bits, shift in [(None, 1), (4, -1), (4, True)]:
            with self.assertRaises(ValueError):
                price([[[0, 0]]], bits, shift)

    def test_construct_and_conflict_pairs(self):
        rng = Random(73)
        for bits in (1, 2, 4, 32, 64):
            for _ in range(12):
                inputs = [[[rng.randrange(-8, 8), rng.randrange(-8, 8)] for _ in range(6)]
                          for _ in range(4)]
                inputs[0][0] = [1, -2]
                for i in range(1, 4):
                    inputs[i][0] = [i, -2*i]
                r = price(inputs, bits, construct=True)
                for info in r["conflict_pairs"]:
                    j = info["block"]
                    self.assertEqual(price([[inputs[i][j]] for i in info["outputs"]], bits)["lower"], 4)
                for j, part in enumerate(r["construction"]):
                    targets = [(1, 0, 0, 1), (0, 1, 1, 1)] + [(*row[j], 0, 0) for row in inputs]
                    for target, weights in zip(targets, part["weights"], strict=True):
                        for x, y in product(range(2), repeat=2):
                            val = sum(w*l[x]*v[y] for w, (l, v) in zip(weights, part["factors"]))
                            self.assertEqual((val-target[2*x+y]) % (1 << bits), 0)

    def test_arbitrary_graph(self):
        edges = [(0, 1), (1, 2), (0, 2), (1, 3)]
        data = [[[int(a == i), int(b == i)] for a, b in edges] for i in range(4)]
        for mask in range(1, 16):
            nodes = {i for i in range(4) if mask & (1 << i)}
            extra = sum(a in nodes and b in nodes for a, b in edges)
            self.assertEqual(price([data[i] for i in nodes], 32)["lower"], 12+extra)

    def test_exact_reuse(self):
        # First two demand distinct full directions. A shared short prefix
        # does not require a third. The last row demands another class.
        data = [[[1, 0]], [[1, 2]], [[2, 0]], [[0, 1]]]
        r = price(data, 2)["shared_input_cache"]
        self.assertEqual(r, dict(independent_recompute=12, directions_per_block=[3],
                                 identical_products_only=9, linear_reuse=4))
        self.assertEqual(price([[[0, 0]]], 2)["shared_input_cache"]["identical_products_only"], 3)
        self.assertIsNone(price(data, 2, 1)["shared_input_cache"])
        self.assertIsNone(price(data)["shared_input_cache"])

    def test_all_conflicts_and_provenance(self):
        data = [[[1, 0]], [[1, 2]], [[2, 0]], [[0, 1]]]
        cache = price(data, 2, details=True)["shared_input_cache"]
        self.assertEqual([r["outputs"] for r in cache["conflicts"]],
                         [[0, 1], [0, 3], [1, 3], [2, 3]])
        self.assertEqual(cache["directions"][2][0], (1, 1, 0))
        r = price([[[1, 0]], [[0, 1]]], 32, shift=32, construct=True)
        self.assertEqual(r["lower_bounds"], {"output_flattening": 4})
        self.assertEqual(r["proof"], "output_flattening")
        self.assertEqual(r["construction_shift"], 0)
        r = price([[[1, 0]]*2, [[0, 1]]*2], 32, shift=1)
        self.assertEqual(r["lower_bounds"], {"finite_precision": 8, "output_flattening": 6})
        self.assertEqual(r["proof"], "finite_precision")
        with self.assertRaises(ValueError):
            price(data*25, 2, details=True)
        with self.assertRaises(ValueError):
            price(data, 2, shift=1, details=True)
