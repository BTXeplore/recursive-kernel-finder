import itertools
import random
import unittest

from .experiment import certificate, design, filter_quotes, gap_bound, two_rounds


class ExperimentTests(unittest.TestCase):
    def test_branch_and_resume(self):
        x = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 1]]
        fees = [1, 2, 2]
        p = design(x + [x[0]], fees)
        self.assertEqual((p["states"], p["hypotheses"], p["first"], p["worst_cost"]),
                         (4, 5, [0], 3))
        for i in (0, 1):
            self.assertEqual(design(x, fees, {"0": i})["first"], [1 + i])
        self.assertEqual(design(x, fees, {0: 9})["status"], "model_miss")
        self.assertEqual(design(x, fees, {0: 0, 1: 1})["status"], "identified")
        q = two_rounds(x, fees)
        self.assertEqual((q["adaptive_cost"], q["fixed_cost"]), (3, None))
        self.assertEqual(q["adaptive"], [{"first": 0, "second": {0: 1, 1: 2}}])

    def test_equal_splits_and_expensive_single(self):
        rows = [[a, 7-a, b, 10*a+b] for a, b in itertools.product(range(2), repeat=2)]
        self.assertEqual(design(rows, [1, 2, 1, 10])["first"], [0, 2])
        self.assertEqual(two_rounds(rows, [1, 2, 1, 10])["fixed_cost"], 2)
        self.assertEqual(two_rounds([[4], [4]], [1])["adaptive_cost"], 0)
        self.assertEqual(two_rounds([[1], [2]], [5])["fixed_cost"], 5)

    def test_exhaustive_two_step_reference(self):
        rng = random.Random(19)
        for _ in range(140):
            m = rng.randint(1, 7)
            x = sorted(set(tuple(rng.randrange(3)*100 for _ in range(m))
                           for _ in range(rng.randint(2, 13))))
            fees = [rng.randint(1, 9) for _ in range(m)]
            p = two_rounds(x, fees)
            fixed = []
            adaptive = []
            for i in range(m):
                cells = [[r for r in x if r[i] == a] for a in {r[i] for r in x}]
                options = [{j for j in range(m) if len({r[j] for r in c}) == len(c)}
                           for c in cells if len(c) > 1]
                if not options:
                    fixed.append(fees[i])
                    adaptive.append(fees[i])
                elif all(options):
                    fixed.extend(fees[i] + fees[j] for j in set.intersection(*options))
                    adaptive.append(fees[i] + max(min(fees[j] for j in s) for s in options))
            self.assertEqual(p["fixed_cost"], min(fixed, default=None) if len(x)>1 else 0)
            self.assertEqual(p["adaptive_cost"], min(adaptive, default=None) if len(x)>1 else 0)
            for rule in p["adaptive"]:
                def signature(r):
                    a = r[rule["first"]]
                    return a, r[rule["second"][a]] if a in rule["second"] else None
                self.assertEqual(len(set(map(signature, x))), len(x))

    def test_price_gaps_are_one_sided_and_within_batch(self):
        x = [[0, 0, 1], [0, 1, 1]]
        self.assertEqual(filter_quotes(x, [[1, 2, None], [90, 90, 90]], 1)["survivors"], [0, 1])
        self.assertEqual(filter_quotes(x, [[1, 3, 3]], 1)["survivors"], [1])
        self.assertEqual(filter_quotes(x, [[1, 3, 5]], 1)["status"], "model_miss")

    def test_certificate_keeps_refinements(self):
        x = [[0, 0, 1, 2], [1, 2, 3, 4], [1, 1, 1, 2], [1, 2, 3, 3]]
        c = certificate(x, 0)
        self.assertEqual(c["unavoidable"], [0, 1])
        self.assertEqual(c["comparisons"], [(0, 2), (2, 3)])

    def test_all_binary_splits(self):
        rng = random.Random(31)
        self.assertEqual(gap_bound([[1, 1]])["worst"], None)
        for width in range(2, 9):
            x = [[rng.randrange(8) for _ in range(width)] for _ in range(32)]
            p = gap_bound(x)
            def count(high):
                prices = [9 if i in high else 5 for i in range(width)]
                return len(filter_quotes(x, [prices], 3)["survivors"])
            choices = [count([i for i in range(width) if mask >> i & 1])
                       for mask in range(2, 1 << width, 2)]
            self.assertEqual(count(p["witness"]), max(choices))
            self.assertEqual(p["worst"], max(choices))

    def test_validation(self):
        for bad in ([], [[1], []], [[True]], [[1.5]]):
            with self.assertRaises(ValueError):
                design(bad)
        with self.assertRaises(ValueError):
            design([[1]], [0])
        with self.assertRaises(ValueError):
            design([[1]], observed={"1": 1})
        with self.assertRaises(ValueError):
            filter_quotes([[1]], [[-1]], 1)
