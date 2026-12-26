"""Compare exact trace inference with small independent enumerations."""
from itertools import combinations, product
import random
import unittest

from . import ordered


def complete(rows, t=0):
    if len(rows) == 1:
        return 0
    k = len(rows[0])
    best = k+1
    for j in range(t, k):
        labels = set(r[j] for r in rows)
        if len(labels) > 1:
            best = min(best, 1 + max(complete([r for r in rows if r[j] == a], j+1)
                                     for a in labels))
    return best


class OrderedTests(unittest.TestCase):
    def check_table(self, rows):
        width = len(rows[0])
        def separates(cols):
            return len({tuple(r[j] for j in cols) for r in rows}) == len(rows)
        plan = ordered.fixed(rows)
        self.assertTrue(separates(plan))
        self.assertTrue(all(not separates(p) for size in range(len(plan))
                            for p in combinations(range(width),size)))
        res = ordered.adaptive(rows)
        self.assertEqual(res["worst"], complete(rows))
        self.assertLessEqual(res["worst"], len(plan))
        for i, row in enumerate(rows):
            node, last, n = res["tree"], -1, 0
            while "column" in node:
                j = node["column"]
                self.assertGreater(j, last)
                node, last, n = node["next"][row[j]], j, n+1
            self.assertEqual(node, {"row":i})
            self.assertLessEqual(n, res["worst"])

    def test_small_exhaustive(self):
        table = list(product(range(2),repeat=3))
        for n in range(1,9):
            for rows in combinations(table, n):
                self.check_table(rows)

    def test_random(self):
        rng = random.Random(120)
        for q in (2,3,5):
            for _ in range(8):
                self.check_table(rng.sample(list(product(range(q), repeat=5)), 8))

    def test_irreversible(self):
        rows = [(0,0,0),(0,1,0),(0,0,1),(1,0,1)]
        self.assertEqual(ordered.adaptive(rows)["worst"],3)
        self.assertEqual(ordered.adaptive([r[::-1] for r in rows])["worst"],2)
        self.check_table([()])

    def test_invalid(self):
        for fn in (ordered.adaptive, ordered.fixed):
            for rows in ([], [[1],[1]], [[0],[1,2]], [[1.1]], [[True]]):
                with self.assertRaises(ValueError):
                    fn(rows)

    def test_free_stream(self):
        free = [(0,0),(0,0),(1,0),(1,0)]
        extra = [(0,0),(1,0),(0,0),(0,1)]
        result = ordered.refine(free, extra)
        self.assertEqual(result["fixed"], (0,1))
        self.assertEqual(result["worst"], 1)
        self.assertEqual(result["tree"]["next"][0]["read"], 0)
        self.assertEqual(result["tree"]["next"][1]["next"][0]["read"], 1)
        # When the group is disclosed only after the two opportunities,
        # both extra readings are necessary in the worst case.
        late = ordered.refine([(0,0,x[0]) for x in free],[x+(0,) for x in extra])
        self.assertEqual(late["worst"], 2)
        self.assertEqual(ordered.refine(extra, free)["worst"], 1)
        self.assertEqual(ordered.refine([(0,),(1,)],[(1,),(1,)])["worst"], 0)
        for a,b in [([],[]), (free,extra[:2]), (free,free), (free,[(1,)]*4)]:
            with self.assertRaises(ValueError):
                ordered.refine(a,b)
