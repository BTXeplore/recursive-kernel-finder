from itertools import product
import random
import unittest

from .combinatorial_solver import branch_and_bound_pipeline, pipeline_budget_sweep
from .suffix_frontier import SuffixFrontier


def brute(blocks, budget):
    return min((sum(o["cost"] for o in plan) for plan in product(*blocks)
                if sum(o["err"] for o in plan) <= budget), default=None)


class SuffixTest(unittest.TestCase):
    def test_random_small_grids_and_witnesses(self):
        rng = random.Random(1208)
        for i in range(36):
            blocks = [[{"cost": rng.randrange(15), "err": rng.randrange(9), "id": j}
                       for j in range(1 + rng.randrange(4))] for _ in range(1 + i % 5)]
            budgets = range(-1, 8*len(blocks) + 2)
            batch = pipeline_budget_sweep(blocks, budgets)
            self.assertEqual(batch["method"], "table")
            for b, row in zip(budgets, batch["results"], strict=True):
                opt = brute(blocks, b)
                for plan in (row, branch_and_bound_pipeline(blocks, b, tail_stages=min(2, len(blocks)))):
                    if opt is None:
                        self.assertEqual(plan["status"], "infeasible")
                        continue
                    self.assertTrue(plan["proved_optimal"])
                    self.assertEqual(plan["optimal_cost"], opt)
                    self.assertTrue(all(o in opts for o, opts in zip(plan["selected"], blocks, strict=True)))
                    self.assertEqual(sum(o["cost"] for o in plan["selected"]), opt)
                    self.assertEqual(sum(o["err"] for o in plan["selected"]), plan["optimal_err"])
                    self.assertLessEqual(plan["optimal_err"], b)

    def test_unsupported_pareto_point_is_the_only_optimum(self):
        opts = [{"cost": c, "err": e} for c, e in [(0, 6), (5, 4), (6, 0), (5, 4), (9, 9)]]
        table = SuffixFrontier.build([opts], 1, 100)
        self.assertEqual(table.errors, (0, 4, 6))
        self.assertEqual(table.best(4)[:2], (5, 4))
        self.assertIsNone(table.best(-1))

    def test_cannot_use_partial_table_as_global_optimality_certificate(self):
        blocks = [[{"cost": c, "err": 2-c} for c in range(3)]] * 4
        table = SuffixFrontier.build(blocks, 4, 3)
        self.assertEqual((table.stages, table.pairs_scored), (1, 3))
        rows = pipeline_budget_sweep(blocks, [3, 4, 8], pair_budget=3, max_expansions=0)
        self.assertEqual(rows["method"], "bounded_search")
        self.assertTrue(all(x["status"] == "feasible_budget_cap" and not x["proved_optimal"] for x in rows["results"]))
        for k in (0, 1, 4):
            row = branch_and_bound_pipeline(blocks, 3, tail_stages=k, tail_pair_budget=3)
            self.assertEqual(row["optimal_cost"], brute(blocks, 3))

    def test_budget_zero_empty_and_noninteger_controls(self):
        self.assertEqual(SuffixFrontier.build([], 0, 0).best(0), (0, 0, ()))
        self.assertEqual(SuffixFrontier.build([[]], 1, 1).points, ())
        self.assertEqual(pipeline_budget_sweep([[{"cost": 0, "err": 0}]], [])["results"], [])
        with self.assertRaises(ValueError):
            pipeline_budget_sweep([[]], [0])
        for score in (2.5, -1):
            with self.assertRaises(ValueError):
                SuffixFrontier.build([[{"cost": score, "err": 0}]], 1, 1)

    def test_symbolic_intervals_match_cartesian_product(self):
        blocks = [[{"cost": 9, "err": 1}, {"cost": 0, "err": 6}],
                  [{"cost": 8, "err": 0}, {"cost": 2, "err": 4}]]
        f = SuffixFrontier.build(blocks, 2, 100)
        for b, db, c, dc in product((-5, 2, 18), (-3, 0, 1, 7), (-9, 5, 17), (-3, 0, 1, 8)):
            cells = f.compare_affine(b, db, c, dc)
            self.assertEqual(cells[0][0], 0)
            self.assertIsNone(cells[-1][1])
            self.assertTrue(all(a[1] == z[0] and a[2] != z[2] for a, z in zip(cells, cells[1:])))
            for t in [*range(25), 2**100]:
                opt = brute(blocks, b+t*db)
                target = c+t*dc
                expected = "infeasible" if opt is None else ("gt" if opt > target else "lt" if opt < target else "eq")
                actual, = [s for lo, hi, s in cells if lo <= t and (hi is None or t < hi)]
                self.assertEqual(actual, expected)

    def test_exact_large_crossing(self):
        t = 2**60 + 19
        table = SuffixFrontier.build([[{"cost": t, "err": 0}]], 1, 1)
        self.assertEqual(table.compare_affine(0, 0, 0, 1), [(0, t, "gt"), (t, t+1, "eq"), (t+1, None, "lt")])
        self.assertEqual(table.compare_affine(0, 0, 2*t, -1), [(0, t, "lt"), (t, t+1, "eq"), (t+1, None, "gt")])


if __name__ == "__main__":
    unittest.main()
