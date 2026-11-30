import unittest

from plan_selection import select


class PlanSelectionTests(unittest.TestCase):
    def record(self, fresh=None):
        trials = lambda values: [{"seed": k, "samples_us": v} for k, v in enumerate(values)]
        full = [[5, 6, 7]]
        split = [[7, 8, 9]]
        if fresh:
            full.append(fresh)
            split.append([10, 10, 10])
        return {"shape": {"row": 4}, "block": 64, "validation": {"seeds": list(range(len(full)))},
                "candidates": {"ab": {"segments": [["a", "b"]], "trials": trials(full)},
                               "a/b": {"segments": [["a"], ["b"]], "trials": trials(split)}},
                "stages": {k: {"reads": ["x"], "writes": ["y"]} for k in ("ab", "a", "b")}}

    def test_confirmation_and_regression(self):
        self.assertEqual(select(self.record([5, 6, 7]))["selected"], "ab")
        reversal = select(self.record([6, 6, 11]))
        self.assertEqual(reversal["selected"], "a/b")
        self.assertEqual([s["symbol"] for s in reversal["launch_order"]], ["a", "b"])

    def test_single_seed(self):
        self.assertEqual(select(self.record())["status"], "awaiting_independent_seed")
