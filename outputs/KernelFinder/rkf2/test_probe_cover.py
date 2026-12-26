"""Offline checks including a direct observation-space oracle on tiny tables."""
from itertools import combinations, product
import json
from random import Random
import unittest

if __package__:
    from .probe_cover import MAX_PROBES, MAX_ROWS, infer, solve, verify
else:
    from probe_cover import MAX_PROBES, MAX_ROWS, infer, solve, verify


def by_observations(centers, gaps, costs, errors, tau):
    # Integer endpoints ensure any real overlap also admits integer readings.
    # Subtract the first reading to enumerate observations up to common shift.
    def safe(subset):
        actions = {}
        for row, gap in zip(centers, gaps):
            legal = {a for a, loss in (("A", gap), ("B", -gap)) if loss <= tau}
            ranges = [range(row[p] - errors[p], row[p] + errors[p] + 1) for p in subset]
            for readings in product(*ranges):
                key = tuple(x - readings[0] for x in readings)
                actions.setdefault(key, {"A", "B"}).intersection_update(legal)
                if not actions[key]:
                    return False
        return True

    return min(((sum(costs[p] for p in s), len(s), list(s))
                for k in range(len(costs) + 1)
                for s in combinations(range(len(costs)), k) if safe(s)), default=None)


class Tests(unittest.TestCase):
    def check(self, *args):
        cert = json.loads(json.dumps(solve(*args)))
        self.assertTrue(verify(*args, cert))
        self.assertIs(cert["dispatch"], False)
        return cert

    def test_closed_bands_unequal_errors(self):
        centers = [[0, 6], [0, 0]]
        args = centers, [-2, 2], [1, 5], [1, 2], 1
        cert = self.check(*args)
        self.assertEqual(cert["status"], "infeasible")
        self.assertIsNone(cert["cost"])
        self.assertEqual(cert["obstruction"]["shift_b_minus_a"], [2, 2])
        result = infer(centers, [-2, 2], [1, 2], 1, [0, 1], [1, 4])
        self.assertEqual(result["status"], "conflict")
        self.assertEqual(result["shift_intervals"], [[0, 0], [2, 2]])
        self.assertEqual(result["allowed"], [])
        centers[0][1] += 1
        self.assertFalse(verify(*args, cert))
        cert = self.check(*args)
        self.assertEqual(cert["selected"], [0, 1])
        self.assertEqual(cert["witnesses"][0]["margin"], 1)
        for shift in (-10**40, 0, 10**40):
            for i, action in enumerate(("A", "B")):
                for e, f in product(range(-1, 2), range(-2, 3)):
                    y = [centers[i][1] + shift + f, shift + e]
                    r = infer(centers, [-2, 2], [1, 2], 1, [1, 0], y)
                    self.assertEqual(r["possible_rows"], [i])
                    self.assertEqual(r["allowed"], [action])
                    self.assertIs(r["dispatch"], False)
        miss = infer(centers, [-2, 2], [1, 2], 1, [0, 1], [1, 30])
        self.assertEqual((miss["status"], miss["allowed"]), ("unknown", []))

    def test_empty_singleton_and_tolerance(self):
        for table, costs in (([[], []], []), ([[10], [100]], [0])):
            cert = self.check(table, [-1, 1], costs, costs, 0)
            self.assertEqual(cert["status"], "infeasible")
        cert = self.check([[1], [0]], [-2, 2], [5], [3], 2)
        self.assertEqual((cert["conflicts"], cert["cost"], cert["selected"]), (0, 0, []))
        result = infer([[], []], [-2, 2], [], 2, [], [])
        self.assertEqual(result["allowed"], ["A", "B"])
        self.assertEqual(result["shift_intervals"], [[None, None], [None, None]])
        self.assertEqual(infer([[], []], [-3, 2], [], 2, [], [])["allowed"], ["A"])

    def test_weighted_and_nonminimum_certificate(self):
        # Each cheap pair misses one row. An expensive pair covers all three.
        table = [[0, 2, 0, 4], [0, 0, 2, 4], [2, 0, 0, 4], [0] * 4]
        args = table, [-1, -1, -1, 1], [1, 1, 1, 5], [0] * 4, 0
        cert = self.check(*args)
        self.assertEqual((cert["selected"], cert["cost"]), ([0, 1, 2], 3))
        expensive = self.check(table, args[1], [1, 1, 1, 0], args[3], 0)
        self.assertEqual(expensive["selected"], [0, 3])
        expensive["cost"] = 6
        self.assertFalse(verify(*args, expensive))
        for bad in (dict(cert, dispatch=True), dict(cert, selected=[False, 1, 2]),
                    dict(cert, witnesses=[]), dict(cert, cost=3.0), dict(cert, extra=0)):
            self.assertFalse(verify(*args, bad))
        cert["witnesses"][0]["margin"] += 1
        self.assertFalse(verify(*args, cert))

    def test_random_tables_against_observation_enumeration(self):
        rng = Random(137)
        for _ in range(80):
            n = rng.randrange(6)
            args = ([[rng.randrange(7) for _ in range(n)] for _ in range(4)],
                    [-3, 3, rng.randrange(-3, 4), rng.randrange(-3, 4)],
                    [rng.randrange(5) for _ in range(n)],
                    [rng.randrange(2) for _ in range(n)], rng.randrange(4))
            expected = by_observations(*args)
            cert = self.check(*args)
            actual = None if cert["status"] == "infeasible" else (
                cert["cost"], len(cert["selected"]), cert["selected"])
            self.assertEqual(actual, expected, args)

    def test_limits_and_malformed(self):
        width = MAX_PROBES + 1
        for bad in (([], [], [], [], 0), ([[1], []], [-1, 1], [2], [0], 0),
                    ([[1]], [True], [2], [0], 0), ([[1]], [1], [-1], [0], 0),
                    ([[1]], [1], [0], [-1], 0), ([[1]], [1], [0], [0], False),
                    ([[1.0]], [1], [1], [0], 0), ([[1]], [1], [1], [], 0),
                    ([[0] * width], [1], [1] * width, [0] * width, 0),
                    ([[]] * (MAX_ROWS + 1), [1] * (MAX_ROWS + 1), [], [], 0)):
            with self.assertRaises(ValueError):
                solve(*bad)
            self.assertFalse(verify(*bad, {}))
        for indices, readings in (([0, 0], [1, 1]), ([2], [0]), ([0], []), ([0], [True])):
            with self.assertRaises(ValueError):
                infer([[1, 2]], [0], [0, 0], 0, indices, readings)


if __name__ == "__main__":
    unittest.main()
