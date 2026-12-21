"""Independent enumeration over actual positive deliveries, not optimizer windows."""
from itertools import product
import unittest

from cerebellum import invoke
from .envelope import envelope
from .envelope_study import replay


def lengths(tokens, k):
    if not tokens:
        return {0}
    return {n+1 for step in range(1, min(tokens, k)+1) for n in lengths(tokens-step, k)}


def clock(steps, table):
    return sum(table[sum(n >= t for n in steps)-1] for t in range(1, max(steps)+1))


class EnvelopeTest(unittest.TestCase):
    def test_brute(self):
        arms = (([3, 1, 6], [1, 5, 2]), ([5, 5, 5], [5, 5, 5]), ([0, 3, 1], [4, 1, 1]))
        for tokens in product((1, 2, 3, 4), repeat=3):
            for k in (1, 2, 4):
                paths = list(product(*(lengths(r, k) for r in tokens)))
                for g, c in arms:
                    for mode in ("shared_steps", "independent"):
                        result = envelope(list(tokens), k, g, c, mode, -2)
                        times = [clock(p, c)-clock(q, g)-2 for p in paths
                                 for q in (paths if mode == "independent" else [p])]
                        for side, value in (("minimum", min(times)), ("maximum", max(times))):
                            witness = result[side]
                            p, q = tuple(witness["candidate_steps"]), tuple(witness["reference_steps"])
                            self.assertIn(p, paths)
                            self.assertIn(q, paths)
                            if mode == "shared_steps":
                                self.assertEqual(p, q)
                            self.assertEqual(witness["delta_ns"], value)
                            self.assertEqual(clock(p, c)-clock(q, g)-2, value)
                        self.assertLessEqual(result["windows"], 2*len(tokens))
                        self.assertFalse(result["can_dispatch"] or result["can_prune"])

    def test_one_slow_width(self):
        for tokens in product((1, 2, 4), repeat=3):
            for k in (1, 2, 4):
                paths = list(product(*(lengths(r, k) for r in tokens)))
                for j in range(1, 4):
                    base = [4]*3
                    alt = [2, 4, 1]
                    alt[j-1] = 7
                    r = envelope(list(tokens), k, base, alt, "shared_steps", 101)
                    report = r["single_slow_width_excluding_setup"]
                    minimum = report["rounds_required_for_tie_or_loss"]
                    exposures = []
                    for p in paths:
                        sizes = sorted(p, reverse=True)+[0]
                        count = sizes[j-1]-sizes[j]
                        exposures.append(count)
                        delta = clock(p, alt)-clock(p, base)
                        self.assertLessEqual(delta, 3*count-report["guaranteed_saving_outside_width_ns"])
                        if delta >= 0:
                            self.assertGreaterEqual(count, minimum)
                    self.assertEqual(report["max_rounds"], max(exposures))
                    if report["threshold_witness"] is not None:
                        p = tuple(report["threshold_witness"])
                        self.assertIn(p, paths)
                        self.assertGreaterEqual(clock(p, alt), clock(p, base))
                        sizes = sorted(p, reverse=True)+[0]
                        self.assertEqual(sizes[j-1]-sizes[j], minimum)

    def test_shared_is_a_real_assumption(self):
        args = dict(remaining=[8, 16], max_chunk=2, reference_ns=[10, 20], candidate_ns=[11, 16])
        independent = invoke("rkf_tail_envelope", args)
        paired = invoke("rkf_tail_envelope", dict(args, coupling="shared_steps"))
        for r, limits in ((independent, (-132, 96)), (paired, (-32, -4))):
            self.assertEqual((r["minimum"]["delta_ns"], r["maximum"]["delta_ns"]), limits)
        self.assertTrue(paired["guaranteed_strict_win_in_model"])
        self.assertFalse(independent["guaranteed_strict_win_in_model"])
        self.assertIsNone(independent["guaranteed_strict_win_from_repetitions"])
        for extra, n in ((-1, 1), (3, 1), (4, 2), (5, 2), (8, 3)):
            r = envelope(**args, coupling="shared_steps", setup_delta_ns=extra)
            self.assertEqual(r["guaranteed_strict_win_from_repetitions"], n)
            self.assertEqual(r["max_setup_delta_ns_for_strict_win"], 3)
            self.assertEqual(r["guaranteed_strict_win_in_model"], extra < 4)
        tied = envelope([1], 1, [5], [5])
        self.assertTrue(tied["strict_win_impossible_in_model"])
        self.assertFalse(tied["strictly_dominated_in_model"])

    def test_bad_and_large(self):
        for data in (([], 1, [], []), ([1], 0, [1], [2]), ([1], 2, [True], [1]),
                     ([0], 1, [0], [0]), ([3], 1, [], [1]), ([1], 1, [0], [0], "same_prompt")):
            with self.assertRaises(ValueError):
                envelope(*data)
        r = envelope([10**15]*256, 1024, [1]*256, [2]*256, "shared_steps")
        self.assertEqual(r["windows"], 2)
        self.assertEqual(r["maximum"]["delta_ns"], 10**15)

    def test_archive(self):
        data = replay()
        self.assertFalse(data["physical_cost_guarantee"])
        self.assertEqual(len(data["cases"]), 4)
        for key, direction in (("r1", 1), ("r2", -1)):
            pair = data["contrasts_by_round"][key]
            self.assertFalse(pair["causal"])
            self.assertGreater(direction*pair["observed_tail_delta_ns"], 0)
            for method in pair["fixed_trajectory"].values():
                price = method["price_delta_on_fixed_trajectory_ns"]
                activity = method["trajectory_delta_at_fixed_prices_ns"]
                self.assertLess(price, 0)
                self.assertGreater(direction*activity, 0)
                self.assertEqual(price+activity+pair["residual_delta_ns"], pair["observed_tail_delta_ns"])
        for r in data["cases"].values():
            low, high = r["shared_steps_delta_range_ns"]
            self.assertLess(low, 0)
            self.assertGreater(high, 0)
            slow = r["single_slow_width"]
            self.assertIsNotNone(slow["threshold_witness"])
            self.assertEqual(slow["width"], 4)
            self.assertLess(r["observed_slow_rounds"], slow["rounds_required_for_tie_or_loss"])
            self.assertLess(r["conditional_upper_ns"], 0)
        self.assertEqual([(r["observed_slow_rounds"], r["single_slow_width"]["rounds_required_for_tie_or_loss"])
                          for r in data["cases"].values()], [(39, 126), (6, 192), (26, 138), (53, 146)])
        self.assertEqual(data["cases"]["b2/r1"]["shared_steps_delta_range_ns"], [-2885484340, 188231850])
