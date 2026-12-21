"""Integer-grid diagnostics on archived PR 38 pairs and synthetic Work only."""
from fractions import Fraction as Q
from itertools import product
import json
import unittest

from .lattice import assess
from .model import Work
from .reversal import forecast_reversal, global_history


def work(elapsed_us=1, steps=1, drafts=1, accepted=0):
    return vars(Work(32, steps, elapsed_us, drafts, accepted))


def point(base, g, t):
    return assess(base, [dict(baseline=g, candidate=t)])["points"][0]


class LatticeTests(unittest.TestCase):
    def test_old_divisors_and_one_microsecond(self):
        history = global_history()
        base = history[0]["baseline"]
        report = assess(base, history)
        self.assertEqual([(p["elapsed_divisor"], p["step_divisor"]) for p in report["points"]],
                         [(12981, 1080), (84527, 1237), (81026, 1147), (41927, 1263)])
        self.assertEqual((report["rate_points_possible"], report["joint_points_possible"]), (1, 1))
        self.assertTrue(report["rate_scorable"] and report["joint_scorable"])
        self.assertEqual(report["points"][0]["joint_witness"], history[0]["candidate"])
        perturbed = dict(base, elapsed_us=77886001)
        frozen = forecast_reversal(perturbed, history=history)
        report = assess(perturbed, history)
        self.assertEqual([p["index"] for p in report["points"]], list(range(4)))
        self.assertEqual((report["rate_points_possible"], report["joint_points_possible"]), (0, 0))
        self.assertFalse(report["rate_scorable"] or report["joint_scorable"])
        self.assertTrue(frozen["reversal_in_every_scenario"])
        self.assertEqual(frozen, forecast_reversal(perturbed, history=history))

    def test_continuous_pass_does_not_imply_integer_witness(self):
        history = global_history()
        base, old_pair = history[0]["baseline"], history[1:2]
        self.assertEqual(forecast_reversal(base, history=old_pair)["decision"], "all_scenarios_clear")
        report = assess(base, old_pair)
        self.assertEqual(report["points"][0]["elapsed_us"], "6050106594000/84527")
        self.assertFalse(report["rate_scorable"] or report["joint_scorable"])
        self.assertIsNone(report["points"][0]["joint_witness"])

    def test_separate_rate_from_joint(self):
        history = [dict(baseline=work(3, 2), candidate=work(4, 3))]
        base = work(6, 3)
        result = assess(base, history)
        p = result["points"][0]
        self.assertEqual((p["elapsed_us"], p["steps"]), ("8", "9/2"))
        self.assertTrue(result["rate_scorable"])
        self.assertFalse(result["joint_scorable"])
        self.assertEqual(p["joint_blockers"], ["steps_nonintegral"])
        digest = forecast_reversal(base, history=history)["frozen_sha256"]
        scored = forecast_reversal(base, history=history, frozen_sha256=digest, candidate=work(8, 3))
        self.assertTrue(scored["observed"]["in_rate_union"])
        self.assertFalse(scored["observed"]["in_joint_set"])

    def test_minimal_witness_and_acceptance_range(self):
        for n, d in ((0, 1), (7, 1), (7, 3)):
            t = work(drafts=5*d, accepted=5*n)
            p = point(work(), work(), t)
            self.assertEqual(p["joint_witness"], work(drafts=d, accepted=n))
            self.assertEqual(Q(p["acceptance"]), 1 + Q(n, d))
        for g, t in ((work(accepted=1), work()), (work(), work(accepted=7))):
            base = work() if g["accepted"] else work(accepted=1)
            p = point(base, g, t)
            self.assertTrue(p["rate_possible"])
            self.assertEqual(p["joint_blockers"], ["acceptance_out_of_range"])
            self.assertIsNone(p["joint_witness"])

    def test_256_bit_counter_boundary(self):
        limit = 2**256 - 1
        self.assertTrue(point(work(limit, limit), work(), work())["joint_possible"])
        self.assertEqual(point(work(limit), work(), work(2))["rate_blockers"], ["elapsed_us_overflow"])
        p = point(work(steps=limit), work(), work(steps=2))
        self.assertTrue(p["rate_possible"])
        self.assertEqual(p["joint_blockers"], ["steps_overflow"])
        tiny = work(drafts=2**130, accepted=1)
        self.assertEqual(point(tiny, work(), tiny)["joint_blockers"], ["drafts_overflow"])
        huge = work(drafts=2**255, accepted=2**255+1)
        self.assertEqual(point(huge, work(), work(accepted=2))["joint_blockers"], ["accepted_overflow"])
        # Cross-cancellation is required before testing the counter limit.
        self.assertEqual(point(huge, huge, tiny)["joint_witness"], tiny)

    def test_divisibility_and_witness_roundtrip(self):
        g, t = work(6, 10, 3, 2), work(4, 15, 5, 8)
        history = [dict(baseline=g, candidate=t)]
        for duration, steps in product(range(1, 10), range(1, 8)):
            base = work(duration, steps, 4, 7)
            p = point(base, g, t)
            self.assertEqual(p["rate_possible"], duration % 3 == 0)
            self.assertEqual(p["joint_possible"], duration % 3 == steps % 2 == 0)
            if p["joint_possible"]:
                digest = forecast_reversal(base, history=history)["frozen_sha256"]
                scored = forecast_reversal(base, history=history, candidate=p["joint_witness"],
                                           frozen_sha256=digest)
                self.assertTrue(scored["observed"]["in_joint_set"])

    def test_invalid_and_empty_inputs(self):
        pair = dict(baseline=work(), candidate=work())
        for bad in ([{}], {}, [pair]*4097, [dict(pair, extra=True)],
                    [dict(pair, candidate=dict(work(), tokens=2))],
                    [dict(pair, candidate=dict(work(), steps=True))],
                    [dict(pair, baseline=dict(work(), accepted=8))]):
            with self.assertRaises(ValueError):
                assess(work(), bad)
        with self.assertRaises(ValueError):
            assess(work(2**256), [])
        result = assess(work(), [])
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertFalse(result["rate_scorable"] or result["joint_scorable"])
        self.assertIsNone(result["physical_feasibility"])
        self.assertFalse(result["can_prune"] or result["can_dispatch"] or result["authorizes_speed_claim"])
