import json
from pathlib import Path
import unittest

from .replay import replay_case


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.seeds = {"screen": 1009, "confirm": [3011, 5011]}
        self.case = {
            "rows": 1,
            "status": "measured_device",
            "timing": "synthetic test fixture",
            "recipe": {"outputs": ["y0"]},
            "baseline": "vendor",
            "scheduled_plans": ["4", "2/4"],
            "trials": {
                str(seed): {
                    "vendor": {"samples_us": [10.0] * 31, "max_abs_error": {"y0": 0.0}},
                    "4": {"samples_us": [7.0] * 31, "max_abs_error": {"y0": 1e-7}},
                }
                for seed in [1009, 3011, 5011]
            },
        }

    def test_two_independent_confirmations(self):
        decision = replay_case(self.case, self.seeds)
        self.assertTrue(decision["promoted"])
        self.assertEqual(decision["selected"], "4")

        self.case["trials"]["5011"].pop("4")
        decision = replay_case(self.case, self.seeds)
        self.assertTrue(decision["awaiting_confirmation"])
        self.assertEqual(decision["selected"], "vendor")

    def test_p95_slowdown_keeps_baseline(self):
        self.case["trials"]["5011"]["4"]["samples_us"][-3:] = [15.0] * 3
        decision = replay_case(self.case, self.seeds)
        self.assertFalse(decision["promoted"])
        self.assertEqual(decision["selected"], "vendor")

    def test_invalid_seed_or_sample_is_rejected(self):
        with self.assertRaises(ValueError):
            replay_case(self.case, {"screen": 1009, "confirm": [3011, 1009]})
        self.case["trials"]["3011"]["4"]["samples_us"][0] = float("nan")
        with self.assertRaises(ValueError):
            replay_case(self.case, self.seeds)

    def test_archive_decisions_and_four_plan_screen(self):
        missed = 0
        attempted = 0
        for filename in ("stream-graph-rmsnorm.json", "stream-graph-loop.json"):
            path = Path(__file__).with_name("evidence") / filename
            record = json.loads(path.read_text(encoding="utf-8"))
            for case in record["cases"]:
                full = replay_case(case, record["seed_roles"])
                short = replay_case(case, record["seed_roles"], budget=4)
                self.assertEqual(full["selected"], case["selected"])
                self.assertEqual(short["selected"], full["selected"])
                attempted += short["attempted_generated"]
                missed += short["best_generated"] != full["best_generated"]
        self.assertEqual(attempted, 24)
        self.assertEqual(missed, 3)
