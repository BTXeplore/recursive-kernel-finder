"""Synthetic receipts, including adversarial failures of the trial checker."""

from copy import deepcopy
from itertools import permutations
import json
import unittest

from .trial import ARMS, analyze, freeze


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.kw = dict(plans={"A": "old", "A+": "amortized", "B": "reuse"},
                       workload=dict(chip="test", runtime="fixture", inputs="held-out batch",
                                     semantics="all consumers", snapshot="empty", requests=2,
                                     reference="a"*64, delivery="b"*64, tokens=[5, 4]),
                       calibration=["probe"], confirmation=["held-out"])

    def run_trial(self, **changes):
        self.lock = freeze(**{**self.kw, **changes})
        self.pinned = self.lock["digest"]
        self.records = []
        spec = self.lock["workload"]
        for order in self.lock["orders"]:
            for arm in order:
                self.records.append(dict(
                    arm=arm, plan=self.lock["plans"][arm], lock=self.pinned,
                    workload=deepcopy(spec), cache_id=str(len(self.records)),
                    reference=spec["reference"], before=spec["reference"],
                    after=spec["reference"], delivered=spec.get("delivery", spec["reference"]),
                    tokens=spec["tokens"][:], prepare_ns={"A": 40, "A+": 30, "B": 20}[arm],
                    hot_ns=[40, 40]))

    def report(self):
        return analyze(self.lock, self.records, expected_digest=self.pinned)

    def test_balanced_frozen_orders_and_replay(self):
        self.run_trial()
        for start in (0, 6):
            self.assertCountEqual(self.lock["orders"][start:start+6],
                                  [list(p) for p in permutations(ARMS)])
        self.assertEqual(self.lock, freeze(**self.kw))
        self.assertNotEqual(self.lock["orders"], freeze(**self.kw, seed=18)["orders"])
        self.kw["plans"]["B"] = "changed"
        self.kw["workload"]["tokens"][0] = 1
        self.assertEqual(self.lock["plans"]["B"], "reuse")
        rpt = self.report()
        self.assertEqual(rpt["arms"]["B"]["total_ns"], [100]*12)
        self.assertEqual(rpt["arms"]["B"]["total_tokens_per_s"], "90000000")
        self.assertEqual(rpt["comparisons"]["B_vs_A+"]["leave_one_out_range"], ["11/10"]*2)
        self.assertEqual(rpt["comparisons"]["B_vs_A"]["total_speedup"], "6/5")
        self.assertEqual(rpt["decision"], "synthetic_only")
        self.assertFalse(rpt["can_dispatch"])
        self.assertEqual(rpt, analyze(json.loads(json.dumps(self.lock)), self.records,
                                      expected_digest=self.pinned))

    def test_same_executable_never_counts_as_a_win(self):
        for old in ("A", "A+"):
            plans = {**self.kw["plans"], "B": self.kw["plans"][old]}
            self.run_trial(plans=plans, source="device")
            rpt = self.report()
            self.assertEqual(rpt["decision"], "indistinguishable")
            self.assertEqual(rpt["comparisons"][f"B_vs_{old}"], dict(status="same_plan", wins=0))

    def test_holdout_and_identity(self):
        for override in (dict(source="online"), dict(seed=True), dict(calibration=[]),
                         dict(confirmation=["probe"]), dict(confirmation=["x", "x"]),
                         dict(plans={"A": "xx", "B": "yy"})):
            with self.assertRaises(ValueError):
                freeze(**{**self.kw, **override})
        for patch in (dict(requests=True), dict(tokens=[5, 0]), dict(unknown=42),
                      dict(snapshot=""), dict(reference="fake"), dict(delivery="")):
            with self.assertRaises(ValueError):
                freeze(**{**self.kw, "workload": {**self.kw["workload"], **patch}})
        self.run_trial()
        self.lock["plans"]["B"] = "picked later"
        self.assertRaises(ValueError, self.report)
        self.run_trial()
        self.lock["orders"][0].reverse()
        self.assertRaises(ValueError, self.report)
        self.run_trial()
        self.pinned = "f"*64
        self.assertRaises(ValueError, self.report)

    def test_complete_isolated_and_verified(self):
        self.run_trial()
        ref = self.records[-1]
        for patch in (dict(cache_id="0"), dict(cache_id=""), dict(arm="other"),
                      dict(plan="wrong"), dict(lock="0"*64), dict(tokens=[5, 5]),
                      dict(before="b"*64), dict(after="b"*64), dict(delivered="a"*64),
                      dict(reference="b"*64), dict(prepare_ns=True), dict(prepare_ns=-1),
                      dict(hot_ns=[1, 1.0]), dict(hot_ns=[1, False]), dict(hot_ns=[4, 0]),
                      dict(hot_ns=[5]), dict(extra=True)):
            self.records[-1] = {**ref, **patch}
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.report()
        for field in ("chip", "runtime", "inputs", "snapshot", "semantics"):
            self.records[-1] = {**ref, "workload": {**ref["workload"], field: "changed"}}
            self.assertRaises(ValueError, self.report)
        self.records.pop()
        self.assertRaises(ValueError, self.report)
        self.records.append(ref)
        self.records[0], self.records[1] = self.records[1], self.records[0]
        self.assertRaises(ValueError, self.report)

    def test_combined_decision_and_tail(self):
        del self.kw["workload"]["delivery"]
        self.run_trial(source="device")
        self.assertEqual(self.report()["decision"], "device_candidate_for_review")
        self.assertFalse(self.report()["can_dispatch"])
        for row in self.records:
            if row["arm"] == "B":
                row["prepare_ns"] = 30  # ties A+ while still beating A
        result = self.report()
        self.assertEqual(result["comparisons"]["B_vs_A+"]["ties"], 12)
        self.assertEqual(result["decision"], "inconclusive")
        for row in self.records:
            if row["arm"] == "B":
                row.update(prepare_ns=0, hot_ns=[42, 42])
        self.assertEqual(self.report()["comparisons"]["B_vs_A"]["wins"], 12)
        self.assertEqual(self.report()["decision"], "inconclusive")

    def test_timing_gate_uses_exact_ratios(self):
        self.run_trial(source="device")
        # One nanosecond near the 1% cutoff vanishes under floating-point rounding.
        for row in self.records:
            total = 100 if row["arm"] == "B" else 101
            row["prepare_ns"] = total * 10**16 - sum(row["hot_ns"])
        self.assertEqual(self.report()["decision"], "device_candidate_for_review")
        for row in self.records:
            if row["arm"] == "B":
                row["prepare_ns"] += 1
        self.assertEqual(self.report()["decision"], "inconclusive")

    def test_minimum_win_count(self):
        self.run_trial(source="device")
        challenger = [r for r in self.records if r["arm"] == "B"]
        challenger[0]["prepare_ns"] = challenger[1]["prepare_ns"] = 30
        self.assertEqual(self.report()["decision"], "device_candidate_for_review")
        challenger[2]["prepare_ns"] = 30
        self.assertEqual(self.report()["decision"], "inconclusive")

    def test_leave_one_out_and_order_catch_aggregate_artifacts(self):
        self.run_trial(source="device")
        # Ten small gains and one larger loss get reversed by a single windfall.
        earlier = [p.index("B") < p.index("A+") for p in self.lock["orders"]]
        windfall = earlier.index(earlier[0], 1)
        for i, row in enumerate(self.records):
            if row["arm"] == "B":
                row["prepare_ns"] = {0: 51, windfall: 0}.get(i//3, 28)
        pair = self.report()["comparisons"]["B_vs_A+"]
        self.assertEqual(pair["wins"], 11)
        self.assertEqual(pair["leave_one_out_range"][0], "1210/1211")
        self.assertEqual(pair["status"], "inconclusive")
        # Deleting one pair now keeps the gain, but one order loses.
        for i, row in enumerate(self.records):
            if row["arm"] == "B":
                row["prepare_ns"] = 85 if i < 3 else 20
        pair = self.report()["comparisons"]["B_vs_A+"]
        self.assertEqual(pair["wins"], 11)
        self.assertEqual(pair["by_order"]["earlier" if earlier[0] else "later"], "132/133")
        self.assertEqual(pair["status"], "inconclusive")
