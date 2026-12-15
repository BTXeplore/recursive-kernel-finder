"""Offline checks for the calibrated layer and its held-out requests."""
from copy import deepcopy
from fractions import Fraction
import json
import unittest

from cerebellum.agent import invoke
from .audit import BASE, SERVICE, FROZEN, calibration, digest, replay, review
from .layer import BLOCKS, DEPS, candidates, select


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((BASE/"measurements.json").read_bytes())
        cls.records = cls.data["calibration"]
        cls.rows = cls.records[3:-1]
        cls.events = cls.data["events"]
        ref = json.loads((SERVICE/"joint1214.json").read_bytes())["events"][1]
        trace = json.loads((SERVICE/"traces1214.json").read_bytes())[ref["reference"]]
        cls.args = (trace, ref["consumers"], cls.records[0], calibration(cls.records)["predicted_savings_ns"])

    def test_agent(self):
        payload = dict(deps=[[], [0], [0], [1, 2]], outputs=[3], barriers=[0])
        result = invoke("rkf_discover_boundaries", payload)
        self.assertIsNone(result["additive_optimum"])
        self.assertFalse(result["can_dispatch"])
        self.assertNotIn([1, 2], [b["nodes"] for b in result["regions"]])
        self.assertEqual(result["regions"][-1], {"nodes": [1, 2, 3], "inputs": [0], "exports": [3]})
        payload["costs"] = [None]*(len(result["regions"])-1)+[7]
        self.assertEqual(invoke("rkf_discover_boundaries", payload)["additive_optimum"],
                         dict(cost=7, count=1, steps=[[0], [1, 2, 3]]))

    def test_trial_coverage(self):
        self.assertEqual(len(BLOCKS), 36)
        self.assertEqual(len(candidates()), 270)
        self.assertEqual(digest(select(self.rows)), FROZEN)
        for corrupt in (self.rows[:-1], self.rows[::-1], self.rows+self.rows[:1]):
            self.assertRaises(ValueError, select, corrupt)
        for value in (True, 0, -8, 17.5):
            changed = deepcopy(self.rows)
            changed[0]["samples"][0][0] = value
            self.assertRaises(ValueError, select, changed)
        disabled = deepcopy(self.rows)
        disabled[83]["matched"] = False
        self.assertRaises(ValueError, select, disabled)
        disabled[83]["samples"] = []
        self.assertNotIn(83, select(disabled)["ids"])

    def test_no_fixed_plan(self):
        # Any capture or multi-node block is expensive in this hypothetical device.
        altered = deepcopy(self.rows)
        for row, spec in zip(altered, candidates(), strict=True):
            cost = 100 if spec["capture"] or len(spec["nodes"]) != 1 else 1
            row["samples"] = [[cost]*9 for _ in range(2)]
        optimum = select(altered)
        self.assertEqual(len(optimum["steps"]), len(DEPS))
        self.assertTrue(all(not c["capture"] for c in optimum["selected"]))
        self.assertNotEqual(digest(optimum), FROZEN)

    def test_independent_audit(self):
        r = calibration(self.records)
        self.assertEqual(r["per_layer_ids"], [[5, 83, 269]]*2)
        self.assertEqual(r["ordered_search"]["orders"], 2232)
        self.assertEqual(r["ordered_search"]["partitions"], 144)
        self.assertEqual(r["ordered_search"]["orders_with_variants"], 4220928)
        self.assertEqual(r["ordered_search"]["gap_ns"], "9340/3")
        self.assertIn([5, 6, 7], r["restricted"])
        self.assertNotIn([5, 6, 7], r["plan"]["steps"])
        self.assertFalse(r["predicted_bound"])

    def test_incomplete_or_changed(self):
        for field, changes in (("frozen", {"frozen": "0"*64}), ("phase", {"layers": 40}),
                               ("distinct", {"distinct": 1}), ("graphs", {"graphs": 1}),
                               ("pair", {"order": "BA"}), ("ready", {"warmups": 0}),
                               ("closed", {"reads": 259}), ("completed", {"released": 39})):
            bad = deepcopy(self.events)
            next(r for r in bad if field in r).update(changes)
            self.assertRaises(ValueError, review, bad, *self.args)
        for change in (dict(first_ns=1), dict(wall_ns=1), dict(replays=200), dict(tokens=[1])):
            bad = deepcopy(self.events)
            next(r for r in bad if "pair" in r)["results"]["B"].update(change)
            self.assertRaises(ValueError, review, bad, *self.args)
        self.assertRaises(ValueError, review, self.events[:-1], *self.args)
        self.assertRaises(ValueError, review, self.events+[{}], *self.args)

    def test_replay(self):
        r = replay()
        self.assertFalse(r["authorizes_speed_claim"])
        self.assertFalse(r["can_dispatch"])
        run = r["holdout"]
        self.assertEqual(run["graphs"], 120+run["distinct_routes"])
        for key, s in run["studies"].items():
            self.assertEqual(s["result"]["requests"], 24)
            self.assertEqual(Fraction(s["saved_ns"])+Fraction(s["residual_ns"]), Fraction(s["estimated_ns"]))
        for case in (r["holdout"], r["repeat"]):
            for primary in ("primary", "system"):
                record = case["studies"][primary]["result"]["entire_request"]
                self.assertEqual(record["wins"], 12)
                self.assertTrue(record["stable_in_sample"])
            self.assertFalse(case["studies"]["noise"]["result"]["entire_request"]["stable_in_sample"])
