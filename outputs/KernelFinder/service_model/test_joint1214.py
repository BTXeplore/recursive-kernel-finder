from copy import deepcopy
from fractions import Fraction
from itertools import combinations
import json
from hashlib import sha256
from pathlib import Path
import unittest

from .joint1214 import AXES, ROUTING, _means, _prediction, replay, review, validate_schedule


class ScheduleTests(unittest.TestCase):
    def test_all_measured_paths(self):
        from cerebellum.agent import invoke
        for a, b in (([20, 5, 3], [21, 4, 1]), ([3, 4, 9], [6, 7, 10]), ([6]*3, [6]*3)):
            result = invoke("rkf_attribute_joint", dict(plain=a, guided=b, calls=7))
            paths = result["paths_ns"]
            self.assertEqual(len(paths), 3)
            self.assertEqual([Fraction(p["bridge"]) for p in paths],
                             [Fraction(x-y, 7) for x, y in zip(a, b)])
            for path in paths+[result["mean_ns"]]:
                self.assertEqual(sum(map(Fraction, path.values())), Fraction(a[0]-b[2], 7))
            self.assertFalse(result["causal"])
        for bad in ([1, 2], [1, 2, True], [1, 0, 3]):
            self.assertRaises(ValueError, invoke, "rkf_attribute_joint", dict(plain=bad, guided=[1]*3))

    def test_every_legal_interleaving(self):
        seen = 0
        for positions in combinations(range(42), 3):
            r, m = iter(ROUTING), iter(AXES)
            plan = [next(r) if i in positions else next(m) for i in range(42)]
            result = validate_schedule(plan)
            self.assertEqual(tuple(result["routing_positions"]), positions)
            self.assertFalse(result["bit_exact_verified"])
            self.assertFalse(result["can_dispatch"])
            seen += 1
        self.assertEqual(seen, 11480)

    def test_reject_reordering(self):
        plan = list(AXES+ROUTING)
        for i in (0, 1, 37, 39, 40):
            changed = plan.copy()
            changed[i:i+2] = reversed(changed[i:i+2])
            self.assertRaises(ValueError, validate_schedule, changed)
        self.assertRaises(ValueError, validate_schedule, plan[1:])
        self.assertRaises(ValueError, validate_schedule, plan+["col"])
        self.assertRaises(ValueError, validate_schedule, plan[:-1]+["unknown"])


class JointStudyTests(unittest.TestCase):
    def setUp(self):
        d = json.loads(Path(__file__).with_name("joint1214.json").read_bytes())
        self.trace = json.loads(Path(__file__).with_name("traces1214.json").read_bytes())[d["events"][1]["reference"]]
        self.events = d["events"]
        self.args = (self.trace, d["programs"], d["boundary_sha256"], d["probe"])

    def test_explicit_release(self):
        directory = Path(__file__).resolve().parents[1] / "ascend" / "joint1214"
        raw = (directory / "sink.py").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(raw.count(b"def sink(c, col_order, row_order):"), 1)
        archived = raw.replace(b"def sink(c, col_order, row_order):",
                               b"def sink(c, col_order=-1, row_order=-1):")
        controls = json.loads(Path(__file__).with_name("joint1214.json").read_bytes())["numeric_controls"]
        self.assertEqual(sha256(archived).hexdigest(), controls["candidate"])
        self.assertEqual(sha256(raw).hexdigest(), self.args[1]["joint1214/sink"])
        self.assertIn("sink(c, col_order=2, row_order=-1)", (directory / "joint.py").read_text())

    def test_marginal_saving(self):
        means = _means(self.args[-1])
        self.assertEqual(means["guided_single"], Fraction(3257527, 16))
        p = _prediction(400, 8, Fraction(23, 4), Fraction(17, 4))
        self.assertEqual(p["predicted_ns"], "388")
        self.assertEqual(p["speedup"], "100/97")
        self.assertFalse(p["certified"])
        self.assertRaises(ValueError, _prediction, 12, 8, 2, 0)
        probes = deepcopy(self.args[-1])
        probes[0]["ns"]["plain_single"].pop()
        self.assertRaises(ValueError, _means, probes)

    def test_corrupt_receipt(self):
        for field, changes in (("start", {"chips": 1}), ("reference", {"spans": 2}),
                               ("selection", {"graphs": 40}), ("phase", {"consumers": "a"*64}),
                               ("ready", {"synchronized": False}), ("ready", {"warmups": 1}),
                               ("closed", {"reads": 259}), ("ready", {"rejected": "single"}), ("pair", {"order": "BA"})):
            events = deepcopy(self.events)
            next(e for e in events if field in e).update(changes)
            self.assertRaises(ValueError, review, events, *self.args)
        self.assertRaises(ValueError, review, self.events[:-1], *self.args)
        self.assertRaises(ValueError, review, self.events+[{}], *self.args)
        for change in (dict(replays=0), dict(tokens=[1]), dict(first_ns=0), dict(wall_ns=2)):
            events = deepcopy(self.events)
            next(r for r in events if "pair" in r)["results"]["B"].update(change)
            self.assertRaises(ValueError, review, events, *self.args)

    def test_release_required(self):
        d = json.loads(Path(__file__).with_name("joint1214.json").read_bytes())
        events = d["repeat"]
        args = self.trace, events[0]["programs"], *self.args[2:]
        for released in (79, None):
            bad = deepcopy(events)
            if released is None:
                del bad[-1]["released"]
            else:
                bad[-1]["released"] = released
            self.assertRaises(ValueError, review, bad, *args, require_release=True)
        self.assertRaises(ValueError, review, events, *args)

    def test_comparisons(self):
        r = replay()
        self.assertEqual(r["calls_per_request"], 200)
        self.assertEqual(r["tokens"], [5, 223, 445, 36914, 525])
        self.assertFalse(r["can_dispatch"])
        self.assertEqual(r["studies"]["same_graph"]["arms"], ["fair", "joint"])
        for name, wins in zip(("system", "increment", "same_graph", "noise"), (12, 12, 6, 6)):
            record = r["studies"][name]["result"]["entire_request"]
            self.assertEqual(record["wins"], wins)
            self.assertEqual(record["stable_in_sample"], wins == 12)
        for label in ("system", "increment", "same_graph", "noise"):
            a, b = r["studies"][label], r["repeat"][label]
            self.assertEqual(a["forecast"]["break_even_penalty_ns"], b["forecast"]["break_even_penalty_ns"])
            self.assertEqual(b["result"]["entire_request"]["stable_in_sample"], label in ("system", "increment"))
        self.assertEqual(r["exits"][1]["destroy_errors"], 0)
        same = r["studies"]["same_graph"]
        self.assertGreater(Fraction(same["forecast"]["speedup"]), 1)
        self.assertLess(Fraction(same["result"]["entire_request"]["throughput_ratio"]), 1)
        for s in r["studies"].values():
            self.assertEqual(s["result"]["requests"], 24)
            self.assertFalse(s["forecast"]["certified"])
            self.assertEqual(Fraction(s["forecast"]["predicted_ns"])+Fraction(s["residual_ns"]),
                             s["wall_ns"][1])
