from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json
import shutil
import tempfile
import unittest

from .graph import parse
from .model import HISTORY, Work, explain, forecast_e2e, gates, predict
from .predict import calibrate, proxy
from .study import FIRST, ROOT, counterexample, model_rows, read


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.x = Work(630, 10, 1_000_000, 100, 320)
        self.box = dict(saving_us=[0, 1000], length_ratio=["97/100", "11/10"],
                        residual_ratio=["9/10", "11/10"])

    def call(self, *boxes):
        return forecast_e2e(vars(self.x), list(boxes))

    def test_identity(self):
        for t, n, a in product(range(1, 10), range(1, 8), range(8)):
            y = Work(7, n, t, 1, a)
            r = explain(self.x, y)
            self.assertEqual(Q(r["rate_ratio"]), Q(r["delivery_ratio"])/Q(r["wall_ratio"]))
            self.assertEqual(r["same_host"], self.x.wall-y.wall > Q(r["required_wall_saving_us_exclusive"]))

    def test_corners(self):
        result = self.call(self.box)
        rates = [self.x.rate*a*o/10000*self.x.wall/(self.x.wall-s)
                 for a, o, s in product(range(97, 111), range(90, 111), range(0, 1001, 100))]
        self.assertEqual(list(map(Q, result["tok_s"])), [min(rates), max(rates)])
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["can_prune"] or result["can_dispatch"])

    def test_no_mixing_or_double_count(self):
        # A faster step pairs with lower delivery; neither scenario is a win.
        x = dict(saving_us=[10000]*2, length_ratio=[1]*2, residual_ratio=["9/10"]*2)
        y = dict(saving_us=[0]*2, length_ratio=[1]*2, residual_ratio=[1]*2)
        self.assertEqual(self.call(x, y)["tok_s"], ["630", "630"])
        self.assertEqual(self.call(x, y)["decision"], "no_scenario_clears")
        self.assertEqual(self.call(dict(y, saving_us=[1000]*2))["decision"], "all_scenarios_clear")

    def test_strict_and_inclusive_thresholds(self):
        self.assertFalse(gates(self.x, HISTORY, self.x.length)["history"])
        self.assertFalse(gates(self.x, self.x.rate, self.x.length)["same_host"])
        self.assertTrue(gates(self.x, HISTORY+Q(1, 10**80), self.x.length)["history"])
        self.assertTrue(gates(self.x, HISTORY, self.x.length*Q(97, 100))["acceptance"])
        self.assertFalse(gates(self.x, HISTORY, self.x.length*Q(97, 100)-Q(1, 10**80))["acceptance"])
        base = Work(630, 10, 1_000_000, 1, 3)
        self.assertTrue(gates(base, HISTORY, Q(406, 100))["acceptance"])
        self.assertFalse(gates(base, HISTORY, Q(406, 100)-Q(1, 10**80))["acceptance"])

    def test_fail_closed(self):
        self.assertEqual(self.call()["decision"], "insufficient_evidence")
        for bad in ([-1, 100000], [1, 0], [True, True], [0], [1, float("inf")], ["0/0", 1]):
            with self.assertRaises(ValueError):
                self.call(dict(self.box, saving_us=bad))
        for key in ("residual_ratio", "length_ratio"):
            with self.assertRaises(ValueError):
                self.call(dict(self.box, **{key: [0, 1]}))
        for k in vars(self.x):
            with self.assertRaises(ValueError):
                Work(**dict(vars(self.x), **{k: False}))
        with self.assertRaises(ValueError):
            Work(1, 1, 1, 1, 8)
        with self.assertRaises(ValueError):
            self.call({"saving_us": [0, 10]})

    def test_first_reversal(self):
        r = counterexample()
        b = r["paired"]
        self.assertEqual((b["work"]["elapsed_us"], b["work"]["steps"]), (327264000, 4766))
        self.assertEqual((r["baseline"]["elapsed_us"], r["baseline"]["steps"]), (324152000, 4650))
        self.assertEqual(b["work"]["tokens"], 196608)
        self.assertEqual((b["wins"], b["history_wins"]), (1, 0))
        self.assertGreater(r["device"]["burst_pct"], 8)
        self.assertTrue(b["decomposition"]["faster_step_slower_run"])
        self.assertGreater(r["device"]["extreme_residual"], .04)
        g, pairs = calibrate()
        self.assertEqual(len(pairs), 8)
        self.assertEqual(predict(g, [], pairs)["decision"], "insufficient_evidence")
        self.assertEqual(predict(g, [-10, 0, 10], pairs)["point_gain"], "0")

    def test_evidence_integrity(self):
        for path, edit in [
            ("a1/summary", lambda v: v["rounds"].reverse()),
            ("b1/summary", lambda v: v["rounds"][0].update(accepted=10)),
            ("boots", lambda v: v["a2"].update(bin=v["b2"]["bin"])),
            ("boots", lambda v: v["a2"].update(dates=v["g1"]["dates"])),
        ]:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)/"study"
                shutil.copytree(FIRST, root)
                p = root/"evidence"/(path+".json")
                data = read(p)
                edit(data)
                p.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    model_rows(root)

    def test_graph(self):
        g = read(ROOT/"graph.json")
        self.assertEqual(len(g["backbone_sha256"]), 8)
        self.assertEqual(g["topology"]["order"].count("tp"), 43)
        self.assertEqual(g["topology"]["sides"].count("C"), 2)
        with self.assertRaises(ValueError):
            parse("def forward():\n    return 1")
        with self.assertRaises(ValueError):
            proxy(dict(boundary="repeated"), ["a", "b"], g)
