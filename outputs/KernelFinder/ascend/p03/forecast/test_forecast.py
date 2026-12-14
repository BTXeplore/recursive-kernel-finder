from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json
import shutil
import tempfile
import unittest

from cerebellum import invoke
from .graph import parse
from .invariant_audit import diagnostics
from .review import REMATCH, frozen_forecast
from .model import HISTORY, Work, explain, forecast_e2e, gates, predict
from .predict import calibrate, proxy
from .study import FIRST, ROOT, counterexample, events, model_rows, read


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

    def test_forecast_tool(self):
        args = read(ROOT/"example.json")
        self.assertEqual(invoke("rkf_forecast_e2e", args), forecast_e2e(**args))
        for malformed in ("1e999999", "NaN", "9"*300, "-Infinity"):
            args["scenarios"][0]["length_ratio"][1] = malformed
            with self.assertRaises(ValueError):
                invoke("rkf_forecast_e2e", args)
        self.assertFalse(invoke("rkf_replay_evidence", {"study": "hot32_reversal"})["can_prune"])

    def test_rematch_blind(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"study"
            data = read(REMATCH/"frozen.json")
            for key in [*data["inputs"], "frozen.json"]:
                (root/key).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REMATCH/key, root/key)
            self.assertFalse((root/"evidence/g1").exists())
            self.assertEqual(frozen_forecast(root), data)
            path = root/"evidence/chain.json"
            rec = read(path)
            rec["samples"][0]["order"].reverse()
            path.write_text(json.dumps(rec))
            with self.assertRaises(ValueError):
                frozen_forecast(root)

    def test_an_invariant_can_fail_with_zero_impl_error(self):
        seq = events(FIRST/"evidence/invarianta/inv.jsonl")
        audit = diagnostics(seq)
        self.assertEqual(len(audit["failed_sinkhorn"]), 6)
        self.assertGreater(audit["max_reorder_error"], 0)
        seq[0], seq[1] = seq[1], seq[0]
        with self.assertRaises(ValueError):
            diagnostics(seq)

    def test_new_reversals_match_the_lean_witnesses(self):
        review = invoke("rkf_replay_evidence", {"study": "hot32_rematch"})
        self.assertTrue(review["reversals"]["b"]["faster_step_longer_accept_slower_run"])
        self.assertTrue(review["reversals"]["a"]["slower_step_faster_run"])
        self.assertEqual(review["graph"]["rank_exports"], 48)
        self.assertFalse(review["can_dispatch"] or review["can_prune"])
        self.assertEqual(review["decision"], "retain_v21")
        for k, values in {
            "g": (4533, 317307000, 46499, 150437),
            "a": (4506, 315679000, 46276, 150683),
            "b": (4655, 319267000, 46248, 150715)
        }.items():
            d = review["service"]["arms"][k]
            self.assertEqual(Work(**d["work"]), Work(196608, *values))
            self.assertEqual(d["history_wins"], 1)
            self.assertFalse(d["stable_throughput_win"])
            self.assertEqual(d["wins"], {"a": 3, "b": 2, "g": 0}[k])
        self.assertAlmostEqual(review["mae_tok_s"]["point"]["per_boot"], 6.94651, places=5)

    def test_reader_paths(self):
        # A tiny synthetic export with the same operator edges, no weights or traces.
        src = ["def forward():", "    d = torch.ops.vllm.dsa_forward(input, x)"]
        for i, side in enumerate("AB"*40+"ACACA"):
            src.append("    b = torch.ops.mk_p0_3.mhc_bridge(x, h, p, c, f, s, z, w,"
                       f" 4, 20, 1e-6, 1e-6, {side == 'A'}, {side == 'C'})")
            src += [f"    {name} = b[{slot}]" for slot, name in enumerate(("h", "p", "c", "y"))]
            if side == "A":
                src += [
                    "    cast = b[4]",
                    "    view = y.view(-1, 4096)",
                    "    m = torch.ops.vllm.moe_forward_shared(view, cast, view)",
                    "    m0 = m[0]",
                    "    m1 = m[1]",
                    "    shared = torch.ops.vllm.maybe_all_reduce_shared_expert(m0)",
                    "    added = torch.ops.vllm.xmd_c75_full_add(shared, m1)",
                    "    x = torch.ops.vllm.maybe_all_reduce_tensor_model_parallel(added)",
                ]
            else:
                if side == "C":
                    src.append(f"    aux{i} = b[5]")
                src.append("    d = torch.ops.vllm.dsa_forward(y, x)")
        src += ["    final = torch.ops._C_ascend.npu_hc_post(x, h, p, c)",
                "    return (final, aux81, aux83, mean)"]
        data = "\n".join(src)
        self.assertEqual(parse(data), read(ROOT/"graph.json")["topology"])
        for before, after in [("h, p, c", "h, c, p"), ("m[0]", "m[1]"), ("view, cast", "view, y"),
                              ("aux81, aux83", "aux83, aux81"),
                              ("maybe_all_reduce_tensor_model_parallel", "skipped")]:
            with self.assertRaises(ValueError):
                parse(data.replace(before, after))

    def test_graph(self):
        g = read(ROOT/"graph.json")
        self.assertEqual(len(g["backbone_sha256"]), 8)
        self.assertEqual(g["topology"]["order"].count("tp"), 43)
        self.assertEqual(g["topology"]["sides"].count("C"), 2)
        with self.assertRaises(ValueError):
            parse("def forward():\n    return 1")
        with self.assertRaises(ValueError):
            proxy(dict(boundary="repeated"), ["a", "b"], g)
