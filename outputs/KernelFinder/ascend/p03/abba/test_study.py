from hashlib import sha256
import unittest

from ..lanes import routes, synthesize, choose, rewrite
from ..report import read
from .device import device
from .model import compare, ORDER, report


def fixture():
    """Use the prior single-boot report to exercise the gate, never as a new result."""
    records = {}
    for name in ORDER:
        obj = read("combo-model")
        obj["tag"] = "weave" if name.startswith("b") else "gold"
        for r in obj["rounds"]:
            r["detail_sha256"] = sha256((name+r["run"]).encode()).hexdigest()
        records[name] = obj
    return records


class LaneTests(unittest.TestCase):
    def test_first_reader_reconstruction(self):
        layouts = choose()
        for name, observations in routes().items():
            candidates = synthesize(observations)
            self.assertEqual(layouts[name].repeats, min(v.repeats for v in candidates))
            self.assertTrue(all(c.observed()==observations for c in candidates))
        self.assertEqual(layouts["rms"].repeats,64)
        self.assertEqual(layouts["base"].right_repeat,8)
        self.assertEqual(layouts["rstd"].right_block,0)
        self.assertEqual(synthesize([0,2,1]),[])
        self.assertEqual(synthesize([1,2]),[])
        with self.assertRaises(ValueError):
            rewrite("foreign source")

    def test_real_evidence(self):
        rec = device()
        self.assertEqual(rec["nomination"],"weave")
        self.assertEqual(rec["frozen"]["checked"],32)
        self.assertEqual(rec["frozen"]["losses_vs_native"],9)
        self.assertEqual((rec["fuzz"],rec["dirty"]),(109,30))
        self.assertEqual(rec["repeated"]["weave"]["wins"],27)
        self.assertLess(rec["single"]["weave"]["all_pct"],0)
        self.assertEqual(rec["invariants"]["affine_conflict"]["status"],"incompatible")
        self.assertEqual(report()["decision"],"retain_v21")

    def test_archived_boots(self):
        data = report()
        self.assertFalse(data["missing"])
        study = data["model"]
        self.assertEqual(len(study["paired_gain_pct"]),4)
        self.assertEqual(study["min_kv_pages"],37428)
        self.assertTrue(study["kv_passed"])
        self.assertEqual(study["preemptions"],0)
        self.assertFalse(study["acceptance_passed"])
        self.assertFalse(study["stable_throughput_win"])
        self.assertFalse(study["clears_history"])
        self.assertAlmostEqual(study["throughput"][1],619.73358,places=4)
        client = study["client_steps"]
        self.assertAlmostEqual(client["work_ratio"]/client["wall_time_ratio"],
                               study["throughput"][1]/study["throughput"][0])
        snapshots = data["snapshots"]
        self.assertEqual(snapshots["python_calls"],0)
        self.assertIsNone(snapshots["graph_fallbacks"])
        self.assertEqual(snapshots["empty_answers"]["b1"],[2,2,2])
        self.assertEqual(snapshots["empty_answers"]["b2"],[2,2,2])

    def test_no_partial_or_reused_runs(self):
        items = fixture()
        items.pop("b2")
        with self.assertRaises(ValueError):
            compare(items)
        for key, bad in (("hit_matches",False), ("complete",False), ("mean_accept_len",7),
                         ("output_tok_s",float("nan")), ("duration_s",1)):
            items = fixture()
            items["b2"]["rounds"][0][key] = bad
            with self.assertRaises(ValueError):
                compare(items)
        items = fixture()
        items["b2"]["rounds"] = items["b1"]["rounds"]
        with self.assertRaises(ValueError):
            compare(items)

    def test_tie_and_one_win_do_not_pass(self):
        items = fixture()
        rec = compare(items)
        self.assertFalse(rec["stable_throughput_win"])
        self.assertFalse(rec["acceptance_passed"])
        for name in ("b1","b2"):
            for item in items[name]["rounds"]:
                item.update(output_tok_s=700, duration_s=48*1024/700)
        self.assertTrue(compare(items)["stable_throughput_win"])
        items["b2"]["rounds"][0].update(output_tok_s=629, duration_s=48*1024/629)
        rec = compare(items)
        self.assertTrue(rec["clears_same_host"])
        self.assertFalse(rec["stable_throughput_win"])
