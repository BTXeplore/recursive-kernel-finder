import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .schedule import cube_tiles, emit
from .select_plan import checked, gain


class FrontierTests(unittest.TestCase):
    def test_l0_capacity_and_rounded_k_tail(self):
        self.assertEqual(cube_tiles(), [64, 128, 256])
        self.assertEqual(cube_tiles(16384), [64, 128])
        self.assertNotIn(512, cube_tiles(65536))

    def test_wrong_upstream_does_not_write(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            (root / "mk_p0_3_kernel.cpp").write_text("wrong")
            with self.assertRaises(ValueError):
                emit(root, root/"cube", "cube")
            self.assertFalse((root/"cube").exists())

    def test_real_frontier(self):
        from .report import single
        result = single()
        self.assertEqual(result["nomination"], "combo")
        self.assertEqual(result["frozen"]["timed"], 31)
        self.assertEqual(result["frozen"]["losses_vs_native"], 4)
        self.assertAlmostEqual(result["kernel"]["gold_us"], 63.321)
        self.assertAlmostEqual(result["kernel"]["candidate_us"], 50.431)
        self.assertGreater(result["graph85"]["ratio_of_medians_gain_pct"], 10)
        self.assertLess(result["confirm"]["median_gain_pct"], 1)
        self.assertLess(result["audit"]["median_gain_pct"], 1)
        self.assertLess(result["normal"], 1e-5)
        self.assertGreater(result["min_entry_change_for_extreme"], 1.3e-6)
        self.assertEqual(result["pooled_graph_bytes_delta"], [0, 0])

    def test_model_decision(self):
        from .report import report
        result = report()
        self.assertEqual(result["decision"], "retain_baseline")
        self.assertFalse(result["checks"]["extreme_sinkhorn"])
        self.assertFalse(result["checks"]["frozen_native"])
        self.assertEqual(result["model"]["kv_pages"], 37428)
        self.assertEqual(result["model"]["preemptions"], 0)
        self.assertEqual(len(result["model"]["self_matches"]), 2)

    def test_evidence_gate(self):
        self.assertAlmostEqual(gain([9, 90, 10], [10, 100, 10]), 10.)
        records = []
        measures = {"gold": [10]*31, "cube": [9]*31}
        for i, side in enumerate("ABC"):
            records.append(dict(m=96, side=side, seed=17+i, repeat=1, profile="normal", graph=True,
                                errors={"cube": [0.]*4+[0. if side == "A" else None,
                                                         0. if side == "C" else None]},
                                cold=measures, hot=measures))
        with TemporaryDirectory() as t:
            f = Path(t)/"data"
            def read(rows):
                f.write_text("\n".join(map(json.dumps, rows)))
                return list(checked(f, [96], ["gold", "cube"], 17))
            self.assertEqual(read(records), records)
            for field in (dict(repeat=16), dict(seed=43), dict(side="C"), dict(errors={}),
                          dict(cold={"gold": [9]*31, "cube": [float("inf")]*31}),
                          dict(errors={"cube": [0, 0, 0, .01, 0, None]})):
                with self.assertRaises(ValueError):
                    read([{**records[0], **field}, *records[1:]])
            with self.assertRaises(ValueError):
                read(records[:-1])
