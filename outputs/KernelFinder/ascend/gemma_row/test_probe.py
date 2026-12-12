"""Offline checks of exact covers, held-out comparisons and rejected evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .probe import EVIDENCE, FUSED, catalog, generate, replay


class GemmaRowTests(unittest.TestCase):
    def test_catalog(self):
        plans = catalog(724)
        self.assertEqual({len(v) for v in plans.values()}, {1, 2, 3})
        for stages in plans.values():
            self.assertEqual(set().union(*(set(s.writes) for s in stages)) & {"r", "y"}, {"r", "y"})
        self.assertEqual(plans[FUSED][0].writes, ("r", "y"))
        self.assertNotIn("plans.inc", generate())

    def test_real_decisions(self):
        d = replay()
        self.assertEqual(d, json.loads((EVIDENCE / "summary.json").read_text()))
        self.assertEqual(d["shapes"]["1"]["selected"], "stage_0_2/stage_2_5")
        for n in ("128", "724"):
            self.assertEqual(d["shapes"][n]["selected"], FUSED)

    def test_incomplete_and_mispaired_data(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / "screening.jsonl").write_bytes((EVIDENCE / "screening.jsonl").read_bytes())
            path = root / "audit.jsonl"
            lines = (EVIDENCE / path.name).read_text().splitlines()
            first = json.loads(lines[0])
            for changed in ([], [first, first], [dict(first, inner=8)], [dict(first, max_abs_y=.01)],
                            [dict(first, inner=True)], [dict(first, max_abs_r=False)],
                            [dict(first, samples_us=[float("nan")] * 31)],
                            [dict(first, plan="other")], [dict(first, samples_us=[0] * 31)]):
                path.write_text("\n".join([*map(json.dumps, changed), *lines[1:]]))
                with self.assertRaises(ValueError):
                    replay(root)

    def test_losing_to_either_vendor_path_rejects_fusion(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            for name in ("screening.jsonl", "audit.jsonl"):
                lines = [json.loads(line) for line in (EVIDENCE / name).read_text().splitlines()]
                for r in lines:
                    if r["rows"] == 724 and r["seed"] == 9011 and r["plan"].count("/") == 2:
                        r["samples_us"] = [1.0] * 31
                (root / name).write_text("\n".join(map(json.dumps, lines)))
            self.assertNotEqual(replay(root)["shapes"]["724"]["selected"], FUSED)
