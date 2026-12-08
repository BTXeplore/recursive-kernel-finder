import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from . import xtrace_import as importer


EXAMPLE = Path(__file__).parent / "evidence" / "xtrace-fa3"
SAMPLE = EXAMPLE / "upstream" / importer.FILENAME
NS = "{http://www.w3.org/2000/svg}"


def invoke(src, dest):
    # No site packages, no dependency on RKF's current working directory.
    return subprocess.run([sys.executable, "-I", "-S", importer.__file__, str(src), "--out", str(dest)],
                          cwd=dest.parent, capture_output=True, text=True)


class CompactTrace(unittest.TestCase):
    def test_offline_replay(self):
        with tempfile.TemporaryDirectory() as scratch:
            dest = Path(scratch) / "export"
            run = invoke(SAMPLE, dest)
            self.assertEqual(run.returncode, 0, run.stderr)
            for filename in ("summary.json", "timeline.svg"):
                self.assertEqual((dest / filename).read_bytes(), (EXAMPLE / filename).read_bytes())
            summary = json.loads((dest / "summary.json").read_bytes())
            self.assertEqual(summary["timeline_sha256"], hashlib.sha256((dest / "timeline.svg").read_bytes()).hexdigest())
        self.assertEqual(hashlib.sha256(SAMPLE.read_bytes()).hexdigest(), importer.SOURCE_SHA256)
        self.assertEqual(summary["source"]["upstream"]["commit"], "05382173690ec9cec31c343a4468da4645cd10a3")
        self.assertEqual((summary["clock"], summary["unit"]), ("anchor", "ns"))
        self.assertEqual(summary["sampling"], dict(sampledEvery=1, laneRepeat=1, totalThreads=144))
        self.assertEqual((summary["all_lanes"]["segments"], summary["recorded_lanes"],
                          summary["recorded_blocks"], summary["declared_blocks"]), (976, 144, 16, 132))
        keys = ["segments", "sum_ns", "union_ns", "span_ns"]
        self.assertEqual([summary["lanes"][0][k] for k in keys], [7, 5306, 4560, 4713])
        self.assertEqual([summary["all_lanes"][k] for k in keys], [976, 810752, 9564, 9668])
        # Discrete nanoseconds give an independent union oracle for this small trace.
        intervals = json.loads(SAMPLE.read_bytes())["intervals"]
        for lane in summary["lanes"]:
            spans = [(t, t+d) for i, _, t, d in intervals if i == lane["lane"]]
            covered = {ns for t, end in spans for ns in range(t, end)}
            expected = [len(spans), sum(end-t for t, end in spans), len(covered),
                        max(end for _, end in spans) - min(t for t, _ in spans)]
            self.assertEqual([lane[k] for k in keys], expected)

    def test_svg_reproduces_every_interval_and_separates_nested_bars(self):
        trace = json.loads(SAMPLE.read_bytes())
        svg = ET.parse(EXAMPLE / "timeline.svg")
        groups = svg.findall(f".//{NS}g")
        self.assertEqual({g.get("id") for g in groups}, {f"lane-{i}" for i in range(144)})
        actual = []
        for group in groups:
            lane = int(group.get("id").split("-")[1])
            for rect in group.findall(f"{NS}rect"):
                actual.append([lane, int(rect.get("data-scope")), int(rect.get("x")), int(rect.get("width"))])
        self.assertEqual(sorted(actual), sorted(trace["intervals"]))
        lane0 = svg.find(f".//{NS}g[@id='lane-0']")
        parent = lane0.find(f"{NS}rect[@data-scope='0']")
        children = [r for r in lane0.findall(f"{NS}rect") if r.get("data-scope") in ("2", "3")]
        self.assertEqual(len(children), 4)
        for bar in children:
            self.assertLessEqual(int(parent.get("x")), int(bar.get("x")))
            self.assertLessEqual(int(bar.get("x")) + int(bar.get("width")),
                                 int(parent.get("x")) + int(parent.get("width")))
            self.assertGreaterEqual(float(bar.get("y")), float(parent.get("y")) + float(parent.get("height")))

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as scratch:
            source, dest = Path(scratch) / "input.json", Path(scratch) / "out"
            for problem in ("unknown stage ID", "negative duration", "anchor clock"):
                with self.subTest(problem=problem):
                    data = json.loads(SAMPLE.read_bytes())
                    if problem == "unknown stage ID":
                        data["intervals"][0][1] = 999
                    elif problem == "negative duration":
                        data["intervals"][0][3] = -1
                    else:
                        data["clock"] = "sm"
                    source.write_text(json.dumps(data), encoding="utf-8")
                    run = invoke(source, dest)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(problem, run.stderr)
                    self.assertFalse(dest.exists())

    def test_counts_follow_recorded_intervals(self):
        data, rows, _ = importer.read_trace(SAMPLE)
        for i, lane in enumerate(data["lanes"]):
            if lane["block"] == 0:
                rows[i] = []
        summary = importer.summarize(data, rows, "modified")
        self.assertEqual((summary["recorded_blocks"], summary["declared_blocks"]), (15, 132))
        self.assertEqual(summary["recorded_lanes"], 135)
        self.assertIsNone(summary["lanes"][0]["span_ns"])
        self.assertIsNone(summary["source"]["upstream"])


if __name__ == "__main__":
    unittest.main()
