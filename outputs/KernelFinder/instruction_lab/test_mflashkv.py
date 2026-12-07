import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .mflashkv import PAGE, compile_plans, emit_header, evaluate, fixture_case, metrics, replay


HERE = Path(__file__).resolve().parent
TRACE = {"block_count": 4, "readers": [
    {"rank": 0, "ranges": [[PAGE - 3, 8], [2, 4], [2, 4]]},
    {"rank": 0, "ranges": [[PAGE + 1, 6], [0, 2], [PAGE * 3, 3]]},
    {"rank": 1, "ranges": [[0, 2]]},
    {"rank": 0, "phase": 1, "ranges": [[0, 2], [PAGE * 4, 0]]},
    {"rank": 0, "ranges": []},
]}
IMAGE = bytes(i % 251 for i in range(4 * PAGE))


class ReadPlanTests(unittest.TestCase):
    def test_rank_phase_order_duplicates_and_page_boundaries(self):
        record, sizes, batches = evaluate(TRACE, 3, 3, io.BytesIO(IMAGE))
        self.assertEqual(record["selected_by_io_counts"], "shared_pages")
        self.assertEqual([b.blocks for b in batches], [(0, 1, 3), (0,), (0,)])
        self.assertEqual(sizes, [16, 11, 2, 2, 0])
        self.assertEqual(record["candidates"]["shared_pages"]["queue_waves"], 4)
        self.assertEqual(record["candidates"]["per_reader"]["read_requests"], 7)
        self.assertEqual(replay(io.BytesIO(IMAGE), sizes, batches)[0],
                         IMAGE[PAGE - 3:PAGE + 5] + IMAGE[2:6] * 2)

    def test_staging_and_empty_tie(self):
        sizes, plans = compile_plans(TRACE, 1)
        self.assertEqual(metrics(plans["shared_pages"], 256)["peak_staging_bytes"], PAGE)
        self.assertEqual(len(sizes), len(TRACE["readers"]))
        empty = {"block_count": 0, "readers": [{"rank": 0, "ranges": [[0, 0]]}]}
        record, sizes, batches = evaluate(empty, 1, 2, io.BytesIO())
        self.assertEqual((record["selected_by_io_counts"], sizes, batches), ("per_reader", [0], []))
        self.assertNotIn("output_sha256", evaluate(TRACE, 3, 2)[0])

    def test_native_ab_and_nonsharing_control(self):
        record, _, baseline = evaluate(TRACE, 3, 3, native_plan="per_reader")
        self.assertEqual((record["selected_by_io_counts"], record["native_plan"]),
                         ("shared_pages", "per_reader"))
        self.assertEqual(metrics(baseline, 3), record["candidates"]["per_reader"])
        separate = {"block_count": 1, "readers": [{"rank": r, "ranges": [[0, 256]]} for r in (0, 1)]}
        record, _, _ = evaluate(separate, 8, 256, io.BytesIO(IMAGE))
        self.assertEqual(record["selected_by_io_counts"], "per_reader")
        self.assertEqual(record["candidates"]["shared_pages"], record["candidates"]["per_reader"])

    def test_invalid_span_and_short_image(self):
        for span in ([PAGE, 1], [-1, 0], [0, True], [0], [0, 1 << 64]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                compile_plans({"block_count": 1, "readers": [{"rank": 0, "ranges": [span]}]}, 1)
        with self.assertRaisesRegex(ValueError, "shorter"):
            evaluate(TRACE, 3, 2, io.BytesIO(IMAGE[:-1]))
        with self.assertRaises(ValueError):
            evaluate(TRACE, 0, 2)
        with self.assertRaises(ValueError):
            evaluate(TRACE, 1, 1)

    def test_all_published_epochs(self):
        counts = []
        for epoch in range(12):
            with self.subTest(epoch=epoch):
                trace, image, verify = fixture_case(epoch)
                record, _, _ = evaluate(trace, 8, 256, io.BytesIO(image), verify)
                self.assertEqual(len(record["archive_reader_sha256"]), 4)
                self.assertEqual(record["selected_by_io_counts"], "shared_pages")
                counts.append(record["candidates"])
                if epoch == 0:
                    self.assertEqual(record["candidates"]["per_reader"]["read_requests"], 86)
                    self.assertEqual(record["candidates"]["shared_pages"]["read_requests"], 67)
        for name, reads, batches in (("per_reader", 1000, 140), ("shared_pages", 788, 106)):
            self.assertEqual(sum(c[name]["read_requests"] for c in counts), reads)
            self.assertEqual(sum(c[name]["submit_finish_pairs"] for c in counts), batches)

    def test_cli_preserves_input_on_output_alias(self):
        with TemporaryDirectory() as temp:
            trace = Path(temp) / "input.json"
            trace.write_text('{"block_count":0,"readers":[]}', encoding="utf8")
            r = subprocess.run([sys.executable, "-B", str(HERE.parent / "finder.py"),
                                "mflashkv", "--trace", str(trace), "--output", str(trace)],
                               capture_output=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(trace.read_bytes(), b'{"block_count":0,"readers":[]}')

    def test_archived_receipt_through_finder(self):
        raw = subprocess.check_output([sys.executable, "-B", str(HERE.parent / "finder.py"),
                                       "mflashkv", "--epoch", "0"])
        self.assertEqual(json.loads(raw), json.loads((HERE / "evidence/mflashkv-224351.json").read_bytes()))

    @unittest.skipUnless(os.environ.get("MFLASHKV_INCLUDE"), "set MFLASHKV_INCLUDE to upstream include")
    def test_native_abi_and_optional_cuda_scatter(self):
        trace, image, verify = fixture_case(0)
        _, sizes, batches = evaluate(trace, 8, 256, io.BytesIO(image), verify)
        oracle = b"".join(image[start:start+n] for r in trace["readers"] for start, n in r["ranges"])
        with TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "plan.hpp").write_text(emit_header(sizes, batches), encoding="utf8")
            _, variants = compile_plans(trace, 8)
            (work / "control.hpp").write_text(
                emit_header(sizes, variants["per_reader"], "per_reader"), encoding="utf8")
            (work / "image.bin").write_bytes(image)
            common = ["-std=c++17", "-I", str(work), "-I", str(HERE),
                      "-I", os.environ["MFLASHKV_INCLUDE"], str(HERE / "tests/mflashkv_replay.cc")]
            builds = [[os.environ.get("CXX", "c++")]]
            if os.environ.get("MFLASHKV_NVCC"):
                builds.append([os.environ["MFLASHKV_NVCC"], "-x", "cu", "-arch=native",
                               "-DRKF_MFLASHKV_CUDA"])
            for compiler in builds:
                exe = work / ("check.exe" if sys.platform == "win32" else "check")
                subprocess.run([*compiler, *common, "-o", str(exe)], check=True)
                data = subprocess.check_output([str(exe), str(work / "image.bin")])
                self.assertEqual(data, oracle)
