"""CPU-only regression checks for matched trials and the pinned CUDA hook."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from .audit import audit, NAMES, ORDERS, PROMPTS, SHAPES
from .prepare import prepare, render

HERE = Path(__file__).resolve().parent


class EngineTests(unittest.TestCase):
    def samples(self):
        return [{"gpu_layers": 99, "mode": m, "rows": n, "prompt": p, "round": i, "hits": 47,
                 "prefill_ms": 10 - m, "ttft_ms": 11 - m, "max_abs_logit": 0.0,
                 "tokens": [123] * (16 if i == 0 else 1), "match": True}
                for n in SHAPES for p in PROMPTS for i, order in enumerate(ORDERS) for m in order]

    def test_incomplete_trials(self):
        data = self.samples()
        cases = [data[:-1], data + [data[0]], [data[1], data[0], *data[2:]]]
        for key, value in [("hits", 0), ("hits", 46), ("ttft_ms", float("nan")), ("gpu_layers", 0)]:
            corrupt = deepcopy(data)
            corrupt[0][key] = value
            cases.append(corrupt)
        for invalid in cases:
            with self.assertRaises(ValueError):
                audit(invalid)

    def test_one_failed_output_or_prompt_blocks_promotion(self):
        data = self.samples()
        self.assertEqual(audit(data)["qualified_on_all_shapes"], list(NAMES[1:]))
        for key, value in [("max_abs_logit", 1.0), ("match", False), ("tokens", [5] * 16)]:
            corrupted = deepcopy(data)
            corrupted[1][key] = value
            self.assertEqual(audit(corrupted)["qualified_on_all_shapes"], [NAMES[2]])
        for row in data:
            if row["mode"] == 1 and row["prompt"] == 2:
                row["ttft_ms"] = 12
        self.assertEqual(audit(data)["qualified_on_all_shapes"], [NAMES[2]])

    def test_pinned_hook(self):
        for schedule, block in (("native", 1024), ("generic", 256)):
            text = render(schedule)
            self.assertIn(f".reqntid {block}, 1, 1", text)
            self.assertIn(f"n, 1, 1, {block}, 1, 1, 0,", text)
            self.assertEqual("rcp.approx.ftz.f32" in text, schedule == "native")
            for symbol in ("stage_0_5", "stage_0_4", "stage_4_5"):
                self.assertIn(".entry " + symbol + "(", text)
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ggml/src/ggml-cuda/ggml-cuda.cu"
            path.parent.mkdir(parents=True)
            path.write_text("// wrong revision")
            with self.assertRaises(ValueError):
                prepare(directory)
            self.assertEqual(path.read_text(), "// wrong revision")

    def test_archived_engine(self):
        directory = HERE.parent / "evidence/gemma-engine-20261212"
        manifest = json.loads((directory / "manifest.json").read_text())
        bench = (HERE / "bench.cpp").read_text(encoding="utf-8")
        self.assertEqual(sha256(bench.encode()).hexdigest(), manifest["benchmark_sha256"])
        for name in ("generic", "matched"):
            schedule = manifest["cases"][name]["schedule"]
            self.assertEqual(sha256(render(schedule).encode()).hexdigest(), manifest["hook_sha256"][schedule])
            samples = [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]
            result = audit(samples)
            self.assertEqual(result["rounds_per_prompt"], manifest["cycles"] * 6)
            self.assertEqual(result, json.loads((directory / f"{name}.summary.json").read_text()))
            if name == "generic":
                self.assertFalse(result["qualified_on_all_shapes"])
                self.assertFalse(result["shapes"]["128"]["stage_0_5"]["output_pass"])
            else:
                self.assertTrue(all(s["hits"] == 47 and s["match"] and s["max_abs_logit"] == 0
                                    for s in samples))
