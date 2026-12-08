"""Partition completeness and the contracts used by generated CUDA segments."""
import itertools
import json
import os
from pathlib import Path
import unittest

from formula_cuda import benchmark, lower, partitions


GEMMA = json.loads(Path(__file__).with_name("norm_formula.json").read_text(encoding="utf-8"))
CENTERED = {
    "axes": {"row": 13, "feature": 67},
    "inputs": {"x": ["feature", "row"], "gain": ["feature"]},
    "equations": [["m", "mean(x, 'feature')"], ["centered", "x - m"],
                  ["gate", "tanh(centered) * gain"]],
    "outputs": ["centered", "gate"]
}


class CodegenTests(unittest.TestCase):
    def test_partitions_agree_with_subsets(self):
        for n in range(1, 9):
            for k in range(1, n + 1):
                reference = set()
                for size in range(k):
                    for cuts in itertools.combinations(range(1, n), size):
                        bounds = (0, *cuts, n)
                        reference.add(tuple(zip(bounds, bounds[1:])))
                actual = partitions(n, k, 256)
                self.assertEqual(len(actual), len(reference))
                self.assertEqual(set(actual), reference)

    def test_generated_interfaces(self):
        _, _, _, stages, plans = lower(GEMMA)
        self.assertEqual(len(plans), 16)
        self.assertEqual(stages[0, 1].outputs, ["s"])
        self.assertEqual(stages[0, 3].outputs, ["r"])
        self.assertEqual(stages[0, 4].outputs, ["r", "t"])
        self.assertEqual(stages[0, 5].outputs, ["r", "y"])
        self.assertEqual(stages[4, 5].inputs, ["r", "t", "w2"])

    def test_budget_and_unsupported_axis(self):
        with self.assertRaisesRegex(ValueError, "16 candidates"):
            lower(GEMMA, max_plans=15)
        with self.assertRaisesRegex(ValueError, "feature-axis"):
            lower({**GEMMA, "equations": [["m", "sum(x, 'row')"]], "outputs": ["m"]})

    def test_constants_must_be_normal_fp32(self):
        recipe = {"axes": {"row": 2, "feature": 4}, "inputs": {"x": ["row", "feature"]}, "outputs": ["y"]}
        for literal in ("1" + "0" * 400, "1e39"):
            with self.assertRaisesRegex(ValueError, "finite FP32"):
                lower({**recipe, "equations": [["y", f"x * {literal}"]]})
        with self.assertRaisesRegex(ValueError, "normal FP32"):
            lower({**recipe, "equations": [["y", "x * 1e-50"]]})
        _, _, _, stages, _ = lower({**recipe, "equations": [["y", "x * 0.0 + 1e-30"]]})
        self.assertIn("1.00000000000000008e-30f", stages[0, 1].source)

    @unittest.skipUnless(os.environ.get("KERNELFINDER_TEST_CUDA") == "1", "set KERNELFINDER_TEST_CUDA=1 on a CUDA machine")
    def test_cuda_edge_shapes(self):
        recipe = {**CENTERED,
                  "equations": [["m", "mean(x + sum(x, 'feature'), 'feature')"],
                                ["c", "sum(gain, 'feature')"], ["f", "exp(-gain) + 1"],
                                ["y", "(x - m) * f / c"]],
                  "outputs": ["x", "m", "c", "f", "y"]}
        for dims in ({"feature": 1, "row": 1}, {"feature": 67, "row": 3}):
            report = benchmark(recipe, dims, 64, None, 32, 1, [217])
            self.assertEqual(report["candidate_count"], 8)
            for c in report["candidates"].values():
                self.assertEqual(set(c["trials"][0]["max_abs_error"]), set(recipe["outputs"]))


if __name__ == "__main__":
    unittest.main()
