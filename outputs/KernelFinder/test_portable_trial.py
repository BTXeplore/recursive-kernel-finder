import json
from pathlib import Path
import unittest
from unittest.mock import patch

from portable_trial import Unavailable, runtime, trial


GEMMA = json.loads(Path(__file__).with_name("norm_formula.json").read_text(encoding="utf-8"))


class PortableTests(unittest.TestCase):
    def test_control_all_cut_locations(self):
        for cuts in ([], ["s"], ["u"], ["r"], ["t"], ["s", "u", "r", "t"]):
            with self.subTest(cuts=cuts):
                out = trial(GEMMA, "numpy-control", cuts=cuts, sizes={"row": 3, "feature": 19},
                            rounds=2, seeds=[101], input_domain="signed-small-row")
                self.assertEqual(out["status"], "measured_control")
                self.assertEqual(len(out["stages"]), len(cuts) + 1)
                self.assertIsNone(out["physical_kernel_count"])
                sample, = out["trials"]
                self.assertEqual(set(sample["max_abs_error"]), {"r", "y"})
                self.assertEqual(len(sample["samples_us"]), 2)
                self.assertTrue(all(x > 0 for x in sample["samples_us"]))

    def test_transpose_diamond_scalar_passthrough(self):
        formula = {"axes": {"feature": 5, "row": 3}, "inputs": {"x": ["feature", "row"], "w": ["feature"]},
                   "equations": [["a", "tanh(x + w)"], ["b", "sum(a, 'feature')"],
                                 ["c", "exp(w)"], ["y", "-a * b + c / 2"], ["d", "+7.5"]],
                   "outputs": ["y", "x", "b", "d"]}
        out = trial(formula, "numpy-control", cuts=["a", "b", "c", "y"], seeds=[13], rounds=1)
        self.assertEqual(out["validated_outputs"], ["y", "x", "b", "d"])
        self.assertEqual(out["trials"][0]["max_abs_error"]["x"], 0)
        self.assertEqual(out["trials"][0]["max_abs_error"]["d"], 0)

    def test_missing_accelerator_never_reports_cpu_samples(self):
        with patch("portable_trial.runtime", side_effect=Unavailable("device unavailable")):
            for backend in ("rocm", "ascend"):
                got = trial(GEMMA, backend)
                self.assertEqual(got["status"], "unavailable")
                self.assertEqual(got["backend_requested"], backend)
                self.assertEqual(got["trials"], [])
                self.assertEqual(got["validated_outputs"], [])

    def test_wrong_cut_rejected(self):
        for cuts in (["r", "r"], ["y"], ["x"]):
            with self.assertRaises(ValueError):
                trial(GEMMA, "numpy-control", cuts=cuts)
        with self.assertRaises(ValueError):
            runtime("numpy-control", 0, True)


if __name__ == "__main__":
    unittest.main()
