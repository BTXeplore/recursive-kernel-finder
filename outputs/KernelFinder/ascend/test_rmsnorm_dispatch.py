import json
from pathlib import Path
import unittest

from formula import derive
from .rmsnorm_dispatch import _build_plan, _dispatch, prepare_forward_oot
from .verified_search import cut_candidates, rms_recipe

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is needed for the dispatch smoke test")
class DispatchTests(unittest.TestCase):
    def setUp(self):
        layer = torch.nn.Module().eval()
        layer.register_parameter("weight", torch.nn.Parameter(torch.linspace(0.5, 1.5, 4096)))
        layer.has_weight = True
        layer.variance_epsilon = 1e-5
        layer.variance_size_override = None
        layer.bias = None
        self.layer = layer

    def test_archive_keeps_exact_native_function(self):
        path = Path(__file__).with_name("evidence") / "stream-graph-rmsnorm.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        native = lambda x, residual=None: (x, residual)
        self.assertIs(prepare_forward_oot(
            self.layer, native, report, graph_mode=True, batch_invariant=False
        ), native)

    def test_generated_plan_and_shape_guard(self):
        weight = self.layer.weight
        recipe = rms_recipe(2, 1)
        plans, _ = cut_candidates(recipe, derive(recipe), 2)
        native = lambda x, residual=None: (x, residual)
        with torch.inference_mode():
            plan = _build_plan(torch, weight, recipe, "2/4", plans["2/4"])
            forward = _dispatch(self.layer, native, weight, {2: plan})
            x = torch.randn(2, 4096, generator=torch.Generator().manual_seed(42))
            expected = torch.nn.functional.rms_norm(x, (4096,), weight, 1e-5)
            torch.testing.assert_close(forward(x), expected, rtol=3e-5, atol=5e-6)
            self.assertIs(forward(x, x)[1], x)
            for unsupported in (x[:1], x.double(), x.T.contiguous().T):
                self.assertIs(forward(unsupported)[0], unsupported)
            self.layer.bias = torch.zeros_like(weight)
            self.assertIs(forward(x)[0], x)

    def test_stage_contract_mismatch_is_rejected(self):
        recipe = rms_recipe(2, 1)
        with self.assertRaises(ValueError):
            _build_plan(torch, self.layer.weight, recipe, "2/4", {"stages": []})
