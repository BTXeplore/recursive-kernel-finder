"""CPU replay and direct graph accounting, independent of any inverse solver."""
from importlib.util import find_spec
import unittest

from tensor_trace import CASES, _audit, build_trace


@unittest.skipUnless(find_spec("torch"), "requires PyTorch on CPU")
class TensorTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = {case: build_trace(case) for case in CASES}

    def test_every_subset(self):
        for name, trace in self.examples.items():
            counts = trace.truth()
            self.assertEqual(trace.checked_masks, 1 << trace.n)
            self.assertEqual(len(set(trace.labels)), trace.n)
            self.assertTrue(all(0 < k < 1 << trace.n and v > 0 for k, v in counts.items()))
            self.assertLessEqual(sum(counts.values()), trace.calls)
            for mask in range(1 << trace.n):
                expected = sum(c for signature, c in counts.items() if signature & mask)
                self.assertEqual(trace.quote(mask), expected, (name, mask))

    def test_model_non_nested_sharing(self):
        t = self.examples["tala"]
        self.assertEqual(t.labels[-1], "logits")
        self.assertEqual(t.quote(1 << (t.n - 1)), t.quote((1 << t.n) - 1))
        # The two SWA projections share the embedding, then diverge.
        self.assertGreater(t.quote(1) + t.quote(2), t.quote(3))
        self.assertGreater(t.quote(3), max(t.quote(1), t.quote(2)))
        self.assertTrue(any(a & b and a & ~b and b & ~a for a in t.truth() for b in t.truth()))

    def test_retrieval_readers(self):
        t = self.examples["retrieval"]
        self.assertEqual(t.labels[:4], ("top2.ids", "top2.scores", "top2.lo", "top2.hi"))
        self.assertEqual(t.quote(3), t.quote(2))  # Scores already use IDs.
        self.assertGreater(t.quote(1) + t.quote(16), t.quote(17))
        self.assertGreater(t.quote(4) + t.quote(8), t.quote(12))

    def test_read_only_and_mask_domain(self):
        t = self.examples["retrieval"]
        old = t.quote(255)
        t.truth().clear()
        self.assertEqual(t.quote(255), old)
        self.assertEqual(sum(t.truth().values()), old)
        for bad in (-1, 256, 2.0, True, None):
            with self.assertRaises(ValueError):
                t.quote(bad)

    def test_two_ports_on_one_node_and_a_dead_user(self):
        import torch

        def fixture(x):
            v = torch.ops.aten.neg.default(x)
            torch.ops.aten.abs.default(v)  # Result deliberately unobserved.
            return v, v

        x = torch.tensor([3.0])
        gm = torch.fx.symbolic_trace(fixture)
        t = _audit(torch, gm, (x,), ("a", "b"), (-x, -x))
        self.assertEqual(t.calls, 2)
        self.assertEqual(t.truth(), {3: 1})
        self.assertEqual([t.quote(i) for i in range(4)], [0, 1, 1, 1])
        with self.assertRaises(AssertionError):
            _audit(torch, gm, (x,), ("a", "b"), (-x, x))

    def test_reject_mutation_before_execution(self):
        import torch

        gm = torch.fx.symbolic_trace(lambda x: (torch.ops.aten.add_.Tensor(x, x),))
        x = torch.tensor([3.0])
        with self.assertRaisesRegex(ValueError, "unsupported operation"):
            _audit(torch, gm, (x,), ("mutating",), (x,))
        self.assertEqual(x.item(), 3)


if __name__ == "__main__":
    unittest.main()
