"""Use a stream-aware CPU double. This checks orchestration, not numerical equivalence."""
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class Buffer:
    def __init__(self, shape, device, dtype=None):
        self.device = device
        self.shape = shape
        self.dtype = dtype
        self.version = 0

    def copy_(self, src):
        self.version = src.version

    def clone(self):
        return Buffer(self.shape, self.device, self.dtype)

    def is_contiguous(self):
        return True


class Streams:
    def __init__(self):
        self.device = SimpleNamespace(index=1)
        self.active = "main1"
        self.first = "capture0"
        self.seen = None

    def synchronize(self, device):
        pass

    def current_device(self):
        return self.device.index

    def current_stream(self, device=None):
        return self.active

    def Stream(self, device):
        return "capture"+str(device.index)

    def NPUGraph(self):
        return SimpleNamespace(replay=lambda: None)

    @contextmanager
    def stream(self, target):
        prev = self.active
        self.active = target
        try:
            yield
        finally:
            self.active = prev

    def graph(self, graph, stream=None):
        # An omitted argument models the process-wide default used on device zero.
        self.seen = self.first if stream is None else stream
        return self.stream(self.seen)


def load_double(npu):
    torch = ModuleType("torch")
    torch.nn = ModuleType("torch.nn")
    torch.nn.functional = ModuleType("torch.nn.functional")
    torch.npu = npu
    torch.bfloat16, torch.float32 = "bf16", "fp32"
    torch.is_inference_mode_enabled = lambda: True
    path = Path(__file__).with_name("joint.py")
    spec = spec_from_file_location("ascend.joint1214.joint", path)
    module = module_from_spec(spec)
    with patch.dict("sys.modules", {"torch": torch, "torch.nn": torch.nn,
                                    "torch.nn.functional": torch.nn.functional,
                                    "ascend.joint1214.sink": SimpleNamespace(sink=None)}):
        spec.loader.exec_module(module)
    module.joint = lambda *args: tuple(range(7))
    return module


class CaptureTests(unittest.TestCase):
    def test_release_under_owner(self):
        index, log = [3], []

        @contextmanager
        def device(i):
            original = index[0]
            index[0] = i
            try:
                yield
            finally:
                index[0] = original

        def sync(i):
            self.assertEqual(index[0], i)
            log.append(("sync", i))

        def graph(i):
            def reset():
                self.assertEqual(index[0], i)
                log.append(("reset", i))
            return SimpleNamespace(device=SimpleNamespace(index=i), graph=SimpleNamespace(reset=reset))

        npu = SimpleNamespace(device=device, current_device=lambda: index[0], synchronize=sync)
        spec = spec_from_file_location("ascend.joint1214.release", Path(__file__).with_name("release.py"))
        module = module_from_spec(spec)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(npu=npu)}):
            spec.loader.exec_module(module)
        cache = {key: graph(i) for key, i in enumerate([1, 0, 1, 3])}
        self.assertEqual(module.release_captures(cache), 4)
        self.assertEqual(cache, {})
        self.assertEqual(module.release_captures(cache), 0)
        self.assertEqual(index[0], 3)
        self.assertEqual(log, [("sync", 1), ("reset", 1), ("reset", 1),
                               ("sync", 0), ("reset", 0), ("sync", 3), ("reset", 3)])

    def test_second_device_and_fresh_inputs(self):
        npu = Streams()
        m = load_double(npu)
        values = [Buffer(s, npu.device, "bf16" if i < 2 else "fp32") for i, s in
                  enumerate([(1, 5120), (1, 4, 5120), (1, 4), (1, 4, 4), (1, 4)])]
        names = ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight",
                 "ffn.gate.weight", "ffn.gate.bias")
        weights = {k: Buffer((384, 5120), npu.device) for k in names}
        graph = m.JointFFN(None, values, weights, fused=True)
        self.assertEqual(npu.seen, "capture1")
        for token in range(5):
            for i, x in enumerate(values):
                x.version = token * 10 + i
            self.assertEqual(graph(values), tuple(range(7)))
            self.assertEqual([v.version for v in graph.inputs], [v.version for v in values])
        with npu.stream("other"):
            self.assertRaises(RuntimeError, graph, values)
        npu.device = SimpleNamespace(index=0)
        self.assertRaises(RuntimeError, graph, values)
        self.assertRaises(ValueError, graph, values[:4])
        self.assertEqual(graph.replays, 5)
