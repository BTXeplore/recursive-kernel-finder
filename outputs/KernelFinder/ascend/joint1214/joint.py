"""An inference-only FFN boundary for the 1214 text decoder, batch one.

Returned tensors alias graph storage until the next call on the same layer.
One instance belongs to one stream, one immutable set of weights and one
device. Do not share across concurrent requests. No automatic dispatch.
"""
import torch
import torch.nn.functional as F

from .sink import sink


def mix_ffn(y, w, fused):
    """Preserve the accepted BF16 producer and FP32 mixing order."""
    f = y.flatten(1).float()
    m = F.linear(f, w["hc_ffn_fn"]) * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-20)
    sc, bias = w["hc_ffn_scale"], w["hc_ffn_base"]
    pre = torch.sigmoid(m[:, :4] * sc[0] + bias[:4]) + 1e-6
    post = 2 * torch.sigmoid(m[:, 4:8] * sc[1] + bias[4:8])
    c = (m[:, 8:] * sc[2] + bias[8:]).view(-1, 4, 4).softmax(-1) + 1e-6
    if fused:
        # Left-fold columns and native rows were checked on Ascend910_9382.
        c = sink(c, col_order=2, row_order=-1)
    else:
        c = c / (c.sum(-2, keepdim=True) + 1e-6)
        for _ in range(19):
            c = c / (c.sum(-1, keepdim=True) + 1e-6)
            c = c / (c.sum(-2, keepdim=True) + 1e-6)
    return post.contiguous(), c.contiguous(), pre.contiguous()


def route(h, w):
    scores = F.softplus(F.linear(h.float(), w["ffn.gate.weight"].float())).sqrt()
    ids = (scores + w["ffn.gate.bias"]).topk(6, dim=-1).indices
    weights = scores.gather(1, ids)
    weights /= weights.sum(-1, keepdim=True) + 1e-20
    return ids, weights * 1.5


def joint(bridge, inputs, w, fused):
    y, h = bridge(*inputs, w["ffn_norm.weight"])
    return y, h, *mix_ffn(y, w, fused), *route(h, w)


class JointFFN:
    """Capture seven observable outputs. The caller validates them before timing."""

    def __init__(self, bridge, inputs, weights, *, fused):
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("capture requires inference mode")
        self.device = inputs[0].device
        self.stream = torch.npu.current_stream(self.device)
        self.weights = {k: weights[k] for k in (
            "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight",
            "ffn.gate.weight", "ffn.gate.bias",
        )}
        self.fused = fused
        self.replays = 0
        shapes = [(1, 5120), (1, 4, 5120), (1, 4), (1, 4, 4), (1, 4)]
        self.spec = [(shape, torch.bfloat16 if j < 2 else torch.float32)
                     for j, shape in enumerate(shapes)]
        self._check(inputs)
        if (any(x.device != self.device for x in self.weights.values())
                or self.weights["ffn.gate.weight"].shape != (384, 5120)):
            raise ValueError("expected layer-local 1214 text weights")
        self.inputs = tuple(x.clone() for x in inputs)
        torch.npu.synchronize(self.device)
        self.capture_stream = torch.npu.Stream(device=self.device)
        with torch.npu.stream(self.capture_stream):
            for _ in range(3):
                joint(bridge, self.inputs, self.weights, fused)
            torch.npu.synchronize(self.device)
            self.graph = torch.npu.NPUGraph()
            # A process-wide default capture stream can point to the first device.
            # Bind the context itself, including when a caller changes devices.
            with torch.npu.graph(self.graph, stream=self.capture_stream):
                if (torch.npu.current_device() != self.device.index
                        or torch.npu.current_stream() != self.capture_stream):
                    raise RuntimeError("capture escaped the layer device")
                self.outputs = joint(bridge, self.inputs, self.weights, fused)
        torch.npu.synchronize(self.device)

    def _check(self, inputs):
        if len(inputs) != len(self.spec) or any(
            x.device != self.device or x.shape != shape or x.dtype != dtype or not x.is_contiguous()
            for x, (shape, dtype) in zip(inputs, self.spec)
        ):
            raise ValueError("joint FFN input contract changed")

    def __call__(self, inputs):
        self._check(inputs)
        if (not torch.is_inference_mode_enabled() or torch.npu.current_device() != self.device.index
                or torch.npu.current_stream(self.device) != self.stream):
            raise RuntimeError("replay requires the original ordered inference stream")
        for target, fresh in zip(self.inputs, inputs):
            target.copy_(fresh)
        self.graph.replay()
        self.replays += 1
        return self.outputs
