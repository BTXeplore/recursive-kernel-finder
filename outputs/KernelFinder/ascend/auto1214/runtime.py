"""Device lowering for arbitrary selected regions of the traced layer.

The caller owns all immutable weights and a single inference stream per device.
A cached region borrows its output buffers until its next invocation.
"""
import torch
import torch.nn.functional as F

from .layer import BY_NODES, DEPS, NAMES


def lowering(ops, plain, guided, sink):
    """Bind the caller's three bridge primitives, reduction and original decoder arithmetic."""
    A, B = ops.A, ops.B
    collapse, norm, expand = ops.collapse, ops.norm, ops.expand
    official, rate, ffn, mixes = ops.official, ops.rate, ops.ffn, ops.mixes

    def mix(x, w, tag, mode):
        if mode == "native":
            return mixes(x, w, tag)
        if mode != "single":
            raise ValueError(mode)
        f = x.flatten(1).float()
        key = "hc_" + tag
        m = F.linear(f, w[key + "_fn"]) * torch.rsqrt(f.square().mean(-1, keepdim=True) + A.norm_eps)
        sc, b = w[key + "_scale"], w[key + "_base"]
        pre = torch.sigmoid(m[:, :4]*sc[0]+b[:4])+1e-6
        post = 2*torch.sigmoid(m[:, 4:8]*sc[1]+b[4:8])
        c = (m[:, 8:]*sc[2]+b[8:]).view(-1, 4, 4).softmax(-1)+1e-6
        return post.contiguous(), sink(c, col_order=2, row_order=-1), pre.contiguous()


    def op(name, args, w, modes):
        if name == "attn_mix":
            return mix(args[0][0], w, "attn", modes[name])
        if name == "attn_norm":
            return (norm(collapse(args[0][0], args[1][0]), w["attn_norm.weight"]),)
        if name == "residual":
            bridge = {"original": official, "plain": plain.bridge, "guided": guided.bridge}[modes[name]]
            data = (args[0][0], args[1][0], *args[2], w["ffn_norm.weight"])
            return bridge(*(x.contiguous() for x in data))
        if name == "ffn_mix":
            return mix(args[0][0], w, "ffn", modes[name])
        if name == "router":
            return rate(args[0][1], w)
        if name == "routed":
            h, v = args[0][1], args[1][1]
            slots, experts = args[2]
            total = torch.zeros((1, A.dim), dtype=torch.float32, device=h.device)
            for slot, expert in zip(slots, experts, strict=True):
                total += ffn(expert, h, v[:, slot:slot+1])
            return (total,)
        if name == "shared":
            return (ffn(w["shared"], args[0][1], None),)
        if name == "add":
            return (args[0][0] + args[1][0],)
        if name == "expand":
            return (expand(args[0][0].to(B), args[1][0], *args[2][:2]),)
        raise ValueError(name)


    def evaluate(spec, env, w):
        local = dict(env)
        block = BY_NODES[tuple(spec["nodes"])]
        for i in block["nodes"]:
            local[i] = op(NAMES[i], [local[j] for j in DEPS[i]], w, spec["modes"])
        return {i: local[i] for i in block["exports"]}
    return evaluate, op


LOOKUP = NAMES.index("lookup")


class Capture:
    """Private, explicitly owned. Immutable slots and expert tensors specialize a lookup."""

    def __init__(self, evaluate, spec, env, w):
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("inference required")
        self.device = w["ffn_norm.weight"].device
        self.stream = torch.npu.current_stream(self.device)
        self.replays = 0
        inputs = BY_NODES[tuple(spec["nodes"])]["inputs"]
        self.buffers = {j: tuple(x.contiguous().clone() for x in env[j]) for j in inputs if j != LOOKUP}
        static = dict(self.buffers)
        self.weights = w
        self.binding = None
        if LOOKUP in inputs:
            self.binding = static[LOOKUP] = env[LOOKUP]
        torch.npu.synchronize(self.device)
        self.owner = torch.npu.Stream(device=self.device)
        with torch.npu.stream(self.owner):
            for _ in range(2):
                evaluate(spec, static, w)
            torch.npu.synchronize(self.device)
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, stream=self.owner):
                if torch.npu.current_device() != self.device.index or torch.npu.current_stream() != self.owner:
                    raise RuntimeError("incorrect capture context")
                self.out = evaluate(spec, static, w)
        torch.npu.synchronize(self.device)

    def __call__(self, env):
        if (not torch.is_inference_mode_enabled() or torch.npu.current_device() != self.device.index
                or torch.npu.current_stream() != self.stream):
            raise RuntimeError("incorrect replay context")
        if self.binding is not None:
            slots, experts = env[LOOKUP]
            if slots != self.binding[0] or any(a is not b for a, b in zip(experts, self.binding[1], strict=True)):
                raise ValueError("expert identity changed")
        for j, tensors in self.buffers.items():
            for dst, src in zip(tensors, env[j], strict=True):
                if src.device != dst.device or src.dtype != dst.dtype or src.shape != dst.shape:
                    raise ValueError("input changed")
                dst.copy_(src)
        self.graph.replay()
        self.replays += 1
        return self.out
