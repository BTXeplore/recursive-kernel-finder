"""Paired Ascend device events. Run in an isolated 910B1 CANN 9.2.1 process."""
import argparse
import json
import random
import statistics
from pathlib import Path

import torch
import torch_npu
import vllm_ascend.vllm_ascend_C  # noqa: F401

N = torch.npu
SIZES = (1, 8, 12, 16, 24, 64, 96, 240, 384, 385, 512, 1035, 1536, 1537,
         1711, 3072, 3073, 4179, 8192, 12545, 16378, 16384, 20000, 32768)
SIDES = {"A": (True, False), "B": (False, False), "C": (False, True), "D": (True, True)}


def native(x, r, p, c, fn, scale, base, w, hc, it, eps, heps, cast, aux):
    h = torch.ops._C_ascend.npu_hc_post(x[None], r[None], p[None], c[None]).squeeze(0)
    mean = h.mean(dim=1) if aux else None
    hp, pn, cn = torch.ops._C_ascend.npu_hc_pre_v2(h, fn, scale, base, hc, it, eps, heps)
    if cast:
        y, yf = torch.ops._C_ascend.npu_rms_norm_cast(hp, w, eps)
    else:
        y, _ = torch_npu.npu_rms_norm(hp, w, eps)
        yf = None
    return h, pn, cn, y, yf, mean


def load(tag):
    if tag == "native":
        return native
    name = "mk_p0_3" if tag == "gold" else "rkf_" + tag
    so, = (Path(tag) / "build").glob("_" + name + "_ext*.so")
    torch.ops.load_library(str(so.resolve()))
    return getattr(torch.ops, name).mhc_bridge


def operands(m, seed, profile="normal"):
    torch.manual_seed(seed)
    def rand(*shape, bf=False):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16 if bf else torch.float32)
    x, r = rand(m, 4096, bf=True), rand(m, 4, 4096, bf=True)
    if profile == "outlier":
        x[:, 0] *= 32
    if profile == "near_zero":
        x *= 1e-5
        r *= 1e-5
    if profile == "zero":
        x.zero_()
        r.zero_()
    c = (torch.eye(4, device="npu")[None] * .5 + .125).expand(m, 4, 4).contiguous()
    return (x, r, rand(m, 4).sigmoid(), c, rand(24, 16384) * .01,
            torch.full((3,), .1, device="npu"), rand(24) * .05,
            (1 + rand(4096, bf=True) * .05), 4, 20, 1e-6, 1e-6)


def errors(ref, out):
    if len(out) != 6:
        raise ValueError("expected six output positions")
    ds = []
    for a, b in zip(ref, out, strict=True):
        if a is None:
            assert b is None
            ds.append(None)
            continue
        assert b is not None and a.dtype == b.dtype and a.shape == b.shape
        # Chunk the check so the 51,200-row witness needs no full-size FP32 copy.
        delta = 0.0
        for i in range(0, len(a), 2048):
            v = (a[i:i+2048].float() - b[i:i+2048].float()).abs().max().item()
            if not 0 <= v < float("inf"):
                raise ValueError("non-finite result")
            delta = max(delta, v)
        ds.append(delta)
    return ds


def run(m, side, seed, methods, rounds, flush, profile="normal", graph=True, hot=True, repeat=1):
    args = (*operands(m, seed, profile), *SIDES[side])
    rec = dict(m=m, side=side, seed=seed, profile=profile, graph=graph, repeat=repeat, errors={})
    blocks, out = {}, {}
    for key, f in methods.items():
        if graph and m:
            for _ in range(3):
                f(*args)
            N.synchronize()
            blocks[key] = N.NPUGraph()
            with N.graph(blocks[key], stream=N.current_stream()):
                for _ in range(repeat):
                    out[key] = f(*args)
            blocks[key].replay()
        else:
            out[key] = f(*args)
        N.synchronize()
    for key in methods:
        if key != "gold":
            ds = errors(out["gold"], out[key])
            rec["errors"][key] = ds
            if key != "native" and any(v for v in ds if v is not None):
                raise ValueError((m, side, key, ds))
    if not rounds or not m:
        return rec
    rng = random.Random(seed)
    for label in (("cold", "hot") if hot else ("cold",)):
        samples = {k: [] for k in blocks}
        order = list(blocks)
        start, end = N.Event(enable_timing=True), N.Event(enable_timing=True)
        for step in range(-10, rounds):
            rng.shuffle(order)
            for k in order:
                if label == "cold":
                    flush.add_(1)
                    N.synchronize()
                start.record()
                blocks[k].replay()
                end.record()
                end.synchronize()
                dt = start.elapsed_time(end) * 1000
                if not 0 < dt < float("inf"):
                    raise ValueError(dt)
                if step >= 0:
                    samples[k].append(round(dt, 4))
        rec[label if repeat == 1 else "group_" + label] = samples
    return rec


def fuzz(seed):
    rng = random.Random(seed)
    sizes = [0, 1, 15, 16, 17, 23, 24, 25, 47, 48, 49, 256, 257, 383, 384, 385,
             1535, 1536, 1537, 3071, 3072, 3073, 16383, 16384, 16385]
    for lo, hi, n in [(1, 24, 10), (25, 384, 18), (385, 1536, 16), (1537, 3072, 14),
                      (3073, 16384, 18), (16385, 51200, 8)]:
        sizes.extend(rng.sample(range(lo, hi + 1), n))
    rng.shuffle(sizes)
    for m in sizes:
        yield m, rng.choice("ABCD"), rng.choice(["normal", "outlier", "near_zero"]), bool(rng.getrandbits(1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--sides", default="ABC")
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--fuzz", action="store_true")
    p.add_argument("--cold-only", action="store_true")
    p.add_argument("--repeat", type=int, default=1, help="calls per captured graph, separate diagnostic")
    p.add_argument("--dirty", action="store_true")
    a = p.parse_args()
    if a.repeat < 1 or a.rounds < 0 or a.repeat > 1 and max(a.sizes) > 4096:
        p.error("invalid graph size or timing budget")
    N.set_device(0)
    assert N.device_count() == 1
    methods = {k: load(k) for k in ["gold", *a.arms]}
    cases = fuzz(a.seed) if a.fuzz else ((m, s, "normal", True) for m in a.sizes for s in a.sides)
    if a.dirty:
        cases = ((m, s, "normal" if m else "zero", True) for s in "ABC"
                 for m in (20000, 3073, 3072, 1537, 385, 384, 64, 15, 0, 8))
    with N.stream(N.Stream()), open(a.output, "x") as f:
        flush = torch.zeros(2**28, dtype=torch.int8, device="npu")
        for j, (m, s, profile, graph) in enumerate(cases):
            result = run(m, s, a.seed+j, methods, 0 if a.fuzz or a.dirty else a.rounds,
                         flush, profile, graph, not a.cold_only, a.repeat)
            print(json.dumps(result, allow_nan=False), file=f, flush=True)
            print(m, s, {k: round(statistics.median(times), 2)
                         for k, times in result.get("cold", result.get("group_cold", {})).items()}, flush=True)
            N.synchronize()
            if m > 3000:
                N.empty_cache()
