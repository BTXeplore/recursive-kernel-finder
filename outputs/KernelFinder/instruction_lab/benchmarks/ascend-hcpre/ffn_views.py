"""Matched full/shard timing with input and output view construction isolated."""

import json
import random
import time

import torch
from ffn_probe import KEYS, ROOT, compare, digest, save
from safetensors import safe_open
from vllm_ascend.utils import enable_custom_op


def run_case(layer, n, idx, cfg):
    seed = 39107 + layer * 37 + n
    gen = torch.Generator().manual_seed(seed)
    weights = []
    pins = {}
    for leaf in ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"):
        k = f"layers.{layer}.{leaf}"
        with safe_open(str(ROOT / idx[k]), framework="pt", device="cpu") as f:
            w = f.get_tensor(k)
        weights.append(w.to("npu:0", torch.float32))
        pins[k] = digest(w)
    x = torch.randn(n, 4, 5120, generator=gen).bfloat16().to("npu:0")
    m = torch.softmax(torch.randn(n, 4, generator=gen), -1).to("npu:0")
    chunk = n // 8
    views = [
        (x.narrow(0, j * chunk, chunk), m.narrow(0, j * chunk, chunk)) for j in range(8)
    ]

    def op(a, b):
        return torch.ops._C_ascend.npu_hc_pre_v3(
            a,
            *weights,
            b,
            hc_mult=4,
            hc_sinkhorn_iters=cfg["hc_sinkhorn_iters"],
            norm_eps=cfg["rms_norm_eps"],
            hc_eps=cfg["hc_eps"],
        )

    methods = {
        "full": lambda j: op(x, m),
        "shard_prebuilt": lambda j: op(*views[j]),
        "shard_dynamic": lambda j: op(
            x.narrow(0, j * chunk, chunk), m.narrow(0, j * chunk, chunk)
        ),
        "full_crop": lambda j: tuple(v.narrow(0, j * chunk, chunk) for v in op(x, m)),
    }
    ref = [t.cpu().contiguous() for t in op(x, m)]
    gathered = [
        torch.cat(tuple(t.cpu().contiguous() for t in parts))
        for parts in zip(*(op(*p) for p in views), strict=True)
    ]
    parity = {k: compare(a, b) for k, a, b in zip(KEYS, ref, gathered, strict=True)}
    for fn in methods.values():
        for j in range(8):
            fn(j)
    torch.npu.synchronize()
    rng = random.Random(seed)
    rounds = []
    for b in range(8):
        names = list(methods)
        rng.shuffle(names)
        rotations = list(range(4))
        rng.shuffle(rotations)
        for off in rotations:
            order = names[off:] + names[:off]
            timings = {}
            for name in order:
                fn = methods[name]
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                before = time.perf_counter_ns()
                start.record()
                for j in range(8):
                    _last_output = fn(j)
                end.record()
                torch.npu.synchronize()
                timings[name] = {
                    "host_ns": time.perf_counter_ns() - before,
                    "event_ns": round(start.elapsed_time(end) * 1e6),
                }
            rounds.append({"order": order, "spans": timings})
    result = {
        "layer": layer,
        "rows": n,
        "seed": seed,
        "weights_sha256": pins,
        "parity": parity,
        "rounds": rounds,
        "reps": 8,
    }
    name = f"l{layer}-rows{n}.json"
    save(name, result)
    return name


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    assert (
        torch.npu.device_count() == 1
        and "910B1" in torch.npu.get_device_name(0)
        and enable_custom_op()
    )
    cfg = json.loads((ROOT / "config.json").read_bytes())
    cfg = cfg.get("text_config", cfg)
    idx = json.loads(
        (ROOT / "quant_model_weights.safetensors.index.json").read_bytes()
    )["weight_map"]
    cases = [run_case(l, n, idx, cfg) for l, n in ((0, 256), (20, 256), (39, 128))]
    save(
        "completed.json",
        {"sku": torch.npu.get_device_name(0), "visible_devices": 1, "cases": cases},
    )
