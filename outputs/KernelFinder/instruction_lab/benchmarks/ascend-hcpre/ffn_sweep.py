"""Calibrate physical padding sizes, then verify the frozen choice on two different layers."""

import hashlib
import json
import random
import time
from statistics import median

import torch
from ffn_probe import KEYS, OUT, ROOT, compare, digest, save
from safetensors import safe_open
from vllm_ascend.utils import enable_custom_op


def sweep(layer, n, widths, seed, config, index):
    g = torch.Generator().manual_seed(seed)
    weights = []
    wh = {}
    for leaf in ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"):
        key = f"layers.{layer}.{leaf}"
        with safe_open(str(ROOT / index[key]), framework="pt", device="cpu") as f:
            w = f.get_tensor(key)
        wh[key] = digest(w)
        weights.append(w.to("npu:0", torch.float32))
    active = [
        (
            torch.randn(n, 4, 5120, generator=g).bfloat16().to("npu:0"),
            torch.softmax(torch.randn(n, 4, generator=g), -1).to("npu:0"),
        )
        for _ in range(2)
    ]
    call = lambda x, m: torch.ops._C_ascend.npu_hc_pre_v3(
        x,
        *weights,
        m,
        hc_mult=4,
        hc_sinkhorn_iters=config["hc_sinkhorn_iters"],
        norm_eps=config["rms_norm_eps"],
        hc_eps=config["hc_eps"],
    )

    def padded(raw, w):
        x, m = raw
        a = x.new_zeros((w, 4, 5120))
        b = m.new_zeros((w, 4))
        a[:n].copy_(x)
        b[:n].copy_(m)
        return a, b

    methods = {"native": lambda bank: call(*active[bank])}
    checks = {}
    oracle = [[t.cpu().contiguous() for t in call(*raw)] for raw in active]
    for w in widths:
        if w == n:
            continue
        ready = [padded(raw, w) for raw in active]
        scratch = padded(active[0], w)
        sa, sb = (v.narrow(0, 0, n) for v in scratch)

        def convert(bank, sa=sa, sb=sb, scratch=scratch):
            src, m = active[bank]
            sa.copy_(src)
            sb.copy_(m)
            return tuple(t.narrow(0, 0, n) for t in call(*scratch))

        def prefilled(bank, ready=ready):
            return tuple(t.narrow(0, 0, n) for t in call(*ready[bank]))

        methods[f"copy-{w}"] = convert
        methods[f"prefilled-{w}"] = prefilled
    for key, fn in methods.items():
        checks[key] = []
        for bank in (1, 0):
            checks[key].append(
                {
                    k: compare(a, t.cpu().contiguous())
                    for k, a, t in zip(KEYS, oracle[bank], fn(bank), strict=True)
                }
            )
        for j in range(4):
            fn(j % 2)
    torch.npu.synchronize()
    rng = random.Random(seed)
    # Each method appears equally often at each timing position.
    reps = 8
    rounds = []
    names = list(methods)
    for block in range(4):
        base = names.copy()
        rng.shuffle(base)
        offsets = list(range(len(base)))
        rng.shuffle(offsets)
        for offset in offsets:
            order = base[offset:] + base[:offset]
            spans = {}
            for key in order:
                fn = methods[key]
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                begin = time.perf_counter_ns()
                start.record()
                for i in range(reps):
                    _last_output = fn(i % 2)
                end.record()
                torch.npu.synchronize()
                spans[key] = {
                    "event_ns": round(start.elapsed_time(end) * 1e6),
                    "host_ns": time.perf_counter_ns() - begin,
                }
            rounds.append({"order": order, "spans": spans})
    obj = {
        "layer": layer,
        "rows": n,
        "physical_widths": widths,
        "seed": seed,
        "weights_sha256": wh,
        "checks": checks,
        "reps": reps,
        "rounds": rounds,
    }
    save(f"l{layer}-n{n}.json", obj)
    return obj


def choose(obj):
    eligible = ["native"]
    for key, v in obj["checks"].items():
        if key.startswith("copy-") and all(
            p["different"] == 0 for bank in v for p in bank.values()
        ):
            eligible.append(key)
    return min(
        eligible, key=lambda k: median(r["spans"][k]["event_ns"] for r in obj["rounds"])
    )


def main():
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
    winners = {
        n: choose(sweep(0, n, [64, 128, 256], 8229 + n, cfg, idx)) for n in (16, 32)
    }
    save("frozen.json", winners)
    frozen = hashlib.sha256((OUT / "frozen.json").read_bytes()).hexdigest()
    for layer in (20, 39):
        for n in (16, 32):
            width = winners[n]
            # The natural service full-tensor size is an additional prefilled control.
            control = 128 if n == 16 else 256
            widths = sorted(
                {control, *([int(width.split("-")[1])] if width != "native" else [])}
            )
            sweep(layer, n, widths, 19321 + layer * 31 + n, cfg, idx)
    save(
        "completed.json",
        {
            "sku": torch.npu.get_device_name(0),
            "visible_devices": 1,
            "frozen_sha": frozen,
            "cases": [f"l{l}-n{n}.json" for l in (0, 20, 39) for n in (16, 32)],
        },
    )


if __name__ == "__main__":
    main()
