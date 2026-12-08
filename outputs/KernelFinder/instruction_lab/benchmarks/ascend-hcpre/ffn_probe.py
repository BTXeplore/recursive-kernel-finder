"""One 910B1, actual checkpoint FFN mHC weights, synthetic controlled activations."""

import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open
from vllm_ascend.utils import enable_custom_op

ROOT = Path(os.environ.get("RKF_MODEL_DIR", "/models/ds41"))
OUT = Path(os.environ.get("RKF_RESULT_DIR", "/result"))
KEYS = ("x", "post", "comb", "pre")


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=OUT, mode="w", encoding="utf-8", delete=False
    ) as tmp:
        staging = Path(tmp.name)
    try:
        staging.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.link(staging, OUT / name)
    finally:
        staging.unlink()


def digest(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def compare(a, b):
    assert (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.isfinite(a).all()
        and torch.isfinite(b).all()
    )
    word = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return {
        "values": a.numel(),
        "different": int(
            (a.contiguous().view(word) != b.contiguous().view(word)).sum()
        ),
        "max_abs": float((a.float() - b.float()).abs().max()),
        "reference_sha": digest(a),
        "candidate_sha": digest(b),
    }


def case(layer, rows, seed, regime, index, config, device):
    weights, hashes = [], {}
    for leaf in ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"):
        k = f"layers.{layer}.{leaf}"
        with safe_open(str(ROOT / index[k]), framework="pt", device="cpu") as db:
            weight = db.get_tensor(k)
        hashes[k] = digest(weight)
        weights.append(weight.to(device=device, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    res = torch.randn(rows, 4, 5120, generator=g)
    mix = torch.softmax(torch.randn(rows, 4, generator=g), dim=-1)
    if regime == "mixed-scale":
        res[:, ::2] *= 8
        res[:, 1::2] *= 1 / 64
    if regime == "zeros-and-signs":
        res[::3] = 0
        mix[1::2] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        res[2::3, 1] = -res[2::3, 0]
    inp = res.bfloat16().to(device)
    pre = mix.to(device)
    chunk = rows // 8

    def run(shard=None):
        x = inp if shard is None else inp.narrow(0, shard * chunk, chunk)
        m = pre if shard is None else pre.narrow(0, shard * chunk, chunk)
        return torch.ops._C_ascend.npu_hc_pre_v3(
            x,
            *weights,
            m,
            hc_mult=4,
            hc_sinkhorn_iters=config["hc_sinkhorn_iters"],
            norm_eps=config["rms_norm_eps"],
            hc_eps=config["hc_eps"],
        )

    ref = [t.contiguous().cpu() for t in run()]
    for t, s, d in zip(
        ref,
        [(rows, 5120), (rows, 4), (rows, 4, 4), (rows, 4)],
        [torch.bfloat16, torch.float32, torch.float32, torch.float32],
        strict=True,
    ):
        assert tuple(t.shape) == s and t.dtype == d
    repeat = [t.contiguous().cpu() for t in run()]
    slices = [[t.contiguous().cpu() for t in run(i)] for i in range(8)]
    joined = [torch.cat(values) for values in zip(*slices, strict=True)]
    parity = {k: compare(a, b) for k, a, b in zip(KEYS, ref, joined, strict=True)}
    self_repeat = {k: compare(a, b) for k, a, b in zip(KEYS, ref, repeat, strict=True)}
    for _ in range(4):
        run()
        run(0)
    torch.npu.synchronize()
    spans = []
    rng = random.Random(seed)
    order = [0, 1] * 12
    rng.shuffle(order)
    reps = 8
    for i, reverse in enumerate(order):
        pair = {}
        for mode in ("shard", "full") if reverse else ("full", "shard"):
            idx = (i % 8) if mode == "shard" else None
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            before = time.perf_counter_ns()
            start.record()
            for _ in range(reps):
                _last_output = run(idx)
            end.record()
            torch.npu.synchronize()
            wall = time.perf_counter_ns() - before
            pair[mode] = {
                "event_ns": round(start.elapsed_time(end) * 1e6),
                "host_ns": wall,
            }
        spans.append(
            {"shard": i % 8, "first": "shard" if reverse else "full", "samples": pair}
        )
    return {
        "layer": layer,
        "rows": rows,
        "seed": seed,
        "regime": regime,
        "weights_sha256": hashes,
        "words": parity,
        "repeat": self_repeat,
        "rounds": spans,
        "reps": reps,
    }


def main():
    torch.set_num_threads(2)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    assert enable_custom_op()
    cfg = json.loads((ROOT / "config.json").read_bytes())
    cfg = cfg.get("text_config", cfg)
    assert cfg["hidden_size"] == 5120 and cfg["hc_mult"] == 4
    idx = json.loads(
        (ROOT / "quant_model_weights.safetensors.index.json").read_bytes()
    )["weight_map"]
    info = {
        "sku": torch.npu.get_device_name(0),
        "visible_devices": torch.npu.device_count(),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "cases": [],
    }
    assert "910B1" in info["sku"]
    for layer, rows in ((0, 256), (20, 256), (39, 128)):
        for i, r in enumerate(("unit", "mixed-scale", "zeros-and-signs")):
            c = case(
                layer, rows, 4127 + layer * 17 + i, r, idx, cfg, torch.device("npu:0")
            )
            name = f"layer{layer}-{r}.json"
            save(name, c)
            info["cases"].append(name)
    save("completed.json", info)


if __name__ == "__main__":
    main()
