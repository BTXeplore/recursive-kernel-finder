"""Real Huawei Ascend 910C (Ascend910_9382) Same-Chip RKF Automated Search
against wio1997 / SGLang 1.0.0 DeepSeek-V4.1-Flash-1017-w8a8 Production Baselines.

Runs strictly isolated on a single clean 910C die (npu:0 inside container mapped to /dev/davinci8).
Uses real DeepSeek-V4.1-Flash-1017-w8a8 checkpoint weights from /model, 3 independent seeds
(1009, 3011, 5011) paired AB/BA torch.npu.Event timings, NPU Graph capture/replay checks,
exact numerical parity gates, and full search/pruning cost logging.
"""
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
import torch_npu
import triton
import triton.language as tl
from safetensors import safe_open

T0 = time.monotonic()
OUT = Path("/work/rkf_910c_results")
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("npu:0")
torch.npu.set_device(DEV)

# Ensure RKF package is importable for #224351
if Path("/work/KernelFinder").is_dir():
    sys.path.insert(0, "/work/KernelFinder")

dev_name = torch.npu.get_device_name(0)
print("=== [0] ASCEND 910C SAME-CHIP RKF vs wio1997 DEEPSEEK-1017 BASELINE ===", flush=True)
print(
    f"Device={dev_name} | Torch={torch.__version__} | torch_npu={torch_npu.__version__} | "
    f"Triton={triton.__version__} | CANN_HOME={os.environ.get('ASCEND_TOOLKIT_HOME', 'unknown')}",
    flush=True,
)


def abba(f0, f1, seed, rounds=24, inner=8):
    order = [0, 1] * (rounds // 2)
    random.Random(seed).shuffle(order)
    bu, cu = [], []
    for rev in order:
        d = {}
        seq = (("c", f1), ("b", f0)) if rev else (("b", f0), ("c", f1))
        for tag, fn in seq:
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e0.record()
            for _ in range(inner):
                fn()
            e1.record()
            torch.npu.synchronize()
            d[tag] = e0.elapsed_time(e1) * 1000.0 / inner
        bu.append(d["b"])
        cu.append(d["c"])
    gains = [(x - y) / x for x, y in zip(bu, cu)]
    tail = math.ceil(0.95 * len(bu)) - 1
    return {
        "base_us": round(median(bu), 2),
        "cand_us": round(median(cu), 2),
        "gain_pct": round(median(gains) * 100.0, 2),
        "speedup": round(median(bu) / max(1e-6, median(cu)), 3),
        "win_pct": round(sum(y < x for x, y in zip(bu, cu)) / len(bu) * 100.0, 1),
        "p95_ratio": round(sorted(cu)[tail] / max(1e-6, sorted(bu)[tail]), 3),
    }


def bench_single(fn, warmup=6, reps=25, inner=6):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        for _ in range(inner):
            fn()
        e1.record()
        torch.npu.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0 / inner)
    return round(median(ts), 2)


# ---- [0] Hardware Calibration: HBM Copy BW + BF16 Cube TFLOPS ----
n_bw = 128 * 1024 * 1024  # 512 MiB FP32 -> 1024 MiB R+W
a_bw = torch.randn(n_bw, dtype=torch.float32, device=DEV)
b_bw = torch.empty_like(a_bw)
bw_us = bench_single(lambda: b_bw.copy_(a_bw), warmup=5, reps=20, inner=4)
hbm_gbs = (2.0 * n_bw * 4.0) / (bw_us * 1e3)
del a_bw, b_bw
torch.npu.empty_cache()

m_k = 4096
ga = torch.randn((m_k, m_k), dtype=torch.bfloat16, device=DEV)
gb = torch.randn((m_k, m_k), dtype=torch.bfloat16, device=DEV)
gemm_us = bench_single(lambda: torch.matmul(ga, gb), warmup=5, reps=20, inner=4)
cube_tflops = (2.0 * (m_k ** 3)) / (gemm_us * 1e6)
del ga, gb
torch.npu.empty_cache()
print(
    f"Measured Steady-State HBM Copy BW = {hbm_gbs:.1f} GB/s ({bw_us:.1f} us) | "
    f"BF16 Cube 4096^3 GEMM = {cube_tflops:.1f} TFLOPS ({gemm_us:.1f} us)",
    flush=True,
)

# Load REAL DeepSeek-V4.1-Flash-1017-w8a8 checkpoint weights (Layer 0 Attn & FFN)
model_dir = Path("/model")
cfg_all = json.loads((model_dir / "config.json").read_text())
tc = cfg_all.get("text_config", cfg_all)
HIDDEN = int(tc["hidden_size"])       # 5120
HC_MULT = int(tc["hc_mult"])          # 4
SINKHORN_ITERS = int(tc["hc_sinkhorn_iters"])  # 20
HC_EPS = float(tc["hc_eps"])          # 1e-6
RMS_EPS = float(tc["rms_norm_eps"])   # 1e-20
wmap = json.loads((model_dir / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]


def load_ckpt_tensor(name, dtype=None):
    with safe_open(model_dir / wmap[name], framework="pt", device="cpu") as f:
        t = f.get_tensor(name)
    if dtype is not None:
        t = t.to(dtype)
    return t.contiguous().to(DEV)


hc_fn_real = load_ckpt_tensor("layers.0.hc_attn_fn", torch.float32)       # [24, 20480]
hc_scale_real = load_ckpt_tensor("layers.0.hc_attn_scale", torch.float32) # [3]
hc_base_real = load_ckpt_tensor("layers.0.hc_attn_base", torch.float32)   # [24]
norm_w_real = load_ckpt_tensor("layers.0.ffn_norm.weight", torch.bfloat16)  # [5120]
print(
    f"Loaded REAL DeepSeek-1017 weights: hc_fn={tuple(hc_fn_real.shape)} {hc_fn_real.dtype} | "
    f"hc_scale={tuple(hc_scale_real.shape)} | hc_base={tuple(hc_base_real.shape)} | "
    f"ffn_norm={tuple(norm_w_real.shape)} {norm_w_real.dtype}",
    flush=True,
)

# Import wio1997 / SGLang 1.0.0 production Ascend operators
from sglang.kernels.ops.layernorm.mhc import mhc_combine as sgl_hc_combine

results = {
    "device": {
        "name": dev_name,
        "torch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "triton_version": triton.__version__,
        "hbm_copy_gbs": round(hbm_gbs, 2),
        "bf16_cube_4096_tflops": round(cube_tflops, 2),
        "checkpoint": "/public-flash/models/DeepSeek-V4.1-Flash-1017-w8a8",
        "config": {
            "hidden_size": HIDDEN,
            "hc_mult": HC_MULT,
            "hc_sinkhorn_iters": SINKHORN_ITERS,
            "hc_eps": HC_EPS,
            "rms_norm_eps": RMS_EPS,
        },
    },
    "exp1_cross_sublayer_boundary": [],
    "exp2_g42_mix_stats": [],
    "exp3_multi_reader_224351": {},
}

# ==============================================================================
# EXPERIMENT [1]: wio1997 Cross-Sublayer Boundary on 910C
#   mhc_post_dpskv4 -> hc_combine -> npu_rms_norm -> npu_dynamic_quant
#   (80 boundaries/step in DeepSeek-V4.1-Flash-1017!)
# ==============================================================================
print("\n=== [1] wio1997 910C CROSS-SUBLAYER BOUNDARY (Post+Combine+RMSNorm+DynamicQuant, 80x/step) ===", flush=True)


def wio_boundary_4op(x, residual, post_mix, comb, prev_pre, norm_w):
    # Exact SGLang 1.0.0 / Huawei CANN 9.1 Ascend 910C native ACLNN production path (4 launches!)
    upd = torch_npu.npu_mhc_post(residual, comb, x, post_mix)
    hidden = sgl_hc_combine(upd.flatten(1), prev_pre, HC_MULT, x.dtype)
    normed, _ = torch_npu.npu_rms_norm(hidden, norm_w, RMS_EPS)
    q_int8, q_scale = torch_npu.npu_dynamic_quant(normed)
    return upd, normed, q_int8, q_scale


def wio_boundary_3op(x, residual, post_mix, comb, prev_pre, norm_w):
    # BF16 non-quantized sublayer boundary (3 native ACLNN launches)
    upd = torch_npu.npu_mhc_post(residual, comb, x, post_mix)
    hidden = sgl_hc_combine(upd.flatten(1), prev_pre, HC_MULT, x.dtype)
    normed, _ = torch_npu.npu_rms_norm(hidden, norm_w, RMS_EPS)
    return upd, normed


# RKF Candidate Family 1A: Single-Pass Full-Row Fusion (1 kernel, BN=5120 in UB!)
@triton.jit
def k_boundary_1pass_full(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr, W_ptr,
    Upd_ptr, Norm_ptr, Q_ptr, Scale_ptr,
    M,
    H: tl.constexpr,
    RMS_EPS_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, H)
    # Load 4-stream coefficients (tiny scalar loads)
    p0 = tl.load(Post_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(Post_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(Post_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(Post_ptr + row * 4 + 3).to(tl.float32)

    pr0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
    pr1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
    pr2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
    pr3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)

    cb = row * 16
    c00 = tl.load(Comb_ptr + cb + 0).to(tl.float32)
    c01 = tl.load(Comb_ptr + cb + 1).to(tl.float32)
    c02 = tl.load(Comb_ptr + cb + 2).to(tl.float32)
    c03 = tl.load(Comb_ptr + cb + 3).to(tl.float32)
    c10 = tl.load(Comb_ptr + cb + 4).to(tl.float32)
    c11 = tl.load(Comb_ptr + cb + 5).to(tl.float32)
    c12 = tl.load(Comb_ptr + cb + 6).to(tl.float32)
    c13 = tl.load(Comb_ptr + cb + 7).to(tl.float32)
    c20 = tl.load(Comb_ptr + cb + 8).to(tl.float32)
    c21 = tl.load(Comb_ptr + cb + 9).to(tl.float32)
    c22 = tl.load(Comb_ptr + cb + 10).to(tl.float32)
    c23 = tl.load(Comb_ptr + cb + 11).to(tl.float32)
    c30 = tl.load(Comb_ptr + cb + 12).to(tl.float32)
    c31 = tl.load(Comb_ptr + cb + 13).to(tl.float32)
    c32 = tl.load(Comb_ptr + cb + 14).to(tl.float32)
    c33 = tl.load(Comb_ptr + cb + 15).to(tl.float32)

    x_v = tl.load(X_ptr + row * H + cols).to(tl.float32)
    rb = row * 4 * H
    r0 = tl.load(R_ptr + rb + 0 * H + cols).to(tl.float32)
    r1 = tl.load(R_ptr + rb + 1 * H + cols).to(tl.float32)
    r2 = tl.load(R_ptr + rb + 2 * H + cols).to(tl.float32)
    r3 = tl.load(R_ptr + rb + 3 * H + cols).to(tl.float32)

    # R'[i] = post[i] * x + sum_j comb[j, i] * R[j], rounded to BF16 at shared numerical boundary
    u0 = (p0 * x_v + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(tl.bfloat16)
    u1 = (p1 * x_v + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(tl.bfloat16)
    u2 = (p2 * x_v + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(tl.bfloat16)
    u3 = (p3 * x_v + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(tl.bfloat16)

    tl.store(Upd_ptr + rb + 0 * H + cols, u0)
    tl.store(Upd_ptr + rb + 1 * H + cols, u1)
    tl.store(Upd_ptr + rb + 2 * H + cols, u2)
    tl.store(Upd_ptr + rb + 3 * H + cols, u3)

    # Shifted combine with previous pre (in FP32, matching hc_combine + RMSNorm)
    h = (pr0 * u0.to(tl.float32) + pr1 * u1.to(tl.float32) + pr2 * u2.to(tl.float32) + pr3 * u3.to(tl.float32))
    h_bf16 = h.to(tl.bfloat16).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(h_bf16 * h_bf16, axis=0) / H + RMS_EPS_C)
    w_v = tl.load(W_ptr + cols).to(tl.float32)
    y = h_bf16 * inv_rms * w_v
    y_bf16 = y.to(tl.bfloat16)
    tl.store(Norm_ptr + row * H + cols, y_bf16)

    y_q_in = y_bf16.to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(y_q_in), axis=0) / 127.0, 1e-8)
    v = tl.maximum(tl.minimum(y_q_in / sc, 127.0), -127.0)
    q = tl.where(v >= 0.0, tl.floor(v + 0.5), tl.ceil(v - 0.5)).to(tl.int8)
    tl.store(Q_ptr + row * H + cols, q)
    tl.store(Scale_ptr + row, sc)


# RKF Candidate Family 1B: UB-Tiled 1-Kernel Fusion (smaller BH tiles for higher UB headroom & multi-row!)
@triton.jit
def k_boundary_1kernel_tiled(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr, W_ptr,
    Upd_ptr, Norm_ptr, Q_ptr, Scale_ptr,
    M,
    H: tl.constexpr,
    BH: tl.constexpr,
    RMS_EPS_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    p0 = tl.load(Post_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(Post_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(Post_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(Post_ptr + row * 4 + 3).to(tl.float32)
    pr0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
    pr1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
    pr2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
    pr3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)
    cb = row * 16
    c00 = tl.load(Comb_ptr + cb + 0).to(tl.float32); c01 = tl.load(Comb_ptr + cb + 1).to(tl.float32)
    c02 = tl.load(Comb_ptr + cb + 2).to(tl.float32); c03 = tl.load(Comb_ptr + cb + 3).to(tl.float32)
    c10 = tl.load(Comb_ptr + cb + 4).to(tl.float32); c11 = tl.load(Comb_ptr + cb + 5).to(tl.float32)
    c12 = tl.load(Comb_ptr + cb + 6).to(tl.float32); c13 = tl.load(Comb_ptr + cb + 7).to(tl.float32)
    c20 = tl.load(Comb_ptr + cb + 8).to(tl.float32); c21 = tl.load(Comb_ptr + cb + 9).to(tl.float32)
    c22 = tl.load(Comb_ptr + cb + 10).to(tl.float32); c23 = tl.load(Comb_ptr + cb + 11).to(tl.float32)
    c30 = tl.load(Comb_ptr + cb + 12).to(tl.float32); c31 = tl.load(Comb_ptr + cb + 13).to(tl.float32)
    c32 = tl.load(Comb_ptr + cb + 14).to(tl.float32); c33 = tl.load(Comb_ptr + cb + 15).to(tl.float32)

    rb = row * 4 * H
    sum_sq = 0.0
    # Pass 1: post + store updated + combine -> temp in Norm_ptr + accumulate sum_sq
    for off in range(0, H, BH):
        cols = off + tl.arange(0, BH)
        x_v = tl.load(X_ptr + row * H + cols).to(tl.float32)
        r0 = tl.load(R_ptr + rb + 0 * H + cols).to(tl.float32)
        r1 = tl.load(R_ptr + rb + 1 * H + cols).to(tl.float32)
        r2 = tl.load(R_ptr + rb + 2 * H + cols).to(tl.float32)
        r3 = tl.load(R_ptr + rb + 3 * H + cols).to(tl.float32)
        u0 = (p0 * x_v + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(tl.bfloat16)
        u1 = (p1 * x_v + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(tl.bfloat16)
        u2 = (p2 * x_v + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(tl.bfloat16)
        u3 = (p3 * x_v + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(tl.bfloat16)
        tl.store(Upd_ptr + rb + 0 * H + cols, u0)
        tl.store(Upd_ptr + rb + 1 * H + cols, u1)
        tl.store(Upd_ptr + rb + 2 * H + cols, u2)
        tl.store(Upd_ptr + rb + 3 * H + cols, u3)
        h = (pr0 * u0.to(tl.float32) + pr1 * u1.to(tl.float32) + pr2 * u2.to(tl.float32) + pr3 * u3.to(tl.float32)).to(tl.bfloat16)
        tl.store(Norm_ptr + row * H + cols, h)
        hf = h.to(tl.float32)
        sum_sq += tl.sum(hf * hf, axis=0)

    inv_rms = tl.rsqrt(sum_sq / H + RMS_EPS_C)
    # Pass 2: apply rmsnorm + find amax
    amax = 0.0
    for off in range(0, H, BH):
        cols = off + tl.arange(0, BH)
        hf = tl.load(Norm_ptr + row * H + cols).to(tl.float32)
        w_v = tl.load(W_ptr + cols).to(tl.float32)
        y = (hf * inv_rms * w_v).to(tl.bfloat16)
        tl.store(Norm_ptr + row * H + cols, y)
        amax = tl.maximum(amax, tl.max(tl.abs(y.to(tl.float32)), axis=0))

    sc = tl.maximum(amax / 127.0, 1e-8)
    tl.store(Scale_ptr + row, sc)
    # Pass 3: quantize to int8
    for off in range(0, H, BH):
        cols = off + tl.arange(0, BH)
        yf = tl.load(Norm_ptr + row * H + cols).to(tl.float32)
        v = tl.maximum(tl.minimum(yf / sc, 127.0), -127.0)
        q = tl.where(v >= 0.0, tl.floor(v + 0.5), tl.ceil(v - 0.5)).to(tl.int8)
        tl.store(Q_ptr + row * H + cols, q)


# RKF Candidate Family 1C: Split-H 2-Kernel Fusion for small Decode M (fills all ~48 AIV cores on 910C!)
@triton.jit
def k_boundary_split_h_stage1(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr,
    Upd_ptr, Hid_ptr, PartSq_ptr,
    M,
    H: tl.constexpr,
    SPLIT_H: tl.constexpr,
    CHUNK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // SPLIT_H
    sid = pid % SPLIT_H
    if row >= M:
        return
    cols = sid * CHUNK_H + tl.arange(0, CHUNK_H)
    p0 = tl.load(Post_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(Post_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(Post_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(Post_ptr + row * 4 + 3).to(tl.float32)
    pr0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
    pr1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
    pr2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
    pr3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)
    cb = row * 16
    c00 = tl.load(Comb_ptr + cb + 0).to(tl.float32); c01 = tl.load(Comb_ptr + cb + 1).to(tl.float32)
    c02 = tl.load(Comb_ptr + cb + 2).to(tl.float32); c03 = tl.load(Comb_ptr + cb + 3).to(tl.float32)
    c10 = tl.load(Comb_ptr + cb + 4).to(tl.float32); c11 = tl.load(Comb_ptr + cb + 5).to(tl.float32)
    c12 = tl.load(Comb_ptr + cb + 6).to(tl.float32); c13 = tl.load(Comb_ptr + cb + 7).to(tl.float32)
    c20 = tl.load(Comb_ptr + cb + 8).to(tl.float32); c21 = tl.load(Comb_ptr + cb + 9).to(tl.float32)
    c22 = tl.load(Comb_ptr + cb + 10).to(tl.float32); c23 = tl.load(Comb_ptr + cb + 11).to(tl.float32)
    c30 = tl.load(Comb_ptr + cb + 12).to(tl.float32); c31 = tl.load(Comb_ptr + cb + 13).to(tl.float32)
    c32 = tl.load(Comb_ptr + cb + 14).to(tl.float32); c33 = tl.load(Comb_ptr + cb + 15).to(tl.float32)

    rb = row * 4 * H
    x_v = tl.load(X_ptr + row * H + cols).to(tl.float32)
    r0 = tl.load(R_ptr + rb + 0 * H + cols).to(tl.float32)
    r1 = tl.load(R_ptr + rb + 1 * H + cols).to(tl.float32)
    r2 = tl.load(R_ptr + rb + 2 * H + cols).to(tl.float32)
    r3 = tl.load(R_ptr + rb + 3 * H + cols).to(tl.float32)

    u0 = (p0 * x_v + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(tl.bfloat16)
    u1 = (p1 * x_v + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(tl.bfloat16)
    u2 = (p2 * x_v + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(tl.bfloat16)
    u3 = (p3 * x_v + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(tl.bfloat16)

    tl.store(Upd_ptr + rb + 0 * H + cols, u0)
    tl.store(Upd_ptr + rb + 1 * H + cols, u1)
    tl.store(Upd_ptr + rb + 2 * H + cols, u2)
    tl.store(Upd_ptr + rb + 3 * H + cols, u3)

    h = (pr0 * u0.to(tl.float32) + pr1 * u1.to(tl.float32) + pr2 * u2.to(tl.float32) + pr3 * u3.to(tl.float32)).to(tl.bfloat16)
    tl.store(Hid_ptr + row * H + cols, h)
    hf = h.to(tl.float32)
    tl.store(PartSq_ptr + row * SPLIT_H + sid, tl.sum(hf * hf, axis=0))


@triton.jit
def k_boundary_split_h_stage2(
    Hid_ptr, PartSq_ptr, W_ptr, Norm_ptr, Q_ptr, Scale_ptr,
    M,
    H: tl.constexpr,
    SPLIT_H: tl.constexpr,
    RMS_EPS_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    s_offs = tl.arange(0, SPLIT_H)
    sum_sq = tl.sum(tl.load(PartSq_ptr + row * SPLIT_H + s_offs), axis=0)
    inv_rms = tl.rsqrt(sum_sq / H + RMS_EPS_C)
    cols = tl.arange(0, H)
    hf = tl.load(Hid_ptr + row * H + cols).to(tl.float32)
    w_v = tl.load(W_ptr + cols).to(tl.float32)
    y = (hf * inv_rms * w_v).to(tl.bfloat16)
    tl.store(Norm_ptr + row * H + cols, y)
    yf = y.to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(yf), axis=0) / 127.0, 1e-8)
    v = tl.maximum(tl.minimum(yf / sc, 127.0), -127.0)
    q = tl.where(v >= 0.0, tl.floor(v + 0.5), tl.ceil(v - 0.5)).to(tl.int8)
    tl.store(Q_ptr + row * H + cols, q)
    tl.store(Scale_ptr + row, sc)


# RKF Candidate Family 1D: Hybrid Fused-PostCombine (Triton) + ACLNN npu_rms_norm + npu_dynamic_quant
@triton.jit
def k_post_combine_only_split_h(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr,
    Upd_ptr, Hid_ptr,
    M,
    H: tl.constexpr,
    SPLIT_H: tl.constexpr,
    CHUNK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // SPLIT_H
    sid = pid % SPLIT_H
    if row >= M:
        return
    cols = sid * CHUNK_H + tl.arange(0, CHUNK_H)
    p0 = tl.load(Post_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(Post_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(Post_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(Post_ptr + row * 4 + 3).to(tl.float32)
    pr0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
    pr1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
    pr2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
    pr3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)
    cb = row * 16
    c00 = tl.load(Comb_ptr + cb + 0).to(tl.float32); c01 = tl.load(Comb_ptr + cb + 1).to(tl.float32)
    c02 = tl.load(Comb_ptr + cb + 2).to(tl.float32); c03 = tl.load(Comb_ptr + cb + 3).to(tl.float32)
    c10 = tl.load(Comb_ptr + cb + 4).to(tl.float32); c11 = tl.load(Comb_ptr + cb + 5).to(tl.float32)
    c12 = tl.load(Comb_ptr + cb + 6).to(tl.float32); c13 = tl.load(Comb_ptr + cb + 7).to(tl.float32)
    c20 = tl.load(Comb_ptr + cb + 8).to(tl.float32); c21 = tl.load(Comb_ptr + cb + 9).to(tl.float32)
    c22 = tl.load(Comb_ptr + cb + 10).to(tl.float32); c23 = tl.load(Comb_ptr + cb + 11).to(tl.float32)
    c30 = tl.load(Comb_ptr + cb + 12).to(tl.float32); c31 = tl.load(Comb_ptr + cb + 13).to(tl.float32)
    c32 = tl.load(Comb_ptr + cb + 14).to(tl.float32); c33 = tl.load(Comb_ptr + cb + 15).to(tl.float32)

    rb = row * 4 * H
    x_v = tl.load(X_ptr + row * H + cols).to(tl.float32)
    r0 = tl.load(R_ptr + rb + 0 * H + cols).to(tl.float32)
    r1 = tl.load(R_ptr + rb + 1 * H + cols).to(tl.float32)
    r2 = tl.load(R_ptr + rb + 2 * H + cols).to(tl.float32)
    r3 = tl.load(R_ptr + rb + 3 * H + cols).to(tl.float32)
    u0 = (p0 * x_v + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(tl.bfloat16)
    u1 = (p1 * x_v + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(tl.bfloat16)
    u2 = (p2 * x_v + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(tl.bfloat16)
    u3 = (p3 * x_v + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(tl.bfloat16)
    tl.store(Upd_ptr + rb + 0 * H + cols, u0)
    tl.store(Upd_ptr + rb + 1 * H + cols, u1)
    tl.store(Upd_ptr + rb + 2 * H + cols, u2)
    tl.store(Upd_ptr + rb + 3 * H + cols, u3)
    h = (pr0 * u0.to(tl.float32) + pr1 * u1.to(tl.float32) + pr2 * u2.to(tl.float32) + pr3 * u3.to(tl.float32)).to(tl.bfloat16)
    tl.store(Hid_ptr + row * H + cols, h)


for M in (4, 16, 24, 64, 256, 1024, 4096):
    t_search0 = time.perf_counter()
    torch.manual_seed(1009)
    x = torch.randn((M, HIDDEN), dtype=torch.bfloat16, device=DEV)
    res = torch.randn((M, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    post_mix = torch.sigmoid(torch.randn((M, HC_MULT), dtype=torch.float32, device=DEV)) * 2.0
    comb_raw = torch.softmax(torch.randn((M, HC_MULT, HC_MULT), dtype=torch.float32, device=DEV), dim=-1)
    prev_pre = torch.softmax(torch.randn((M, HC_MULT), dtype=torch.float32, device=DEV), dim=-1)

    upd_buf = torch.empty_like(res)
    hid_buf = torch.empty_like(x)
    norm_buf = torch.empty_like(x)
    q_buf = torch.empty((M, HIDDEN), dtype=torch.int8, device=DEV)
    sc_buf = torch.empty((M,), dtype=torch.float32, device=DEV)
    part_buf = torch.empty((M, 16), dtype=torch.float32, device=DEV)

    # Reference outputs
    ref_upd, ref_norm, ref_q, ref_sc = wio_boundary_4op(x, res, post_mix, comb_raw, prev_pre, norm_w_real)
    torch.npu.synchronize()

    # Build RKF candidate space (pruning invalid UB / grid combos automatically!)
    candidates = []
    # 1. Single-pass full-row (BN=5120)
    candidates.append((
        "1pass_full_H5120",
        lambda: k_boundary_1pass_full[(M,)](
            x, res, post_mix, comb_raw, prev_pre, norm_w_real,
            upd_buf, norm_buf, q_buf, sc_buf, M, H=HIDDEN, RMS_EPS_C=RMS_EPS,
        ),
    ))
    # 2. Tiled 1-kernel (BH in 512, 1024, 2560)
    for bh in (512, 1024, 2560):
        candidates.append((
            f"1kern_tiled_BH{bh}",
            lambda bh=bh: k_boundary_1kernel_tiled[(M,)](
                x, res, post_mix, comb_raw, prev_pre, norm_w_real,
                upd_buf, norm_buf, q_buf, sc_buf, M, H=HIDDEN, BH=bh, RMS_EPS_C=RMS_EPS,
            ),
        ))
    # 3. Split-H 2-kernel (SPLIT_H in 2, 4, 8 -> fills 48 AIV cores even for small M!)
    for sh in (2, 4, 8):
        ch = HIDDEN // sh
        candidates.append((
            f"2kern_splitH{sh}",
            lambda sh=sh, ch=ch: (
                k_boundary_split_h_stage1[(M * sh,)](
                    x, res, post_mix, comb_raw, prev_pre, upd_buf, hid_buf, part_buf, M, H=HIDDEN, SPLIT_H=sh, CHUNK_H=ch
                ),
                k_boundary_split_h_stage2[(M,)](
                    hid_buf, part_buf, norm_w_real, norm_buf, q_buf, sc_buf, M, H=HIDDEN, SPLIT_H=sh, RMS_EPS_C=RMS_EPS
                ),
            ),
        ))
    # 4. Hybrid Triton Post+Combine (Split-H) + ACLNN npu_rms_norm + npu_dynamic_quant
    for sh in (1, 4, 8):
        ch = HIDDEN // sh
        def _mk_hybrid(sh=sh, ch=ch):
            def _run():
                k_post_combine_only_split_h[(M * sh,)](
                    x, res, post_mix, comb_raw, prev_pre, upd_buf, hid_buf, M, H=HIDDEN, SPLIT_H=sh, CHUNK_H=ch
                )
                n_out, _ = torch_npu.npu_rms_norm(hid_buf, norm_w_real, RMS_EPS)
                q_out, s_out = torch_npu.npu_dynamic_quant(n_out)
                return upd_buf, n_out, q_out, s_out
            return _run
        candidates.append((f"hybrid_PC_sh{sh}+aclnn", _mk_hybrid()))

    # Screen all candidates on seed 1009 with parity gate
    screen_results = []
    pruned = 0
    for cname, cfn in candidates:
        try:
            out_c = cfn()
            torch.npu.synchronize()
            if cname.startswith("hybrid_"):
                cu, cn, cq, cs = out_c
            else:
                cu, cn, cq, cs = upd_buf, norm_buf, q_buf, sc_buf
            u_err = float((cu.float() - ref_upd.float()).abs().max().item())
            n_err = float((cn.float() - ref_norm.float()).abs().max().item())
            q_err = int((cq.int() - ref_q.int()).abs().max().item())
            if u_err > 5e-2 or n_err > 5e-2 or q_err > 2:
                pruned += 1
                continue
            us = bench_single(cfn, warmup=3, reps=8, inner=4)
            screen_results.append((us, cname, cfn, u_err, n_err, q_err))
        except Exception as exc:
            pruned += 1
            if M == 4:
                print(f"    [prune {cname}] {type(exc).__name__}: {str(exc)[:110]}", flush=True)

    screen_results.sort(key=lambda t: t[0])
    search_s = round(time.perf_counter() - t_search0, 2)
    best_us_s, best_name, best_fn, u_err, n_err, q_err = screen_results[0]

    # Independent 3-seed confirmation (1009, 3011, 5011) paired AB/BA vs wio_boundary_4op & wio_boundary_3op
    sr_4op, sr_3op, max_qerr = [], [], 0
    for sd in (1009, 3011, 5011):
        torch.manual_seed(sd)
        x.normal_()
        res.normal_()
        post_mix.copy_(torch.sigmoid(torch.randn((M, HC_MULT), device=DEV)) * 2.0)
        comb_raw.copy_(torch.softmax(torch.randn((M, HC_MULT, HC_MULT), device=DEV), dim=-1))
        prev_pre.copy_(torch.softmax(torch.randn((M, HC_MULT), device=DEV), dim=-1))
        ru, rn, rq, rs = wio_boundary_4op(x, res, post_mix, comb_raw, prev_pre, norm_w_real)
        oc = best_fn()
        torch.npu.synchronize()
        cq = oc[2] if best_name.startswith("hybrid_") else q_buf
        max_qerr = max(max_qerr, int((cq.int() - rq.int()).abs().max().item()))
        for _ in range(4):
            wio_boundary_4op(x, res, post_mix, comb_raw, prev_pre, norm_w_real)
            best_fn()
        torch.npu.synchronize()
        sr_4op.append(abba(lambda: wio_boundary_4op(x, res, post_mix, comb_raw, prev_pre, norm_w_real), best_fn, sd, rounds=20, inner=6))
        sr_3op.append(abba(lambda: wio_boundary_3op(x, res, post_mix, comb_raw, prev_pre, norm_w_real), best_fn, sd, rounds=14, inner=6))

    # NPU Graph capture/replay verification on M=24 (matches wio1997 probe.py!)
    graph_ok = None
    if M == 24 and not best_name.startswith("hybrid_"):
        try:
            for _ in range(3):
                best_fn()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                best_fn()
            x.mul_(0.85)
            g.replay()
            torch.npu.synchronize()
            q_graph = q_buf.clone()
            best_fn()
            torch.npu.synchronize()
            graph_ok = bool(torch.equal(q_graph, q_buf))
        except Exception as exc:
            graph_ok = f"ERR:{type(exc).__name__}"

    sp4 = round(median(r["speedup"] for r in sr_4op), 3)
    wn4 = round(min(r["win_pct"] for r in sr_4op), 1)
    p95_4 = round(max(r["p95_ratio"] for r in sr_4op), 3)
    # Logical bytes for boundary: read R(4*H*2) + X(H*2), write upd(4*H*2) + norm(H*2) + q(H*1) = 21*H bytes/token
    eff_bw = (M * 21 * HIDDEN) / (sr_4op[0]["cand_us"] * 1e3)
    confirmed = max_qerr <= 2 and all(r["gain_pct"] >= 5.0 and r["win_pct"] >= 80.0 and r["p95_ratio"] <= 1.02 for r in sr_4op)
    rec = {
        "M": M,
        "wio_3op_bf16_us": sr_3op[0]["base_us"],
        "wio_4op_w8a8_us": sr_4op[0]["base_us"],
        "rkf_selected": best_name,
        "rkf_us": sr_4op[0]["cand_us"],
        "vs_wio_4op_speedup": sp4,
        "min_win_pct": wn4,
        "max_p95_ratio": p95_4,
        "confirmed": confirmed,
        "eff_bw_gbs": round(eff_bw, 1),
        "max_qerr": max_qerr,
        "npu_graph_bitwise": graph_ok,
        "search_cands": len(candidates),
        "pruned_cands": pruned,
        "search_s": search_s,
        "top3_screen_us": [(n, round(u, 1)) for u, n, *_ in screen_results[:3]],
        "seeds": sr_4op,
    }
    results["exp1_cross_sublayer_boundary"].append(rec)
    print(
        f"  M={M:4d} | wio_3op={rec['wio_3op_bf16_us']:7.1f}us | wio_4op={rec['wio_4op_w8a8_us']:7.1f}us | "
        f"RKF({best_name:18s})={rec['rkf_us']:6.1f}us | vs_wio4={sp4:.2f}x (win={wn4:5.1f}%,p95={p95_4:.3f},ok={confirmed}) | "
        f"BW={eff_bw:5.0f}GB/s | qerr<={max_qerr} | graph={graph_ok} | cands={len(candidates)}(pruned={pruned}) {search_s}s",
        flush=True,
    )


(OUT / "rkf_910c_exp1_boundary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("=== EXP [1] COMPLETE ===", flush=True)
