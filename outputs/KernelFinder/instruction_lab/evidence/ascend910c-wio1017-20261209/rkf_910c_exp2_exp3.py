"""Ascend 910C (Ascend910_9382) Exp [2] wio1997 G42 `_mix_stats_impl` (real 1017 ckpt, atol=2e-5)
and Exp [3] Cross-Chip `#224351` Multi-Reader Top-k Merge Tree.
"""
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

if Path("/work/KernelFinder").is_dir():
    sys.path.insert(0, "/work/KernelFinder")

dev_name = torch.npu.get_device_name(0)
print(f"=== ASCEND 910C EXP [2] G42 + EXP [3] #224351 | Device={dev_name} ===", flush=True)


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


# Load REAL DeepSeek-V4.1-Flash-1017-w8a8 Layer 0 hc_attn weights
model_dir = Path("/model")
cfg_all = json.loads((model_dir / "config.json").read_text())
tc = cfg_all.get("text_config", cfg_all)
HIDDEN = int(tc["hidden_size"])               # 5120
HC_MULT = int(tc["hc_mult"])                  # 4
SINKHORN_ITERS = int(tc["hc_sinkhorn_iters"]) # 20
HC_EPS = float(tc["hc_eps"])                  # 1e-6
RMS_EPS = float(tc["rms_norm_eps"])           # 1e-20
K_FLAT = HC_MULT * HIDDEN                     # 20480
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
ONES_FLAT = torch.ones((K_FLAT,), dtype=torch.bfloat16, device=DEV)

# Pre-split hc_fn_real [24, 20480] FP32 into Ozaki 2-slice and 3-slice BF16 (offline at model load)
fn_s0 = hc_fn_real.to(torch.bfloat16)
fn_rem1 = hc_fn_real - fn_s0.float()
fn_s1 = fn_rem1.to(torch.bfloat16)
fn_rem2 = fn_rem1 - fn_s1.float()
fn_s2 = fn_rem2.to(torch.bfloat16)
fn_ozaki3_cat = torch.cat([fn_s0, fn_s1, fn_s2], dim=0).contiguous()   # [72, 20480] bf16
fn_ozaki2_cat = torch.cat([fn_s0, fn_s1], dim=0).contiguous()          # [48, 20480] bf16

# Exact PyTorch/NPU split_sinkhorn matching SGLang / wio1997 NPU path + check native npu_mhc_sinkhorn!
def npu_split_sinkhorn_torch(mixes, scale, base, hc_mult=4, iters=20, eps=1e-6):
    pre = torch.sigmoid(mixes[..., :hc_mult] * scale[0] + base[:hc_mult]) + eps
    post = torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * scale[1] + base[hc_mult : 2 * hc_mult]) * 2.0
    comb = (mixes[..., 2 * hc_mult :] * scale[2] + base[2 * hc_mult :]).reshape(*mixes.shape[:-1], hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


# Check if CANN 9.1 native torch_npu.npu_mhc_sinkhorn matches & works!
HAS_NPU_SINKHORN = False
try:
    t_m = torch.randn((4, 24), dtype=torch.float32, device=DEV)
    p0, po0, c0 = npu_split_sinkhorn_torch(t_m, hc_scale_real, hc_base_real, HC_MULT, SINKHORN_ITERS, HC_EPS)
    c_in = (t_m[..., 8:] * hc_scale_real[2] + hc_base_real[8:]).reshape(4, 4, 4).contiguous()
    c_npu = torch_npu.npu_mhc_sinkhorn(c_in, eps=HC_EPS, num_iters=SINKHORN_ITERS)[0]
    torch.npu.synchronize()
    sk_err = float((c_npu.float() - c0.float()).abs().max().item())
    print(f"CANN 9.1 native npu_mhc_sinkhorn probe: shape={tuple(c_npu.shape)} err_vs_ref={sk_err:.2e}", flush=True)
    if sk_err <= 2e-5:
        HAS_NPU_SINKHORN = True
except Exception as exc:
    print(f"CANN 9.1 native npu_mhc_sinkhorn unavailable/mismatch: {type(exc).__name__}: {str(exc)[:120]}", flush=True)


def npu_split_sinkhorn_aclnn(mixes, scale, base, hc_mult=4, iters=20, eps=1e-6):
    pre = torch.sigmoid(mixes[..., :hc_mult] * scale[0] + base[:hc_mult]) + eps
    post = torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * scale[1] + base[hc_mult : 2 * hc_mult]) * 2.0
    c_in = (mixes[..., 2 * hc_mult :] * scale[2] + base[2 * hc_mult :]).reshape(-1, hc_mult, hc_mult).contiguous()
    comb = torch_npu.npu_mhc_sinkhorn(c_in, eps=eps, num_iters=iters)[0]
    return pre, post, comb


def wio_g42_orig(x_3d):
    # Original SGLang NPU path (before wio1997 G42 patch)
    x_flat = x_3d.flatten(1).float()
    rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = F.linear(x_flat, hc_fn_real) * rsqrt
    return npu_split_sinkhorn_torch(mixes, hc_scale_real, hc_base_real, HC_MULT, SINKHORN_ITERS, HC_EPS)


def wio_g42_fused_rms(x_3d):
    # wio1997 G42 SGLANG_NPU_MHC_FUSED_RMS=1 (+ native npu_mhc_sinkhorn if verified exact!)
    x_flat = x_3d.flatten(1)
    unused_norm, rsqrt = torch_npu.npu_rms_norm(x_flat, ONES_FLAT, RMS_EPS)
    del unused_norm
    rsqrt = rsqrt.reshape(x_flat.shape[0], 1)
    mixes = F.linear(x_flat.float(), hc_fn_real) * rsqrt
    if HAS_NPU_SINKHORN:
        return npu_split_sinkhorn_aclnn(mixes, hc_scale_real, hc_base_real, HC_MULT, SINKHORN_ITERS, HC_EPS)
    return npu_split_sinkhorn_torch(mixes, hc_scale_real, hc_base_real, HC_MULT, SINKHORN_ITERS, HC_EPS)


# RKF G42 Kernels
@triton.jit
def k_row_sqrsum_splitk(X_ptr, PartSq_ptr, M, K: tl.constexpr, SPLIT_K: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // SPLIT_K
    sid = pid % SPLIT_K
    if row >= M:
        return
    chunk = K // SPLIT_K
    base = row * K + sid * chunk
    acc = 0.0
    for off in range(0, chunk, BK):
        cols = off + tl.arange(0, BK)
        v = tl.load(X_ptr + base + cols).to(tl.float32)
        acc += tl.sum(v * v, axis=0)
    tl.store(PartSq_ptr + row * SPLIT_K + sid, acc)


@triton.jit
def k_ozaki_sinkhorn_epilogue(
    Proj_ptr, PartSq_ptr, Scale_ptr, Base_ptr,
    Pre_ptr, Post_ptr, Comb_ptr,
    M,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    N_SLICES: tl.constexpr,
    SINK_ITERS: tl.constexpr,
    RMS_EPS_C: tl.constexpr,
    HC_EPS_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    s_offs = tl.arange(0, SPLIT_K)
    sq = tl.sum(tl.load(PartSq_ptr + row * SPLIT_K + s_offs), axis=0)
    rsqrt = tl.rsqrt(sq / K + RMS_EPS_C)

    pbase = row * (N_SLICES * 24)
    sc0 = tl.load(Scale_ptr + 0).to(tl.float32)
    sc1 = tl.load(Scale_ptr + 1).to(tl.float32)
    sc2 = tl.load(Scale_ptr + 2).to(tl.float32)

    idx4 = tl.arange(0, 4)
    m_pre = tl.load(Proj_ptr + pbase + idx4).to(tl.float32)
    m_post = tl.load(Proj_ptr + pbase + 4 + idx4).to(tl.float32)
    if N_SLICES >= 2:
        m_pre += tl.load(Proj_ptr + pbase + 24 + idx4).to(tl.float32)
        m_post += tl.load(Proj_ptr + pbase + 24 + 4 + idx4).to(tl.float32)
    if N_SLICES >= 3:
        m_pre += tl.load(Proj_ptr + pbase + 48 + idx4).to(tl.float32)
        m_post += tl.load(Proj_ptr + pbase + 48 + 4 + idx4).to(tl.float32)

    b_pre = tl.load(Base_ptr + idx4).to(tl.float32)
    b_post = tl.load(Base_ptr + 4 + idx4).to(tl.float32)
    tl.store(Pre_ptr + row * 4 + idx4, tl.sigmoid(m_pre * rsqrt * sc0 + b_pre) + HC_EPS_C)
    tl.store(Post_ptr + row * 4 + idx4, tl.sigmoid(m_post * rsqrt * sc1 + b_post) * 2.0)

    r_i = tl.arange(0, 4)[:, None]
    c_j = tl.arange(0, 4)[None, :]
    lin = r_i * 4 + c_j
    m_comb = tl.load(Proj_ptr + pbase + 8 + lin).to(tl.float32)
    if N_SLICES >= 2:
        m_comb += tl.load(Proj_ptr + pbase + 24 + 8 + lin).to(tl.float32)
    if N_SLICES >= 3:
        m_comb += tl.load(Proj_ptr + pbase + 48 + 8 + lin).to(tl.float32)
    b_comb = tl.load(Base_ptr + 8 + lin).to(tl.float32)
    cm = m_comb * rsqrt * sc2 + b_comb

    rmax = tl.max(cm, axis=1)[:, None]
    cm = tl.exp(cm - rmax)
    rsum = tl.sum(cm, axis=1)[:, None]
    cm = cm / rsum + HC_EPS_C
    csum = tl.sum(cm, axis=0)[None, :]
    cm = cm / (csum + HC_EPS_C)
    for _ in range(SINK_ITERS - 1):
        rsum = tl.sum(cm, axis=1)[:, None]
        cm = cm / (rsum + HC_EPS_C)
        csum = tl.sum(cm, axis=0)[None, :]
        cm = cm / (csum + HC_EPS_C)
    tl.store(Comb_ptr + row * 16 + lin, cm)


@triton.jit
def k_g42_aiv_splitk_proj(
    X_ptr, Fn_ptr, PartProj_ptr, PartSq_ptr,
    M,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // SPLIT_K
    sid = pid % SPLIT_K
    if row >= M:
        return
    chunk = K // SPLIT_K
    k_start = sid * chunk
    offs24 = tl.arange(0, 24)[:, None]
    sq_acc = 0.0
    proj_acc = tl.zeros((24,), dtype=tl.float32)
    for off in range(0, chunk, BK):
        cols = k_start + off + tl.arange(0, BK)
        xv = tl.load(X_ptr + row * K + cols).to(tl.float32)
        sq_acc += tl.sum(xv * xv, axis=0)
        fv = tl.load(Fn_ptr + offs24 * K + cols[None, :]).to(tl.float32)
        proj_acc += tl.sum(fv * xv[None, :], axis=1)
    tl.store(PartSq_ptr + row * SPLIT_K + sid, sq_acc)
    o24 = tl.arange(0, 24)
    tl.store(PartProj_ptr + (row * SPLIT_K + sid) * 24 + o24, proj_acc)


@triton.jit
def k_g42_aiv_reduce_sinkhorn(
    PartProj_ptr, PartSq_ptr, Scale_ptr, Base_ptr,
    Pre_ptr, Post_ptr, Comb_ptr,
    M,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SINK_ITERS: tl.constexpr,
    RMS_EPS_C: tl.constexpr,
    HC_EPS_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    s_offs = tl.arange(0, SPLIT_K)
    sq = tl.sum(tl.load(PartSq_ptr + row * SPLIT_K + s_offs), axis=0)
    rsqrt = tl.rsqrt(sq / K + RMS_EPS_C)

    sc0 = tl.load(Scale_ptr + 0).to(tl.float32)
    sc1 = tl.load(Scale_ptr + 1).to(tl.float32)
    sc2 = tl.load(Scale_ptr + 2).to(tl.float32)

    i4 = tl.arange(0, 4)[None, :]
    p_pre = tl.sum(tl.load(PartProj_ptr + (row * SPLIT_K + s_offs[:, None]) * 24 + i4), axis=0) * rsqrt
    p_post = tl.sum(tl.load(PartProj_ptr + (row * SPLIT_K + s_offs[:, None]) * 24 + 4 + i4), axis=0) * rsqrt
    idx4 = tl.arange(0, 4)
    tl.store(Pre_ptr + row * 4 + idx4, tl.sigmoid(p_pre * sc0 + tl.load(Base_ptr + idx4).to(tl.float32)) + HC_EPS_C)
    tl.store(Post_ptr + row * 4 + idx4, tl.sigmoid(p_post * sc1 + tl.load(Base_ptr + 4 + idx4).to(tl.float32)) * 2.0)

    i16 = tl.arange(0, 16)[None, :]
    p_comb_16 = tl.sum(tl.load(PartProj_ptr + (row * SPLIT_K + s_offs[:, None]) * 24 + 8 + i16), axis=0) * rsqrt
    b_comb_16 = tl.load(Base_ptr + 8 + tl.arange(0, 16)).to(tl.float32)
    cm = tl.reshape(p_comb_16 * sc2 + b_comb_16, (4, 4))

    rmax = tl.max(cm, axis=1)[:, None]
    cm = tl.exp(cm - rmax)
    rsum = tl.sum(cm, axis=1)[:, None]
    cm = cm / rsum + HC_EPS_C
    csum = tl.sum(cm, axis=0)[None, :]
    cm = cm / (csum + HC_EPS_C)
    for _ in range(SINK_ITERS - 1):
        rsum = tl.sum(cm, axis=1)[:, None]
        cm = cm / (rsum + HC_EPS_C)
        csum = tl.sum(cm, axis=0)[None, :]
        cm = cm / (csum + HC_EPS_C)
    r_i = tl.arange(0, 4)[:, None]
    c_j = tl.arange(0, 4)[None, :]
    tl.store(Comb_ptr + row * 16 + r_i * 4 + c_j, cm)


exp2_rows = []
print("\n=== [2] wio1997 G42 `_mix_stats_impl` (REAL 1017 CKPT WEIGHTS, atol=2e-5) vs RKF SEARCH ===", flush=True)
for M in (1, 6, 24, 64, 256, 1024, 4096):
    t_s0 = time.perf_counter()
    torch.manual_seed(1009)
    x3d = torch.randn((M, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    ref_pre, ref_post, ref_comb = wio_g42_orig(x3d)
    torch.npu.synchronize()

    pre_buf = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    post_buf = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    comb_buf = torch.empty((M, 4, 4), dtype=torch.float32, device=DEV)
    part_sq = torch.empty((M, 20), dtype=torch.float32, device=DEV)
    part_proj = torch.empty((M, 20, 24), dtype=torch.float32, device=DEV)

    g42_cands = []
    # Family A: Ozaki 3-slice BF16 Cube GEMM (single fused [72, 20480] BF16 matmul!) + Fused SqrSum & 20-iter Sinkhorn
    for sk, bk in ((1, 1024), (4, 1024), (8, 512), (16, 1280)):
        if K_FLAT % sk != 0 or (K_FLAT // sk) % bk != 0:
            continue
        def _mk_ozaki3(sk=sk, bk=bk):
            def _run():
                xf = x3d.flatten(1)
                proj = F.linear(xf, fn_ozaki3_cat)
                k_row_sqrsum_splitk[(M * sk,)](xf, part_sq, M, K=K_FLAT, SPLIT_K=sk, BK=bk)
                k_ozaki_sinkhorn_epilogue[(M,)](
                    proj, part_sq, hc_scale_real, hc_base_real, pre_buf, post_buf, comb_buf,
                    M, K=K_FLAT, SPLIT_K=sk, N_SLICES=3, SINK_ITERS=SINKHORN_ITERS, RMS_EPS_C=RMS_EPS, HC_EPS_C=HC_EPS,
                )
                return pre_buf, post_buf, comb_buf
            return _run
        g42_cands.append((f"ozaki3_cube_sk{sk}", _mk_ozaki3()))

    # Family B: Ozaki 2-slice BF16 Cube GEMM + Fused SqrSum & Sinkhorn (checked against strict 2e-5 parity gate!)
    for sk, bk in ((1, 1024), (8, 512)):
        def _mk_ozaki2(sk=sk, bk=bk):
            def _run():
                xf = x3d.flatten(1)
                proj = F.linear(xf, fn_ozaki2_cat)
                k_row_sqrsum_splitk[(M * sk,)](xf, part_sq, M, K=K_FLAT, SPLIT_K=sk, BK=bk)
                k_ozaki_sinkhorn_epilogue[(M,)](
                    proj, part_sq, hc_scale_real, hc_base_real, pre_buf, post_buf, comb_buf,
                    M, K=K_FLAT, SPLIT_K=sk, N_SLICES=2, SINK_ITERS=SINKHORN_ITERS, RMS_EPS_C=RMS_EPS, HC_EPS_C=HC_EPS,
                )
                return pre_buf, post_buf, comb_buf
            return _run
        g42_cands.append((f"ozaki2_cube_sk{sk}", _mk_ozaki2()))

    # Family C: Pure AIV Single-Pass Split-K Triton-Ascend (reads x_bf16 ONCE, zero Cube/FP32 cast!)
    for sk, bk in ((4, 512), (8, 512), (16, 256), (20, 256)):
        if K_FLAT % sk != 0 or (K_FLAT // sk) % bk != 0:
            continue
        def _mk_aiv(sk=sk, bk=bk):
            def _run():
                xf = x3d.flatten(1)
                k_g42_aiv_splitk_proj[(M * sk,)](xf, hc_fn_real, part_proj, part_sq, M, K=K_FLAT, SPLIT_K=sk, BK=bk)
                k_g42_aiv_reduce_sinkhorn[(M,)](
                    part_proj, part_sq, hc_scale_real, hc_base_real, pre_buf, post_buf, comb_buf,
                    M, K=K_FLAT, SPLIT_K=sk, SINK_ITERS=SINKHORN_ITERS, RMS_EPS_C=RMS_EPS, HC_EPS_C=HC_EPS,
                )
                return pre_buf, post_buf, comb_buf
            return _run
        g42_cands.append((f"aiv_1pass_sk{sk}_bk{bk}", _mk_aiv()))

    screen_g42 = []
    pruned_g42 = 0
    for cname, cfn in g42_cands:
        try:
            cp, cpo, ccb = cfn()
            torch.npu.synchronize()
            err_max = max(
                float((cp - ref_pre).abs().max().item()),
                float((cpo - ref_post).abs().max().item()),
                float((ccb - ref_comb).abs().max().item()),
            )
            if err_max > 2e-5 or not (torch.isfinite(cp).all() and torch.isfinite(cpo).all() and torch.isfinite(ccb).all()):
                pruned_g42 += 1
                if M == 24:
                    print(f"    [G42 parity prune {cname}] max_err={err_max:.2e} > 2e-5", flush=True)
                continue
            us = bench_single(cfn, warmup=3, reps=8, inner=4)
            screen_g42.append((us, cname, cfn, err_max))
        except Exception as exc:
            pruned_g42 += 1
            if M == 1:
                print(f"    [G42 compile prune {cname}] {type(exc).__name__}: {str(exc)[:110]}", flush=True)

    screen_g42.sort(key=lambda t: t[0])
    s_g42 = round(time.perf_counter() - t_s0, 2)
    best_u, best_n, best_f, best_err = screen_g42[0]

    sr_orig, sr_wio, max_e_all = [], [], 0.0
    for sd in (1009, 3011, 5011):
        torch.manual_seed(sd)
        x3d.normal_()
        rp, rpo, rcb = wio_g42_orig(x3d)
        cp, cpo, ccb = best_f()
        torch.npu.synchronize()
        max_e_all = max(
            max_e_all,
            float((cp - rp).abs().max().item()),
            float((cpo - rpo).abs().max().item()),
            float((ccb - rcb).abs().max().item()),
        )
        for _ in range(4):
            wio_g42_orig(x3d)
            wio_g42_fused_rms(x3d)
            best_f()
        torch.npu.synchronize()
        sr_orig.append(abba(lambda: wio_g42_orig(x3d), best_f, sd, rounds=20, inner=6))
        sr_wio.append(abba(lambda: wio_g42_fused_rms(x3d), best_f, sd, rounds=20, inner=6))

    # NPU Graph bitwise check on M=24 (matches wio1997 probe.py!)
    g_ok = None
    if M == 24:
        try:
            for _ in range(3):
                best_f()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                best_f()
            x3d.mul_(0.91)
            g.replay()
            torch.npu.synchronize()
            snap = (pre_buf.clone(), post_buf.clone(), comb_buf.clone())
            best_f()
            torch.npu.synchronize()
            g_ok = all(torch.equal(a, b) for a, b in zip(snap, (pre_buf, post_buf, comb_buf)))
        except Exception as exc:
            g_ok = f"ERR:{type(exc).__name__}"

    sp_orig = round(median(r["speedup"] for r in sr_orig), 3)
    sp_wio = round(median(r["speedup"] for r in sr_wio), 3)
    wn_wio = round(min(r["win_pct"] for r in sr_wio), 1)
    p95_wio = round(max(r["p95_ratio"] for r in sr_wio), 3)
    conf_wio = max_e_all <= 2e-5 and all(r["gain_pct"] >= 5.0 and r["win_pct"] >= 80.0 and r["p95_ratio"] <= 1.02 for r in sr_wio)
    rec2 = {
        "M": M,
        "wio_orig_us": sr_orig[0]["base_us"],
        "wio_g42_fused_rms_us": sr_wio[0]["base_us"],
        "rkf_selected": best_n,
        "rkf_us": sr_wio[0]["cand_us"],
        "vs_wio_orig_speedup": sp_orig,
        "vs_wio_g42_speedup": sp_wio,
        "min_win_pct": wn_wio,
        "max_p95_ratio": p95_wio,
        "confirmed": conf_wio,
        "max_abs_err": float(f"{max_e_all:.3e}"),
        "npu_graph_bitwise": g_ok,
        "search_cands": len(g42_cands),
        "pruned_cands": pruned_g42,
        "search_s": s_g42,
        "top3_screen_us": [(n, round(u, 1)) for u, n, *_ in screen_g42[:3]],
        "seeds_vs_wio_g42": sr_wio,
    }
    exp2_rows.append(rec2)
    print(
        f"  G42 M={M:4d} | orig={rec2['wio_orig_us']:7.1f}us | wio_G42={rec2['wio_g42_fused_rms_us']:7.1f}us | "
        f"RKF({best_n:20s})={rec2['rkf_us']:6.1f}us | vs_wioG42={sp_wio:.2f}x (vs_orig={sp_orig:.2f}x, win={wn_wio:5.1f}%, p95={p95_wio:.3f}, ok={conf_wio}) | "
        f"err={max_e_all:.2e} | graph={g_ok} | cands={len(g42_cands)}(pruned={pruned_g42}) {s_g42}s",
        flush=True,
    )

# ==============================================================================
# EXPERIMENT [3]: Cross-Chip #224351 Multi-Reader Top-k Merge Tree on Ascend 910C
# ==============================================================================
print("\n=== [3] CROSS-CHIP #224351 MULTI-READER TOP-K MERGE TREE ON ASCEND 910C ===", flush=True)
from instruction_lab.offline_campaign import CONTROL_NAMES, selection_input
from instruction_lab.summary_search import WireReplay, run as run_sum, synthesize

dom, pr = selection_input(224351)
pls = synthesize(dom, pr)
rp = pls[min(CONTROL_NAMES, key=lambda k: pr.key(pls[k].cost))]
cp = pls["generated"]
st_off = [0]
for r in dom.rows:
    st_off.append(st_off[-1] + r)
NN = sum(dom.rows)


def rtree_npu(pl, ts, tv, ti):
    out = {}
    for gr in pl.groups:
        qf = ts[dom.readers[gr.audience[0]].score_key]

        def ev(t, kl=gr.k):
            if t.children:
                ps = [ev(ch, kl) for ch in t.children]
                sc, ix = torch.cat([x[0] for x in ps]), torch.cat([x[1] for x in ps])
            else:
                sc, ix = qf[st_off[t.rank] : st_off[t.rank + 1]], ti[st_off[t.rank] : st_off[t.rank + 1]]
            if t.compact:
                v, p = torch.topk(sc, k=min(kl, int(sc.numel())), largest=True, sorted=True)
                return v, ix.index_select(0, p)
            return sc, ix

        tsc, tix = ev(gr.tree)
        for ri in gr.audience:
            rd = dom.readers[ri]
            sub = tix[: rd.k]
            vb = tv[rd.value_key].index_select(0, sub)
            out[ri] = (sub, tsc[: rd.k], ((vb & 15) ^ 8) - 8, ((vb >> 4) ^ 8) - 8)
    return out


sr_224 = []
bit_exact = True
for sd in (1009, 3011, 5011):
    rg = random.Random(sd)
    sc = {q: [float(rg.randrange(-63, 64)) for _ in range(NN)] for q in sorted({r.score_key for r in dom.readers})}
    va = {v: [rg.randrange(256) for _ in range(NN)] for v in sorted({r.value_key for r in dom.readers})}
    assert run_sum(dom, rp, sc, lambda _r, vk, i: (((va[vk][i] & 15) ^ 8) - 8, ((va[vk][i] >> 4) ^ 8) - 8), wire=WireReplay(dom)) == run_sum(
        dom, cp, sc, lambda _r, vk, i: (((va[vk][i] & 15) ^ 8) - 8, ((va[vk][i] >> 4) ^ 8) - 8), wire=WireReplay(dom)
    )
    ti = torch.arange(NN, dtype=torch.int64, device=DEV)
    ts = {k: torch.tensor(v, dtype=torch.float32, device=DEV) for k, v in sc.items()}
    tv = {k: torch.tensor(v, dtype=torch.int32, device=DEV) for k, v in va.items()}
    o_r = rtree_npu(rp, ts, tv, ti)
    o_c = rtree_npu(cp, ts, tv, ti)
    torch.npu.synchronize()
    for k_i in o_r:
        for ar, ac in zip(o_r[k_i], o_c[k_i]):
            if not torch.equal(ar, ac):
                bit_exact = False
    for _ in range(6):
        rtree_npu(rp, ts, tv, ti)
        rtree_npu(cp, ts, tv, ti)
    torch.npu.synchronize()
    sr_224.append(abba(lambda: rtree_npu(rp, ts, tv, ti), lambda: rtree_npu(cp, ts, tv, ti), sd, rounds=28, inner=8))

sp224 = round(median(r["speedup"] for r in sr_224), 3)
wn224 = round(min(r["win_pct"] for r in sr_224), 1)
p95_224 = round(max(r["p95_ratio"] for r in sr_224), 3)
exp3 = {
    "balanced_us": sr_224[0]["base_us"],
    "cand_224351_us": sr_224[0]["cand_us"],
    "speedup": sp224,
    "min_win_pct": wn224,
    "max_p95_ratio": p95_224,
    "bit_exact": bit_exact,
    "seeds": sr_224,
}
print(
    f"  [#224351 910C] balanced={sr_224[0]['base_us']:.1f}us vs #224351={sr_224[0]['cand_us']:.1f}us | "
    f"{sp224:.2f}x | min_win={wn224:.1f}% | p95={p95_224:.3f} | BIT_EXACT={bit_exact}",
    flush=True,
)

out_json = OUT / "rkf_910c_exp2_exp3.json"
out_json.write_text(
    json.dumps({"has_npu_sinkhorn": HAS_NPU_SINKHORN, "exp2_g42_mix_stats": exp2_rows, "exp3_multi_reader_224351": exp3}, indent=2),
    encoding="utf-8",
)
print(f"\nSaved JSON to {out_json}", flush=True)
print(f"=== EXP [2] & EXP [3] DONE IN {(time.monotonic() - T0) / 60:.2f} MIN ===", flush=True)
