"""TRUE BOSS FIGHT on Real Huawei Ascend 910C (Ascend910_9382, Chip 8):
RKF Automated Search vs wio1997's EXACT VERBATIM STRONGEST 910C Kernels:
  - wio_G42_G31:      npu_rms_norm + F.linear(FP32) + verbatim G31 _hc_split_sinkhorn_triton
  - wio_G122_small:   verbatim sglang_mhc_small122.py (BM=32, BK=64, slices=16, M in {6,12,20,24})
  - wio_G119_prefill: verbatim sglang_mhc_projection119.py (BM=128, BK=64, slices=16) + G31 Triton Sinkhorn (M=2048,4096)

Real DeepSeek-V4.1-Flash-1017-w8a8 Layer-0 weights, 3 independent seeds (1009, 3011, 5011),
paired AB/BA torch.npu.Event timing, strict atol <= 2e-5 gate, AND fair NPUGraph-vs-NPUGraph replay!
"""
import json
import math
import random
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
DEV = torch.device("npu:0")
torch.npu.set_device(DEV)
OUT = Path("/work/rkf_910c_results")
OUT.mkdir(parents=True, exist_ok=True)

model_dir = Path("/model")
cfg_all = json.loads((model_dir / "config.json").read_text())
tc = cfg_all.get("text_config", cfg_all)
HIDDEN = int(tc["hidden_size"])
HC_MULT = int(tc["hc_mult"])
SINKHORN_ITERS = int(tc["hc_sinkhorn_iters"])
HC_EPS = float(tc["hc_eps"])
RMS_EPS = float(tc["rms_norm_eps"])
K_FLAT = HC_MULT * HIDDEN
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


def split_bf16_hc_weight(weight: torch.Tensor):
    high = weight.bfloat16()
    residual = weight - high.float()
    middle = residual.bfloat16()
    low = (residual - middle.float()).bfloat16()
    return high.contiguous(), middle.contiguous(), low.contiguous()


W_HI, W_MID, W_LO = split_bf16_hc_weight(hc_fn_real)  # wio1997 [24, 20480] layout

# RKF offline transposed-padded [20480, 32] contiguous layout (zero-padded cols 24..31 -> 100% coalesced DMA!)
def pack_wt32(w_24_k: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((K_FLAT, 32), dtype=torch.bfloat16, device=DEV)
    out[:, :24] = w_24_k.transpose(0, 1)
    return out.contiguous()


WT_HI = pack_wt32(W_HI)
WT_MID = pack_wt32(W_MID)
WT_LO = pack_wt32(W_LO)


def abba(f0, f1, seed, rounds=24, inner=10):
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


def bench_single(fn, warmup=4, reps=12, inner=6):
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


# ==============================================================================
# VERBATIM wio1997 BASELINE KERNELS (G31 + G119 + G122 from Inference-Foundry)
# ==============================================================================
@triton.jit
def _wio_g31_split_sinkhorn_kernel(
    mixes_ptr, hc_scale_ptr, hc_base_ptr, pre_ptr, post_ptr, comb_ptr, n,
    HC: tl.constexpr, MIX_HC: tl.constexpr, SINKHORN_ITERS: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n:
        return
    scale0 = tl.load(hc_scale_ptr + 0)
    scale1 = tl.load(hc_scale_ptr + 1)
    scale2 = tl.load(hc_scale_ptr + 2)
    j = tl.arange(0, BLOCK)
    jmask = j < HC
    pre = tl.sigmoid(tl.load(mixes_ptr + row * MIX_HC + j, mask=jmask, other=0.0) * scale0 + tl.load(hc_base_ptr + j, mask=jmask, other=0.0)) + EPS
    tl.store(pre_ptr + row * HC + j, pre, mask=jmask)
    post = 2.0 * tl.sigmoid(tl.load(mixes_ptr + row * MIX_HC + HC + j, mask=jmask, other=0.0) * scale1 + tl.load(hc_base_ptr + HC + j, mask=jmask, other=0.0))
    tl.store(post_ptr + row * HC + j, post, mask=jmask)
    jj = j[:, None]; kk = j[None, :]
    mmask = (jj < HC) & (kk < HC)
    coff = 2 * HC + jj * HC + kk
    comb = tl.load(mixes_ptr + row * MIX_HC + coff, mask=mmask, other=0.0) * scale2 + tl.load(hc_base_ptr + coff, mask=mmask, other=0.0)
    comb_masked = tl.where(mmask, comb, float("-inf"))
    row_max = tl.max(comb_masked, axis=1)
    comb = tl.where(mmask, tl.exp(comb - row_max[:, None]), 0.0)
    comb = tl.where(mmask, comb / tl.sum(comb, axis=1)[:, None] + EPS, 0.0)
    comb = tl.where(mmask, comb / (tl.sum(comb, axis=0)[None, :] + EPS), 0.0)
    for _ in tl.static_range(SINKHORN_ITERS - 1):
        comb = tl.where(mmask, comb / (tl.sum(comb, axis=1)[:, None] + EPS), 0.0)
        comb = tl.where(mmask, comb / (tl.sum(comb, axis=0)[None, :] + EPS), 0.0)
    tl.store(comb_ptr + row * HC * HC + jj * HC + kk, comb, mask=mmask)


@triton.jit
def _wio_g119_bf16x3_kernel(
    X, W_HI, W_MID, W_LO, MIX, SQ, M,
    K: tl.constexpr, K_PER_SLICE: tl.constexpr, MIX_COLS: tl.constexpr, MIX_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, MIX_PAD)
    start = tl.program_id(1) * K_PER_SLICE
    ks = start + tl.arange(0, BLOCK_K)
    hi = tl.zeros((BLOCK_M, MIX_PAD), tl.float32)
    mid = tl.zeros((BLOCK_M, MIX_PAD), tl.float32)
    lo = tl.zeros((BLOCK_M, MIX_PAD), tl.float32)
    sq = tl.zeros((BLOCK_M,), tl.float32)
    for block in range(K_PER_SLICE // BLOCK_K):
        k = ks + block * BLOCK_K
        x = tl.load(X + rows[:, None].to(tl.int64) * K + k[None, :], rows[:, None] < M, 0)
        offsets = cols[None, :] * K + k[:, None]
        w_hi = tl.load(W_HI + offsets, cols[None, :] < MIX_COLS, 0)
        w_mid = tl.load(W_MID + offsets, cols[None, :] < MIX_COLS, 0)
        w_lo = tl.load(W_LO + offsets, cols[None, :] < MIX_COLS, 0)
        hi = tl.dot(x, w_hi, hi)
        mid = tl.dot(x, w_mid, mid)
        lo = tl.dot(x, w_lo, lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, 1)
    offsets = (tl.program_id(1) * M + rows[:, None]) * MIX_COLS + cols[None, :]
    tl.store(MIX + offsets, (hi + mid) + lo, (rows[:, None] < M) & (cols[None, :] < MIX_COLS))
    tl.store(SQ + tl.program_id(1) * M + rows, sq, rows < M)


@triton.jit
def _wio_g119_reduce_kernel(
    part_mix_ptr, part_sq_ptr, mixes_ptr, M, inv_k, eps,
    MIX: tl.constexpr, MIX_PAD: tl.constexpr, NUM_SLICES: tl.constexpr, BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, MIX_PAD)
    mask_m = offs_m < M
    mask_n = offs_n < MIX
    acc = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    for s in tl.static_range(NUM_SLICES):
        acc += tl.load(part_mix_ptr + (s * M + offs_m[:, None]) * MIX + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        sq += tl.load(part_sq_ptr + s * M + offs_m, mask=mask_m, other=0.0)
    rsqrt = 1.0 / tl.sqrt(sq * inv_k + eps)
    tl.store(mixes_ptr + offs_m[:, None] * MIX + offs_n[None, :], acc * rsqrt[:, None], mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _wio_g122_reduce_sinkhorn_kernel(
    part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr,
    m, inv_k, rms_eps,
    MIX: tl.constexpr, HC: tl.constexpr, NUM_SLICES: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= m:
        return
    j = tl.arange(0, HC)
    jj = j[:, None]; kk = j[None, :]
    a_pre = tl.zeros([HC], dtype=tl.float32)
    a_post = tl.zeros([HC], dtype=tl.float32)
    a_comb = tl.zeros([HC, HC], dtype=tl.float32)
    sq = tl.zeros([], dtype=tl.float32)
    for s in tl.static_range(NUM_SLICES):
        off = (s * m + row) * MIX
        a_pre += tl.load(part_mix_ptr + off + j)
        a_post += tl.load(part_mix_ptr + off + HC + j)
        a_comb += tl.load(part_mix_ptr + off + 2 * HC + jj * HC + kk)
        sq += tl.load(part_sq_ptr + s * m + row)
    rsqrt = 1.0 / tl.sqrt(sq * inv_k + rms_eps)
    s0 = tl.load(scale_ptr + 0); s1 = tl.load(scale_ptr + 1); s2 = tl.load(scale_ptr + 2)
    tl.store(pre_ptr + row * HC + j, tl.sigmoid(a_pre * rsqrt * s0 + tl.load(base_ptr + j)) + EPS)
    tl.store(post_ptr + row * HC + j, 2.0 * tl.sigmoid(a_post * rsqrt * s1 + tl.load(base_ptr + HC + j)))
    comb = a_comb * rsqrt * s2 + tl.load(base_ptr + 2 * HC + jj * HC + kk)
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    tl.store(comb_ptr + row * HC * HC + jj * HC + kk, comb)


# ==============================================================================
# RKF AUTOMATED 910C SEARCH FAMILIES
# ==============================================================================
# Family 1: RKF Pure-AIV Split-K (reads x ONCE, zero Cube M-padding waste at small M!)
@triton.jit
def k_rkf_aiv_splitk(X_ptr, Fn_ptr, PartProj_ptr, PartSq_ptr, M, K: tl.constexpr, SPLIT_K: tl.constexpr, BK: tl.constexpr):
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
    tl.store(PartSq_ptr + sid * M + row, sq_acc)
    tl.store(PartProj_ptr + (sid * M + row) * 24 + tl.arange(0, 24), proj_acc)


# Family 2: RKF Coalesced-DMA [K, 32] BF16x3 Cube-Dot + Flexible (BLOCK_M, BLOCK_K, NUM_SLICES)
@triton.jit
def k_rkf_bf16x3_coalesced_dot(
    X, WT_HI, WT_MID, WT_LO, MIX, SQ, M,
    K: tl.constexpr, K_PER_SLICE: tl.constexpr, MIX_COLS: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 32)
    start = tl.program_id(1) * K_PER_SLICE
    ks = start + tl.arange(0, BLOCK_K)
    hi = tl.zeros((BLOCK_M, 32), tl.float32)
    mid = tl.zeros((BLOCK_M, 32), tl.float32)
    lo = tl.zeros((BLOCK_M, 32), tl.float32)
    sq = tl.zeros((BLOCK_M,), tl.float32)
    row_mask = rows[:, None] < M
    for block in range(K_PER_SLICE // BLOCK_K):
        k = ks + block * BLOCK_K
        x = tl.load(X + rows[:, None].to(tl.int64) * K + k[None, :], mask=row_mask, other=0)
        # 100% coalesced contiguous [BLOCK_K, 32] DMA burst! Zero stride-20480 jumps!
        woff = k[:, None] * 32 + cols[None, :]
        w_hi = tl.load(WT_HI + woff)
        w_mid = tl.load(WT_MID + woff)
        w_lo = tl.load(WT_LO + woff)
        hi = tl.dot(x, w_hi, hi)
        mid = tl.dot(x, w_mid, mid)
        lo = tl.dot(x, w_lo, lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, axis=1)
    offsets = (tl.program_id(1) * M + rows[:, None]) * MIX_COLS + cols[None, :]
    tl.store(MIX + offsets, (hi + mid) + lo, mask=row_mask & (cols[None, :] < MIX_COLS))
    tl.store(SQ + tl.program_id(1) * M + rows, sq, mask=rows < M)


# Family 3: RKF Coalesced 1-Kernel NO-SPLIT-K Direct-to-Sinkhorn (for large M >= 1024 where M/BM fills all Cube cores!)
@triton.jit
def k_rkf_bf16x3_nosplit_proj(
    X, WT_HI, WT_MID, WT_LO, MIXES, M, inv_k, rms_eps,
    K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 32)
    ks = tl.arange(0, BLOCK_K)
    hi = tl.zeros((BLOCK_M, 32), tl.float32)
    mid = tl.zeros((BLOCK_M, 32), tl.float32)
    lo = tl.zeros((BLOCK_M, 32), tl.float32)
    sq = tl.zeros((BLOCK_M,), tl.float32)
    row_mask = rows[:, None] < M
    for block in range(K // BLOCK_K):
        k = ks + block * BLOCK_K
        x = tl.load(X + rows[:, None].to(tl.int64) * K + k[None, :], mask=row_mask, other=0)
        woff = k[:, None] * 32 + cols[None, :]
        hi = tl.dot(x, tl.load(WT_HI + woff), hi)
        mid = tl.dot(x, tl.load(WT_MID + woff), mid)
        lo = tl.dot(x, tl.load(WT_LO + woff), lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, axis=1)
    rsqrt = tl.rsqrt(sq * inv_k + rms_eps)
    mix = ((hi + mid) + lo) * rsqrt[:, None]
    tl.store(MIXES + rows[:, None] * 24 + cols[None, :], mix, mask=row_mask & (cols[None, :] < 24))


# Exact FP32 reference
def ref_fp32(xf):
    x32 = xf.float()
    rsqrt = torch.rsqrt(x32.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = F.linear(x32, hc_fn_real) * rsqrt
    m = xf.shape[0]
    pre = torch.empty((m, 4), dtype=torch.float32, device=DEV)
    post = torch.empty((m, 4), dtype=torch.float32, device=DEV)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=DEV)
    _wio_g31_split_sinkhorn_kernel[(m,)](mixes.contiguous(), hc_scale_real, hc_base_real, pre, post, comb, m, HC=4, MIX_HC=24, SINKHORN_ITERS=20, EPS=HC_EPS, BLOCK=4)
    return pre, post, comb


print("=== TRUE BOSS FIGHT: RKF vs wio1997 STRONGEST (G42+G31 / G122 / G119) ON REAL 910C ===", flush=True)
summary = {"eager_boss_fight": [], "npu_graph_boss_fight": []}

for M in (1, 6, 12, 24, 64, 256, 1024, 2048, 4096):
    torch.manual_seed(1009)
    xf = torch.randn((M, K_FLAT), dtype=torch.bfloat16, device=DEV)
    rp, rpo, rcb = ref_fp32(xf)
    torch.npu.synchronize()

    pre_b = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    post_b = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    comb_b = torch.empty((M, 4, 4), dtype=torch.float32, device=DEV)
    mixes_b = torch.empty((M, 24), dtype=torch.float32, device=DEV)
    part_b = torch.empty((32, M, 24), dtype=torch.float32, device=DEV)
    sq_b = torch.empty((32, M), dtype=torch.float32, device=DEV)

    # ---- Build wio1997's EXACT VERBATIM STRONGEST BASELINE FOR THIS M ----
    def run_wio_g42_g31():
        un, rsq = torch_npu.npu_rms_norm(xf, ONES_FLAT, RMS_EPS)
        del un
        mix = (F.linear(xf.float(), hc_fn_real) * rsq.reshape(M, 1)).contiguous()
        _wio_g31_split_sinkhorn_kernel[(M,)](mix, hc_scale_real, hc_base_real, pre_b, post_b, comb_b, M, HC=4, MIX_HC=24, SINKHORN_ITERS=20, EPS=HC_EPS, BLOCK=4)
        return pre_b, post_b, comb_b

    def run_wio_g122_small():
        _wio_g119_bf16x3_kernel[(triton.cdiv(M, 32), 16)](xf, W_HI, W_MID, W_LO, part_b, sq_b, M, K=K_FLAT, K_PER_SLICE=K_FLAT // 16, MIX_COLS=24, MIX_PAD=32, BLOCK_K=64, BLOCK_M=32)
        _wio_g122_reduce_sinkhorn_kernel[(M,)](part_b, sq_b, hc_scale_real, hc_base_real, pre_b, post_b, comb_b, M, 1.0 / K_FLAT, RMS_EPS, MIX=24, HC=4, NUM_SLICES=16, ITERS=20, EPS=HC_EPS)
        return pre_b, post_b, comb_b

    def run_wio_g119_prefill():
        _wio_g119_bf16x3_kernel[(triton.cdiv(M, 128), 16)](xf, W_HI, W_MID, W_LO, part_b, sq_b, M, K=K_FLAT, K_PER_SLICE=K_FLAT // 16, MIX_COLS=24, MIX_PAD=32, BLOCK_K=64, BLOCK_M=128)
        _wio_g119_reduce_kernel[(triton.cdiv(M, 32),)](part_b, sq_b, mixes_b, M, 1.0 / K_FLAT, RMS_EPS, MIX=24, MIX_PAD=32, NUM_SLICES=16, BLOCK_M=32)
        _wio_g31_split_sinkhorn_kernel[(M,)](mixes_b, hc_scale_real, hc_base_real, pre_b, post_b, comb_b, M, HC=4, MIX_HC=24, SINKHORN_ITERS=20, EPS=HC_EPS, BLOCK=4)
        return pre_b, post_b, comb_b

    # Pick wio1997's ACTUAL production dispatch (G133 deepseek_v4_mhc.py) + also measure G122/G119 directly!
    if M in (6, 12, 24):
        wio_name, wio_fn = "wio_G122_small(BM32_BK64_s16)", run_wio_g122_small
    elif M >= 2048:
        wio_name, wio_fn = "wio_G119_prefill(BM128_BK64_s16+3k)", run_wio_g119_prefill
    else:
        wio_name, wio_fn = "wio_G42_G31(rms+fp32lin+tritSink)", run_wio_g42_g31

    # Also test G122/G119 even on M=64,256,1024 as an extra "wio_best_ever" reference!
    wio_alt_us = {}
    for alt_n, alt_f in (("G42_G31", run_wio_g42_g31), ("G122_BM32", run_wio_g122_small), ("G119_BM128", run_wio_g119_prefill)):
        try:
            wio_alt_us[alt_n] = bench_single(alt_f, warmup=3, reps=8, inner=4)
        except Exception as e:
            wio_alt_us[alt_n] = f"ERR:{type(e).__name__}"

    # ---- Build RKF Candidate Search Space ----
    cands = []
    # Family 1: Pure-AIV Split-K (dominant for small decode M)
    if M <= 256:
        for sk, bk in ((4, 512), (8, 512), (16, 256), (20, 256)):
            def _mk_aiv(sk=sk, bk=bk):
                def _run():
                    k_rkf_aiv_splitk[(M * sk,)](xf, hc_fn_real, part_b, sq_b, M, K=K_FLAT, SPLIT_K=sk, BK=bk)
                    _wio_g122_reduce_sinkhorn_kernel[(M,)](part_b, sq_b, hc_scale_real, hc_base_real, pre_b, post_b, comb_b, M, 1.0 / K_FLAT, RMS_EPS, MIX=24, HC=4, NUM_SLICES=sk, ITERS=20, EPS=HC_EPS)
                    return pre_b, post_b, comb_b
                return _run
            cands.append((f"rkf_aiv_sk{sk}_bk{bk}", _mk_aiv()))

    # Family 2: Coalesced-DMA [K,32] BF16x3 Cube-Dot + 2-Kernel Fused Sinkhorn (searches BM, BK, slices!)
    bm_list = (16, 32) if M <= 64 else ((32, 64, 128) if M <= 512 else (64, 128))
    sl_list = (8, 16, 32) if M <= 64 else ((4, 8, 16) if M <= 512 else (2, 4, 8))
    for bm in bm_list:
        for bk in (64, 128, 256):
            for sl in sl_list:
                if (K_FLAT // sl) % bk != 0:
                    continue
                def _mk_dot(bm=bm, bk=bk, sl=sl):
                    def _run():
                        k_rkf_bf16x3_coalesced_dot[(triton.cdiv(M, bm), sl)](
                            xf, WT_HI, WT_MID, WT_LO, part_b, sq_b, M,
                            K=K_FLAT, K_PER_SLICE=K_FLAT // sl, MIX_COLS=24, BLOCK_K=bk, BLOCK_M=bm,
                        )
                        _wio_g122_reduce_sinkhorn_kernel[(M,)](
                            part_b, sq_b, hc_scale_real, hc_base_real, pre_b, post_b, comb_b,
                            M, 1.0 / K_FLAT, RMS_EPS, MIX=24, HC=4, NUM_SLICES=sl, ITERS=20, EPS=HC_EPS,
                        )
                        return pre_b, post_b, comb_b
                    return _run
                cands.append((f"rkf_dotT_BM{bm}_BK{bk}_s{sl}", _mk_dot()))

    # Family 3: No-Split-K Coalesced BF16x3 (2 kernels: proj+rms -> sinkhorn, zero Split-K partial HBM traffic!)
    if M >= 256:
        for bm in (64, 128):
            for bk in (128, 256):
                def _mk_nosplit(bm=bm, bk=bk):
                    def _run():
                        k_rkf_bf16x3_nosplit_proj[(triton.cdiv(M, bm),)](
                            xf, WT_HI, WT_MID, WT_LO, mixes_b, M, 1.0 / K_FLAT, RMS_EPS,
                            K=K_FLAT, BLOCK_K=bk, BLOCK_M=bm,
                        )
                        _wio_g31_split_sinkhorn_kernel[(M,)](
                            mixes_b, hc_scale_real, hc_base_real, pre_b, post_b, comb_b,
                            M, HC=4, MIX_HC=24, SINKHORN_ITERS=20, EPS=HC_EPS, BLOCK=4,
                        )
                        return pre_b, post_b, comb_b
                    return _run
                cands.append((f"rkf_nosplitT_BM{bm}_BK{bk}", _mk_nosplit()))

    # Screen with strict atol <= 2e-5 gate
    screened, pruned = [], 0
    for cn, cf in cands:
        try:
            cp, cpo, ccb = cf()
            torch.npu.synchronize()
            err = max(float((cp - rp).abs().max()), float((cpo - rpo).abs().max()), float((ccb - rcb).abs().max()))
            if err > 2e-5 or not (torch.isfinite(cp).all() and torch.isfinite(cpo).all() and torch.isfinite(ccb).all()):
                pruned += 1
                continue
            us = bench_single(cf, warmup=2, reps=6, inner=4)
            screened.append((us, cn, cf, err))
        except Exception:
            pruned += 1
    screened.sort(key=lambda t: t[0])
    _, best_n, best_f, best_err = screened[0]

    # 3-seed paired AB/BA confirmation vs wio1997's EXACT dispatched baseline
    srs = []
    for sd in (1009, 3011, 5011):
        torch.manual_seed(sd); xf.normal_()
        for _ in range(4):
            wio_fn(); best_f()
        torch.npu.synchronize()
        srs.append(abba(wio_fn, best_f, sd, rounds=20, inner=8))
    sp = round(median(r["speedup"] for r in srs), 3)
    wn = round(min(r["win_pct"] for r in srs), 1)
    p95 = round(max(r["p95_ratio"] for r in srs), 3)
    rec = {
        "M": M, "wio_dispatched": wio_name, "wio_all_us": wio_alt_us,
        "wio_us": srs[0]["base_us"], "rkf_selected": best_n, "rkf_us": srs[0]["cand_us"],
        "speedup": sp, "min_win_pct": wn, "max_p95": p95, "max_abs_err": float(f"{best_err:.3e}"),
        "cands": len(cands), "pruned": pruned, "top3": [(n, u) for u, n, *_ in screened[:3]],
    }
    summary["eager_boss_fight"].append(rec)
    print(
        f"  [Eager M={M:4d}] {wio_name:35s}={rec['wio_us']:6.1f}us vs RKF({best_n:24s})={rec['rkf_us']:6.1f}us | "
        f"{sp:.2f}x (win={wn:5.1f}%, p95={p95:.3f}) | err={best_err:.2e} | all_wio={wio_alt_us}",
        flush=True,
    )

    # FAIR NPUGraph vs NPUGraph on Decode shapes (M in 1, 6, 12, 24, 64)!
    if M in (1, 6, 12, 24, 64):
        # Also pit against wio_G122_small even if M=1,64 wasn't in G122's whitelist, so ZERO strawman!
        g_targets = [(wio_name, wio_fn)]
        if M in (1, 64):
            g_targets.append(("wio_G122_hypothetical(BM32_BK64_s16)", run_wio_g122_small))
        for g_wname, g_wfn in g_targets:
            for _ in range(4):
                g_wfn(); best_f()
            torch.npu.synchronize()
            gb = torch.npu.NPUGraph()
            with torch.npu.graph(gb):
                g_wfn()
            gr = torch.npu.NPUGraph()
            with torch.npu.graph(gr):
                best_f()
            torch.npu.synchronize()
            gsrs = []
            for sd in (1009, 3011, 5011):
                torch.manual_seed(sd); xf.normal_()
                gsrs.append(abba(lambda: gb.replay(), lambda: gr.replay(), sd, rounds=24, inner=12))
            gsp = round(median(r["speedup"] for r in gsrs), 3)
            gwn = round(min(r["win_pct"] for r in gsrs), 1)
            gp95 = round(max(r["p95_ratio"] for r in gsrs), 3)
            grec = {
                "M": M, "wio_baseline": g_wname, "wio_graph_us": gsrs[0]["base_us"],
                "rkf_selected": best_n, "rkf_graph_us": gsrs[0]["cand_us"],
                "speedup": gsp, "min_win_pct": gwn, "max_p95": gp95,
            }
            summary["npu_graph_boss_fight"].append(grec)
            print(
                f"    [NPUGraph M={M:2d}] {g_wname:36s}={grec['wio_graph_us']:6.1f}us vs RKF({best_n:24s})={grec['rkf_graph_us']:6.1f}us | "
                f"{gsp:.2f}x (win={gwn:5.1f}%, p95={gp95:.3f})",
                flush=True,
            )

out_p = OUT / "rkf_910c_true_boss_fight.json"
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\n=== TRUE BOSS FIGHT DONE IN {(time.monotonic() - T0):.1f}s -> {out_p} ===", flush=True)
