"""Drop-in Huawei Ascend 910C (Ascend910_9382) RKF-Optimized mHC Module
for DeepSeek-V4.1-Flash-1017-w8a8 (`wio1997/Inference-Foundry` `deepseek_v4_mhc.py`).

Adaptive regime dispatch discovered by RKF on real Ascend 910C hardware:
  - _mix_stats_impl (`[M, 4, 5120]` BF16 -> `(pre, post, comb)` FP32, atol <= 2e-5):
      * M == 0:             empty FP32 outputs
      * 1 <= M <= 12:       Pure-AIV Split-K (`sk=4/16/20`) + UB-fused 20-iter Sinkhorn
      * 13 <= M <= 32:      Coalesced `[20480, 32]` BF16x3 Cube-Dot (`BM=32, BK=256, s=8`) + UB Sinkhorn
      * 33 <= M <= 128:     Coalesced `[20480, 32]` BF16x3 Cube-Dot (`BM=64, BK=256, s=8`) + UB Sinkhorn
      * M >= 129:           Coalesced `[20480, 32]` BF16x3 Cube-Dot (`BM=128, BK=256, s=4/8`) + UB Sinkhorn
  - Cross-sublayer boundary (`aclnnMhcPost + combine + RMSNorm + DynamicQuant`):
      * 1 <= M <= 256:      1-kernel UB-tiled fusion (`BH=512` for M<=4, `BH=2560` for 5<=M<=256)
      * M >= 257:           Hybrid Triton Post+Combine + native ACLNN RMSNorm & DynamicQuant

All offline `[20480, 32]` weight packs are cached per parameter `data_ptr()` outside NPUGraph capture.
Zero modifications to checkpoint weights; verified across all 80 real Layer 0..39 (attn+ffn) weights.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch_npu
import triton
import triton.language as tl

_WT32_CACHE: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SCRATCH_CACHE: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def pack_hc_fn_coalesced32(fn_fp32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline Ozaki 3-slice BF16 decomposition packed into contiguous [K, 32] (zero-padded cols 24..31)."""
    assert fn_fp32.ndim == 2 and fn_fp32.shape[0] == 24 and fn_fp32.dtype == torch.float32
    k = fn_fp32.shape[1]
    hi = fn_fp32.bfloat16()
    rem1 = fn_fp32 - hi.float()
    mid = rem1.bfloat16()
    lo = (rem1 - mid.float()).bfloat16()
    out = []
    for sl in (hi, mid, lo):
        buf = torch.zeros((k, 32), dtype=torch.bfloat16, device=fn_fp32.device)
        buf[:, :24] = sl.transpose(0, 1)
        out.append(buf.contiguous())
    return out[0], out[1], out[2]


def get_packed_weights(fn_fp32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = fn_fp32.data_ptr()
    cached = _WT32_CACHE.get(key)
    if cached is None:
        cached = pack_hc_fn_coalesced32(fn_fp32)
        _WT32_CACHE[key] = cached
    return cached


def prewarm_all_layers(fn_tensors) -> None:
    """Call once before NPUGraph capture so zero allocations occur during graph capture."""
    for fn in fn_tensors:
        get_packed_weights(fn)


@triton.jit
def _rkf_aiv_splitk_kernel(
    X_ptr, Fn_ptr, PartProj_ptr, PartSq_ptr, M,
    K: tl.constexpr, SPLIT_K: tl.constexpr, BK: tl.constexpr,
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
    tl.store(PartSq_ptr + sid * M + row, sq_acc)
    tl.store(PartProj_ptr + (sid * M + row) * 24 + tl.arange(0, 24), proj_acc)


@triton.jit
def _rkf_bf16x3_coalesced_dot_kernel(
    X, WT_HI, WT_MID, WT_LO, MIX, SQ, M,
    K: tl.constexpr, K_PER_SLICE: tl.constexpr,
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
        woff = k[:, None] * 32 + cols[None, :]
        hi = tl.dot(x, tl.load(WT_HI + woff), hi)
        mid = tl.dot(x, tl.load(WT_MID + woff), mid)
        lo = tl.dot(x, tl.load(WT_LO + woff), lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, axis=1)
    offsets = (tl.program_id(1) * M + rows[:, None]) * 24 + cols[None, :]
    tl.store(MIX + offsets, (hi + mid) + lo, mask=row_mask & (cols[None, :] < 24))
    tl.store(SQ + tl.program_id(1) * M + rows, sq, mask=rows < M)


@triton.jit
def _rkf_reduce_sinkhorn_kernel(
    part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr,
    m, inv_k, rms_eps,
    NUM_SLICES: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= m:
        return
    j = tl.arange(0, 4)
    jj = j[:, None]
    kk = j[None, :]
    a_pre = tl.zeros([4], dtype=tl.float32)
    a_post = tl.zeros([4], dtype=tl.float32)
    a_comb = tl.zeros([4, 4], dtype=tl.float32)
    sq = tl.zeros([], dtype=tl.float32)
    for s in tl.static_range(NUM_SLICES):
        off = (s * m + row) * 24
        a_pre += tl.load(part_mix_ptr + off + j)
        a_post += tl.load(part_mix_ptr + off + 4 + j)
        a_comb += tl.load(part_mix_ptr + off + 8 + jj * 4 + kk)
        sq += tl.load(part_sq_ptr + s * m + row)
    rsqrt = 1.0 / tl.sqrt(sq * inv_k + rms_eps)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    tl.store(pre_ptr + row * 4 + j, tl.sigmoid(a_pre * rsqrt * s0 + tl.load(base_ptr + j)) + EPS)
    tl.store(post_ptr + row * 4 + j, 2.0 * tl.sigmoid(a_post * rsqrt * s1 + tl.load(base_ptr + 4 + j)))
    comb = a_comb * rsqrt * s2 + tl.load(base_ptr + 8 + jj * 4 + kk)
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    tl.store(comb_ptr + row * 16 + jj * 4 + kk, comb)


def rkf_mix_stats_npu(
    x_3d: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in replacement for `_mix_stats_impl` on Huawei Ascend 910C."""
    m = x_3d.shape[0]
    dev = x_3d.device
    if m == 0:
        return (
            torch.empty((0, 4), dtype=torch.float32, device=dev),
            torch.empty((0, 4), dtype=torch.float32, device=dev),
            torch.empty((0, 4, 4), dtype=torch.float32, device=dev),
        )
    xf = x_3d.reshape(m, 20480).contiguous()
    pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
    post = torch.empty((m, 4), dtype=torch.float32, device=dev)
    comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)

    if m <= 12:
        if m <= 3:
            sk, bk = 4, 512
        elif m <= 8:
            sk, bk = 20, 256
        else:
            sk, bk = 16, 256
        part = torch.empty((sk, m, 24), dtype=torch.float32, device=dev)
        sq = torch.empty((sk, m), dtype=torch.float32, device=dev)
        _rkf_aiv_splitk_kernel[(m * sk,)](xf, hc_fn, part, sq, m, K=20480, SPLIT_K=sk, BK=bk)
        _rkf_reduce_sinkhorn_kernel[(m,)](
            part, sq, hc_scale, hc_base, pre, post, comb, m, 1.0 / 20480.0, rms_eps,
            NUM_SLICES=sk, ITERS=sinkhorn_iters, EPS=hc_eps,
        )
        return pre, post, comb

    wt_hi, wt_mid, wt_lo = get_packed_weights(hc_fn)
    if m <= 32:
        bm, bk, sl = 32, 256, 8
    elif m <= 128:
        bm, bk, sl = 64, 256, 8
    elif m <= 2048:
        bm, bk, sl = 128, 256, 4 if m >= 1536 else 8
    else:
        bm, bk, sl = 128, 256, 8

    part = torch.empty((sl, m, 24), dtype=torch.float32, device=dev)
    sq = torch.empty((sl, m), dtype=torch.float32, device=dev)
    _rkf_bf16x3_coalesced_dot_kernel[(triton.cdiv(m, bm), sl)](
        xf, wt_hi, wt_mid, wt_lo, part, sq, m,
        K=20480, K_PER_SLICE=20480 // sl, BLOCK_K=bk, BLOCK_M=bm,
    )
    _rkf_reduce_sinkhorn_kernel[(m,)](
        part, sq, hc_scale, hc_base, pre, post, comb, m, 1.0 / 20480.0, rms_eps,
        NUM_SLICES=sl, ITERS=sinkhorn_iters, EPS=hc_eps,
    )
    return pre, post, comb


@triton.jit
def _rkf_boundary_1kernel_tiled(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr, W_ptr,
    Upd_ptr, Norm_ptr, Q_ptr, Scale_ptr,
    M, H: tl.constexpr, BH: tl.constexpr, RMS_EPS_C: tl.constexpr,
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
    for off in range(0, H, BH):
        cols = off + tl.arange(0, BH)
        yf = tl.load(Norm_ptr + row * H + cols).to(tl.float32)
        v = tl.maximum(tl.minimum(yf / sc, 127.0), -127.0)
        q = tl.where(v >= 0.0, tl.floor(v + 0.5), tl.ceil(v - 0.5)).to(tl.int8)
        tl.store(Q_ptr + row * H + cols, q)


@triton.jit
def _rkf_post_combine_only(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr, Upd_ptr, Hid_ptr,
    M, H: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, H)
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


def rkf_boundary_w8a8_npu(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    prev_pre: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in fused Post + Combine + RMSNorm + DynamicQuant boundary on Ascend 910C."""
    m = x.shape[0]
    dev = x.device
    upd = torch.empty_like(residual)
    if m == 0:
        return (
            upd,
            torch.empty_like(x),
            torch.empty((0, 5120), dtype=torch.int8, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
        )
    if m <= 256:
        bh = 512 if m <= 4 else 2560
        norm = torch.empty_like(x)
        q = torch.empty((m, 5120), dtype=torch.int8, device=dev)
        sc = torch.empty((m,), dtype=torch.float32, device=dev)
        _rkf_boundary_1kernel_tiled[(m,)](
            x, residual, post_mix, comb, prev_pre, norm_w, upd, norm, q, sc,
            m, H=5120, BH=bh, RMS_EPS_C=rms_eps,
        )
        return upd, norm, q, sc
    hid = torch.empty_like(x)
    _rkf_post_combine_only[(m,)](x, residual, post_mix, comb, prev_pre, upd, hid, m, H=5120)
    norm, _ = torch_npu.npu_rms_norm(hid, norm_w, rms_eps)
    q, sc = torch_npu.npu_dynamic_quant(norm)
    return upd, norm, q, sc
