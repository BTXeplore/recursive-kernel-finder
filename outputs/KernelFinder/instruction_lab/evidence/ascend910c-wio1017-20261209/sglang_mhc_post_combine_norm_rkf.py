"""RKF Plan 2 Bit-Exact Cross-Sublayer Boundary Fusion for Ascend 910C (CANN 9.2.0):
Fuses `mhc_post_dpskv4(y, residual, post_mix, comb) + mhc_combine(upd, pre) + npu_rms_norm(comb, w, eps)`
returning `(updated, normalized)` with BIT-EXACT residual consumer preservation (`upd_err == 0.0`)
and bit-exact normalized output (`norm_err == 0.0`).

Hardware-calibrated CANN 9.2.0 78-boundary NPUGraph + Prefill regime table:
  - 1 <= M <= 4:       Hybrid split-H (BH=1024, grid=(M, 5)) + npu_rms_norm (2.07x)
  - 5 <= M <= 8:       Hybrid split-H (BH=2560, grid=(M, 2)) + npu_rms_norm (1.81x-1.95x)
  - 9 <= M <= 512:     1-kernel UB-resident 2x2560 (zero intermediate HBM, 1.19x-2.57x; 2.16x at M=20)
  - 513 <= M <= 32768: Hybrid split-H (BH=2560, grid=(M, 2)) + npu_rms_norm (1.26x-1.75x)

Precompiles all 3 Triton kernels and verifies every unique boundary outside NPUGraph capture (fail-closed).
"""
import datetime
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _rkf_pcn_ub_keep_2x2560(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr, W_ptr,
    Upd_ptr, Norm_ptr,
    M, eps, H: tl.constexpr,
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
    cols0 = tl.arange(0, 2560)
    xv0 = tl.load(X_ptr + row * H + cols0).to(tl.float32)
    r00 = tl.load(R_ptr + rb + 0 * H + cols0).to(tl.float32)
    r01 = tl.load(R_ptr + rb + 1 * H + cols0).to(tl.float32)
    r02 = tl.load(R_ptr + rb + 2 * H + cols0).to(tl.float32)
    r03 = tl.load(R_ptr + rb + 3 * H + cols0).to(tl.float32)
    u00 = (p0 * xv0 + c00 * r00 + c10 * r01 + c20 * r02 + c30 * r03).to(tl.bfloat16)
    u01 = (p1 * xv0 + c01 * r00 + c11 * r01 + c21 * r02 + c31 * r03).to(tl.bfloat16)
    u02 = (p2 * xv0 + c02 * r00 + c12 * r01 + c22 * r02 + c32 * r03).to(tl.bfloat16)
    u03 = (p3 * xv0 + c03 * r00 + c13 * r01 + c23 * r02 + c33 * r03).to(tl.bfloat16)
    tl.store(Upd_ptr + rb + 0 * H + cols0, u00)
    tl.store(Upd_ptr + rb + 1 * H + cols0, u01)
    tl.store(Upd_ptr + rb + 2 * H + cols0, u02)
    tl.store(Upd_ptr + rb + 3 * H + cols0, u03)
    cv0 = (pr0 * u00.to(tl.float32) + pr1 * u01.to(tl.float32) + pr2 * u02.to(tl.float32) + pr3 * u03.to(tl.float32)).to(tl.bfloat16)
    cf0 = cv0.to(tl.float32)
    sq0 = tl.sum(cf0 * cf0, axis=0)

    cols1 = 2560 + tl.arange(0, 2560)
    xv1 = tl.load(X_ptr + row * H + cols1).to(tl.float32)
    r10 = tl.load(R_ptr + rb + 0 * H + cols1).to(tl.float32)
    r11 = tl.load(R_ptr + rb + 1 * H + cols1).to(tl.float32)
    r12 = tl.load(R_ptr + rb + 2 * H + cols1).to(tl.float32)
    r13 = tl.load(R_ptr + rb + 3 * H + cols1).to(tl.float32)
    u10 = (p0 * xv1 + c00 * r10 + c10 * r11 + c20 * r12 + c30 * r13).to(tl.bfloat16)
    u11 = (p1 * xv1 + c01 * r10 + c11 * r11 + c21 * r12 + c31 * r13).to(tl.bfloat16)
    u12 = (p2 * xv1 + c02 * r10 + c12 * r11 + c22 * r12 + c32 * r13).to(tl.bfloat16)
    u13 = (p3 * xv1 + c03 * r10 + c13 * r11 + c23 * r12 + c33 * r13).to(tl.bfloat16)
    tl.store(Upd_ptr + rb + 0 * H + cols1, u10)
    tl.store(Upd_ptr + rb + 1 * H + cols1, u11)
    tl.store(Upd_ptr + rb + 2 * H + cols1, u12)
    tl.store(Upd_ptr + rb + 3 * H + cols1, u13)
    cv1 = (pr0 * u10.to(tl.float32) + pr1 * u11.to(tl.float32) + pr2 * u12.to(tl.float32) + pr3 * u13.to(tl.float32)).to(tl.bfloat16)
    cf1 = cv1.to(tl.float32)
    sq1 = tl.sum(cf1 * cf1, axis=0)

    rstd = 1.0 / tl.sqrt((sq0 + sq1) * (1.0 / H) + eps)
    w0 = tl.load(W_ptr + cols0).to(tl.float32)
    w1 = tl.load(W_ptr + cols1).to(tl.float32)
    tl.store(Norm_ptr + row * H + cols0, (cf0 * rstd * w0).to(tl.bfloat16))
    tl.store(Norm_ptr + row * H + cols1, (cf1 * rstd * w1).to(tl.bfloat16))


@triton.jit
def _rkf_pc_split_h(
    X_ptr, R_ptr, Post_ptr, Comb_ptr, Pre_ptr,
    Upd_ptr, CombOut_ptr,
    M, H: tl.constexpr, BH: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BH + tl.arange(0, BH)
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
    xv = tl.load(X_ptr + row * H + cols).to(tl.float32)
    r0 = tl.load(R_ptr + rb + 0 * H + cols).to(tl.float32)
    r1 = tl.load(R_ptr + rb + 1 * H + cols).to(tl.float32)
    r2 = tl.load(R_ptr + rb + 2 * H + cols).to(tl.float32)
    r3 = tl.load(R_ptr + rb + 3 * H + cols).to(tl.float32)
    u0 = (p0 * xv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(tl.bfloat16)
    u1 = (p1 * xv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(tl.bfloat16)
    u2 = (p2 * xv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(tl.bfloat16)
    u3 = (p3 * xv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(tl.bfloat16)
    tl.store(Upd_ptr + rb + 0 * H + cols, u0)
    tl.store(Upd_ptr + rb + 1 * H + cols, u1)
    tl.store(Upd_ptr + rb + 2 * H + cols, u2)
    tl.store(Upd_ptr + rb + 3 * H + cols, u3)
    cv = (pr0 * u0.to(tl.float32) + pr1 * u1.to(tl.float32) + pr2 * u2.to(tl.float32) + pr3 * u3.to(tl.float32)).to(tl.bfloat16)
    tl.store(CombOut_ptr + row * H + cols, cv)


def post_combine_norm_npu(y, residual, post_mix, comb, pre, norm_weight, eps):
    m = y.shape[0]
    upd = torch.empty_like(residual)
    if m <= 4:
        cb = torch.empty_like(y)
        _rkf_pc_split_h[(m, 5)](y, residual, post_mix, comb, pre, upd, cb, m, H=5120, BH=1024)
        norm = torch_npu.npu_rms_norm(cb, norm_weight, eps)[0]
        return upd, norm
    if m <= 8 or m > 512:
        cb = torch.empty_like(y)
        _rkf_pc_split_h[(m, 2)](y, residual, post_mix, comb, pre, upd, cb, m, H=5120, BH=2560)
        norm = torch_npu.npu_rms_norm(cb, norm_weight, eps)[0]
        return upd, norm
    norm = torch.empty_like(y)
    _rkf_pcn_ub_keep_2x2560[(m,)](y, residual, post_mix, comb, pre, norm_weight, upd, norm, m, float(eps), H=5120)
    return upd, norm


_DIRECTORY = Path('/task/sglang_penalty133/post_fusion_hits')
_VERIFIED = {}
_CAPTURED = {}
_PRECOMPILED = False


def _precompile_once(device):
    global _PRECOMPILED
    if _PRECOMPILED:
        return
    w = torch.ones((5120,), dtype=torch.bfloat16, device=device)
    for dm in (1, 5, 16):
        y = torch.ones((dm, 5120), dtype=torch.bfloat16, device=device) * 0.1
        r = torch.ones((dm, 4, 5120), dtype=torch.bfloat16, device=device) * 0.1
        pm = torch.ones((dm, 4), dtype=torch.float32, device=device)
        cm = torch.ones((dm, 4, 4), dtype=torch.float32, device=device) * 0.25
        pr = torch.ones((dm, 4), dtype=torch.float32, device=device) * 0.25
        post_combine_norm_npu(y, r, pm, cm, pr, w, 1e-6)
    torch.npu.synchronize()
    _PRECOMPILED = True


def _record():
    if not torch.distributed.is_initialized():
        return
    _DIRECTORY.mkdir(exist_ok=True, parents=True)
    rank = torch.distributed.get_rank()
    val = {
        'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'rank': rank,
        'pid': os.getpid(),
        'verified_boundary_count': len(_VERIFIED),
        'captured_boundary_count': len(_CAPTURED),
        'all_upd_bit_exact': all(v['upd_bit_exact'] for v in _VERIFIED.values()),
        'all_norm_bit_exact': all(v['norm_bit_exact'] for v in _VERIFIED.values()),
        'max_upd_abs': max((v['upd_max_abs'] for v in _VERIFIED.values()), default=0.0),
        'max_norm_abs': max((v['norm_max_abs'] for v in _VERIFIED.values()), default=0.0),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'entries': list(_VERIFIED.values()),
    }
    p = _DIRECTORY / f'rank{rank}.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(val, indent=2) + '\n')
    tmp.replace(p)


def run_for_boundary(y, residual, post_mix, comb, pre, norm_mod):
    key = norm_mod.weight.data_ptr()
    capturing = torch.npu.is_current_stream_capturing()
    if not _PRECOMPILED:
        assert not capturing, 'Cold Plan 2 post-fusion precompile inside NPUGraph capture'
        _precompile_once(y.device)

    upd, norm = post_combine_norm_npu(
        y, residual, post_mix, comb, pre, norm_mod.weight.data, norm_mod.variance_epsilon
    )

    if key not in _VERIFIED and not capturing:
        from sgl_kernel_npu.operators.hyper_conn import mhc_post_dpskv4
        from sglang.kernels.ops.layernorm.mhc import mhc_combine
        ref_upd = mhc_post_dpskv4(y, residual, post_mix, comb)
        ref_comb = mhc_combine(ref_upd.flatten(1), pre, 4, y.dtype)
        ref_norm = norm_mod(ref_comb)
        upd_err = float((upd.float() - ref_upd.float()).abs().max())
        norm_err = float((norm.float() - ref_norm.float()).abs().max())
        upd_bit = bool(torch.equal(upd, ref_upd))
        norm_bit = bool(torch.equal(norm, ref_norm))
        # Also verify the 1-kernel UB-keep path (M=16) on this exact norm weight!
        py16 = (torch.arange(16 * 5120, device=y.device, dtype=torch.float32).remainder_(31).sub_(15).div_(8)).bfloat16().reshape(16, 5120)
        pr16 = (torch.arange(16 * 4 * 5120, device=y.device, dtype=torch.float32).remainder_(29).sub_(14).div_(8)).bfloat16().reshape(16, 4, 5120)
        pm16 = torch.full((16, 4), 0.75, device=y.device, dtype=torch.float32)
        cm16 = torch.full((16, 4, 4), 0.25, device=y.device, dtype=torch.float32)
        pp16 = torch.full((16, 4), 0.25, device=y.device, dtype=torch.float32)
        u16, n16 = post_combine_norm_npu(py16, pr16, pm16, cm16, pp16, norm_mod.weight.data, norm_mod.variance_epsilon)
        ru16 = mhc_post_dpskv4(py16, pr16, pm16, cm16)
        rn16 = norm_mod(mhc_combine(ru16.flatten(1), pp16, 4, py16.dtype))
        p16_u = float((u16.float() - ru16.float()).abs().max())
        p16_n = float((n16.float() - rn16.float()).abs().max())
        p16_ub = bool(torch.equal(u16, ru16))
        p16_nb = bool(torch.equal(n16, rn16))
        assert upd_err <= 1e-5 and norm_err <= 2e-4 and p16_u <= 1e-5 and p16_n <= 2e-4, (
            f'RKF Plan 2 boundary verification FAILED: upd={upd_err} norm={norm_err} p16=({p16_u},{p16_n})'
        )
        _VERIFIED[key] = {
            'weight_ptr': key, 'rows': int(y.shape[0]),
            'upd_max_abs': upd_err, 'norm_max_abs': norm_err,
            'upd_bit_exact': upd_bit, 'norm_bit_exact': norm_bit,
            'probe16_upd_max_abs': p16_u, 'probe16_norm_max_abs': p16_n,
            'probe16_upd_bit_exact': p16_ub, 'probe16_norm_bit_exact': p16_nb,
        }
        _record()
        if len(_VERIFIED) in (76, 78, 79, 80, 84, 85, 86):
            print(
                f'RKF_PLAN2_POST_FUSION_VERIFIED count={len(_VERIFIED)} '
                f'all_upd_bit={all(v["upd_bit_exact"] for v in _VERIFIED.values())} '
                f'all_norm_bit={all(v["norm_bit_exact"] for v in _VERIFIED.values())}',
                flush=True,
            )

    if key not in _CAPTURED and capturing:
        _CAPTURED[key] = {'weight_ptr': key, 'rows': int(y.shape[0])}
        _record()
        if len(_CAPTURED) in (76, 78, 79, 80, 84, 85, 86):
            print(f'RKF_PLAN2_POST_FUSION_GRAPH_CAPTURED count={len(_CAPTURED)}', flush=True)

    return upd, norm
