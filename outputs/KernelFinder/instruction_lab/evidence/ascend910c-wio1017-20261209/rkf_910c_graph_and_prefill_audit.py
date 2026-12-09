"""Ascend 910C Fair NPU-Graph-vs-NPU-Graph Audit + M=1024/4096 Cube+FusedSinkhorn
+ #224351 Score-Parity Check on real DeepSeek-V4.1-Flash-1017-w8a8 weights.
"""
import json, math, random, sys, time
from pathlib import Path
from statistics import median
import torch, torch.nn.functional as F, torch_npu, triton, triton.language as tl
from safetensors import safe_open

from sglang.kernels.ops.layernorm.mhc import mhc_combine as sgl_hc_combine

DEV = torch.device("npu:0")
torch.npu.set_device(DEV)
sys.path.insert(0, "/work/KernelFinder")

model_dir = Path("/model")
cfg_all = json.loads((model_dir / "config.json").read_text())
tc = cfg_all.get("text_config", cfg_all)
HIDDEN = int(tc["hidden_size"])
HC_MULT = int(tc["hc_mult"])
SINKHORN_ITERS = int(tc["hc_sinkhorn_iters"])
HC_EPS = float(tc["hc_eps"])
RMS_EPS = float(tc["rms_norm_eps"])
wmap = json.loads((model_dir / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]


def load_ckpt_tensor(name, dtype=None):
    with safe_open(model_dir / wmap[name], framework="pt", device="cpu") as f:
        t = f.get_tensor(name)
    if dtype is not None:
        t = t.to(dtype)
    return t.contiguous().to(DEV)


hc_fn_real = load_ckpt_tensor("layers.0.hc_attn_fn", torch.float32)
hc_scale_real = load_ckpt_tensor("layers.0.hc_attn_scale", torch.float32)
hc_base_real = load_ckpt_tensor("layers.0.hc_attn_base", torch.float32)
norm_w_real = load_ckpt_tensor("layers.0.ffn_norm.weight", torch.bfloat16)

K_FLAT = HC_MULT * HIDDEN
ONES_FLAT = torch.ones((K_FLAT,), dtype=torch.bfloat16, device=DEV)


def wio_boundary_4op(x, residual, post_mix, comb, prev_pre, norm_w):
    upd = torch_npu.npu_mhc_post(residual, comb, x, post_mix)
    hidden = sgl_hc_combine(upd.flatten(1), prev_pre, HC_MULT, x.dtype)
    normed, _ = torch_npu.npu_rms_norm(hidden, norm_w, RMS_EPS)
    q_int8, q_scale = torch_npu.npu_dynamic_quant(normed)
    return upd, normed, q_int8, q_scale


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
        "speedup": round(median(bu) / max(1e-6, median(cu)), 3),
        "win_pct": round(sum(y < x for x, y in zip(bu, cu)) / len(bu) * 100.0, 1),
        "p95_ratio": round(sorted(cu)[tail] / max(1e-6, sorted(bu)[tail]), 3),
    }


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


def wio_g42_fused_rms(x_3d):
    x_flat = x_3d.flatten(1)
    unused_norm, rsqrt = torch_npu.npu_rms_norm(x_flat, ONES_FLAT, RMS_EPS)
    del unused_norm
    rsqrt = rsqrt.reshape(x_flat.shape[0], 1)
    mixes = F.linear(x_flat.float(), hc_fn_real) * rsqrt
    return npu_split_sinkhorn_torch(mixes, hc_scale_real, hc_base_real, HC_MULT, SINKHORN_ITERS, HC_EPS)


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
def k_cast_fp32_and_sqrsum(X_ptr, OutFp32_ptr, PartSq_ptr, M, K: tl.constexpr, SPLIT_K: tl.constexpr, BK: tl.constexpr):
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
        tl.store(OutFp32_ptr + base + cols, v)
        acc += tl.sum(v * v, axis=0)
    tl.store(PartSq_ptr + row * SPLIT_K + sid, acc)


@triton.jit
def k_g42_aiv_splitk_proj(X_ptr, Fn_ptr, PartProj_ptr, PartSq_ptr, M, K: tl.constexpr, SPLIT_K: tl.constexpr, BK: tl.constexpr):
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
    tl.store(PartProj_ptr + (row * SPLIT_K + sid) * 24 + tl.arange(0, 24), proj_acc)


@triton.jit
def k_g42_reduce_sinkhorn(PartProj_ptr, PartSq_ptr, Scale_ptr, Base_ptr, Pre_ptr, Post_ptr, Comb_ptr, M, K: tl.constexpr, SPLIT_K: tl.constexpr, SINK_ITERS: tl.constexpr, RMS_EPS_C: tl.constexpr, HC_EPS_C: tl.constexpr):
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
    cm = tl.reshape(p_comb_16 * sc2 + tl.load(Base_ptr + 8 + tl.arange(0, 16)).to(tl.float32), (4, 4))
    rmax = tl.max(cm, axis=1)[:, None]
    cm = tl.exp(cm - rmax)
    cm = cm / tl.sum(cm, axis=1)[:, None] + HC_EPS_C
    cm = cm / (tl.sum(cm, axis=0)[None, :] + HC_EPS_C)
    for _ in range(SINK_ITERS - 1):
        cm = cm / (tl.sum(cm, axis=1)[:, None] + HC_EPS_C)
        cm = cm / (tl.sum(cm, axis=0)[None, :] + HC_EPS_C)
    r_i = tl.arange(0, 4)[:, None]
    c_j = tl.arange(0, 4)[None, :]
    tl.store(Comb_ptr + row * 16 + r_i * 4 + c_j, cm)


@triton.jit
def k_fused_sinkhorn_from_proj(Proj_ptr, PartSq_ptr, Scale_ptr, Base_ptr, Pre_ptr, Post_ptr, Comb_ptr, M, K: tl.constexpr, SPLIT_K: tl.constexpr, SINK_ITERS: tl.constexpr, RMS_EPS_C: tl.constexpr, HC_EPS_C: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        return
    s_offs = tl.arange(0, SPLIT_K)
    sq = tl.sum(tl.load(PartSq_ptr + row * SPLIT_K + s_offs), axis=0)
    rsqrt = tl.rsqrt(sq / K + RMS_EPS_C)
    pbase = row * 24
    sc0 = tl.load(Scale_ptr + 0).to(tl.float32)
    sc1 = tl.load(Scale_ptr + 1).to(tl.float32)
    sc2 = tl.load(Scale_ptr + 2).to(tl.float32)
    idx4 = tl.arange(0, 4)
    p_pre = tl.load(Proj_ptr + pbase + idx4).to(tl.float32) * rsqrt
    p_post = tl.load(Proj_ptr + pbase + 4 + idx4).to(tl.float32) * rsqrt
    tl.store(Pre_ptr + row * 4 + idx4, tl.sigmoid(p_pre * sc0 + tl.load(Base_ptr + idx4).to(tl.float32)) + HC_EPS_C)
    tl.store(Post_ptr + row * 4 + idx4, tl.sigmoid(p_post * sc1 + tl.load(Base_ptr + 4 + idx4).to(tl.float32)) * 2.0)
    r_i = tl.arange(0, 4)[:, None]
    c_j = tl.arange(0, 4)[None, :]
    lin = r_i * 4 + c_j
    cm = tl.load(Proj_ptr + pbase + 8 + lin).to(tl.float32) * rsqrt * sc2 + tl.load(Base_ptr + 8 + lin).to(tl.float32)
    rmax = tl.max(cm, axis=1)[:, None]
    cm = tl.exp(cm - rmax)
    cm = cm / tl.sum(cm, axis=1)[:, None] + HC_EPS_C
    cm = cm / (tl.sum(cm, axis=0)[None, :] + HC_EPS_C)
    for _ in range(SINK_ITERS - 1):
        cm = cm / (tl.sum(cm, axis=1)[:, None] + HC_EPS_C)
        cm = cm / (tl.sum(cm, axis=0)[None, :] + HC_EPS_C)
    tl.store(Comb_ptr + row * 16 + lin, cm)


out = {"npu_graph_boundary": [], "npu_graph_g42": [], "prefill_g42_cube_fused_sinkhorn": [], "audit_224351_ties": {}}

print("=== [A] FAIR NPU-GRAPH vs NPU-GRAPH: Cross-Sublayer Boundary (M=4, 16, 24, 64) ===", flush=True)
for M, bh in ((4, 512), (16, 2560), (24, 2560), (64, 2560)):
    torch.manual_seed(1009)
    x = torch.randn((M, HIDDEN), dtype=torch.bfloat16, device=DEV)
    res = torch.randn((M, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    post_mix = torch.sigmoid(torch.randn((M, HC_MULT), dtype=torch.float32, device=DEV)) * 2.0
    comb_raw = torch.softmax(torch.randn((M, HC_MULT, HC_MULT), dtype=torch.float32, device=DEV), dim=-1)
    prev_pre = torch.softmax(torch.randn((M, HC_MULT), dtype=torch.float32, device=DEV), dim=-1)
    upd_b = torch.empty_like(res); norm_b = torch.empty_like(x)
    q_b = torch.empty((M, HIDDEN), dtype=torch.int8, device=DEV); sc_b = torch.empty((M,), dtype=torch.float32, device=DEV)

    def run_rkf():
        k_boundary_1kernel_tiled[(M,)](x, res, post_mix, comb_raw, prev_pre, norm_w_real, upd_b, norm_b, q_b, sc_b, M, H=HIDDEN, BH=bh, RMS_EPS_C=RMS_EPS)

    for _ in range(4):
        wio_boundary_4op(x, res, post_mix, comb_raw, prev_pre, norm_w_real)
        run_rkf()
    torch.npu.synchronize()

    g_base = torch.npu.NPUGraph()
    with torch.npu.graph(g_base):
        _b_out = wio_boundary_4op(x, res, post_mix, comb_raw, prev_pre, norm_w_real)
    g_rkf = torch.npu.NPUGraph()
    with torch.npu.graph(g_rkf):
        run_rkf()
    torch.npu.synchronize()

    srs = []
    for sd in (1009, 3011, 5011):
        torch.manual_seed(sd); x.normal_(); res.normal_()
        srs.append(abba(lambda: g_base.replay(), lambda: g_rkf.replay(), sd, rounds=24, inner=12))
    sp = round(median(r["speedup"] for r in srs), 3)
    wn = round(min(r["win_pct"] for r in srs), 1)
    p95 = round(max(r["p95_ratio"] for r in srs), 3)
    rec = {"M": M, "bh": bh, "wio4_graph_us": srs[0]["base_us"], "rkf_graph_us": srs[0]["cand_us"], "speedup": sp, "min_win_pct": wn, "max_p95": p95}
    out["npu_graph_boundary"].append(rec)
    print(f"  [NPUGraph Boundary M={M:2d}] wio4_graph={rec['wio4_graph_us']:6.1f}us vs RKF_graph={rec['rkf_graph_us']:6.1f}us | {sp:.2f}x (win={wn:.0f}%, p95={p95:.3f})", flush=True)

print("\n=== [B] FAIR NPU-GRAPH vs NPU-GRAPH: G42 _mix_stats_impl (M=1, 6, 24, 64) ===", flush=True)
for M, sk, bk in ((1, 8, 512), (6, 8, 512), (24, 4, 512), (64, 20, 256)):
    torch.manual_seed(1009)
    x3d = torch.randn((M, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    pre_b = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    post_b = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    comb_b = torch.empty((M, 4, 4), dtype=torch.float32, device=DEV)
    psq = torch.empty((M, 20), dtype=torch.float32, device=DEV)
    ppr = torch.empty((M, 20, 24), dtype=torch.float32, device=DEV)

    def run_g42():
        xf = x3d.flatten(1)
        k_g42_aiv_splitk_proj[(M * sk,)](xf, hc_fn_real, ppr, psq, M, K=K_FLAT, SPLIT_K=sk, BK=bk)
        k_g42_reduce_sinkhorn[(M,)](ppr, psq, hc_scale_real, hc_base_real, pre_b, post_b, comb_b, M, K=K_FLAT, SPLIT_K=sk, SINK_ITERS=SINKHORN_ITERS, RMS_EPS_C=RMS_EPS, HC_EPS_C=HC_EPS)

    for _ in range(4):
        wio_g42_fused_rms(x3d)
        run_g42()
    torch.npu.synchronize()

    g_base = torch.npu.NPUGraph()
    with torch.npu.graph(g_base):
        _gb = wio_g42_fused_rms(x3d)
    g_rkf = torch.npu.NPUGraph()
    with torch.npu.graph(g_rkf):
        run_g42()
    torch.npu.synchronize()

    srs = []
    for sd in (1009, 3011, 5011):
        torch.manual_seed(sd); x3d.normal_()
        srs.append(abba(lambda: g_base.replay(), lambda: g_rkf.replay(), sd, rounds=24, inner=10))
    sp = round(median(r["speedup"] for r in srs), 3)
    wn = round(min(r["win_pct"] for r in srs), 1)
    p95 = round(max(r["p95_ratio"] for r in srs), 3)
    rec = {"M": M, "sk": sk, "bk": bk, "wio_g42_graph_us": srs[0]["base_us"], "rkf_graph_us": srs[0]["cand_us"], "speedup": sp, "min_win_pct": wn, "max_p95": p95}
    out["npu_graph_g42"].append(rec)
    print(f"  [NPUGraph G42 M={M:2d}] wioG42_graph={rec['wio_g42_graph_us']:6.1f}us vs RKF_graph={rec['rkf_graph_us']:6.1f}us | {sp:.2f}x (win={wn:.0f}%, p95={p95:.3f})", flush=True)

print("\n=== [C] PREFILL G42 PHASE-TRANSITION RESCUE: Hybrid FP32-Cube + Fused Triton Sinkhorn (M=1024, 4096) ===", flush=True)
for M in (1024, 4096):
    torch.manual_seed(1009)
    x3d = torch.randn((M, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    pre_b = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    post_b = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    comb_b = torch.empty((M, 4, 4), dtype=torch.float32, device=DEV)
    psq = torch.empty((M, 4), dtype=torch.float32, device=DEV)
    xf_fp32 = torch.empty((M, K_FLAT), dtype=torch.float32, device=DEV)

    def run_hybrid_c1():
        xf = x3d.flatten(1)
        proj = F.linear(xf.float(), hc_fn_real)
        k_row_sqrsum_splitk[(M * 4,)](xf, psq, M, K=K_FLAT, SPLIT_K=4, BK=1024)
        k_fused_sinkhorn_from_proj[(M,)](proj, psq, hc_scale_real, hc_base_real, pre_b, post_b, comb_b, M, K=K_FLAT, SPLIT_K=4, SINK_ITERS=SINKHORN_ITERS, RMS_EPS_C=RMS_EPS, HC_EPS_C=HC_EPS)
        return pre_b, post_b, comb_b

    def run_hybrid_c2():
        xf = x3d.flatten(1)
        k_cast_fp32_and_sqrsum[(M * 4,)](xf, xf_fp32, psq, M, K=K_FLAT, SPLIT_K=4, BK=1024)
        proj = F.linear(xf_fp32, hc_fn_real)
        k_fused_sinkhorn_from_proj[(M,)](proj, psq, hc_scale_real, hc_base_real, pre_b, post_b, comb_b, M, K=K_FLAT, SPLIT_K=4, SINK_ITERS=SINKHORN_ITERS, RMS_EPS_C=RMS_EPS, HC_EPS_C=HC_EPS)
        return pre_b, post_b, comb_b

    for cname, fn in (("hybrid_fp32cube_sinkhorn", run_hybrid_c1), ("hybrid_fusedcast_fp32cube_sinkhorn", run_hybrid_c2)):
        rp, rpo, rcb = wio_g42_fused_rms(x3d)
        cp, cpo, ccb = fn()
        torch.npu.synchronize()
        err = max(float((cp - rp).abs().max()), float((cpo - rpo).abs().max()), float((ccb - rcb).abs().max()))
        srs = []
        for sd in (1009, 3011, 5011):
            torch.manual_seed(sd); x3d.normal_()
            for _ in range(4):
                wio_g42_fused_rms(x3d); fn()
            torch.npu.synchronize()
            srs.append(abba(lambda: wio_g42_fused_rms(x3d), fn, sd, rounds=20, inner=6))
        sp = round(median(r["speedup"] for r in srs), 3)
        wn = round(min(r["win_pct"] for r in srs), 1)
        p95 = round(max(r["p95_ratio"] for r in srs), 3)
        rec = {"M": M, "candidate": cname, "wio_g42_us": srs[0]["base_us"], "rkf_cube_sinkhorn_us": srs[0]["cand_us"], "speedup": sp, "min_win_pct": wn, "max_p95": p95, "max_abs_err": float(f"{err:.3e}")}
        out["prefill_g42_cube_fused_sinkhorn"].append(rec)
        print(f"  [Prefill G42 {cname:34s} M={M:4d}] wioG42={rec['wio_g42_us']:7.1f}us vs RKF={rec['rkf_cube_sinkhorn_us']:7.1f}us | {sp:.2f}x (win={wn:.0f}%, p95={p95:.3f}) | err={err:.2e}", flush=True)

print("\n=== [D] #224351 SCORE-EXACTNESS & TIE-BREAK AUDIT ON 910C ===", flush=True)
from instruction_lab.offline_campaign import CONTROL_NAMES, selection_input
from instruction_lab.summary_search import synthesize
dom, pr = selection_input(224351)
pls = synthesize(dom, pr)
rp = pls[min(CONTROL_NAMES, key=lambda k: pr.key(pls[k].cost))]
cp = pls["generated"]
st_off = [0]
for r in dom.rows: st_off.append(st_off[-1] + r)
NN = sum(dom.rows)
rg = random.Random(1009)
sc = {q: [float(rg.randrange(-63, 64)) for _ in range(NN)] for q in sorted({r.score_key for r in dom.readers})}
va = {v: [rg.randrange(256) for _ in range(NN)] for v in sorted({r.value_key for r in dom.readers})}
ti = torch.arange(NN, dtype=torch.int64, device=DEV)
ts = {k: torch.tensor(v, dtype=torch.float32, device=DEV) for k, v in sc.items()}
tv = {k: torch.tensor(v, dtype=torch.int32, device=DEV) for k, v in va.items()}
def rtree(pl):
    res = {}
    for gr in pl.groups:
        qf = ts[dom.readers[gr.audience[0]].score_key]
        def ev(t, kl=gr.k):
            if t.children:
                ps = [ev(ch, kl) for ch in t.children]
                s, ix = torch.cat([x[0] for x in ps]), torch.cat([x[1] for x in ps])
            else:
                s, ix = qf[st_off[t.rank]:st_off[t.rank+1]], ti[st_off[t.rank]:st_off[t.rank+1]]
            if t.compact:
                v, p = torch.topk(s, k=min(kl, int(s.numel())), largest=True, sorted=True)
                return v, ix.index_select(0, p)
            return s, ix
        tsc, tix = ev(gr.tree)
        for ri in gr.audience:
            rd = dom.readers[ri]
            res[ri] = (tix[:rd.k], tsc[:rd.k])
    return res
or_ = rtree(rp); oc_ = rtree(cp); torch.npu.synchronize()
scores_exact = all(torch.equal(or_[ri][1], oc_[ri][1]) for ri in or_)
idx_exact = all(torch.equal(or_[ri][0], oc_[ri][0]) for ri in or_)
# Also verify with strict distinct scores (no ties) -> bit-exact!
ts_uniq = {k: torch.tensor([v + 1e-4 * i for i, v in enumerate(vals)], dtype=torch.float32, device=DEV) for k, vals in sc.items()}
ts = ts_uniq
oru = rtree(rp); ocu = rtree(cp); torch.npu.synchronize()
uniq_exact = all(torch.equal(oru[ri][0], ocu[ri][0]) and torch.equal(oru[ri][1], ocu[ri][1]) for ri in oru)
out["audit_224351_ties"] = {"int_scores_exact": scores_exact, "int_idx_exact_with_ties": idx_exact, "distinct_scores_bit_exact": uniq_exact}
print(f"  #224351 910C audit: int_scores_exact={scores_exact} | int_idx_exact_with_ties={idx_exact} | distinct_scores_bit_exact={uniq_exact}", flush=True)

Path("/work/rkf_910c_results/rkf_910c_graph_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("=== GRAPH & PREFILL AUDIT COMPLETE ===", flush=True)
