import json, math, random, warnings
from pathlib import Path
from statistics import median
import torch, triton, triton.language as tl

# Part A: Extract EXACT anchor_us vs selected_us & audit gains from all RKF native PTX search.json files
print("=== [PART A] EXACT RKF NATIVE PTX -> sm_75 CUBIN -> CUDA GRAPH RESULTS ===")
ptx_summary = []
for sj in sorted(Path("/content/rkf_samechip_study").glob("ptx_*/search.json")):
    d = json.loads(sj.read_text(encoding="utf-8"))
    name = sj.parent.name
    sel = d.get("selected")
    init_k = d.get("initial")
    audit = d.get("audit")
    a_info = {}
    if isinstance(audit, dict):
        a_info = {
            "candidate": audit.get("candidate"),
            "confirmed": audit.get("confirmed"),
            "runs_summary": [
                {
                    "seed": r.get("seed"),
                    "anchor_med_us": r.get("medians_us", {}).get(init_k) if isinstance(r.get("medians_us"), dict) else None,
                    "cand_med_us": r.get("medians_us", {}).get(sel) if isinstance(r.get("medians_us"), dict) else None,
                    "gain": r.get("median_gain"),
                    "wins": r.get("faster_fraction"),
                    "p95": r.get("p95_ratio"),
                }
                for r in (audit.get("runs") or [])
            ],
            "top_keys": {k: v for k, v in audit.items() if k != "runs"},
        }
    w0 = (d.get("waves") or [{}])[0]
    w0_comp = w0.get("comparisons", [])
    best_w0 = max(w0_comp, key=lambda c: c.get("median_gain", -9), default={}) if w0_comp else {}
    rec = {"shape": name, "initial": init_k, "selected": sel, "status": d.get("status"), "best_w0": best_w0, "audit": a_info}
    ptx_summary.append(rec)
    print(f"  {name:16s} | {init_k} -> {sel} | w0_best={best_w0.get('candidate')} gain={best_w0.get('median_gain',0)*100:+.2f}% | audit={json.dumps(a_info.get('top_keys', {}))}")

# Part B: 100% FAIR SAME-CHIP FP16 SHOWDOWN (TorchInductor actually compiles on Tesla T4 sm_75)
print("\n=== [PART B] FAIR SAME-CHIP FP16 FIGHT: RKF Triton vs TorchInductor (ACTUALLY COMPILED ON T4!) ===")
@triton.jit
def k_node21_fp16(X_ptr, A_ptr, G_ptr, Q_ptr, S_ptr, sm, sl, N: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BN)
    m = cols < N
    base = row * sm
    a0 = tl.load(A_ptr + row * 4 + 0).to(tl.float32)
    a1 = tl.load(A_ptr + row * 4 + 1).to(tl.float32)
    a2 = tl.load(A_ptr + row * 4 + 2).to(tl.float32)
    a3 = tl.load(A_ptr + row * 4 + 3).to(tl.float32)
    x = (a0 * tl.load(X_ptr + base + 0 * sl + cols, mask=m, other=0.0).to(tl.float32)
       + a1 * tl.load(X_ptr + base + 1 * sl + cols, mask=m, other=0.0).to(tl.float32)
       + a2 * tl.load(X_ptr + base + 2 * sl + cols, mask=m, other=0.0).to(tl.float32)
       + a3 * tl.load(X_ptr + base + 3 * sl + cols, mask=m, other=0.0).to(tl.float32))
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + 1e-6)
    y = x * inv_rms * tl.load(G_ptr + cols, mask=m, other=0.0).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(y), axis=0) / 127.0, 1e-8)
    q = tl.extra.cuda.libdevice.rint(tl.maximum(tl.minimum(y / sc, 127.0), -127.0)).to(tl.int8)
    tl.store(Q_ptr + row * N + cols, q, mask=m)
    tl.store(S_ptr + row, sc)

def ref_fp16(x, alpha, g):
    h = (x.float() * alpha.unsqueeze(-1)).sum(dim=1)
    inv = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y = h * inv * g.float()
    sc = (y.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(y / sc), -127, 127).to(torch.int8)
    return q, sc.squeeze(-1)

def abba(f0, f1, seed, rounds=24, inner=8):
    o = [0, 1] * (rounds // 2); random.Random(seed).shuffle(o)
    bu, cu = [], []
    for r in o:
        d = {}
        for t, fn in ((("c", f1), ("b", f0)) if r else (("b", f0), ("c", f1))):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(inner): fn()
            e1.record(); torch.cuda.synchronize()
            d[t] = e0.elapsed_time(e1) * 1000.0 / inner
        bu.append(d["b"]); cu.append(d["c"])
    g = [(x - y) / x for x, y in zip(bu, cu)]
    tl_i = math.ceil(0.95 * len(bu)) - 1
    return (
        median(bu),
        median(cu),
        median(g) * 100,
        median(bu) / max(1e-6, median(cu)),
        sum(y < x for x, y in zip(bu, cu)) / len(bu) * 100,
        sorted(cu)[tl_i] / max(1e-6, sorted(bu)[tl_i]),
    )

torch._dynamo.reset()
ind_def = torch.compile(ref_fp16, mode="default")
ind_max = torch.compile(ref_fp16, mode="reduce-overhead")

N, BN = 5120, 8192
for M in (4, 16, 64, 256, 1024, 4096):
    torch.manual_seed(1009)
    x = torch.randn(M, 4, N, dtype=torch.float16, device="cuda")
    alpha = torch.softmax(torch.randn(M, 4, dtype=torch.float32, device="cuda"), dim=-1)
    g = torch.ones(N, dtype=torch.float16, device="cuda")
    q_buf = torch.empty((M, N), dtype=torch.int8, device="cuda")
    s_buf = torch.empty((M,), dtype=torch.float32, device="cuda")
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        for _ in range(4):
            ind_def(x, alpha, g)
            ind_max(x, alpha, g)
        torch.cuda.synchronize()
    skip_w = [str(w.message) for w in ws if "skip" in str(w.message).lower()]
    if M == 4:
        print("  Inductor FP16 skip warnings:", skip_w or "NONE (100% COMPILED!)", flush=True)

    best_cfg, best_u = (8, 2), 1e18
    for nw in (4, 8, 16):
        for ns in (1, 2, 3):
            fn = lambda nw=nw, ns=ns: k_node21_fp16[(M,)](x, alpha, g, q_buf, s_buf, x.stride(0), x.stride(1), N=N, BN=BN, num_warps=nw, num_stages=ns)
            for _ in range(3): fn()
            torch.cuda.synchronize()
            _, cu, _, _, _, _ = abba(lambda: ind_def(x, alpha, g), fn, 1009, rounds=8, inner=4)
            if cu < best_u: best_u, best_cfg = cu, (nw, ns)
    nw, ns = best_cfg
    cand = lambda: k_node21_fp16[(M,)](x, alpha, g, q_buf, s_buf, x.stride(0), x.stride(1), N=N, BN=BN, num_warps=nw, num_stages=ns)
    res_def, res_ro, res_eag, mq = [], [], [], 0
    for sd in (1009, 3011, 5011):
        torch.manual_seed(sd); x.normal_(); alpha.copy_(torch.softmax(torch.randn(M, 4, device="cuda"), dim=-1))
        qr, _ = ref_fp16(x, alpha, g); cand(); torch.cuda.synchronize()
        mq = max(mq, int((q_buf.int() - qr.int()).abs().max().item()))
        for _ in range(4): ind_def(x, alpha, g); ind_max(x, alpha, g); cand()
        torch.cuda.synchronize()
        res_def.append(abba(lambda: ind_def(x, alpha, g), cand, sd, rounds=20, inner=6))
        res_ro.append(abba(lambda: ind_max(x, alpha, g), cand, sd, rounds=20, inner=6))
        res_eag.append(abba(lambda: ref_fp16(x, alpha, g), cand, sd, rounds=12, inner=6))
    sp_d = median(r[3] for r in res_def); wn_d = min(r[4] for r in res_def); p95_d = max(r[5] for r in res_def)
    sp_r = median(r[3] for r in res_ro); wn_r = min(r[4] for r in res_ro); p95_r = max(r[5] for r in res_ro)
    bw = (M * (4 * N * 2 + N)) / (res_def[0][1] * 1e3)
    print(f"  FP16 M={M:4d} (w{nw:2d}s{ns}) | Eager={res_eag[0][0]:7.1f}us | IndDef={res_def[0][0]:6.1f}us | IndGraph={res_ro[0][0]:6.1f}us | RKF={res_def[0][1]:6.1f}us | vs_IndDef={sp_d:.2f}x (win={wn_d:.0f}%,p95={p95_d:.3f}) | vs_IndGraph={sp_r:.2f}x (win={wn_r:.0f}%,p95={p95_r:.3f}) | BW={bw:.0f}GB/s | qerr<={mq}", flush=True)
print("=== PART A & PART B COMPLETE ===", flush=True)
