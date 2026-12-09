import json, math, os, random, subprocess, sys, time
from pathlib import Path
from statistics import median
import torch, triton, triton.language as tl

assert torch.cuda.is_available(), "NO CUDA GPU ATTACHED!"
T0 = time.monotonic()
OUT = Path("/content/rkf_samechip_study")
OUT.mkdir(parents=True, exist_ok=True)
p = torch.cuda.get_device_properties(0)
ARCH = f"sm_{p.major}{p.minor}"
print(f"=== [0] SAME-CHIP RKF vs TORCHINDUCTOR + NATIVE PTX/SASS STUDY ===", flush=True)
print(f"GPU={p.name} | Arch={ARCH} | SMs={p.multi_processor_count} | L2={p.L2_cache_size/1024**2:.1f} MiB | VRAM={p.total_memory/1024**3:.1f} GiB | Torch={torch.__version__} | Triton={triton.__version__}", flush=True)

# Steady-state DRAM copy BW
n_bw = 64 * 1024 * 1024
a_bw = torch.randn(n_bw, dtype=torch.float32, device="cuda")
b_bw = torch.empty_like(a_bw)
for _ in range(8): b_bw.copy_(a_bw)
torch.cuda.synchronize()
e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
e0.record()
for _ in range(25): b_bw.copy_(a_bw)
e1.record(); torch.cuda.synchronize()
bw_gbs = (2 * n_bw * 4) / ((e0.elapsed_time(e1) / 25.0) * 1e6)
del a_bw, b_bw; torch.cuda.empty_cache()
print(f"Measured Steady-State DRAM BW = {bw_gbs:.1f} GB/s", flush=True)

if not Path("/content/rkf/.git").is_dir():
    subprocess.run("git clone --depth 1 -b codex/certified-periodic-tiling https://github.com/BTXeplore/recursive-kernel-finder.git /content/rkf", shell=True, check=True)
sys.path.insert(0, "/content/rkf/outputs/KernelFinder")

def abba(f0, f1, seed, rounds=24, inner=8):
    order = [0, 1] * (rounds // 2); random.Random(seed).shuffle(order)
    bu, cu = [], []
    for rev in order:
        d = {}
        for tag, fn in ((("c", f1), ("b", f0)) if rev else (("b", f0), ("c", f1))):
            s0, s1 = torch.cuda.Event(True), torch.cuda.Event(True)
            s0.record()
            for _ in range(inner): fn()
            s1.record(); torch.cuda.synchronize()
            d[tag] = s0.elapsed_time(s1) * 1000.0 / inner
        bu.append(d["b"]); cu.append(d["c"])
    gains = [(x - y) / x for x, y in zip(bu, cu)]
    tail = math.ceil(0.95 * len(bu)) - 1
    return {
        "base_us": round(median(bu), 2), "cand_us": round(median(cu), 2),
        "gain_pct": round(median(gains) * 100.0, 2),
        "speedup": round(median(bu) / max(1e-6, median(cu)), 3),
        "win_pct": round(sum(y < x for x, y in zip(bu, cu)) / len(bu) * 100.0, 1),
        "p95_ratio": round(sorted(cu)[tail] / max(1e-6, sorted(bu)[tail]), 3),
    }

# ---- [1] DeepSeek-1017 Node #21 vs SAME-CHIP TorchInductor (`torch.compile`) ----
@triton.jit
def k_node21(X_ptr, A_ptr, G_ptr, Q_ptr, S_ptr, sm, sl, N: tl.constexpr, BN: tl.constexpr):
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

def ref_node21_fn(x, alpha, g):
    h = (x.float() * alpha.unsqueeze(-1)).sum(dim=1)
    inv = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y = h * inv * g.float()
    sc = (y.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(y / sc), -127, 127).to(torch.int8)
    return q, sc.squeeze(-1)

# Same-chip production compiler baseline: TorchInductor!
compiled_node21 = torch.compile(ref_node21_fn, mode="default")

print("\n=== [1] DeepSeek-1017 Node #21 (X[M,4,5120] HcPre+RMSNorm+INT8Quant): RKF vs SAME-CHIP TorchInductor ===", flush=True)
N, BN = 5120, 8192
for M in (4, 16, 64, 256, 1024, 4096):
    torch.manual_seed(1009)
    x = torch.randn(M, 4, N, dtype=torch.bfloat16, device="cuda")
    alpha = torch.softmax(torch.randn(M, 4, dtype=torch.float32, device="cuda"), dim=-1)
    g = torch.ones(N, dtype=torch.bfloat16, device="cuda")
    q_buf = torch.empty((M, N), dtype=torch.int8, device="cuda")
    s_buf = torch.empty((M,), dtype=torch.float32, device="cuda")

    # Warmup & compile TorchInductor for this exact shape
    for _ in range(4):
        compiled_node21(x, alpha, g)
    torch.cuda.synchronize()

    # Screen best (warps, stages) on seed 1009
    best_cfg, best_us = None, 1e18
    for nw in (4, 8, 16):
        for ns in (1, 2, 3):
            fn = lambda nw=nw, ns=ns: k_node21[(M,)](x, alpha, g, q_buf, s_buf, x.stride(0), x.stride(1), N=N, BN=BN, num_warps=nw, num_stages=ns)
            for _ in range(3): fn()
            torch.cuda.synchronize()
            st = abba(lambda: compiled_node21(x, alpha, g), fn, 1009, rounds=10, inner=4)
            if st["cand_us"] < best_us:
                best_us, best_cfg = st["cand_us"], (nw, ns)

    nw, ns = best_cfg
    cand = lambda: k_node21[(M,)](x, alpha, g, q_buf, s_buf, x.stride(0), x.stride(1), N=N, BN=BN, num_warps=nw, num_stages=ns)
    sr_ind, sr_eag, max_qerr = [], [], 0
    for sd in (1009, 3011, 5011):
        torch.manual_seed(sd)
        x.normal_(); alpha.copy_(torch.softmax(torch.randn(M, 4, device="cuda"), dim=-1))
        q_ref, _ = ref_node21_fn(x, alpha, g); cand(); torch.cuda.synchronize()
        max_qerr = max(max_qerr, int((q_buf.int() - q_ref.int()).abs().max().item()))
        for _ in range(4): compiled_node21(x, alpha, g); cand()
        torch.cuda.synchronize()
        sr_ind.append(abba(lambda: compiled_node21(x, alpha, g), cand, sd, rounds=20, inner=6))
        sr_eag.append(abba(lambda: ref_node21_fn(x, alpha, g), cand, sd, rounds=14, inner=6))

    sp_ind = median(r["speedup"] for r in sr_ind)
    win_ind = min(r["win_pct"] for r in sr_ind)
    p95_ind = max(r["p95_ratio"] for r in sr_ind)
    conf_ind = max_qerr <= 1 and all(r["gain_pct"] >= 5.0 and r["win_pct"] >= 80.0 and r["p95_ratio"] <= 1.02 for r in sr_ind)
    eff_bw = (M * (4 * N * 2 + N * 1)) / (sr_ind[0]["cand_us"] * 1e3)
    print(f"  M={M:4d} (w{nw:2d}s{ns}) | Eager={sr_eag[0]['base_us']:8.1f}us | Inductor={sr_ind[0]['base_us']:7.1f}us | RKF={sr_ind[0]['cand_us']:6.1f}us | vs_Inductor={sp_ind:.2f}x (min_win={win_ind:5.1f}%, p95={p95_ind:.3f}, ok={conf_ind}) | BW={eff_bw:.0f}GB/s | qerr<={max_qerr}", flush=True)

# ---- [2] RKF NATIVE PTX -> CUBIN -> SASS -> CUDA GRAPH SEARCH (`search_loop.py`) ----
print(f"\n=== [2] RKF NATIVE PTX -> {ARCH} CUBIN -> CUDA GRAPH RECURSIVE SEARCH (SAME-CHIP PTX BASELINE) ===", flush=True)
shapes = [(724, 3840), (724, 5120), (724, 7168), (256, 5120), (1024, 5120), (2048, 5120), (1448, 3840), (1024, 7168)]
for rows, width in shapes:
    out_d = OUT / f"ptx_{rows}x{width}"
    cmd = f"cd /content/rkf/outputs/KernelFinder && python3 -m instruction_lab.search_loop --rows {rows} --width {width} --rounds 21 --replays 24 --out {out_d}"
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    sj = out_d / "search.json"
    if proc.returncode != 0 or not sj.is_file():
        print(f"  [PTX {rows:4d}x{width}] FAIL rc={proc.returncode}: {(proc.stderr or proc.stdout)[-220:].strip()}", flush=True)
        continue
    rep = json.loads(sj.read_text(encoding="utf-8"))
    sel = rep.get("selected", "?")
    st = rep.get("status", "?")
    init_k = rep.get("initial", "stage_0_4/stage_4_5 @ b256-vec4-fma-serial")
    # Extract initial vs selected median timing and audit confirmation
    audit = rep.get("audit")
    waves = rep.get("waves", [])
    n_cands = sum(len(w.get("comparisons", [])) for w in waves)
    audit_str = "no_change"
    if audit:
        audit_str = f"audit_gain={audit.get('median_gain',0)*100:+.2f}%,wins={audit.get('faster_fraction',0)*100:.0f}%,p95={audit.get('p95_ratio',0):.3f},confirmed={audit.get('confirmed')}"
    # Also find anchor vs selected median_us from first/last wave runs
    init_us = sel_us = None
    for w in waves:
        for run in w.get("runs", []):
            meds = run.get("medians_us") or {}
            if init_k in meds and init_us is None: init_us = meds[init_k]
            if sel in meds: sel_us = meds[sel]
    ws_mib = (rows * width * 4) / (1024**2)
    print(f"  [PTX {rows:4d}x{width} | 1-tensor={ws_mib:5.1f}MiB] status={st} | cands={n_cands:2d} | selected={sel} | {audit_str}", flush=True)

print(f"\n=== [3] TONIGHT'S SM89 PERIODIC DISPATCH SOLVER CHECK ===", flush=True)
out_p = subprocess.check_output("cd /content/rkf/outputs/KernelFinder && python3 -m instruction_lab.periodic_dispatch_benchmark --repeats 5", shell=True, text=True)
print(out_p[-500:], flush=True)
print(f"=== ALL DONE IN {(time.monotonic()-T0)/60:.1f} MIN ===", flush=True)
