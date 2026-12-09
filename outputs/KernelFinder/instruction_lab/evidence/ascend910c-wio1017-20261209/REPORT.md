# Huawei Ascend 910C (`Ascend910_9382`) Same-Chip RKF vs `wio1997` DeepSeek-V4.1-Flash-1017 Evidence (2026-12-09)

- **Device**: Huawei Ascend 910C (`Ascend910_9382`, single isolated die, `64 GiB` HBM, measured steady-state HBM copy BW = **`1,269.3 GB/s`**, BF16 Cube `4096³` GEMM = **`318.7 TFLOPS`**)
- **Software**: `lmsysorg/sglang:v1.0.0-cann9.1.0-a3` — CANN `9.1.0`, PyTorch `2.10.0+cpu`, `torch_npu 2.10.0.post6`, Triton-Ascend `3.2.0`, SGLang `1.0.0`
- **Production Baseline**: `wio1997/Inference-Foundry` (`fusion-sglang(xllm_deepinfer)-dsv4.1flash1017-910c @ 9c606f14`, `deepseek-v4.1-ascend-operator-optimization @ c0cce2c6`) using **real `DeepSeek-V4.1-Flash-1017-w8a8` checkpoint Layer-0 weights** (`hidden_size=5120`, `hc_mult=4`, `hc_sinkhorn_iters=20`, `hc_eps=1e-6`, `rms_norm_eps=1e-20`, `40` layers = `80` boundaries & `80` G42 calls/step)
- **Protocol**: 3 independent seeds (`1009, 3011, 5011`), paired randomized AB/BA `torch.npu.Event` timings, strict numerical parity gates (`qerr <= 2` for W8A8 boundary; `atol <= 2e-5` for G42), plus fair **`torch.npu.NPUGraph` vs `torch.npu.NPUGraph`** replay audits.

---

## 1. Exp [1] — Cross-Sublayer Boundary (`aclnnMhcPost + sgl_hc_combine + aclnnRmsNorm + aclnnDynamicQuant`, 80×/step)

### 1A. Eager Same-Chip 3-Seed Search (10 Candidates; 1 UB-Overflow Automatically Pruned)

RKF automatically pruned `1pass_full_H5120` (`MLIRCompilationError: ConvertLinalgRToBinary` exceeding 910C's 256 KiB Unified Buffer) and discovered a **hardware phase transition at `M >= 1024`**:
- **Decode / Small-Batch (`M <= 256`)**: 1-kernel UB-tiled fusion (`1kern_tiled_BH512` / `BH2560`) wins **`2.91× – 3.44×`** (`100%` wins, `NPUGraph` bitwise replay verified at `M=24`).
- **Prefill (`M >= 1024`)**: RKF flips automatically to **Hybrid Triton Post+Combine + native ACLNN RMSNorm/DynamicQuant** (`hybrid_PC_sh1+aclnn`), hitting **`802 GB/s`** with **`qerr = 0`**!

| Batch `M` | `wio_3op` (BF16) | `wio_4op` (W8A8) | RKF Selected | RKF Latency | vs `wio_4op` | Min Win / Max p95 | Eff. BW | `qerr` |
|---:|---:|---:|---|---:|---:|:---:|---:|:---:|
| `4` | `250.5 µs` | `247.5 µs` | `1kern_tiled_BH512` | **`79.0 µs`** | **3.30×** | 100% / `0.316` | `5 GB/s` | `≤ 1` |
| `16` | `257.4 µs` | `289.8 µs` | `1kern_tiled_BH2560` | **`82.5 µs`** | **3.44×** | 100% / `0.303` | `21 GB/s` | `≤ 1` |
| `24` | `217.9 µs` | `245.8 µs` | `1kern_tiled_BH2560` | **`77.0 µs`** | **3.14×** | 100% / `0.325` | `34 GB/s` | `≤ 1` |
| `64` | `227.2 µs` | `258.5 µs` | `1kern_tiled_BH2560` | **`78.6 µs`** | **3.28×** | 100% / `0.306` | `88 GB/s` | `≤ 1` |
| `256` | `223.0 µs` | `252.7 µs` | `1kern_tiled_BH2560` | **`87.0 µs`** | **2.91×** | 100% / `0.347` | `316 GB/s` | `≤ 1` |
| `1024` | `209.1 µs` | `235.6 µs` | **`hybrid_PC_sh1+aclnn`** | **`155.8 µs`** | **1.51×** | 100% / `0.664` | `707 GB/s` | **`0`** |
| `4096` | `890.4 µs` | `956.6 µs` | **`hybrid_PC_sh1+aclnn`** | **`548.9 µs`** | **1.74×** | 100% / `0.570` | **`802 GB/s`** | **`0`** |

### 1B. Fair `NPUGraph` vs `NPUGraph` Audit (Zero Host Dispatch Overhead)

Capturing both `wio_4op` and RKF inside `torch.npu.NPUGraph` exposes pure on-device wave-occupancy physics (48 AIV cores per 910C die: 1 wave for `M=16, 24` → **up to `1.98×`**, 2 waves at `M=64` → `1.06×`):

| Batch `M` | `wio_4op` (`NPUGraph`) | RKF (`NPUGraph`) | Speedup | Min Win / Max p95 |
|---:|---:|---:|---:|:---:|
| `4` | `28.80 µs` | `28.50 µs` | `1.01×` | 91.7% / `0.988` |
| `16` | `38.07 µs` | **`23.22 µs`** | **1.64×** | 100.0% / `0.615` |
| `24` | `48.42 µs` | **`24.47 µs`** | **1.98×** | 100.0% / `0.512` |
| `64` | `50.05 µs` | **`47.13 µs`** | `1.06×` | 100.0% / `0.953` |

---

## 2. Exp [2] — `wio1997` G42 (`_mix_stats_impl`, Real 1017 Weights, Strict `atol <= 2e-5`, 80×/step)

RKF evaluated 10 candidates per shape and **automatically pruned all 6 BF16-output Ozaki candidates** (`max_abs_err = 1.43e-4 > 2e-5`), because BF16 matmul output truncates the primary slice before residual recombination.

### 2A. Decode Regimes (`M = 1, 6, 24, 64`) — Fair `NPUGraph` vs `NPUGraph` & Eager

Because CANN 9.1's `npu_mhc_sinkhorn` errors on `(4, 4, 4)` FP32, `wio1997`'s G42 path executes 20 Sinkhorn iterations as 45+ separate HBM-bound micro-kernels even inside `NPUGraph`. RKF's 2-kernel Pure-AIV Split-K + UB-resident Sinkhorn achieves **`7.70× – 17.96×` inside fair `NPUGraph` replay** with **`1.19e-7`** max absolute error (`168×` tighter than `2e-5`):

| Batch `M` | Eager `wio_G42` → RKF | Eager Speedup | **`NPUGraph` `wio_G42`** | **`NPUGraph` RKF** | **`NPUGraph` Speedup** | Max Abs Err | 80-Call Step Savings (`NPUGraph`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `2069.2 → 151.7 µs` | `12.04×` | `364.94 µs` | **`20.32 µs`** | **17.96×** | `1.19e-7` | **`27.57 ms/step`** |
| `6` | `1789.9 → 157.1 µs` | `11.40×` | `397.93 µs` | **`27.58 µs`** | **14.43×** | `1.19e-7` | **`29.63 ms/step`** |
| `24` | `1825.4 → 156.4 µs` | `11.72×` | `403.38 µs` | **`45.37 µs`** | **8.89×** | `1.19e-7` | **`28.64 ms/step`** |
| `64` | `1857.9 → 146.9 µs` | `12.64×` | `862.28 µs` | **`111.83 µs`** | **7.70×** | `1.19e-7` | **`60.04 ms/step`** |

*(At `M = 256` Eager: `wio_G42 = 1860.45 µs` → RKF `aiv_1pass_sk8_bk512 = 309.25 µs` = **`6.02×`**, `100%` wins, `err = 2.38e-7`.)*

### 2B. Honest Compute-Bound Crossover & Prefill Phase-Transition Rescue (`M = 1024, 4096`)

At large Prefill `M = 4096`, Pure-AIV GEMV becomes compute-bound and **loses** to `wio_G42` (`4467.8 µs` vs `2643.8 µs`, `0.59×`, `ok=False`). Switching RKF's plan at `M >= 1024` to **Hybrid FP32-Cube + Fused Triton SqrSum & UB Sinkhorn** (`hybrid_fp32cube_sinkhorn`) eliminates both the wasted `160 MiB` `unused_norm` write and the 45+ Sinkhorn micro-kernels, turning the loss into a **100%-win speedup across all 7/7 shapes (`M = 1..4096`)**:

| Batch `M` | `wio_G42` | Pure-AIV (Eager) | **RKF Hybrid (`FP32 Cube + Fused Sinkhorn`)** | Hybrid Speedup | Min Win / Max p95 | Max Abs Err |
|---:|---:|---:|---:|---:|:---:|---:|
| `1024` | `2459.41 µs` | `1146.98 µs` (`1.63×`) | **`500.06 µs`** | **4.92×** | 100.0% / `0.204` | `1.19e-7` |
| `4096` | `2707.16 µs` | `4467.82 µs` (`0.59×`, LOSS) | **`2320.86 µs`** | **1.16×** | 100.0% / `0.861` | `1.79e-7` |

---

## 3. Exp [3] — Cross-Chip `#224351` Multi-Reader Top-k Merge Tree (3 Real Silicon Platforms)

| Hardware | Baseline (`balanced`) | RKF `#224351` | Speedup | Min Win / Max p95 | Numerical Parity |
|---|---:|---:|---:|:---:|---|
| **Ascend 910B3** | `490.12 µs` | **`215.25 µs`** | **2.28×** | Confirmed | Exact (`WireReplay`) |
| **NVIDIA Tesla T4 (`sm_75`)** | `1,213.67 µs` | **`691.14 µs`** | **1.77×** | 100.0% | `SHA256_EXACT` |
| **Ascend 910C (`Ascend910_9382`)** | `1,338.07 µs` | **`894.08 µs`** | **1.50×** | 100.0% / `0.684` | `int_scores_exact=True`, **`distinct_scores_bit_exact=True`** |

*(Tie-break audit note on 910C: CANN `torch.topk` is non-stable on equal integer scores across differing merge trees (`int_idx_exact_with_ties=False`), while every top-k score value is exact (`int_scores_exact=True`) and distinct floating-point scores are 100% bit-exact (`distinct_scores_bit_exact=True`).)*

---

## 4. CANN 9.1 Native Quirks Observed on Hardware

1. **`sgl_kernel_npu.operators.hyper_conn.mhc_post_dpskv4`** rejects `hidden_size = 5120` (`only support 4096 or 7168, actual 5120`). Native **`torch_npu.npu_mhc_post` (`aclnnMhcPost`)** supports `5120` and was used as the fair baseline.
2. **`torch_npu.npu_mhc_sinkhorn`** fails on `(4, 4, 4)` FP32 in CANN `9.1.0` (`MhcSinkhornKernelNpuOpApi.cpp:45 NPU function error`), confirming why `wio1997`'s G42 path relies on multi-op PyTorch/NPU Sinkhorn on 910C — and why RKF's UB-fused Triton-Ascend Sinkhorn delivers an `8×–18×` `NPUGraph` speedup.

---

## 5. Archived Files & Reproduction Commands

- `evidence.json`: consolidated machine-readable raw measurements, seed tables, and environment metadata.
- `rkf_910c_exp1_boundary.py`: hardware calibration (`1,269 GB/s` HBM, `319 TFLOPS` Cube) + Exp [1] 3-seed cross-sublayer boundary search.
- `rkf_910c_exp2_exp3.py`: Exp [2] G42 3-seed search + Exp [3] `#224351` 3-seed benchmark.
- `rkf_910c_graph_and_prefill_audit.py`: fair `NPUGraph`-vs-`NPUGraph` audits (`[A]` & `[B]`), Prefill `M=1024/4096` Hybrid Cube+Sinkhorn rescue (`[C]`), and `#224351` tie-break audit (`[D]`).

```bash
# Run inside lmsysorg/sglang:v1.0.0-cann9.1.0-a3 with a single isolated 910C die
# and DeepSeek-V4.1-Flash-1017-w8a8 mounted at /model:
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -u /work/rkf_910c_exp1_boundary.py
python3 -u /work/rkf_910c_exp2_exp3.py
python3 -u /work/rkf_910c_graph_and_prefill_audit.py
```
