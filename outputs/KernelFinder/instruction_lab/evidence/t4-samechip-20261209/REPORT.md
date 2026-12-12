# Tesla T4 (`sm_75`, 4 MiB L2) Same-Chip RKF vs TorchInductor & Cross-GPU Observations (2026-12-09)

> Historical contributor measurements. The attached JSON contains summaries. Different chips, blocks and protocols cannot isolate an L2 effect. The INT8 comparison alone does not establish full model parity.

- **Device**: NVIDIA Tesla T4 (`sm_75`, 40 SMs, `4.0 MiB` L2, `14.6 GiB` VRAM, driver `580.82.07`, measured steady-state DRAM copy BW = **`241.6 GB/s`**)
- **Software**: PyTorch `2.14.1+cu130`, Triton `3.8.0` (Google Colab Pro)
- **Protocol**: 3 independent seeds (`1009, 3011, 5011`) paired AB/BA `torch.cuda.Event` for Triton/Inductor; RKF native `instruction_lab.search_loop` (PTX → `sm_75` CUBIN → CUDA Graph, 3 confirmation seeds + 2 independent audit seeds `7013, 9011`).

## 1. Fair Same-Chip FP16 Showdown: DeepSeek-V4.1-Flash (1017) Node `#21` vs Fully-Compiled TorchInductor

`torch.compile(mode="default")` compiled with **ZERO skip warnings** on Tesla T4 FP16 (already accelerating Eager by `3.5× – 11.4×`). RKF's single-pass fused Triton megakernel (`HcPre(4-lane) + RMSNorm + Dynamic INT8 Quant` on `X[M, 4, 5120]`) still beat fully-compiled TorchInductor on every shape (`100%` wins, `max_qerr <= 1`):

| Batch `M` | Eager | TorchInductor (`default`, compiled) | RKF Best Fused | vs Inductor | Min Win / Max p95 Ratio | Eff. BW | Parity |
|---:|---:|---:|---:|---:|:---:|---:|:---:|
| `4` | `273.2 µs` | `79.0 µs` | **`32.5 µs`** (`w16s1`) | **2.50×** | 100% / `0.487` | `6 GB/s` | `qerr = 0` |
| `16` | `269.5 µs` | `89.5 µs` | **`32.4 µs`** (`w8s2`) | **2.85×** | 100% / `0.365` | `23 GB/s` | `qerr = 0` |
| `64` | `318.4 µs` | `89.4 µs` | **`32.0 µs`** (`w16s3`) | **2.79×** | 100% / `0.387` | `92 GB/s` | `qerr ≤ 1` |
| `256` | `942.4 µs` | `106.6 µs` | **`66.6 µs`** (`w4s1`) | **1.60×** | 100% / `0.609` | `177 GB/s` | `qerr ≤ 1` |
| `1024` | `3,318.2 µs` | `307.5 µs` | **`199.3 µs`** (`w16s3`) | **1.54×** | 100% / `0.651` | **`237 GB/s`** | `qerr ≤ 1` |
| `4096` | `13,086.2 µs` | `1,146.6 µs` | **`745.6 µs`** (`w16s1`) | **1.54×** | 100% / `0.650` | **`253 GB/s`** | `qerr ≤ 1` |

## 2. Cross-GPU Observations: RKF Native PTX → `sm_75` CUBIN → CUDA Graph (`search_loop`)

On **RTX 4060 Laptop (`24 MiB` L2)**, `724 × 3840` (`21.2 MiB` 2-tensor WS ≤ `24 MiB` L2) preferred the 2-stage split `stage_0_4/stage_4_5` (`153.22 µs` vs `178.18 µs` fused). On **Tesla T4 (`4.0 MiB` L2)**, every shape's single tensor (`5.0 – 40.0 MiB`) overflows the `4 MiB` L2 cache — and RKF's native PTX/CUDA Graph search **automatically overrode the 4060 anchor to full fusion `stage_0_5`** (plus tuned `b512` vs `b256` per width) across **8/8 shapes** with **100% wins** on both independent audit seeds (`7013, 9011`):

| Shape | 1-Tensor Size | Anchor (`stage_0_4/stage_4_5 @ b256`) | Selected on T4 (`sm_75`) | Audit Gain (`7013 / 9011`) | Max p95 Ratio |
|---|---:|---:|---|---:|---:|
| `724 × 3840` | `10.6 MiB` | `238.99 / 238.75 µs` | **`stage_0_5 @ b512`** (`187.81 / 187.31 µs`) | **+21.60% / +21.57%** | `0.782` |
| `724 × 5120` | `14.1 MiB` | `318.90 / 318.89 µs` | **`stage_0_5 @ b512`** (`252.87 / 252.84 µs`) | **+20.68% / +20.71%** | `0.792` |
| `724 × 7168` | `19.8 MiB` | `449.28 / 449.33 µs` | **`stage_0_5 @ b256`** (`361.13 / 360.90 µs`) | **+19.64% / +19.68%** | `0.803` |
| `256 × 5120` | `5.0 MiB` | `115.14 / 115.11 µs` | **`stage_0_5 @ b256`** (`92.48 / 92.67 µs`) | **+19.69% / +19.54%** | `0.805` |
| `1024 × 5120` | `20.0 MiB` | `450.45 / 450.65 µs` | **`stage_0_5 @ b512`** (`353.05 / 353.26 µs`) | **+21.62% / +21.65%** | `0.784` |
| `2048 × 5120` | `40.0 MiB` | `896.63 / 896.27 µs` | **`stage_0_5 @ b512`** (`712.19 / 711.95 µs`) | **+20.57% / +20.56%** | `0.794` |
| `1448 × 3840` | `21.2 MiB` | `472.74 / 472.57 µs` | **`stage_0_5 @ b512`** (`370.78 / 370.71 µs`) | **+21.56% / +21.56%** | `0.785` |
| `1024 × 7168` | `28.0 MiB` | `633.08 / 633.17 µs` | **`stage_0_5 @ b256`** (`500.36 / 500.48 µs`) | **+20.94% / +20.96%** | `0.790` |

## 3. Archived Files & Exact Reproduction Commands

All raw numbers, environment metadata, and exact experiment scripts are archived in this directory:

- `evidence.json`: machine-readable raw measurements, audit seeds, and environment versions.
- `rkf_samechip_inductor_and_ptx.py`: steady-state DRAM BW calibration + 8-shape native PTX → `sm_75` CUBIN → CUDA Graph `instruction_lab.search_loop` sweep + SM89 periodic dispatch check.
- `rkf_samechip_fp16_showdown.py`: fair same-chip FP16 Node `#21` comparison (TorchInductor `default` + `reduce-overhead` with zero skip warnings vs RKF Triton single-pass megakernel) + `search.json` extractor.

### Reproducing on NVIDIA Tesla T4 (`sm_75`) or another CUDA GPU

```bash
# 1. Native PTX -> CUBIN -> CUDA Graph recursive search (single shape example):
cd outputs/KernelFinder
python3 -m instruction_lab.search_loop --rows 724 --width 3840 --rounds 21 --replays 24 --out /tmp/ptx_724x3840

# 2. Full 8-shape PTX/CUDA Graph sweep + DRAM BW calibration:
python3 -u instruction_lab/evidence/t4-samechip-20261209/rkf_samechip_inductor_and_ptx.py

# 3. Fair same-chip FP16 Node #21 showdown (TorchInductor default & reduce-overhead vs RKF):
python3 -u instruction_lab/evidence/t4-samechip-20261209/rkf_samechip_fp16_showdown.py
```

## 4. Methodology Notes & Next Verification Milestones

- **Why FP16 (not BF16) for TorchInductor on T4**: On `sm_75`, PyTorch Inductor skips BF16 (`Tesla T4 does not support bfloat16 compilation natively, skipping`). Switching Node `#21` to FP16 eliminated all skip warnings (`NONE`), giving a genuine compiled TorchInductor baseline (`3.5×–11.4×` faster than Eager).
- **Why `IndGraph` (`reduce-overhead`) trailed `IndDef`**: Under repeated per-call CUDA Graph overhead + dynamic-input re-copying in `reduce-overhead` mode, `IndDef` (`mode="default"`) was the stronger TorchInductor baseline on T4, so headline speedups (`1.54×–2.85×`) are reported against `IndDef`.
- **Planned Follow-Ups**:
  1. Repeat the exact same cross-architecture fusion & `#224351` study on **Google TPU v6e-1 (Trillium, 32 MiB VMEM, native BF16)** against XLA `@jax.jit` and Pallas.
  2. Repeat the NVIDIA L2-cliff & Node `#21` showdown on **A100 (`sm_80`, `40 MiB` L2, native BF16)** with `torch.compile(mode="max-autotune")`, a hand-tuned Triton baseline, and full RKF search-cost / candidate-count / pruning ablations.
