# Recursive Megakernel Pipeline Report (`724 × 3840`)

- **Planner mode**: `bellman_dp` (16 plans, 21 unique stages)
- **Target**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`sm_89`), CTA block=`256`, `vector_io=True`, `use_fma=True`, replays/sample=`16`
- **Partition selection**: `stage_0_4/stage_4_8` (status: `confirmed_against_baseline`, baseline: `stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_5/stage_5_6/stage_6_7/stage_7_8`)

> Static SASS counts (`LDG.128`, `STG.128`, `FFMA`, `BAR`, `SHI_REGISTERS`) describe compiled machine code only; dynamic DRAM/L2 traffic requires hardware counters.

## Key Partition Confirmation

| Plan | Kernels | Logical IO (elems) | Seed Medians (µs/launch) |
| --- | ---: | ---: | --- |
| `stage_0_4/stage_4_8` | 2 | 16,690,088 | 217.728 / 217.856 / 217.792 |
| `stage_0_3/stage_3_8` | 2 | 16,688,640 | 217.920 / 217.856 / 217.792 |
| `stage_0_3/stage_3_4/stage_4_8` | 3 | 19,470,248 | 223.488 / 223.488 / 223.552 |
| `stage_0_8` | 1 | 13,908,480 | 231.872 / 231.232 / 231.872 |
| `stage_0_1/stage_1_4/stage_4_8` | 3 | 19,471,696 | 235.904 / 235.968 / 236.096 |
| `stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_5/stage_5_6/stage_6_7/stage_7_8` | 8 | 44,493,136 | 466.432 / 466.304 / 466.368 |

## Static SASS Summary (Selected / Key Stages)

| Stage | Regs | Frame (B) | Total Ops | `LDG.128` / `LDG.32` | `STG.128` / `STG.32` | `FFMA` | `SHFL` | `BAR` | Spill Ops |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `stage_0_4` | 48 | 0 | 212 | 12 / 0 | 4 / 1 | 30 | 20 | 3 | 0 |
| `stage_4_8` | 59 | 0 | 463 | 12 / 1 | 4 / 0 | 80 | 0 | 0 | 0 |
| `stage_0_1` | 24 | 0 | 83 | 4 / 0 | 0 / 1 | 15 | 10 | 1 | 0 |
| `stage_0_2` | 39 | 0 | 131 | 8 / 0 | 4 / 0 | 15 | 10 | 1 | 0 |
| `stage_0_3` | 40 | 0 | 157 | 12 / 0 | 4 / 0 | 15 | 10 | 1 | 0 |
| `stage_0_8` | 59 | 0 | 643 | 20 / 0 | 8 / 0 | 110 | 20 | 3 | 0 |
| `stage_1_2` | 30 | 0 | 79 | 8 / 1 | 4 / 0 | 0 | 0 | 0 | 0 |

## Megakernel Schedule Matrix (`stage_0_8`)

- **Selected schedule**: `vec4_b256` (baseline: `scalar_b256`, confirmed: `True`)

| Schedule | Block | Vec4 | FMA | Regs | Frame (B) | `LDG.128` / `LDG.32` | `STG.128` / `STG.32` | `FFMA` | Seed Medians (µs) |
| --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `vec4_b256` | 256 | True | False | 59 | 0 | 20 / 0 | 8 / 0 | 80 | 231.744 / 231.616 / 231.936 |
| `vec4_fma_b256` | 256 | True | True | 59 | 0 | 20 / 0 | 8 / 0 | 110 | 232.064 / 231.680 / 231.808 |
| `vec4_fma_b128` | 128 | True | True | 95 | 0 | 40 / 0 | 16 / 0 | 222 | 237.056 / 236.672 / 236.864 |
| `vec4_b128` | 128 | True | False | 95 | 0 | 40 / 0 | 16 / 0 | 160 | 237.120 / 236.928 / 237.056 |
| `scalar_b256` | 256 | False | False | 94 | 0 | 0 / 75 | 0 / 30 | 75 | 267.648 / 267.520 / 267.520 |
| `scalar_b128` | 128 | False | False | 168 | 0 | 0 / 150 | 0 / 60 | 150 | 302.784 / 302.720 / 302.848 |

## Ascend 910C Planning Export (Compile/Plan Only — No NPU Execution)

- **Plan**: `stage_0_8` (`execution_status: planning_only_no_ascend_npu`)
- **Total logical IO**: 55,633,920 bytes (0 cross-stage handoffs)
