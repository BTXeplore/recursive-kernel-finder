# Recursive Megakernel Pipeline Report (`724 × 3840`)

- **Planner mode**: `exhaustive` (16 plans, 15 unique stages)
- **Target**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`sm_89`), CTA block=`256`, `vector_io=True`, `use_fma=True`, replays/sample=`16`
- **Partition selection**: `stage_0_4/stage_4_5` (status: `confirmed_against_baseline`, baseline: `stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_5`)

> Static SASS counts (`LDG.128`, `STG.128`, `FFMA`, `BAR`, `SHI_REGISTERS`) describe compiled machine code only; dynamic DRAM/L2 traffic requires hardware counters.

## Key Partition Confirmation

| Plan | Kernels | Logical IO (elems) | Seed Medians (µs/launch) |
| --- | ---: | ---: | --- |
| `stage_0_4/stage_4_5` | 2 | 13,909,928 | 153.152 / 153.216 / 153.280 |
| `stage_0_3/stage_3_5` | 2 | 13,908,480 | 156.480 / 156.480 / 156.544 |
| `stage_0_3/stage_3_4/stage_4_5` | 3 | 16,690,088 | 159.936 / 159.872 / 159.872 |
| `stage_0_5` | 1 | 11,128,320 | 178.176 / 178.048 / 178.240 |
| `stage_0_1/stage_1_4/stage_4_5` | 3 | 16,691,536 | 180.160 / 180.096 / 180.224 |
| `stage_0_1/stage_1_2/stage_2_3/stage_3_4/stage_4_5` | 5 | 25,032,016 | 239.424 / 239.424 / 239.488 |

## Static SASS Summary (Selected / Key Stages)

| Stage | Regs | Frame (B) | Total Ops | `LDG.128` / `LDG.32` | `STG.128` / `STG.32` | `FFMA` | `SHFL` | `BAR` | Spill Ops |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `stage_0_4` | 48 | 0 | 212 | 12 / 0 | 4 / 1 | 30 | 20 | 3 | 0 |
| `stage_4_5` | 30 | 0 | 79 | 8 / 1 | 4 / 0 | 0 | 0 | 0 | 0 |
| `stage_0_1` | 24 | 0 | 83 | 4 / 0 | 0 / 1 | 15 | 10 | 1 | 0 |
| `stage_0_2` | 39 | 0 | 131 | 8 / 0 | 4 / 0 | 15 | 10 | 1 | 0 |
| `stage_0_3` | 40 | 0 | 157 | 12 / 0 | 4 / 0 | 15 | 10 | 1 | 0 |
| `stage_0_5` | 48 | 0 | 259 | 16 / 0 | 8 / 0 | 30 | 20 | 3 | 0 |
| `stage_1_2` | 30 | 0 | 79 | 8 / 1 | 4 / 0 | 0 | 0 | 0 | 0 |

## Megakernel Schedule Matrix (`stage_0_5`)

- **Selected schedule**: `vec4_fma_b128` (baseline: `scalar_b256`, confirmed: `True`)

| Schedule | Block | Vec4 | FMA | Regs | Frame (B) | `LDG.128` / `LDG.32` | `STG.128` / `STG.32` | `FFMA` | Seed Medians (µs) |
| --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `vec4_fma_b128` | 128 | True | True | 88 | 0 | 32 / - | 16 / - | 62 | 178.560 / 178.560 / 178.496 |
| `vec4_b128` | 128 | True | False | 96 | 0 | 32 / - | 16 / - | 0 | 178.624 / 178.368 / 178.560 |
| `vec4_fma_b256` | 256 | True | True | 48 | 0 | 16 / - | 8 / - | 30 | 178.688 / 179.712 / 179.328 |
| `vec4_b256` | 256 | True | False | 48 | 0 | 16 / - | 8 / - | 0 | 178.752 / 178.624 / 178.240 |
| `scalar_b256` | 256 | False | False | 94 | 0 | 0 / 60 | 0 / 30 | 0 | 202.944 / 202.944 / 202.880 |
| `scalar_b128` | 128 | False | False | 168 | 0 | 0 / 120 | 0 / 60 | 0 | 219.968 / 219.904 / 219.840 |

## Ascend 910C Planning Export (Compile/Plan Only — No NPU Execution)

- **Plan**: `stage_0_5` (`execution_status: planning_only_no_ascend_npu`)
- **Total logical IO**: 44,513,280 bytes (0 cross-stage handoffs)
