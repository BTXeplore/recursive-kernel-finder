# 指令级巨核融合框架

这套小实验从你仓库里的双 RMSNorm 出发。输入一份张量公式，输出可复用的依赖和切分计划、能执行的 GPU 二进制、可读的 SASS，以及数值和硬件测量记录。搜索、校验和选优由确定的规则执行。

[后续实验](WINDOW-AND-HANDOFF.md)记录了 128 位读写的实测、16 条计划的 Lean 回放和双槽交接模型。

## 双 RMSNorm 联合搜索复跑

RTX 4060 Laptop 的 `724×3840` 实验复现了两核优于全融合。两组独立种子下，两核 p50 为 153.02 / 153.09 µs，全融合为 179.46 / 179.33 µs，五核全拆分为 238.91 / 238.91 µs。四类搜索依次测试切分、CTA 大小、读写与 FMA、归约顺序。

| 合成 FP32 形状 | 最终选择 | 相对同形状两核起点的配对中位收益 |
| --- | --- | --- |
| 16×4096 | 1 核，b512，vec4 + FMA | 33.83% / 33.83% |
| 128×3840 | 1 核，b512，vec4 + FMA | 24.42% / 24.53% |
| 128×4096 | 1 核，b512，vec4 + FMA | 24.27% / 24.55% |
| 724×3840 | 2 核，b256，vec4 + FMA | 保留起点 |
| 724×4096 | 2 核，b256，vec4 + FMA | 保留起点 |

五组共试了 117 个新候选。每轮筛选复用种子 1009，p50 最快的两个新候选进入复核。复核种子 3011、5011 各有 31 对样本，逐轮随机化方案顺序。每组配对收益至少 3%、更快轮次占比至少 80%、p95 不高于对照才晋级。最终胜者还用从未参与搜索的 7013、9011 对照起点。每个计时样本回放含 32 次计算区域的 CUDA Graph，再取每区域耗时。区域输出 `r` 与 `y` 均经 FP64 对拍。

两个宽度上均观察到行数变化伴随最优方案切换。候选空间最后两轮未出现通过门槛的方案。该停止原因适用于这批搜索邻域。动态带宽、寄存器占用和交叉点待测，910C 的记录仍是规划。

打开 [面板](dashboard.html#search) 的「搜索复盘」，选择形状与轮次，再点候选即可查看 p50、p95、配对收益与 SASS 阶段读写。发布样本位于 [search-runs](search-runs)。也可选择本地 `search.json` 查看后续运行。

```powershell
python -m instruction_lab.search_loop --rows 128 --width 4096 --out search-replay
python -m instruction_lab.review_round search-replay/search.json --out review-packet
python -m instruction_lab.build_dashboard --search-report search-replay/search.json --reviews review-packet/reviews.json
```

评审包只包含形状、调度、性能和复核摘要。可提交给两个独立 DeepSeek 会话及 Antigravity 的项目 Review 会话。有已配置的 CLI 时，`review_round` 支持 `--dsh` 并行调用两条 DeepSeek 评审，或 `--agy` 与 `--gemini-conversation` 继续已有的 CLI 会话。面板显示调用状态和收到的文字回复，搜索门槛由测量决定。

## 升级后的确定性基座（`pipeline.py`）

为支撑真实 LLM 隐藏维度（3840 / 4096 / 5120）与后续昇腾 910C 后端对接，基座新增了一套不依赖大模型的确定性端到端管线：

- **精确 Bellman-DP 递归规划（[`planner.py`](planner.py)）**：利用阶段逻辑访存 `reads(i,j) + writes(i,j)` 在切点处严格可加的数学性质，提供 `pareto_plan_dp` 与 `plan_auto`——小图走全枚举，超出预算或存在片上资源上限时自动切到 `O(N²·K)` 的精确帕累托前沿规划，不再被 `2^(N-1)` 爆炸卡死。
- **多 Warp CTA + 128 位向量化 + FMA PTX 后端（[`ptx.py`](ptx.py)）**：打破此前单 warp、宽度 ≤ 256 的限制，支持 `block ∈ {32, 64, 128, 256, 512}`、两级无分支 warp-shuffle + 共享内存归约（每次归约最多 1~2 次 `bar.sync 0`）、任意 `width % 4 == 0` 的带尾谓词 128 位 `ld.global.v4.f32`/`st.global.v4.f32`、显式 `fma.rn.f32`（`FFMA`）以及 `exp`/`tanh` 发射。
- **广义向量布局形式化证明（[`lean/GeneralizedVectorLayout.lean`](lean/GeneralizedVectorLayout.lean)）**：在 Lean 4.36.0 下零公理证明了任意 `block` 与 `width = 4 * vecCols` 的坐标双射、尾谓词防越界与 16 字节对齐（含 3840 与 5120 特化检查）。
- **细粒度 SASS 审计与昇腾 910C 规划契约（[`evidence.py`](evidence.py)、[`targets.py`](targets.py)）**：从 `nvdisasm` 输出自动提取每阶段寄存器数（`SHI_REGISTERS`）、局部栈帧（`EIATTR_FRAME_SIZE`）、`LDG.128`/`STG.128`/`FFMA`/`SHFL`/`BAR` 与溢出指令数（严格区分静态 SASS 与动态 DRAM/L2 硬件计数器）；同时为 `ascend_910c` 导出分块行数、L2/UB 槽位和 mode 2 核间同步规划（显式标明 `planning_only_no_ascend_npu`，绝不伪造 NPU 计时）。

### 真实 3840 宽度实测（RTX 4060 Laptop，SM89）

| 实验与规划模式 | 形状 | 独立复核胜出方案 | 相对全拆分基线中位收益（两 holdout 种子，胜率均为 100%） | 相对单核全融合对比 | 静态 SASS 关键指标（单核全融合 `vec4+fma@b256`） | Lean 4.36.0 核验 |
| --- | --- | --- | --- | --- | --- | --- |
| [双 RMSNorm (`evidence-3840-gemma`)](evidence-3840-gemma/summary.md) · `exhaustive` (16 plans) | 724×3840 | `stage_0_4/stage_4_5`（2 核） | **+36.01% / +35.97%**（239.4 → 153.2 µs） | 比全融合 `stage_0_5`（178.2 µs）**快 14.0%** | 48 regs, 0 B frame, 16 `LDG.128`, 8 `STG.128`, 30 `FFMA`, 3 `BAR`, 0 spill | 16 合法 + 4 负例通过 |
| [8 等式 MoE 门控归一化 (`evidence-3840-moe-gate`)](evidence-3840-moe-gate/summary.md) · `bellman_dp` (128→16 plans) | 724×3840 | `stage_0_4/stage_4_8`（2 核） | **+53.26% / +53.29%**（466.4 → 217.8 µs） | 比全融合 `stage_0_8`（231.8 µs）**快 6.1%** | 59 regs, 0 B frame, 20 `LDG.128`, 8 `STG.128`, 110 `FFMA`, 3 `BAR`, 0 spill | 16 合法 + 4 负例通过 |

在同形状的调度矩阵对照中，128 位向量化相比同 block 标量版在两组独立复核种子上均确认提速（双 RMSNorm **+12.02% / +12.05%**，8 等式门控 **+13.35% / +13.32%**，寄存器压力由 94 降至 48/59，静态 `LDG`/`STG` 数量压缩近 4 倍）。

```powershell
# 一键运行：数学依赖推导 -> Bellman DP -> 多 warp 向量化 PTX -> cubin/SASS -> 独立复核 -> Lean 4
py -m instruction_lab.pipeline run --formula norm_formula.json --rows 724 --width 3840 --block 256 --vector-io --fma --explore-schedules --tools <nvdisasm_dir> --lean <lean.exe> --out replay-3840-gemma
py -m instruction_lab.pipeline run --formula instruction_lab/moe_norm_gate_formula.json --rows 724 --width 3840 --block 256 --vector-io --fma --max-plans 16 --explore-schedules --tools <nvdisasm_dir> --lean <lean.exe> --out replay-3840-moe

# Looped-Gemma (5 SWA + 1 Full 周期 × 4 轮循环) + TALA 共享 Base KV + 零拷贝递归 PTX 桥接（含笔记本温控护栏）
py -m instruction_lab.looped_gemma_tala --steps 120 --cooldown-ms 25 --max-temp 72 --tools <nvdisasm_dir> --out replay-looped-gemma

# SM89 原生零查表 PRMT E2M1 FP4 KV-Dot 基准（Gemma-4 global_head_dim=512，64K 上下文）
py -m instruction_lab.fp4_e2m1 --seq-len 65536 --rounds 31 --replays 16 --tools <nvdisasm_dir> --out replay-fp4

# 标准化评测基线（冻结 Hugging Face ARC-Challenge/GSM8K 切片 + 多跳深度基线 + 双递归 PTX 验证）
py -m instruction_lab.eval_harness fetch-hf --arc-count 50 --gsm8k-count 30
py -m instruction_lab.eval_harness eval-loop-suite --steps 300 --cooldown-ms 10 --max-temp 74 --tools <nvdisasm_dir>
py -m instruction_lab.eval_harness eval-openai --url http://127.0.0.1:18126/v1 --model gemma-4-12b --suite both
```

### SM89 原生 E2M1 FP4（零查表 `PRMT`）与标准化评测基线

- **零查表 E2M1 FP4 寄存器解包（[`fp4_e2m1.py`](fp4_e2m1.py)、[`lean/FP4E2M1.lean`](lean/FP4E2M1.lean)）**：利用单周期 `prmt.b32` 配合常量 `(0x03020100, 0x0c080604)` 直接把 3-bit 幅值解包成精确 `2 × E2M1` 整数 `{0,1,2,3,4,6,8,12}`，将 `0.5` 折入每 32 元素一份的 `half_scale`（并在 Lean 4.36.0 零公理证毕 16 码字往返、8×4-bit 打包及 16B 对齐）。
- **Gemma-4 全局头（`head_dim=512`, `seq_len=65536`）实测（[report.json](evidence-fp4-e2m1/report.json)）**：在 RTX 4060 Laptop 上，三组独立种子全部跑出 **FP32 542.5 µs (247.9 GB/s) → BF16 272.6 µs (247.2 GB/s) → E2M1 FP4 `PRMT` 72.0 µs (294.9 GB/s)**，相对 BF16 确认 **3.785× 提速（+73.58%，100% 胜率）**、相对 FP32 确认 **7.532× 提速（+86.72%，100% 胜率）**；静态 SASS 仅用 68 regs、0 B 栈帧、每 128 个 FP4 元素恰好 128 `PRMT` + 128 `FFMA` + 4 `LDG.128`（不含查表访存）。
- **标准化基线与持续回归（[`eval_harness.py`](eval_harness.py)、[`geglu_formula.json`](geglu_formula.json)）**：冻结了 Hugging Face `allenai/ai2_arc` (`ARC-Challenge` 50 题) 与 `openai/gsm8k` (`test` 30 题) 切片，以及 2/4/6-hop 多跳深度基线并写入 [`benchmarks/bench_history.jsonl`](benchmarks/bench_history.jsonl)。在 300 步控制对照（峰值 55°C / 29.6 W）中，`gemma_6L_4loop_tala_fp4base` 相对 8K 朴素循环 KV 压缩 **8.38×**（共享槽）并将 6-hop `all_hops_acc` 拉升至 **76.56%**（`avg_eval_loss = 1.4803` vs 单遍 `2.7452`）；同时接入 `dual_rmsnorm` + `geglu` 共 48 次零拷贝递归 PTX 调用，端到端 logits 最大误差 `≤ 1.14e-5`（top-1 100% 一致）。

### PyTorch 零拷贝递归 PTX 桥接与 Looped-Gemma + TALA 原型

- [`torch_bridge.py`](torch_bridge.py) 直接在 PyTorch 当前 CUDA 上下文与流上通过 `nvcuda.dll` / `cuLink` 加载并启动递归生成的 PTX 巨核（零拷贝读写 `torch.Tensor.data_ptr()`）。
- [`looped_gemma_tala.py`](looped_gemma_tala.py) 基于 Gemma-4 的「5 层 SWA + 1 层 Full (`k_eq_v=True`)」6 层周期实现了 4 轮轻量循环适配器 + TALA 共享 Token Base KV，并内置 `nvidia-smi` 温控与步间冷却。
- 在 RTX 4060 Laptop（峰值 58 °C、41.5 W、1211 MiB 显存）的[实测档案](evidence-looped-gemma-tala/report.json)中：TALA 将 8K BF16 KV 相对朴素 6×4 循环压缩 **2.34×（逐轮 Stage）至 4.18×（共享 Stage 槽）**；将递归生成的 `stage_0_5`（27 regs, 0 B frame, 4 `LDG.128`, 2 `STG.128`, 6 `FFMA`, 3 `BAR`）零拷贝接入全部 24 有效层双 RMSNorm 后，端到端 logits 最大误差 `≤ 1.24e-5`（top-1 100% 一致），并在两组独立复核种子上取得 **+4.69% / +3.37%** 的端到端前向中位提速（胜率 `80.0% / 86.7%`）。

## 整条链

```text
张量等式 + 必须交付的输出
  → 元素依赖 + 有序计算图
  → 递归枚举分段 + 每段读入和写出
  ├─ NVIDIA 后端 → PTX → 驱动编译为 cubin → 反汇编为 SASS
  │                        ↓
  │    FP64 对照 → 整段计时 → 独立输入复核 → 选择方案
  │                        └─ 行内周期 + 设备频率、功耗和温度
  ├─ 其他指令集后端 → 复用分段接口，按目标设备生成并重测
  └─ FPGA 设计分支 → 选择流水级和缓冲 → RTL → 综合及布局布线
                                          └─ 时序、资源、功耗与上板验证
```

| 想理解什么 | 从哪里开始 |
| --- | --- |
| 一个输出元素读哪些输入元素 | [双 RMSNorm 公式](../norm_formula.json)和[依赖推导](../formula.py)。逐元素运算合并坐标约束，归约释放被归约的轴。 |
| 递归在做什么 | [`formula.py` 的 `partitions`](../formula.py)。先给出剩余等式全融合的方案，再枚举第一刀并递归处理右边。 |
| 切开后要搬什么 | [分段计划](evidence-4060/plan.json)里的 `reads` 和 `writes`。后面要读的中间值与对外输出都要写出。 |
| 方程怎样变成指令 | [生成器](ptx.py)和[生成的 PTX](evidence-4060/kernels.ptx)。每行交给一个 32 线程 warp，归约用 `shfl.sync.bfly` 交换部分和。 |
| 硬件到底执行了什么 | [SASS 反汇编](evidence-4060/kernels.sass.txt)。搜索 `stage_0_5:`，再查 `stage_0_3:` 和 `stage_3_5:`。它们分别对应全融合和在残差 `r` 后切开。 |
| 程序凭什么选一条计划 | [FP64 参考](reference.py)校验输出，[实验入口](study.py)测整段，[选优规则](../plan_selection.py)在第一组输入提名候选、用余下输入复核。 |

一种容易手算的情况是在 `r` 后切开。第一段计算 `s,u,r`，把 `r` 写出。第二段为了算 `t,y` 又得把 `r` 读回来。全融合仍要交付 `r` 和 `y`，同时可以在核内继续使用 `r`。查看 SASS 就能追踪这次读入是否消失。

## 本机实测

RTX 4060 Laptop，目标 `sm_89`，双 RMSNorm 形状为 724×128。五条命名等式的 16 种连续切分全部通过三组输入的 FP64 对照，两个输出的最大绝对误差约为 6.6×10⁻⁷。第二份居中归一化公式的 8 种切分也通过 GPU 校验。[双 RMSNorm 数据](evidence-4060/report.json) · [居中归一化数据](evidence-centered/report.json)

| 双 RMSNorm 方案 | 静态 SASS `LDG` 条数 | 静态 SASS `STG` 条数 | 三组输入的单次整段中位时间，µs |
| --- | ---: | ---: | --- |
| 全部融合成一个核 | 16 | 8 | 10.240 / 11.264 / 10.240 |
| 在 `r` 后切成两个核 | 20 | 8 | 11.264 / 12.128 / 10.240 |
| 每条等式各用一个核 | 见原始反汇编 | 见原始反汇编 | 14.336 / 14.336 / 14.336 |

`LDG` 统计的是静态全局加载指令，实际 DRAM 流量要由内存计数器测定。当前由首组输入提名的全融合方案在一组复核输入上只有 76% 的配对轮次快于全拆分基线，低于代码设定的 80%，因此自动保留了基线。两种重点方案的延迟差较小，单凭这一轮数据难以给出稳定的排名。

`report.json` 保留每轮计时、静态指令摘要、两个对照方案逐行的 `clock64` 差值和单独重复执行时的设备遥测。插桩测的是各行 warp 内部的一段周期，其中包括等待和调度。它独立于普通核的计时，不能把各行的周期直接加作端到端延迟。设备遥测按 GPU 标识查询，记录了 SM 和显存频率、瓦数和温度。电压随设备是否开放相应传感器而定。

## 复制到另一台机器

从仓库的 `outputs/KernelFinder` 目录运行命令。用 Python 标准库就能得到依赖图和 PTX，可以先读 `replay-plan/plan.json`。

```powershell
py -m instruction_lab.study plan --out replay-plan
```

有 NVIDIA 驱动和 GPU 时可运行完整实验。驱动把 PTX 编译为 cubin。将官方 `nvdisasm` 所在目录传给 `--tools`，或将它放入 PATH，就会同时保存 SASS。频率等遥测使用 PATH 中的 `nvidia-smi`。测试环境为 Windows 和 Python 3.14。

```powershell
py -m instruction_lab.study run --out replay-run
py -m instruction_lab.study run --formula instruction_lab/centered_formula.json --rows 23 --width 64 --rounds 5 --out replay-centered
```

当前 PTX 后端面向稠密 FP32 行计算，支持逐元素四则运算、`rsqrt` 和 feature 轴的 `sum`、`mean`。每行可用 32 到 256 个元素，须为 32 的倍数。默认编译目标是本机 GPU，离线生成默认使用 `sm_89`。默认搜索预算为 256 个分段。

## 接入更底层的硬件

- **更多 GPU 或 CPU。** 实现同一组阶段读写接口，提供本机指令生成、运行和测量。参考结果和切分枚举能复用。每台机器独立评估延迟、周期、带宽与功耗。
- **动态访存证据。** 可为固定输入分别采集每个阶段的 DRAM 字节数、L2 命中和寄存器溢出，把这些数据与 SASS 和整段计时对齐。原型当前采集的是静态 SASS、插桩周期和设备遥测，动态内存计数器是后续接口。
- **FPGA 和供电。** 同一依赖图可以用于设计一个 32 元素行归约器，枚举乘法器数量、归约树、流水级与缓冲深度。RTL 测试先对照相同的公式，再用布局布线报告读取最高可达频率、资源和功耗估算。板级电压或能耗需要支持的传感器或者外部测量。此支线是框架设计，随包实测针对现有 NVIDIA GPU。

原有 CUDA C++ 后端和指令级实验共用依赖推导、连续分段枚举和切口校验。指令级实验沿用双 RMSNorm 输入和选优规则。[原始提交](https://github.com/BTXeplore/recursive-kernel-finder/commit/a2a40fd4e4f89b38c56eecb30a28668ee0f77457)

工具参考可见 [PTX 指令集](https://docs.nvidia.com/cuda/parallel-thread-execution/)、[驱动编译接口](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html)、[反汇编工具](https://docs.nvidia.com/cuda/cuda-binary-utilities/)、[板级遥测](https://docs.nvidia.com/deploy/nvidia-smi/index.html) 和 [FPGA RTL 设计流程](https://docs.amd.com/r/2023.2-English/ug949-vivado-design-methodology/Design-Creation-with-RTL)。
