# 指令级巨核融合框架

行公式实验从双 RMSNorm 出发。输入一份张量公式，输出可复用的依赖和切分计划、能执行的 GPU 二进制、可读的 SASS，以及数值和硬件测量记录。搜索、校验和选优由确定的规则执行。

[AI 编译器接口](../cerebellum/README.md)提供消费者公式搜索、直接 PTX 生成、SASS 与 AI Core 反汇编分析、实测回放和整模型审计。

[从消费者反推 XOR 卷积](spectral/README.md)将共同频率、带符号投影与 GPU 搬运方式联系起来。带保护位的整数解码另有 [Lean 证明](lean/SpectralLift.lean)。

[同源码 CUDA 对照与预算回放](../../../docs/row-validation.md)提供 CPU 复算命令。[Gemma 4 12B 整机实验](gemma_engine/README.md)检查预填充、首词延迟和生成序列。

[后续实验](WINDOW-AND-HANDOFF.md)记录了 128 位读写的实测、16 条计划的 Lean 回放和双槽交接模型。

公开的 FlashAttention-3 时间轴可在 CPU 上重放。导入器按 lane 保留阶段边界，分别统计时长之和、覆盖和首尾跨度。[Xtrace 示例图与离线验收](evidence/xtrace-fa3/README.md)

**从前沿仓库接入公式候选。** 已从 AlphaTensor 的整数与模 2 档案导入两份 2×2 矩阵乘法，并用 Lean 证明各自的适用域。独立检查入口 `python -m instruction_lab.run_seven_axis --lean lean --independent` 可用 con-ron 重放七轴与矩阵证书。[十个研究仓库、数学结论与复现记录](FRONTIER-TRANSFER.md)

**AlphaTensor 七乘法与寄存器占用。** 在 RTX 4060 Laptop GPU 上，384 个原生整数 GEMM 候选经过两轮实测。固定每象限 8×32 的分块时，4 个 uint32 条件重复达到切换门槛。允许两族自由选块时，16 个条件均保留普通乘法。Lean 覆盖带符号复用、槽分配、模算术与实测表上的有限最优性。[分块切换表、反例与复现命令](ALPHATENSOR-4060.md)

**FP32 输入范围与舍入预算。** 允许两族各自选择分块和工作精度时，180 个契约中有 124 个允许直接比较，14 个仅普通乘法通过，42 个尚无误差证书。4060 的两轮测量均未支持切换七乘法。Lean 重算了 576 个舍入上界及 360 个族内最优选择。[按形状和精度的结果、反例与复现命令](FP32-ERROR-4060.md)

**七轴联合归约。** 双站点双线性核在同一目标下选择公式、融合、精度、分块、调度、布局和通信。Lean 将分隔变量消元的结果与全部 576 个原始方案联系起来，并证明固定宽度通信下界与可达到的最坏量化误差。64 bit 暂存下，误差预算从 51 增至 52，最优方案从发送投影和改为发送分量，模型成本从 68 降至 53 tick。[研究说明与复现命令](SEVEN-AXIS.md) · [实例证书](lean/SevenAxisCerts.lean)

## 形式化组合最优搜索机（反汇编证人 + 精度格 + 收缩分块 + A* 分支定界 + 拉格朗日对偶）

在确定性巨核基座之上，框架进一步把**反汇编硬件反馈**、**混合精度量化搜索**与**3D 矩阵收缩分块**统一到同一套 Lean 4.36.0 零 `sorry` 数学底座与精确组合求解器中，原生支持 **NVIDIA SM89（48 KiB SMEM）**、**华为昇腾 910C（256 KiB UB）** 与 **Tenstorrent Blackhole（1.5 MiB L1 SRAM + 2D Mesh NoC）** 三端架构：

1. **反汇编证人规约与 Loop 级复用闭环（[`lean/HardwareWitness.lean`](lean/HardwareWitness.lean)、[`witness_feedback.py`](witness_feedback.py)）**
   - 将静态反汇编指标压缩为结构化 `DisasmWitness`（严格区分静态 SASS 指令计数与动态 DRAM/L2 硬件计数器），在 Lean 4 中证明循环复用定理 `loopRepeat_legal`、寄存器溢出/爆片上内存永久剪枝定理（`spill_prunes_all_seq_extensions`、`fastMem_overflow_prunes_seq`）及多目标 Pareto 支配同余定理 `dominates_composeSeq_right`。
   - 在本地归档的 6 套 RTX 4060 `evidence-3840-gemma` 真实 SASS 语料上：**251,025 B → 4,542 B（55.27× 压缩）**，按静态 Pareto 指标标记 4/6 套被支配调度，并自动生成并通过 Lean 4.36.0 机器验真的 [`lean/MeasuredWitnessCerts.lean`](lean/MeasuredWitnessCerts.lean) 与历史缓存 [`witness-cache-sm89.json`](witness-cache-sm89.json)。
   - 动态计时仅用于校准经验代价模型权重（`calibrate_loop_round`），绝不污染 Lean 形式化公理；`planner.py` 的 `pareto_plan_dp` 已接入 `witness_store` 实现 O(1) 永久剪枝与反馈加权。
2. **精度格相变与二维 Pareto 联合搜索（[`lean/PrecisionLattice.lean`](lean/PrecisionLattice.lean)、[`joint_planner.py`](joint_planner.py)）**
   - 形式化 6 档精度格（`fp32 / bf16 / fp8_e4m3 / bfp8 / fp4_e2m1 / bfp4`）与芯片解码指令代价，证明片上容量单调性、三端芯片容量相变定理、2D `(hwCost, err)` Pareto 前缀剪枝同余 `paretoDom_add_right` 与拉格朗日扫描可靠性 `lagrangian_respects_paretoDom`。
   - 通过自动二阶微扰（`estimate_hessian_sensitivity`，零人工特判）自动识别 `r`（逆 RMS，`H=42`）的高敏感度，并在三芯片上自动捕获“降精度解锁片上融合”的相变前沿；自动生成并通过 Lean 4.36.0 验真的 [`lean/JointFrontierCerts.lean`](lean/JointFrontierCerts.lean)。
3. **收缩分块、精确 A* 分支定界与拉格朗日对偶**。固定输出驻留在片上的调度方式后，`tiledTraffic_ge_coldLB` 给出冷访存下界，`tiledTraffic_ge_capacityLB` 在给定分块行列上限时给出条带重读下界。[分块模型](lean/ContractionTiling.lean) · [求解器](combinatorial_solver.py)
   - **G42 MHC Stage-2 零落盘融合收缩（`BF16 [4096, 20480] × [24, 20480]^T`）**：在 CPU K-分块零落盘参考上相对 FP64 最大绝对误差 `3.008e-6`（同步输出 Triton-Ascend 融合核 [`g42_stage2_fused_triton.py`](g42_stage2_fused_triton.py)），在昇腾 910C 与 Blackhole 上即便保留精确 `BF16×FP32` 权重也可将片外流量相对 Stage-1 压缩 **4.57×**（相对 G42 原版 **6.40×**），量化后最高压缩至 **18.99×**（Blackhole 原生 `BFP4`）。

### 八个收缩算子的最优性证书

对于 `Attn_Q_Proj` 和 `Attn_O_Proj` 这类投影，默认的 `solve_contraction_tiling` 会按行数直接选择 BF16 输入对的分块。适用条件是 SM89、48 KiB 容量、对齐 1、无缩放元数据、FP32 输出、`N=K=3840`、`M≥145`，且原候选网格允许单缓冲。令 `r=M%192`，在 65–96 或 129–191 取 `(tm,tn)=(96,64)`，其余取 `(64,96)`。两者的 `tk=64`、`bufs=1`；`r=0` 打平时，后者的 `tm` 更小，符合原搜索器的同分排序。在 144 行，`(48,128)` 更省搬运，搜索器会正常枚举。[周期代价定理](lean/PeriodicCost.lean) · [分块最优性与同分证明](lean/SM89Projection.lean)

数学上，两个周期增量序列的累计代价差满足 `Δ(kP+r)=Δ(r)+kD`，其中 `P` 为共同周期，`D` 为一个周期积累的差。通用 Lean 模块由此判定某个整数代价差是否可达，投影证书从原始流量公式导出 `P=192` 的分块规则。这个特例由 RKF 独立证明。[Skolem 问题的原始陈述包](https://alpo.ge/statements_only.tar.gz)

默认多精度搜索只对满足条件的格式对使用这条规则。返回值保留完整分块、流量、容量下界和 Pareto 前沿，`stats.periodic_dtype_pairs` 记录命中的格式对数。可传 `use_periodic_dispatch=False` 用原网格枚举复核结果。下方 benchmark 对完整 CPU 搜索调用计时，搜索目标是固定输出驻留模型下的搬运量。

在本次 CPU 回放的七轮中，192 个 BF16 形状的整批耗时中位数由 282.16 ms 降至 5.73 ms，深度候选探测由 189,504 次降至 192 次。对 8 个形状按默认 16 种输入格式组合搜索，整批由 188.41 ms 降至 178.47 ms；每个形状只有 BF16×BF16 命中规则。两组共 200 个返回结果的所有决策字段均相同。[原始逐轮计时与探测数](benchmarks/periodic-dispatch-cpu.json)

在固定的候选分块、精度格式和整数误差预算下，Lean 从网格重新计算每种格式组合的流量下界，逐块核对所选 tile 的容量、流量和误差，然后排除所有至少便宜一个字节的可行方案。表中的组合数是八个局部 Pareto 前沿大小的乘积，节点数是 A* 展开的前缀数。[图谱数据](combinatorial-atlas.json) · [三组实例定理](lean/AtlasPipelineCerts.lean)

| 目标 | 前沿组合数 | A* 展开节点 | 方案误差 / 预算 | 校准后最优模型流量（B） | 对偶下界（B） |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA SM89 | 8,235,430 | 126 | 4,812 / 4,821 | 3,120,791,552 | 3,076,191,964 |
| Ascend 910C | 47,829,690 | 24 | 4,812 / 4,821 | 1,598,472,192 | 1,597,024,443 |
| Tenstorrent Blackhole | 8,235,430 | 63 | 5,544 / 5,624 | 763,084,800 | 752,726,472 |

`floor_footprint` 证明在固定行列分块下，缩小 K 分块或减少缓冲只会降低或保持片上占用（含 2D tile 补齐与块共享指数字节）。这个模型的片外流量只取决于行列分块，因此用最小 K 和单缓冲扫描就能覆盖原网格。证书另外回放获选方案实际使用的 K 和缓冲数。[网格覆盖与方案回放](lean/ContractionPipeline.lean)

A* 对每个后缀使用有理乘子 `p/q`。它逐块取 `q × 字节 + p × 误差` 的最小值，求和，再用剩余误差预算换算出字节下界。所有参与剪枝和零间隙判定的运算都使用整数或精确分数。910C 的对偶下界比最优值低 1,447,749 B（0.0906%），离散搜索的独立核验排除了这段区间里的可行解。[后缀下界与排除证明](lean/PipelineBounds.lean)

这里借鉴了可认证优化中分开求解与检查的方法，以及 PBLean 用布尔检查器和可靠性定理连接搜索结果与原问题的做法。本仓库的检查器直接针对分块与精度模型，通过 Lean 内核归约具体实例。对三个 `optimal` 和三个 `dual` 定理运行 `#print axioms`，结果均为标准公理 `propext`、`Classical.choice`、`Quot.sound`。[CP 2025 的可认证优化研究](https://doi.org/10.4230/LIPIcs.CP.2025.21) · [PBLean，2026](https://arxiv.org/abs/2602.08692)

**物理字节模型已完成块浮点与 tile 对齐校准**（见 [`PrecisionLattice.lean`](lean/PrecisionLattice.lean) 与 [`ContractionTiling.lean`](lean/ContractionTiling.lean)）：
- **Tenstorrent Blackhole**：计入每 16 个值 1 字节共享指数（`32×32` BFP4 = **576 B**，BFP8 = **1,088 B**）及 `32×32` 硬件 tile 对齐填充（`G42` 的 `N=24` 补齐到 `32`）。校准后原贴边选出的 `bfp8×bfp8@(512,512,512)` 占用 `1,605,632 B` 溢出 1.5 MiB L1 共 32 KiB，4 个算子（`Attn_Q/V/O`、`MLP_Down`）自动退守合法的 `tk=256`，而 `bfp4×bfp8@(512,512,512)`（`1,474,560 B`）仍可驻留片上。
- **NVIDIA SM89 / OCP MXFP4**：计入每 32 个值 1 字节 E8M0 块缩放因子（1024 元素 = **544 B**）。原贴边选出的 `fp4_e2m1×fp8_e4m3@(128,64,128)` 占用 `49,664 B` 溢出 48 KiB SMEM 共 512 B，3 个 MLP 算子（`MLP_Gate/Up/Down`）自动退守合法的 `tk=64`。
- 设备实测延迟与任务精度仍需在真实硬件上另行测量。[Tenstorrent 的 BFP 编码](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.from_torch.html) · [tile 布局](https://github.com/tenstorrent/tt-metal/blob/main/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst)

在 `outputs/KernelFinder` 运行以下命令。`pipeline_certificates` 会检查图谱与证书的一致性，再用 Lean 4.36.0 从空的构建目录核验周期分块与图谱证书。可用 `--lean` 指定可执行文件。

```powershell
py -m instruction_lab.run_combinatorial_atlas
py -m instruction_lab.pipeline_certificates
py -m instruction_lab.periodic_dispatch_benchmark --repeats 7
py -m instruction_lab.run_v2_showcase --lean <lean.exe>
py -m instruction_lab.run_v3_v4_grand_atlas --lean <lean.exe>
py -m instruction_lab.run_seven_axis --lean <lean.exe>
py -m instruction_lab.build_dashboard
py -m unittest discover -v
```

### 按误差预算搜索混合精度

从 `outputs/KernelFinder` 运行。下面两个预算共用一次建表，返回每个算子的 A、B 格式、具体分块、片上占用、模型搬运字节和误差。最优性只覆盖目标设备的有限分块网格和所选格式。三种设备各自的默认格式见 [格式表](joint_planner.py)。

```sh
python finder.py precision --target nvidia_sm89 --error-budget 478 3544
python finder.py precision --target nvidia_sm89 --ops instruction_lab/examples/mixed_precision.json --error-budget 20
python finder.py precision --target nvidia_sm89 --error-budget 558 4821 --maximize-fp4-within-bytes 8483602432
```

`ops.json` 接受有序收缩列表，例如 `[{"name":"proj","m":257,"n":3840,"k":3840,"hessian_a":18,"hessian_b":24,"bits_c":32}]`。输出位宽固定。每阶段误差为两输入各自的 Hessian 敏感度乘以格式误差单位，再求和。选择只比较独立阶段的模型搬运量，跨算子强制共用的张量格式、转换开销以及端到端任务精度需要另外建模或测量。不可行预算返回 `infeasible`。

小例子的三个输入对依次为 FP32×BF16、FP8×FP32 和 FP4×BF16，总搬运量为 401,482 B。可用 `--dtype-a fp32 bf16` 和 `--dtype-b fp32 fp8_e4m3` 分别限制两个输入的允许格式。

`--maximize-fp4-within-bytes` 在误差和搬运上限内，最大化用 E2M1 存储的输入元素数。每次算子使用 A 和 B 分别计入 M×K 和 K×N，共享输入按使用次数计。覆盖相同则优先少搬运，再选误差小的方案。SM89 八算子示例共 210,862,080 个输入元素次，上述两档预算分别允许 0 个和 121,896,960 个使用 E2M1。规划器给每 32 个 E2M1 值计 1 字节尺度，仓库的 SM89 KV 点积内核给每 32 个值计 4 字节尺度。实际延迟和任务质量应按具体格式测量。

在 SM89 的标准八算子网格上，误差预算 478 的精确最优为 7,772,536,832 B。原价格采样菜单最低为 9,121,267,712 B。完整前沿按可达分数合并，保留各阶段的原始格式和分块，支持打平时还原一条最优路径。[搜索实现](precision_search.py) · [逐格式分块投影证明](lean/PrecisionProjection.lean) · [物理枚举与 CLI 测试](test_precision_search.py)

### V3 与 V4 的 80 层候选表、空间布局与通信模型

80 层入口复用同一完整层内前沿。模型按位置将误差乘以 4、2 或 1，该正数缩放保持支配关系。整网继续用有理价格计算下界，并搜索一条预算内可行路径。`precision_runs` 按层序压缩相同选择，记录实际格式与分块。Lean 在导出表上核对 80 个索引、总误差、可行上界和对偶下界。上下界相等时报告 `proved_optimal`。[逐层回放](lean/WholeModel80LCerts.lean)

- **V3 大规模归约：Treewidth 分支 DAG + 80 层整网 Benders / 拉格朗日对偶（[`whole_model_benders.py`](whole_model_benders.py)、[`lean/TreewidthBenders.lean`](lean/TreewidthBenders.lean)、[`lean/WholeModel80LCerts.lean`](lean/WholeModel80LCerts.lean)）**：
  - 证明并行分支 Pareto 剪枝同余 `parallel_pareto_congruence`、率失真单调性 `scaleRD_preserves_monotone` 与全模型多层对偶下界定理 `checkWholeModelDual_sound`。
  - 在 80 层、640 个收缩算子的模型上，三个设备的可行解与 Lean 核验下界分别相差 0.0044%（Blackhole）、0.0020%（910C）和 0.0185%（SM89）。[完整字节数、分块与精度见证](v3-v4-grand-atlas.json)
- **V4 空间与通信几何（轴 $L, C$）（[`spatial_noc_router.py`](spatial_noc_router.py)、[`lean/SpatialCommGeometry.lean`](lean/SpatialCommGeometry.lean)、[`lean/SpatialNoCCerts.lean`](lean/SpatialNoCCerts.lean)）**：
  - 证明 2D 曼哈顿 NoC 度量三角不等式 `manhattan_triangle`、共享张量站点凸包半周长下界 `pairwise_le_bboxHalfPerim`、偏移子网格双射防越界定理 `sharded_offset_grid_safe`（直击多核 Sharded 偏移 Bug）与 2D Mesh 通信跳数严格优于 1D Ring（`mesh2D_strictly_fewer_steps_than_ring`）。
  - 在 Blackhole `10×12` Tensix 上，`4×4` 紧凑子网格相对分散布局将凸包跨度压缩 **3.33×**（`20 → 6` 跳）；在 32 卡 **Galaxy Blackhole (`4×8`)** 上，2D Mesh AllReduce 将同步跳数从 `62` 降至 `20`（**3.1×**）。

### V2 扩建：E-Graph 代数重构（轴 R）与 Max-Plus 双缓冲流水重叠（轴 S）

在保持零 Mathlib 依赖与严格标准公理审计（借鉴 `grh-lean` 的 `#print axioms` 门禁）的前提下，V2 将优化坐标从 $(F, P, B)$ 扩展至 **$(R, F, P, B, S)$**：

- **E-Graph 等价饱和 + 零 TCB Lean 轨迹验真（[`egraph_rewriter.py`](egraph_rewriter.py)、[`lean/AlgebraicRewrite.lean`](lean/AlgebraicRewrite.lean)、[`lean/EGraphRewriteCerts.lean`](lean/EGraphRewriteCerts.lean)）**：
  - V2 在表达式树上做有界广度优先搜索，Lean 4 通过 `verifyTrace_sound` 逐条回放轨迹。七轴实验复用该检查器，并在有限词项库上加入等价类合并、父项同余重建和解释提取。[七轴 E-graph](ground_egraph.py)
  - 自动发现 G42/RMSNorm 双分支归约合并 + 标量外提（`cost 2200 → 1053, -52.1%`）、量化双缩放因子合并外提（`-10.6%`）与共享输入并行收缩合并（`-49.3%`）。
- **Max-Plus 硬件双缓冲流水重叠（[`maxplus_scheduler.py`](maxplus_scheduler.py)、[`lean/MaxPlusPipeline.lean`](lean/MaxPlusPipeline.lean)）**：
  - 在 Lean 4 中构造性证明 2 级状态机闭式解 `sim2Aux_closed`、双缓冲节省精确公式 `overlap2_savings_exact`（省 `(steps-1)·min(dma,comp)`）、瓶颈下界与 3 级流水定理（仅依赖 `propext`、`Quot.sound`）。
  - 在三芯片 9 组代表算子（[v2-showcase.json](v2-showcase.json)）上，8 组自动翻转选择 `bufs=2`（Ascend 910C `MLP_Gate` **1.806×**、Blackhole `Attn_Q` **1.731×**、Blackhole `MLP_Gate` **1.624×**），而在 48 KiB SMEM 极度受限的 SM89 `G42` 上自动保留 `bufs=1`（`0.971×`）。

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

下表沿用归档的全拆分对照。当前默认选择器在首轮锁定最快可用两段方案和全拆分中较快的一个，独立输入只作确认。请先阅读[同卡压力实验和候选预算回放](../../../docs/row-validation.md)。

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
