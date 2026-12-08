# MultiAddRmsNormDynamicQuant 的多预算搜索

同一张已检查的 CANN 融合图一次查询 128 个片上容量时，共享后缀前沿在两轮独立 CPU 实验中分别把规划耗时从 24.695、25.623 ms 降至 6.162、6.202 ms。加入图区域发现和原生 Lean 准入后，两轮的快慢方向不同。32 张图中逐条枚举的 637,432 条模型路径给出了独立最优值，6,202 个容量查询全部一致。[首轮输入、反例和计时](../outputs/KernelFinder/instruction_lab/cann/evidence/budget-search.json) · [第二轮计时](../outputs/KernelFinder/instruction_lab/cann/evidence/budget-repeat.json)

## 两种预算

本次沿用 CANN 纯数据图的有序算术。精度、浮点舍入、分支的量化数据和 scale、可观察的残差与外部消费者都属于契约。原图的保序分组以及已经由 Lean 接纳的等价实现，其逻辑误差均为 0。因此给同一容量传入误差上限 0 或 17 均得到相同最优值。未经准入的厂商整核没有进入备选。片上容量是另一个会实际改变候选的维度，单位是**模型内 SSA 端口缓冲的峰值字节数**，目标为**逻辑全局内存搬运字节数**。[准入流程和浮点重排反例](cann-fusion-knowledge.md) · [固定的上游图融合 pass](https://gitcode.com/cann/ops-nn/blob/918939e07ff15e7957360795cf0b51532930ab03/norm/multi_add_rms_norm_dynamic_quant/op_graph/fusion_pass/multi_add_rms_norm_dynamic_quant_fusion_pass.cpp)

## 布局和驻留怎样进入递归

每个状态记录图的切点，以及仍驻留的每个 SSA 端口和它的物理布局。端口身份在同一张图上确定逻辑形状、元素类型和余下读者。图输入与已公开的结果在全局内存中始终采用稠密 ND。内部值留在片上时可以省去一次写回和后续读取。下一个阶段只能直接消费相同布局的驻留值，也可以在进入前逐出，由全局 ND 重新载入。还有外部读者的值要么继续保留，要么按实际字节数写回。多个阶段可以共用同一个驻留副本。[状态、转移与求解器](../outputs/KernelFinder/instruction_lab/cann/budget_search.py)

默认的 `materialized` 模式在独立阶段之间物化结果。显式选择 `persistent` 时，模型假设同一持久化执行单元拥有私有缓冲。该模式有两种执行选择。

- `dense` 整段保序执行，读取和局部结果按完整稠密张量计费。通过原生准入的替代阶段沿用对应程序的物化大小和输出契约。
- `rows32` 保持每行原有算术和归约次序，在物理行距为 32 字节整数倍的缓冲上逐行运行。仅在受支持的逐行算子、相同特征宽度和对应独立行上启用。归约轴改变的视图需要稠密路径。跨阶段保留张量要支付所有行的物理容量。公开结果和只读权重仍遵守原图接口。32 字节是本实验采用的物理表示参数。

一个前缀的搬运量与后缀相加，峰值容量则取两者最大值。相同接口下，这两种运算都保持分量支配关系。每个保留分数带原路径，且覆盖全部被删分数，所以每个可行预算保留至少一个最优实现。实现复用了 RKF 多预算搜索的 Pareto 筛选和二分查询。一张图只有一个不同容量时，入口直接使用单容量 Bellman，多个数值误差阈值也可复用同一答案。区域搜索未完成或准入检查器不可用时，只返回已经找到的可行解或未知。构图或前沿超出工作量上限时显式返回 `work_limit`。[通用 Lean 证明](../formal/current/RecursiveFuser/FusionBudget.lean) · [多预算索引的原始 PR](https://github.com/BTXeplore/recursive-kernel-finder/pull/6)

当前域固定了拓扑序和连续整节点分组，允许同时保留多个活跃端口。跨物理 kernel 的私有内存共享、多核同步、异步重叠、缓冲碎片、后端内部 workspace 和实机延迟需要各自的后端模型。这些容量数字只用于本模型中的方案选择。

## 编译决策的确定性

给定图、已准入候选、内存模型和整数容量，先要求峰值不超过容量，再最小化总搬运量，搬运量相同则最小化峰值。Lean 的 `choose_graph_spec` 证明了这条规则覆盖完整模型中的每条路径。`choose_exact_eq` 允许两张精简程度不同的前沿表产生相同的最优分数。构图或搜索未完成时，生产入口仍返回 `work_limit`、`unknown` 或 `feasible_incomplete`。[分数选择证明](../formal/current/RecursiveFuser/BudgetPolicy.lean)

**同分的两个可执行方案仍可以有不同的布局。** 两 Add、双量化的 5×17 主例在容量 544 B 时，旧单容量路径最后一级选 `dense`，批量查询选 `rows32`。前一级已经用到 544 B，最后一级的布局差异在全图峰值中消失了。两者的搬运量都是 1,842 B。现在每个后缀独立按上述规则取分数，多个出边能实现该分数时，取固定顺序中的第一个，再进入子状态。单容量用每状态一个回溯指针完成，批量仍用前沿索引。Lean 证明在终点无出边、沿边排名严格下降且前沿精确的图上，每个容量恰有一个可接受的答案。固定出边顺序后，更换为另一套精确的前沿表也保留同一条物理路径。[路径裁决和回放证明](../formal/current/RecursiveFuser/BudgetWitness.lean)

主例的 CPU 导出器把生产方案中的每一步映射到 17 个状态、206 条转移的原始图。独立账本复算搬运量、布局、驻留和峰值，物理图的 SHA-256 覆盖准入请求标识及有序的具体阶段，Lean 检查容量、最优性及每一步的同分裁决。0 到 735 B 的每个整数和一个超过 64 位的容量共 737 个查询通过，9 个反例全部被拒绝，包括一字节超预算、合法次优路径以及 544 B 时得分完全相同的旧路径。[主例回放工具](../outputs/KernelFinder/instruction_lab/cann/policy_replay.py)

32 张图、两种内存模型的 4,107 个边界查询中，旧单容量与批量有 620 个查询选出了不同的完整阶段路径。修正后差异为 0，全部查询保留原最优搬运量与峰值。反转候选枚举顺序并分别采用两个 Python 哈希种子，两次完整结果的 SHA-256 一致。单容量累计检查的边从 460,773 增至 584,404。三张重点图分别用 128 次独立查询、九轮交错计时，单次规划中位数为 1.418 → 1.397、2.785 → 2.750 和 0.3360 → 0.3363 ms。这次收益是决策复现性。上述测量均在 CPU 上进行。[独立复现实验](../outputs/KernelFinder/instruction_lab/cann/budget_policy_study.py)

整数预算的数学结论也已进入 Lean 库。把峰值按任意非负有理价格线性计入搬运成本，会同时漏掉主例在 544 B 和 608 B 下的最优点。另一种罚法只按**完整路径最终超出容量的字节数**收费。通用定理证明，若容量每增一字节时最低搬运量的降幅至多为整数 `J`，则在可行预算上，费率 `J + 1` 足以保留全部硬约束下的最小搬运解。5×17 主例的最小统一整数费率恰为 341，费率 340 在容量 733 B 时会放过一条超出一字节的并列路径。生产选择器直接执行硬容量规则。[通用整数罚价定理](../formal/current/RecursiveFuser/BudgetPrice.lean) · [主例的精确阈值和线性价格反例](../formal/current/RecursiveFuser/MultiAddPriceEvidence.lean)

在已安装仓库固定版 Lean 且 Python 环境包含 NumPy 时，从 `outputs/KernelFinder` 运行以下命令。第一条打印 Lean 验证过的具体方案。

~~~sh
python -m instruction_lab.cann.policy_replay 544
python -m instruction_lab.cann.policy_replay
python -m instruction_lab.cann.budget_policy_study --timing-reps 9
~~~

## 两个删除状态信息的反例

同一张 `5 × 17` FP16 图有两个前置 Add、两个 smooth 量化分支，并将激活重塑为 `1 × 5 × 17`。一个激活行有效载荷 34 字节，填充行占 64 字节。下表在同一份可执行转移上只改变前缀合并条件。

| 容量 | 错误的合并条件 | 错选搬运量 | 正确最优搬运量 |
|---:|---|---:|---:|
| 352 B | 只按切点合并，丢掉驻留端口 | 2,182 B | **2,012 B** |
| 734 B | 记住驻留端口，丢掉每个端口的布局 | 1,672 B | **1,332 B** |

在 734 B 下，最优路径让 Add 的结果以稠密布局逐段留在片上，让两个量化消费者复用同一个视图。另一条路径先把中间值保留为填充行，阻碍了后续阶段的直接读取。把容量降至 733 B 后，正确最优搬运量也升至 1,672 B。17 个状态、206 条转移及所有状态的前沿都导出到 Lean，内核验证这两个容量的可达见证与下界，同时证明该转移图在任意容量下的覆盖性。[具体图和 Lean 证书](../formal/current/RecursiveFuser/MultiAddBudgetEvidence.lean)

## 切点上哪些信息可以忘掉

目标图的 17 个可达状态在同一切点内两两可区分。这里的观察是“从这个状态出发，给定容量能做到的最低搬运量”，包括不可行。第一个 Add 之后，若只留下同一个端口 `n1.0`，后缀在 448 B 容量下以 `rows32` 更优（1,672 B 对稠密的 2,012 B），在 734 B 下以稠密更优（992 B 对 1,332 B）。只问一个固定容量时，有些状态碰巧给出相同数值；例如在 544 B 下，按切点和最低搬运量只分出 11 类。这个数值相等不足以复用另一状态的具体调度。主例的全容量区分性已由 Lean 验证；另在 32 张图上枚举后缀，446 个接口分属 446 个图内、同切点的全容量代价类别。[实例证明](../formal/current/RecursiveFuser/MultiAddCutEvidence.lean) · [逐状态代价曲线与反例](../outputs/KernelFinder/instruction_lab/cann/evidence/cut-observations.json)

安全的共享点在**选好保留集合之后**。设进入切点时的驻留映射为 `I`，下一阶段保留的带布局端口为 `K ⊆ I`。对固定的图和准入集，后续直接执行只看切点与 `K`。在 `I\K` 中，公开输出已有全局 ND 副本，其余驻留端口各支付一次逻辑大小的写回，逐出在本模型中不另增加片上峰值。例如私有的 `n1.0` 是 5×17 的 FP16 张量，保留时稠密占 170 B、填充占 320 B；无论原布局是哪一种，逐出均只写回 170 B。写回计入原路径后，其余搜索可以共享；返回方案仍记录本次实际收取的搬运。若后端允许同一未公开端口在不同路径上拥有不同的全局副本状态，或写回需要异步缓冲，新的模型还需记录这些条件。[通用分解定理](../formal/current/RecursiveFuser/CutObservations.lean) · [独立字节账本](../outputs/KernelFinder/instruction_lab/cann/budget_replay.py)

持久化模式下，查询多个不同容量时默认共享这部分计算。单容量走后缀 Bellman，物化模式的批量查询沿用完整图。可用 `budget_sweep(..., factor_evictions=False)` 对照完整转移。工作量上限分别约束转移构图、保留集合枚举和前沿扩展；两种算法到达上限的时机可以不同，未完成的搜索返回 `work_limit`。

| 双 Add 双量化主例 | 原搜索器 | 逐出后共享 |
|---|---:|---:|
| 可达物理状态 | 17 | 17 |
| 可实现的逻辑转移 | 206 | 206 |
| 存储的物理阶段候选 | 206 | 114 |
| 评分扩展 | 420 | 287（242 次阶段扩展，45 次写回调整） |

原图的 7,344 条完整调度独立枚举得到 4 个最优前沿点。32 图合计枚举 637,432 条完整调度，6,202 个容量查询的可行性、最低搬运、所选峰值及返回的具体阶段路径与原搜索器一致，其中 958 个查询不可行。另对最优方案做了 278 次 FP16/INT8 数值回放。Lean 在主例上核对生产实现导出的全部 17 张前沿、分解前后的可达分数及任意自然数预算。实际后端延迟与设备容量不属于这份逻辑搬运证书。[表生成器](../outputs/KernelFinder/instruction_lab/cann/cut_certificate.py) · [CPU 对照脚本](../outputs/KernelFinder/instruction_lab/cann/cut_study.py)

每张图查询 128 个容量，包含重新构图、建索引、查询及还原见证。复测的每个样本连续运行 16 次全新的规划，以下为七轮按单次折算的中位数。两轮均与 PR #7 的原始代码交错计时。

| 单次 CPU 规划 | 原搜索器 | 逐出后共享 |
|---|---:|---:|
| 两 Add、双量化，5×17 | 2.292 ms | 1.786 ms |
| 四 Add、双量化，5×17 | 4.266 ms | 3.266 ms |
| 一个 smooth 的 256×512 参考图 | 0.547 ms | 0.520 ms |

三图的规划中位数之和两次分别减少 16.3% 和 21.6%。若将区域发现和原生 Lean 准入也计时，三图首轮为 735.5 → 717.0 ms，复测为 753.6 → 754.4 ms；这个较宽口径没有稳定提速。这组历史对照中的单容量基线为前向 Bellman。[首轮原始计时](../outputs/KernelFinder/instruction_lab/cann/evidence/cut-observations.json) · [独立复测原始计时](../outputs/KernelFinder/instruction_lab/cann/evidence/cut-timing-repeat.json)

在 `outputs/KernelFinder` 复现。原搜索模块直接从 PR #7 的 Git 提交 `725691a5d1726af67eb2aa9eacbb0538a631d3e5` 读取；浅克隆可用 `--baseline-checkout` 指向包含该提交的本地仓库。

~~~sh
python -B -m unittest instruction_lab.cann.test_cut_study
python -B -m instruction_lab.cann.cut_certificate ../../formal/current/RecursiveFuser/MultiAddCutTables.lean --check
python -B -m instruction_lab.cann.cut_study --planning-calls 1 --reps 7 --out first.json
python -B -m instruction_lab.cann.cut_study --timing-only --planning-calls 16 --reps 7 --out repeat.json
~~~

## CPU 比较

设备为 Core i9-13900HX，Windows、Python 3.14.0。正确性集包含 30 个公开模式变体，每个以 `5 × 17` 构造，另有既有 CPU 参考实验的 `256 × 512` 单 smooth 图，以及一个增加外部 rstd 消费者的图。三张计时图取两 Add 双量化、四 Add 双量化及 `256 × 512` 参考图。每轮对每个配置预热后交错执行 7 次，按图取中位数，再将三图时间相加。以下为首轮 / 复测的毫秒数。

| 范围 | 每图容量数 | 逐容量 Bellman | 按可行转移阈值缓存 Bellman | 共享后缀前沿 |
|---|---:|---:|---:|---:|
| 规划 | 1 | 4.326 / 4.442 | 4.380 / 4.413 | 5.432 / 5.467 |
| 规划 | 8 | 5.481 / 5.514 | 5.405 / 5.409 | 5.494 / 5.525 |
| 规划 | 32 | 8.937 / 8.954 | 6.602 / 6.515 | 5.581 / 5.587 |
| 规划 | 128 | 24.695 / 25.623 | 10.541 / 10.701 | 6.162 / 6.202 |
| 从图发现与准入到方案 | 1 | 706.145 / 720.325 | 703.684 / 710.930 | 725.778 / 727.094 |
| 从图发现与准入到方案 | 128 | 743.649 / 749.080 | 716.427 / 706.145 | 754.413 / 701.314 |

三种规划方法每次都从相同准入结果重建接口转移图，并还原具体方案。单容量基线将 CANN 的前向 Bellman 递推扩展到同一组布局和驻留选择。阈值缓存基线还合并了可行转移集合相同的预算。共享前沿的时间计入了建表。128 个容量下，计分扩展从 68,822 次降至 1,514 次，三图另有 384 次查询，三种方法均承担建图成本。图到方案计时在同一 Python 进程内，每批重新发现区域并重新运行原生 Lean 准入一次，计至恢复方案，磁盘加载输入图、打印 JSON 和初次编译工具链在计时外。[逐轮纳秒、计数及计时程序](../outputs/KernelFinder/instruction_lab/cann/budget_study.py)

另在原搜索器本来支持的“稠密、阶段间全部落全局内存、原序程序”上，**直接调用未经修改的 `partition`**。逐预算运行 128 次共 264.552 / 270.944 ms，稠密共享表共 1.102 / 1.102 ms，各预算最优值一致。原接口还输出多份候选并验证每条切分，这两个数字比较的是这两个公开接口完成“取最低搬运方案”这项任务的成本。上表使用相同状态、相同返回要求，更能衡量共享前沿本身的收益。[原搜索器](../outputs/KernelFinder/instruction_lab/cann/partition.py)

## 最优性和数值校验

- 32 张图共 446 个可达接口、4,895 条转移。独立商图枚举核对可用区域，另以笛卡尔积核对每个接口的保留与逐出选择。独立字节账本逐条检查载入、写回、物理行距及峰值分配。
- 不做任何支配剪枝，逐条访问 637,432 条完整调度，对每个确切峰值记录最小搬运量。测试每图的 128 个不同预算及所有可达峰值的边界和相邻整数。6,202 个去重图内查询里 5,244 个可行、958 个不可行，单预算和共享搜索全部一致。两者均核对返回路径。
- 139 个前沿拐点各用两组 FP16 输入运行，其中一组在有前置 Add 时注入消去算例。CPU 实际编码和解码填充行，逐字节比较原图所有公开输出、形状和 dtype，包括两个独立的 INT8 分支及其 scale。额外回归选择含两个同时驻留端口或脏值逐出的路径。通用 Lean 定理验证逐行独立时的程序等价、最小对齐行距、地址无碰撞和预算支配。模型到设备代码仍需后端验证。[独立字节与数值回放](../outputs/KernelFinder/instruction_lab/cann/budget_replay.py) · [边界与故障测试](../outputs/KernelFinder/instruction_lab/cann/test_budget_search.py)

## 哪些数学可以进入基座

| 已能使用的数学 | 对应的工程问题 |
|---|---|
| 有资源约束的最短路、Bellman 递推与 Pareto 支配 | 切点和驻留映射是图顶点。搬运量较小、峰值也较小的后缀，在相同接口下可以替代另一条后缀。反例给出了接口不同的实际代价 |
| 整数除法与布局索引 | `ceil(width/32) × 32` 是容纳该行的最小 32 字节倍数。`row × pitch + offset` 在行内偏移严格小于行距时是单射，可以安全保留行尾填充 |
| 行独立性与函数复合 | 每个独立行执行同一串操作，可以交换“跑完一行”和“按算子遍历所有行”的循环次序。行内浮点加法、舍入与量化次序继续保留 |
| 分段常值函数与整数仿射阈值 | 先计算真实误差或容量拐点，再用整除与不等式确定参数在哪些区间达标或打平。在这些精确 CANN 候选上误差恒为 0，容量轴才产生拐点 |

在双量化实例上，把容量设为 `351+t` 字节，目标设为 2,012 字节搬运。对所有自然数 `t`，取 0 时不可行，1 到 192 时恰好达标，自 193 起可以严格低于目标。Python 的符号查询和 Lean 证书给出了相同阈值。进一步处理含符号 shape 的 tile 和行距，可沿整数仿射约束推进。Alpöge 陈述中的一般 Skolem、子空间定理及和积增长界没有进入本次实现。[Irnich 与 Desaulniers 的资源约束路径章节](https://www2.imm.dtu.dk/courses/02735/rcsppchapter.pdf) · [MLIR 对整数仿射与准仿射索引的定义](https://mlir.llvm.org/docs/Dialects/Affine/#affine-maps)

## 复现

先在 `formal/current` 用仓库固定的 Lean 4.36.0 执行 `lake build`。从 `outputs/KernelFinder` 运行以下命令。`persistent` 在本地 CPU 建模，图的输出接口保持 ND。

~~~sh
python -c "from pathlib import Path; from instruction_lab.cann.fixtures import residual; from instruction_lab.cann.records import write_json; write_json(Path('multiadd.json'), residual(2,2,(1,5,17),shape=(5,17)).record())"
python finder.py cann search multiadd.json --soc Ascend910B --capacity-budgets 351 352 733 734 --error-budgets 0 17 --memory-model persistent
python -m unittest instruction_lab.cann.test_budget_search
python -m instruction_lab.cann.budget_study --replay
python -m instruction_lab.cann.budget_study --out first-local.json
python -m instruction_lab.cann.budget_study --repeat-timing --out repeat-local.json
python -m instruction_lab.cann.budget_certificate ../../formal/current/RecursiveFuser/MultiAddBudgetEvidence.lean --check
~~~

在 `formal/current` 运行 `lake env lean -DwarningAsError=true RecursiveFuser/MultiAddBudgetEvidence.lean` 可独立检查生成的图。十项打印出的定理依赖均在 Lean 标准基础内。仓库只保存 RKF 实现和派生证据。
