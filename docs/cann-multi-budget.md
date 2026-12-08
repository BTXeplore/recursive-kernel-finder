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

## 两个删除状态信息的反例

同一张 `5 × 17` FP16 图有两个前置 Add、两个 smooth 量化分支，并将激活重塑为 `1 × 5 × 17`。一个激活行有效载荷 34 字节，填充行占 64 字节。下表在同一份可执行转移上只改变前缀合并条件。

| 容量 | 错误的合并条件 | 错选搬运量 | 正确最优搬运量 |
|---:|---|---:|---:|
| 352 B | 只按切点合并，丢掉驻留端口 | 2,182 B | **2,012 B** |
| 734 B | 记住驻留端口，丢掉每个端口的布局 | 1,672 B | **1,332 B** |

在 734 B 下，最优路径让 Add 的结果以稠密布局逐段留在片上，让两个量化消费者复用同一个视图。另一条路径先把中间值保留为填充行，阻碍了后续阶段的直接读取。把容量降至 733 B 后，正确最优搬运量也升至 1,672 B。17 个状态、206 条转移及所有状态的前沿都导出到 Lean，内核验证这两个容量的可达见证与下界，同时证明该转移图在任意容量下的覆盖性。[具体图和 Lean 证书](../formal/current/RecursiveFuser/MultiAddBudgetEvidence.lean)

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
