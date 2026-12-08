# 用精确后缀复用 RKF 的预算搜索

2026-12-08。RKF 同时搜索精度与分块时，常常需要回答同一组候选在多个误差预算下的最小访存代价。六组已有候选表各查 128 个不同预算，逐次运行现有 A* 共用 839.34 ms，一次建表后查询共用 74.01 ms。两边都返回具体方案，768 项最优值全部通过独立动态规划核对。单预算场景仍默认使用现有 A*。测量的是 CPU 求解时间，优化目标是模型中的访存字节数。[原始输入、逐轮计时及结果](../outputs/KernelFinder/instruction_lab/evidence/suffix-frontier/ablation.json)

## 上游 41 个文件能提供什么

逐个检查了 12 月 7 日发布包的 41 个 Lean 主声明。每个文件的主声明都有一个证明占位。归档共 69,913 字节，SHA-256 为 `8320c39d8c43ba74d4ba5d3b2e3bb87a6340764d1c2e5d923d3f99f848636796`。仓库只记录来源、逐文件字节数、哈希和声明行号。下面按数学对象梳理主声明，一个文件可能包含多个结论。[作者原包](https://alpo.ge/statements_only.tar.gz) · [独立数学目录](https://www.math.uwaterloo.ca/~mrubinst/alpoge_41_statements/) · [固定版本文件清单](../outputs/KernelFinder/instruction_lab/evidence/suffix-frontier/statements.json)

| 数学对象 | 文件 | 与当前求解器的关系 |
|---|---|---|
| L 函数与零点（3） | ArtinHolomorphy、DedekindConjecture、ExtendedRiemannHypothesis | 候选代价没有相应的 L 函数 |
| abc 与丢番图逼近（6） | AbcInequalityFields、AbcInequalityRationals、AbcInequalityRelative、EffectiveRidout、EffectiveRoth、EffectiveSubspace | 缺少能保持代价、约束和可行补全的高度与局部线性形式 |
| 椭圆曲线、阿贝尔簇及高度（8） | SzpiroConjecture、SzpiroConjectureSharp、TorsionConjecture、SerreUniformityQuestion、HeightConjecture、LangSilvermanConjecture、EffectiveFaltings、EffectiveFaltingsCosets | 未找到能从调度生成相应代数对象并还原可行解的映射 |
| 曲线、有理点及模型（8） | EffectiveMordell、EffectiveMordellSharp、SharpMordellConjecture、MordellPlaneCurves、UniformMordellCount、UniformMordellCountSharp、EffectiveShafarevich、ShafarevichVarieties | 计数、有限性和高度界都不足以选出最低代价的合法补全 |
| 高维算术几何（8） | VojtaConjecture、BombieriLangConjecture、BombieriLangHeights、BombieriLangHypersurface、UniformBombieriLang、BogomolovMiyaokaYau、ZilberPinkConjecture、ZilberPinkHeights | 当前图模型缺少定义这些高度、不等式与例外子簇的对象 |
| 离散集合、整数递推及数域（8） | ClassGroupsAndFields、FourTermEquation、FueterPolyaConjecture、FueterPolyaExplicit、PolynomialValues、ErdosSzemeredi、SkolemProblem、SkolemPositivity | 两个 Skolem 文件提出了 RKF 能独立回答的窄问题，详见下表 |

| 重点文件 | 原声明的前提与结论 | 对 RKF 的决定 |
|---|---|---|
| EffectiveSubspace | 数域上给定在指定赋值处线性独立的局部标架。满足足够大高度和足够小局部乘积的每个非零向量 `x`，各自存在一个与它正交的有界高度非零向量 `y` | 量词允许 `y` 随 `x` 改变。将调度投影到一个固定超平面缺少依据，可能丢掉最优方案。放弃此投影 |
| SkolemProblem | 整数常系数线性递推的零点可判定、零点集可由有限例外与等差数列描述，另含显式界和简单递推的正性结论 | RKF 要在许多可行延续中取最小值，未得到一般的常系数线性递推。只对固定步长整数递推用归纳和整除判等 |
| SkolemPositivity | 区分所有项非负与最终非负，用剩余类上的指数多项式、主导项等条件表述判定，并包含简单递推和阶数至多五等子类 | 在预算的两个相邻拐点之间最优值恒定，可以与上升、下降或恒定的整数目标精确比较，保留恰好打平的参数值 |
| ErdosSzemeredi | 数域有限集在规模条件下满足和集或积集增长的析取界，另有多重和积集的增长界 | 基数增长没有标识哪个方案被支配，也没有给出满足精度预算的替代者。放弃用它剪枝 |

## 如何合并递归状态

对固定设备、形状、选项表和算子次序，递归状态取 `(剩余阶段, 剩余误差预算 b)`。在同一阶段，每个候选的输入输出接口固定，代价 `c` 和误差 `e` 是可加的非负整数。前缀代价只是最后加回的常数。末端空计划在非负预算下代价为 0，不可行状态取无穷大。若阶段 `i` 的候选集为 `Oᵢ`，则

~~~text
Vᵢ(b) = min { c + Vᵢ₊₁(b − e) | (c, e) ∈ Oᵢ, e ≤ b }
~~~

从末级向前合成候选，若一个可达方案的代价和误差都不大于另一个，就可以保留前者作为替代。每一级都要证明保留的每个分数有真实路径，原始每条路径也都有一个保留分数覆盖。给这两条路径加上同一个前缀，上述不等式仍成立。因此替换保持最优值和至少一条原始可行最优路径。多个同价方案可以返回不同的代表。按误差排列后，两个相邻拐点间共享同一最优值和见证。该归约压缩了搜索历史和预算值。最坏情况下 Pareto 前沿本身仍然可以很大。[通用证明](../outputs/KernelFinder/instruction_lab/lean/SuffixFrontier.lean)

`PrecisionLattice` 提供代价、误差和支配关系。`ContractionTiling` 与 `ContractionPipeline` 将设备网格中可行的精度及分块方案映射到阶段候选。`PipelineBounds.Attains` 定义端到端路径及其累加分数。新增的 `bellman`、`fold_exact`、`prefix_safe` 和 `grid_exclusion` 把这些对象接入同一递归状态。`JointFrontierCerts` 另有七个已导出的取舍点，可直接用来验证参数比较。[现有流水线下界](../outputs/KernelFinder/instruction_lab/lean/PipelineBounds.lean) · [物理网格与流水线的对应](../outputs/KernelFinder/instruction_lab/lean/ContractionPipeline.lean) · [联合前沿证书](../outputs/KernelFinder/instruction_lab/lean/JointFrontierCerts.lean)

有两处边界会实质影响正确性。第一，若一个前缀改变后续布局、别名或片上驻留张量，可用后缀已经改变。扩展到此类图必须先把影响可行性的接口加入状态并证明接口相同允许互换。第二，线性加权最小化可能漏掉实际预算下唯一最优的分数。用 `(代价, 误差)` 表示选项 `(0,6)、(5,4)、(6,0)` 时，预算 4 唯一最优的分数是 `(5,4)`，任何非负权重都无法使它最小化 `代价 + 权重 × 误差`。后缀表保留该点，原 A* 的拉格朗日下界仍可使用。[反例、枚举与边界测试](../outputs/KernelFinder/instruction_lab/test_suffix_frontier.py)

## 参数递推能判到哪里

对整数递推 `x(0)=a`、`x(t+1)=x(t)+d`，Lean 用归纳证明 `x(t)=a+td`。当 `d>0` 时，某个自然数下标取值 `u` 当且仅当 `a≤u` 且 `d` 整除 `u−a`。正、负步长对应的阈值用整数除法求出。将预算 `b₀+tΔb` 和目标 `c₀+tΔc` 代入分段恒定的 `V`，只需要考虑首次跨越预算拐点和首次跨越价格的下标。计算使用任意精度整数，输出的半开区间覆盖所有自然数。

以 `JointFrontierCerts` 实际导出的七个分数为整个待查集合，取预算 `−46+20t`，目标 `44,021,184−20,000t`。Python 给出下面五段，生成的 Lean 定理 `symbolic_total` 对任意自然数 `t` 证明这一分类。这项覆盖仅针对这七个输入分数，更广的物理候选空间另用网格证书检验。

| 自然数参数 | 该表的最优访存代价与目标的关系 |
|---|---|
| `0 ≤ t < 10` | 不可行 |
| `t = 10` | 等于 |
| `11 ≤ t < 16` | 大于 |
| `16 ≤ t < 1489` | 小于 |
| `1489 ≤ t` | 大于 |

## CPU 消融

基线为 `46ac4d8` 上的现有 A*（误差界、精确有理数拉格朗日下界和同深度支配），在同一进程、同一候选表上比较。三个设备模型分别为 NVIDIA SM89、Ascend 910C 和 Tenstorrent Blackhole。每个使用已有八阶段投影及注意力/MLP contraction 表，再以同一表重复至 16、32 阶段检验规模变化。这两组重复输入共享结构。另取各目标已归档的 80 层模型的前四层，按原价格采样重建候选，用指纹核对当时的 [Lean 表](https://github.com/BTXeplore/recursive-kernel-finder/blob/46ac4d8de8914c4fbf9ed12c07a3172b03fd6d52/outputs/KernelFinder/instruction_lab/lean/WholeModel80LCerts.lean)。当前主线的 80 层搜索使用完整精度前沿。共 63 个单预算场景。全部计时在 Windows、Core i9-13900HX、Python 3.14.0 上完成。候选生成和独立校验在计时外，建表、搜索和还原方案均在计时内。

单次求解每个配置预热后配对轮换执行 12 轮。耗时为各场景中位数之和。选项扩展是 A* 实际尝试的阶段选项数，基线与各变体都启用这一计数，建表配对另计。单次建表最多评估 4,096 对，超限时只使用已完整折叠的后缀。

| 最多折叠末端阶段数 | 展开的前缀节点 | 选项扩展 | 建表配对 | 后缀查询 | 合计 ms | 快于基线的场景 |
|---:|---:|---:|---:|---:|---:|---:|
| 0，原 A* | 8,558 | 73,355 | 0 | 0 | 97.33 | 基线 |
| 1 | 8,001 | 65,692 | 798 | 557 | 95.13 | 27 / 63 |
| 2 | 7,347 | 58,693 | 20,406 | 654 | 103.25 | 17 / 63 |
| 4 | 6,151 | 49,645 | 40,944 | 652 | 109.12 | 13 / 63 |

最多折叠四级使展开节点减少 28.13%，但算上预处理，耗时增加 12.12%。所有 63 × 4 次配置的最优值均与独立求解一致。早期还试过按剩余误差的最大公约数合并预算，初测的取模和状态维护开销抵消了少展开节点的收益，因此未纳入实现。

批量实验使用三个八阶段图和三个四层保留图。每个图固定 128 个互异预算，另测试这组查询的前 1、8、32 个。每次都从空表开跑，每个查询都还原具体路径。对照组包括每个预算独立运行 A*、共享同一精确表后线性扫描，以及共享表后二分查询。各配置预热后配对轮换 6 轮，下表汇总六组的中位数。批量建表配对上限为每图 65,536。

| 每图预算数 | 逐次 A*，ms | 共享表线性扫描，ms | 共享表二分，ms | A* 选项扩展 | 共享表建表配对 |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.10 | 63.51 | 67.00 | 6,469 | 80,000 |
| 8 | 38.33 | 59.03 | 57.87 | 35,059 | 80,000 |
| 32 | 155.14 | 59.40 | 60.55 | 149,889 | 80,000 |
| 128 | 839.34 | 85.95 | 74.01 | 564,802 | 80,000 |

128 个预算时，六组分别都更快。合计耗时相对逐次 A* 加速 11.34 倍，相对共享表线性扫描加速 1.16 倍。尝试的分数扩展从 564,802 降为 80,000，减少 85.84%，另需 768 次表查询。以 SM89 的八阶段图为例，8,235,430 种选项组合只需保留 277 个误差拐点，建表过程实际评估了 3,126 对。主要工程收益来自跨预算复用。8 和 32 是本次数据集观察到由慢变快的两个采样点，切换策略需要结合每个图的大小和预算查询分布。[逐实例分数、最优值、工作量与原始纳秒样本](../outputs/KernelFinder/instruction_lab/evidence/suffix-frontier/ablation.json)

## 哪些最优性由谁验证

- 独立动态规划按**精确总误差**保留最小代价，无 Pareto 压缩或拉格朗日下界。核对单预算全部 252 个结果和批量 768 个结果，包括返回选项的成员资格、总误差、总代价和求解器终态。另对 36 个小型随机候选网格做笛卡尔积穷举，覆盖重复分数、相同代价、负预算等边界。[独立对照与重放](../outputs/KernelFinder/instruction_lab/suffix_study.py)
- Lean 4.36.0 验证通用支配归纳、预算区间和带符号的参数判定。三个设备的末两级都用未经这次 Pareto 折叠的原有分格式表验证覆盖。在三组八阶段 18% 预算实例上，直接重放新搜索器返回的精度与分块序列，结合原有网格下界证书证明其全局最优。Lean 得到的 `(预算, 实际误差, 模型字节数)` 分别为 SM89 `(4821,4812,3120791552)`，910C `(4821,4812,1598472192)`，Blackhole `(5624,5544,763084800)`。[证书生成与公理依赖核验](../outputs/KernelFinder/instruction_lab/suffix_certificates.py)
- 对 18 个新定理或实例的公理依赖进行了核验，覆盖递推、剪枝、阈值和具体最优方案。内核报告的依赖均属于 Lean 标准基础 `propext`、`Classical.choice`、`Quot.sound`，其中三个定理不依赖任何公理。新增 Lean 源码没有证明占位或自定义公理。
- 所有最优性结论均带有各自的候选域。与已有网格证书衔接的三例覆盖原有限精度/分块网格，四层保留集的对照域是已导出的选项。真实芯片延迟、数值误差和端到端吞吐需要独立实测。

## 接口与复现

现有单预算入口 `branch_and_bound_pipeline(blocks, budget)` 默认关闭预计算。实验性末两级查询可用 `tail_stages=2`。多预算入口 `pipeline_budget_sweep(blocks, budgets)` 在完整表超过建表上限时回退到逐次 A* 并传递原有的求解状态。触及搜索上限的可行方案保留 `feasible_budget_cap` 标记。直接调用 `SuffixFrontier.build(blocks, len(blocks), pair_budget)` 后，用 `table.stages == len(blocks)` 确认完整覆盖，再用 `table.compare_affine(b0, db, c0, dc)` 查询全图的参数符号。[代码](../outputs/KernelFinder/instruction_lab/suffix_frontier.py) · [搜索入口](../outputs/KernelFinder/instruction_lab/combinatorial_solver.py)

从仓库根目录执行。`--replay` 重新生成模型、复核选项哈希、计数和最优解。`--out` 在当前机器上重新计时。最后一条命令在已有作者原包时重建来源清单。

~~~sh
cd outputs/KernelFinder
python -m unittest instruction_lab.test_suffix_frontier
python -m instruction_lab.suffix_study --replay
python -m instruction_lab.suffix_certificates --lean lean --emit CheckedSuffixes.lean
python -m instruction_lab.suffix_study --out ablation-local.json
python -m instruction_lab.suffix_study --audit-archive statements_only.tar.gz --out statements-local.json
~~~
