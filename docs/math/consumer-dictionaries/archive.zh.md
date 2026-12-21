# 从共享乘积到有限缓存，RKF 数学研究去向

[消费者字典总览](README.md) · [两星与共同扩张](history/RKF-C1-Checkpoint.md) · [交付与可评分性](history/delivery.zh.md) · [1% 的三个量词](history/RKF-Math-Handoff-One-Percent.zh.md)

读这些稿件时先看计价单位。一次同时供多个输出使用的秩一乘积、一次跨阶段新增的独立方向、一本字典里互异的出口以及一次请求的交付时间，是四个分别定义的量。在同一个计算图上，它们也可能给出不同排序。

## 一、同一批乘积能交给多少消费者

早期问题要求逐系数实现 $T_{xyz}=3^{|x\oplus y\oplus z|}\bmod 2^{32}$。每个秩一项只付一次费。纯字模型取 $d=0$，允许精确加宽时，全部项共用一个非负右移量 $d$，分子须逐系数同余于 $2^dT\bmod 2^{32+d}$。设 $n=\sum_{j=0}^{10}\binom kj$，$M=\binom k9$，$r_*$ 为所有输出共享的最优乘积数。下列研究中，对两种模型分别得到的无条件范围为

$$
 \frac12\le\liminf_{k\to\infty}\frac{r_*-n}{M}
 \le\limsup_{k\to\infty}\frac{r_*-n}{M}\le1 .
$$

这里没有假定极限存在。下面各项的常数要连同固定的列、允许的提升以及要求交付的标签一起读。

| 阶段 | 主要证明、反例与后续修正 |
|---|---|
| RKF-Math-1217 | 从[左侧信息相同](history/RKF-Math-1217/guide.md)到[额外九次项](history/RKF-Math-1217/ninth.md)。[纯字修正](history/RKF-Math-1217/word.md)把误差合成一次修正。[前沿反例与修复](history/RKF-Math-1217/review.md)另问每个报价有无可执行计划。 |
| RKF-Limit 与 RKF-Common | [标记下界](history/RKF-Limit/stronger.md)把早期的 $1/220$ 加强到 $1/2$。[消费者判据](history/RKF-Limit/consumers.md)说明何时继承差距。[一阶共同因子](history/RKF-Limit/common.md)达到半宽，仅交付约化交换子。详见[全阶段目录](history/RKF-Limit/README.md)。 |
| RKF-Even 与 C1 | [两星](history/RKF-Extension/prior/even/README.md)在局部端点限制下把归一化极限夹到 1。[有理代表](history/RKF-Extension/prior/even/rational.md)限制了单次检验。[另一类非局部修正](history/RKF-Extension/shadow-bound.md)把该分支的下界从 $19/32$ 改进到 $77/125$。 |
| RKF-Extension | [可共同对角化的扩张](history/RKF-Extension/README.md)区分两类受限构造与三轴拼接。[零块及重填代价](history/RKF-Extension/zero-lean/README.md)说明模数倍数的条目为什么不能随意设成零。 |
| RKF-Triangle | 从[两个秩 7 的矩阵拼出秩 10](history/RKF-Extension/obstruction/stack.md)到[三轴共同读出](history/RKF-Triangle/README.md)。联合差秩的上界从 $3d$ 改为 $2d$，此处 $d$ 表示缺陷维数。[十次项](history/RKF-Triangle/joint.md)有指定有理读出的前提。 |
| RKF-FreeLift | [改写高位](history/RKF-FreeLift/README.md)可保持成本而破坏固定读出。[混合检验](history/RKF-FreeLift/mixed.md)同时使用星和单点，对局部取向仍有效。 |
| RKF-Nonlocal | [全标签提升](history/RKF-Nonlocal/README.md)让首位混合检验同时停在半宽尺度。[小模型](history/RKF-Nonlocal/next-bit.md)的第二位多出 38 个方向，受指定改写限制。 |
| RKF-Lift2 | [放宽改写后 38 可以降到零](history/RKF-Lift2/finite/README.md)。[二进提升与共同因子](history/RKF-Lift2/README.md)分别处理精确有理秩、压缩后的整因子和真正的共同完成。 |
| RKF-Star | [主干定稿](../consumer-stars/README.md)给出次线性个中心的半宽结论和匹配上界。另存[单星与双高槽](history/RKF-Star/A/README.md)、[对称分解](history/RKF-Star/B/README.md)、[独立构造](history/RKF-Star/anchor/README.md)、[同轴多星](history/RKF-Star/mixed/README.md)及[中心递推](history/RKF-Star/orig/README.md)，各目录含验算程序。 |
| RKF-Cycles | [环路与奇偶的研究分支](https://github.com/BTXeplore/recursive-kernel-finder/tree/a3539cfdd84cdaded64e998f5ddd88a4df944d86/docs/math/consumer-stars/cycles)包括图公式、重选中心、配对与权重。另存[较早的权重界](history/RKF-Cycles/orig/freeweights.md)。它固定更多输入列，却不要求交付空和单点读数，不能只对比常数。 |
| RKF-Invariants | [几何与重建研究分支](https://github.com/BTXeplore/recursive-kernel-finder/tree/1c261d1a5b364d31169e7f86ba8ed5bc13f384e6/docs/math/consumer-stars/invariants)收录矩阵、各向同性、外幂、共同补全、重建与分裂反例，也保留教学稿与检验程序。 |

## 二、从表示到交付

- **共同表示。** RKF-Global-0731 在[主干的全局兼容性研究](../global-compatibility/README.md)中按独立块、读出、掩码与精度区分定价。两种消元、拼接、换基和反例各有证明。与硬件相关的观察另见该目录的实验报告。
- **共享同一对系数。** RKF-Graph-0731 的[配方限制](history/RKF-Graph-0731/anchor/README.md)、[精确定价](history/RKF-Graph-0731/anchor/shared.md)与[对称四通道构造](history/RKF-Graph-0731/anchor/post.md)补充不同读出下的价格。[注意力分数差](history/RKF-Graph-0731/audit/README.md)给出独立键的一行精确价格、共享键的多头上下界和半精度舍入反例。局部精确恒等式不能替代完整输出与数值核验。
- **时序、步数与服务交付。** [交付专题](history/delivery.zh.md)整理调度阈值、路由、同输入相反标签、反转与整数网格。0731 的[排队与交付](../../../outputs/KernelFinder/ascend/p03/delivery/README.md)、1214 的[曝光与交付](../../../outputs/KernelFinder/service_model/EXPOSURE.md)、[共同消费者](../../../outputs/KernelFinder/ascend/joint1214/README.md)和[边界发现](../../../outputs/KernelFinder/ascend/auto1214/README.md)分别保留其研究范围。

## 三、从时间顺序到在线字典

在同一输入上，缓存入口 $S$、请求 $W$、出口 $T$ 的阶段价为 $\dim(S+W+T)-\dim S$。这一等式的上界要求每个所需商方向都能用一次付费操作取得。后继何时揭晓直接影响可行策略。

| 问题 | 阅读入口 |
|---|---|
| 同一份表示必须依次交付时，跨切口能省多少 | [离线切口](notes/RKF-Offline-Cuts.zh.md) · [最小状态](notes/RKF-Minimal-State.zh.md) · [可执行的切口检验和形式化范围](../consumer-memory/README.md) |
| 有限容量与控制流怎样改变出口 | [有限缓存](notes/RKF-Finite-Cache.zh.md) · [几何动力学](notes/RKF-Geometric-Dynamics.zh.md) · [单槽与双槽](notes/RKF-One-vs-Two-Slots.zh.md) |
| 价格容差能否降低坐标复杂度 | [1% 手算入口](history/RKF-Math-Handoff-One-Percent.zh.md) · [完整定理](notes/RKF-One-Percent-Law.zh.md) · [三步 32 次证书](notes/RKF-Three-Step-S32.zh.md) |
| 一个请求族覆盖所有图和一个固定图，最少条目是否相同 | [通用公式](notes/RKF-Dictionary-Exact-Formula.zh.md) · [1,184 与 29,506](notes/RKF-Exact-29506.zh.md) · [十节点图](notes/RKF-Ten-Node-Exact.zh.md) |
| 怎样从计数转到执行 | [有理复位环](ring.zh.md) · [短程序](symbolic.zh.md) · [逐时长最优](deadlines.zh.md) · [通用字典](universal.zh.md) · [规划器接口建议](history/RKF-Refactor-Decision.zh.md) |

[总目录](README.md)列出 20 份阶段笔记和四份 JSON 数据。1% 只放宽最坏路径的总价。单份缓存次数、所有分支的共同域次数、显式条目数和在线程序长度各有自己的量词。

## 四、复核与取舍

在仓库根目录运行以下小例。前三条只用 Python 标准库，最后一条还会读取仓库已有的模型源码和因子表，独立检查系数，不加载模型。

~~~sh
python -B -S docs/math/consumer-dictionaries/history/RKF-Math-1217/small_cases.py
python -B -S docs/math/consumer-dictionaries/history/RKF-Limit/certify.py --check
python -I -B -S docs/math/consumer-dictionaries/history/RKF-Graph-0731/anchor/check.py .
python -I -B -S docs/math/consumer-dictionaries/history/RKF-Graph-0731/audit/attention_certificate.py --source outputs/KernelFinder/instruction_lab/looped_gemma_tala.py
~~~

早期有限界与 Lean 检查分别见[前沿](history/RKF-Math-1217/review.md)和[九次差距](history/RKF-Limit/lean-guide.md)。后者注明半宽下界的核空间估计仍依赖纸面证明。进入 RKF-Extension、RKF-Triangle、RKF-FreeLift、RKF-Nonlocal 或 RKF-Lift2 目录，可用 `python -B -X utf8 run_checks.py` 逐阶段复算。准备好 NumPy、SymPy 与 Lean 4.36.0，保留断言。不同阶段验证的是局部恒等式、指定定理或有限样本，不能据此给整套论证贴上形式化证明的标签。

本索引按上述研究系列定位证明与复核入口。旧稿的“下一步”按写作阶段阅读。归档做了以下合并和取舍。

- RKF-Common 与 RKF-Extension 的重复早期目录合并到同级 RKF-Limit 和 RKF-Math-1217。零块证明直接复用同版 [Lean 依赖](history/RKF-Limit/Lean/)。保留早期检查脚本，省去包含相同实验的笔记本、网页、云端运行记录和旧输出。叶点交互页的计数见[独立权重实验](history/RKF-Extension/discovery.md)。
- RKF-Star 的通俗导读和双高层定稿见[主干导读](../consumer-stars/guide.md)与[双高层证明](../consumer-stars/both.md)，匹配实验见[程序](../consumer-stars/matching_base.py)。环路和几何分支以固定提交定位，未把分支状态标成主干成果。
- RKF-Graph-0731 中 A 组的 post、capacity 与另一条 branch 证明分别见[端口与价格](../../../outputs/KernelFinder/ascend/p03/representation/POST.md)、[容量](../graph-rematch/math/capacity.md)和[非零支路](../graph-rematch/math/branch.md)。A 组编译图和装填审查包含特定设备与构建细节，仅引用[已发布的核验边界](../graph-rematch/README.md)。B 组的预测、审计与决策稿取数学部分并入交付专题，原始观测、试验协议及版本检查由各公开实验目录维护。
- 1214 调度、路由和 0731 交付的早期证明可从主干 [Lean 目录](../../../outputs/KernelFinder/instruction_lab/lean/)中的 WaveLaw、RouteLaw、Exposure、JointConsumers、BoundaryDiscovery、Delivery、Hot32Delivery 查询。外部资料评述、硬件运行包与部署配置不属于这份数学归档。
