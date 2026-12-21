# Lean 证明导航

[最终定理](Lean/DegreeNine.lean)与[精确小实例](Lean/Eleven.lean)使用 Lean 4.36.0 和 Std。所有向量、矩阵和乘积都在本目录定义。源码共 46 个模块，构建不调用 Mathlib 或远端求解器。

## 规格

[Main](Lean/Main.lean) 中的 `xorTarget` 直接对三个比特串的逐位异或计数，再取 3 的相应次幂。[Guard](Lean/Guard.lean) 中的 `IntegerTerm` 是三条整数向量。一个三轴纯张量计一次左线性式与右线性式的相乘，第三轴是共享读出权重。所有结论都采用逐系数同余，对数据相关分支、舍入右移、任意布尔电路或设备时延没有作出断言。

令 $n=\sum_{j=0}^{10}\binom kj$。选择任意包含 0 的非负整数集合作为准许的统一移位量。取 $\{0\}$ 即纯字，取所有自然数即任意精确加宽。定理从算法存在性与最小性两侧刻画成本。

| 定理 | 精确含义 |
|---|---|
| `RKFLimit.baseline` | 对每个 $k$，只取全零输出时，纯字可达 $n$，任意统一移位也不能低于 $n$ |
| `RKFLimit.ninth` | 对任一合法分解，$k\ge2$ 时有 $\binom{k-2}9\le220(r-n)$ 及 $(k-10)^9\le79\,833\,600(r-n)$ |
| `RKFLimit.consumer_ninth` | 任意三轴线性限制后得到指定的扰动切片，原始分解长度也受同一下界约束 |
| `RKFLimit.word_ninth` | 直接生成满足逐系数同余的纯字算法，其长度不超过 $n+(10\cdot4^9+3\cdot5^9)k^9$ |
| `RKFLimit.degree_nine` | 对上述每一个移位集合给出最优值的存在性和两侧有限不等式 |
| `RKFLimit.single_eleven`、`joint_eleven` | 取 $k=11$，两任务最小值精确为 2047 与 2048 |

Lean 中减法取自然数截断。若 $k\ge20$，则 $k-10\ge k/2$，由两侧有限式即得通常渐近记号下的 $\Theta(k^9)$。这里的最优值存在性指每个有限 $k$ 可选最小值，尚未据此推导归一化序列收敛。

## 依赖关系

1. [Guard](Lean/Guard.lean) 将任意共同移位的整数分解变为原张量加整数误差的有理分解，长度不变。[RawXor](Lean/RawXor.lean)、[BitSlice](Lean/BitSlice.lean) 和 [XorLower](Lean/XorLower.lean) 把原始比特串换基到空切片与单点切片。三个轴都按同一整数规则变换。
2. [OuterRank](Lean/OuterRank.lean)、[SliceRank](Lean/SliceRank.lean) 通过秩一分解、消元和反对称三切片证明交换子所需的秩一项数至多为 $2(r-n)$。允许某项的空切片权重为零。
3. [LocalInverse](Lean/LocalInverse.lean) 在奇分母有理数环内证明扰动对角块可逆并控制分母。[LocalBlocks](Lean/LocalBlocks.lean)、[Family](Lean/Family.lean)、[Glue](Lean/Glue.lean) 和 [JoinBlocks](Lean/JoinBlocks.lean) 在非对称整数扰动下拼接对应子块。单独的 [FullPatch](Lean/FullPatch.lean) 另验反向局部块。
4. [Triangle](Lean/Triangle.lean) 中只在行侧选定对应边。三个单位项的和模 2 为 1，同一个误差出现两次。[Ninth](Lean/Ninth.lean) 将任意无重复列表的十一元子集和坐标对实例化。[Ratio](Lean/Ratio.lean) 用 Pascal 递推把行边计数化成九次式。
5. [Layers](Lean/Layers.lean)、[Truncate](Lean/Truncate.lean) 与 [Telescope](Lean/Telescope.lean) 给出独立的纯字上界。把已扫描前缀的纯乘积 $g$ 和一阶改动 $e$ 一起递推，读到下一位变成 $(gP,eP+gE)$。乘积法则使 $e$ 始终至多占三项。剩余误差下降一层，逐层归纳得到第十层除每集一项外只需九次量级的修正。[Both](Lean/Both.lean) 合并两侧。
6. [SingleLower](Lean/SingleLower.lean) 与 [SingleUpper](Lean/SingleUpper.lean) 分别证明基准最小值的下界和构造。[DegreeNine](Lean/DegreeNine.lean) 通过自然数良序选出最优解。[Eleven](Lean/Eleven.lean) 使用每位两个纯张量的整数恒等式证出小实例的精确值。

## 证据边界

[纯字精细构造](../RKF-Math-1217/word.md)可把上界系数大幅缩小。[Powers](Lean/Powers.lean) 机检其**计数公式**，使用该公式约束任意算法最小值时需要构造成立的前提。独立的 `degree_nine` 没有这个前提。两组标记的 $1/2$ 已有下面的条件形式化。稠密结构下的常数 1、共同空间的精细估计和矩判据保留为纸面证明及有限验证。

## 1/2 下界的形式化进度

目前最强的入口是 [HalfConcrete.lean](Lean/HalfConcrete.lean) 的 `RKFLimit.Marker.half_of_kernel_bounds`。对于每个合法的加宽算法族，**给定下述核空间估计**，对每个正整数 $p$ 存在 $N_p$，使 $k\ge N_p$ 时

$
 p\binom k9\le (2p+1)\bigl(r(k)-n(k)\bigr).
$

这是下极限至少 $1/2$ 的自然数表述。有限不等式和门槛由 [HalfLimit](Lean/HalfLimit.lean) 给出。它不假定归一化序列收敛。

1. [MarkerPatch](Lean/MarkerPatch.lean) 由整数同余抽取共同的提升，允许非对称扰动。它证明任意线性组合的交换子秩界、整系数补向量的误差分拆及左右核消去。[MarkerClean](Lean/MarkerClean.lean) 与 [MarkerGeometry](Lean/MarkerGeometry.lean) 将同一批向量在每条边上的表示连到余数。
2. [MarkerConcrete](Lean/MarkerConcrete.lean) 对实际的有序子集插入标记。[MarkerFrame](Lean/MarkerFrame.lean) 先取一侧的主元，再在剩下的行上取另一侧主元，从而自动获得不交的尾项支持。对角型限制到剩余行时不产生交叉项。
3. [PolyRank](Lean/PolyRank.lean) 用无除法的消元及模 2 最低非零项证明形式秩。[HalfBridge](Lean/HalfBridge.lean) 给第 $i,j$ 条边分配指数 $i|B|+j$，它分裂为两侧指数之和且无重复。由此能一次读取所有命中行，无需在有限域中找到同一个非零取值点。
4. [HalfAverage](Lean/HalfAverage.lean) 处理三点着色与未命中计数。[HalfShuffle](Lean/HalfShuffle.lean) 枚举无放回的全部标记位置，证明置换不改变计数、每个九元集有九种指定根的方法，以及未命中上界 $6/(m+1)$。[HalfLoss](Lean/HalfLoss.lean) 证明主元投影计数、两侧期望损失与碰撞估计。[HalfConcrete](Lean/HalfConcrete.lean) 将这些结论用于实际 $D$ 给出的奇偶着色。
5. **尚未闭合的前提**是 `KernelBounds` 的无条件构造。它要求给出共同对角部分、两侧主元与支持见证以及两边独立行长度的界。纸面上来自[分块近对角引理](peer.md)和[投影余维论证](stronger.md)。机检已从这些数据推出每个样本的秩界与完整计数，没有把所求的下界放进数据中。请勿把条件定理当成从原始张量单独出发的无条件机检。此前无条件的九次差距定理依然独立有效。

## 本地复跑

在本目录用 `python -I -S -B check_lean.py`。请确保 Lean 4.36.0 已在路径中或已由 elan 安装。脚本把 LEAN_PATH 指向新建临时目录，按 import 次序编译，警告视为错误，检查核心定理的公理列表，完成后清理构建产物。
