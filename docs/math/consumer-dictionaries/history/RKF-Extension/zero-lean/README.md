# 两个切片的秩下界与高层块

在有理数上设三阶张量 $T$ 有 $r$ 个简单张量组成的分解。记

$$
M_{ij}=T(a_i,b_j,z_0),\qquad
N_{uk}=T(x_0,y_u,z_k),\qquad
B_{(i,j),k}=T(a_i,b_j,z_k).
$$

[ZeroBlock.lean](ZeroBlock.lean) 证明

$$
\operatorname{rank}_{\mathbb Q} M+\operatorname{rank}_{\mathbb Q}N
\le r+\operatorname{rank}_{\mathbb Q}B.
$$

矩阵可以是矩形，指标也允许重叠。$B$ 的每列把一个完整切片子块拉直。特别地，若 $B=0$ 且 $M,N$ 分别有大小为 $m,p$ 的非奇异对角子式，则 $r\ge m+p$。

## 复核

需要 Lean 4.36.0 和 Python 3。进入本目录后运行

```text
python -I -S -B check_zero.py
```

[检查脚本](check_zero.py) 在本目录下建立临时空缓存，按依赖顺序编译全部 26 个源文件，把警告视为错误，核查 21 条新增公开定理的公理报告，然后清除缓存。无需 Mathlib 或第三方 Python 包。23 个依赖源文件直接复用 [RKF-Limit 的 Lean 目录](../../RKF-Limit/Lean/)。可通过 `--deps PATH` 指向另一份同版源码。

检查脚本只允许 Lean 标准的 `propext`、`Classical.choice`、`Quot.sound`。

## 如何阅读

所有新增定理都在命名空间 `RKFLimit.ZeroBlock`。分解由 [Restrict.Term](../../RKF-Limit/Lean/Simultaneous.lean) 的列表表示。`Cost t B` 见 [OuterRank.lean](../../RKF-Limit/Lean/OuterRank.lean)，表示 $B$ 可以表示成 $t$ 个有理向量外积之和，允许零项。定理对每个这样的 $t$ 成立，因此可取矩阵秩。

| 文件 | 主要定理 | 内容 |
|---|---|---|
| [ZeroBlock.lean](ZeroBlock.lean) | `split_zero`、`split_cost`、`rank_bound` | 分别给出零块时的分解、一般块的分解和秩下界 |
| [ZeroBlock.lean](ZeroBlock.lean) | `diagonal_zero`、`diagonal_defect`、`split_forms`、`diagonal_forms` | 对角子式和三轴任意线性泛函 |
| [MaskedLift.lean](MaskedLift.lean) | `masked_defect`、`layers_defect`、`fixed_lift` | 任意两个布尔掩码、按层筛选的计数和固定提升 |
| [WordDefect.lean](WordDefect.lean) | `word_defect`、`word_layers`、`word_quotient` | 从逐系数整数同余出发，在实际提升上得到有理秩必要条件 |

**消元思路。** 若 $B=0$ 且 $N$ 有非零列，就选该列上有贡献的一个简单张量。沿第三轴作列代换，删去这个简单张量。代换保持 $M$ 和零块不变，恢复原 $N$ 至多花一个外积。一般情形先把 $z_0$ 单独保留，对 $B$ 的列做消元。每步让 $B$ 少一个外积，恢复 $N$ 至多花一个外积。至多 $t$ 步后回到零块情形。

## 两个应用的范围

写 $B_j=\sum_{i=0}^j\binom{k}{i}$、$n=B_{10}$，在代码中 $B_j$ 为 `ways true k j`。取 $H$ 为第 9、10 层，$Z$ 为第 5 至 10 层。

* `fixed_lift` 假设两个空切片在相应子块上均为 $m(-8)^{|S|}$ 的对角阵，其中 $m\ne0$，且 $H\times H\times Z$ 在有理数上严格为零。于是 $r\ge 2n-B_8-B_4$。这一结论只使用上述条目，未在这里构造这份提升或核查其余公式。
* `word_defect` 允许任意公共移位 $d\ge0$，包括 $d=0$。对任意两个掩码 $H,Z$，算法先除去公共因子 $2^d$，再做三轴换基。此时 $|H|+|Z|\le r+t$，其中 $t$ 可取实际提升在 $H\times H\times Z$ 上按第三轴展开的有理矩阵秩。
* 对上面的高层选择，`high_dvd` 和 `word_quotient` 还证明展开矩阵逐项除以 $2^{32}$ 后得到整数矩阵 $F$，并有 $r+\operatorname{rank}_{\mathbb Q}F\ge 2n-B_8-B_4$。原始同余只保证这些条目是模数的倍数，不能据此令 $F=0$。因此固定提升的下界不能直接用于所有合法算法。
