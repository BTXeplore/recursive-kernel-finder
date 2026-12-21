# 有理矩阵族的纵拼秩上界

[Stability.lean](Stability.lean) 中的 `RKFLimit.Pencil.stack_bound` 证明了两组一般参数控制纵拼秩的引理。取有理矩阵 $X$ 为 $m\times r$，$r=m+\tau$，给定右逆 $R$ 满足 $XR=I_m$。令 $Y,Z$ 有 $r$ 行，列数相同。它们在代码中已经转置。系数表 $A,B$ 均为 $n\times r$，以 $A_i,B_i$ 表示第 $i$ 行。设

$$
\Delta_i=X\,\mathrm{diag}(A_i)Y-X\,\mathrm{diag}(B_i)Z.
$$

若对每个 $u\in\mathbb Q^n$ 都有 $\operatorname{rank}(\sum_i u_i\Delta_i)\le d$，则

$$
\operatorname{rank}\begin{bmatrix}\Delta_1\\ \vdots\\ \Delta_n\end{bmatrix}
\le 2(d+\tau).
$$

单独检查每个生成元的秩无法替代对全部线性组合的假设。若有以 $X$ 为左因子的可逆基切片 $XC$，可在应用时取 $R=C(XC)^{-1}$。该构造是输入右逆的一种方法。Lean 定理直接接收 $R$ 和 $XR=I_m$ 的证明，无需指定基切片。

## 如何复核

进入本目录，用 Lean 4.36.0 和 Python 3 运行

```text
python -I -S -B check_pencil.py
```

[检查脚本](check_pencil.py) 在空临时目录中按依赖关系重编译所有源码，把警告视为错误。它对 34 个公开定理逐一调用 `#print axioms`，核对公理集合，结束时删除临时目录。公开定理只使用 Lean 标准的 `propext`、`Classical.choice`、`Quot.sound`。无需 Mathlib 或第三方 Python 包。

[OuterRank.lean](OuterRank.lean) 逐字复制自 RKF-Extension 的 `zero-lean/deps/OuterRank.lean`，含 10 个公开定理。其余 6 个模块新增 24 个公开定理。这里的 `Cost k T` 表示 $T$ 可写成 $k$ 个有理向量外积之和，允许零项。有限矩阵的秩上界在整个证明中均以这种方式表达。

## 证明路线

记 $f_p(u)=\sum_i u_i A_{ip}$、$g_p(u)=\sum_i u_i B_{ip}$，令 $E_u$ 的第 $p$ 行为 $f_p(u)Y_p-g_p(u)Z_p$。于是 $XE_u=\sum_i u_i\Delta_i$。

1. [Sylvester.lean](Sylvester.lean) 的 `sylvester` 用分块矩阵 $[X,0;I,E]$ 证明乘上 $X$ 至多损失 $\tau$ 秩。该矩阵是 $[X;I][I,E]$ 加上仅在右上角有 $-XE$ 的修正项，故成本至多 $r+d$。在右下角消元保持左上角不变，后者至少需要 $m$ 个外积，于是 $E$ 的成本至多 $d+\tau$。
2. [Generic.lean](Generic.lean) 的 `generic_pair` 先选 $u$ 使所有非零系数线性形式同时不消失。对每个位置 $p$，第二点 $v$ 再避开所有不恒为零的二阶行列式的零点。每次沿一条有理直线避开有限多个禁值。`coordinates` 处理二维、一维和全零三种情形。
3. [TwoPoint.lean](TwoPoint.lean) 的 `two_point` 将所有 $E_w$ 逐行写成 $E_u,E_v$ 的线性组合，再左乘 $X$。两项各有 $d+\tau$ 个外积的预算。[Pencil.lean](Pencil.lean) 的 `pencil_bound` 合并这些步骤，结论对全部参数纵拼也成立。
4. [Finite.lean](Finite.lean) 的 `finite_bound` 从右逆推出秩下界，取参数为有理向量并选取标准基。[Stability.lean](Stability.lean) 的 `weighted_diff` 明确验证先加权系数再取差，与直接加权各差矩阵得到相同的矩阵。

## 加入误差

同文件中 `stable_bound` 设实际差额为 $\Delta_i=D_i+F_i$。若 $D_i,F_i$ 的任意加权和秩分别至多为 $d,t$，误差 $F_i$ 纵拼秩至多为 $e$，则模型 $D_i$ 的纵拼秩至多为 $2(d+t+\tau)+e$。`weighted_cost` 证明缺少独立的 $t$ 估计时可取 $t=e$。

形式化在有理数域进行，覆盖矩阵引理及上述误差估计。十层信号的纵拼秩下界、匹配交维数及其渐近推论需要另外论证。
