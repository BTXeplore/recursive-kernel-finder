# 一次使用很多张切片仍可能得到半宽

这是[有理提升反例](rational.md)的研究推论，依赖其扩张矩阵恒等式，尚未形式化。这里只讨论在完整 $n$ 维输入空间上对输出轴取外幂的秩检验。

固定同一份整数提升及任一输出轴，任取 $t$ 张切片的线性组合 $A_i$（允许相关）。下文对它们作有理数域内共同可逆左右变换，这不改变相应的秩。对 $0\le l\le t-1$，定义

$$
\mathcal K_l(A)=\sum_{i=0}^{t-1}(e_i\wedge\,\cdot\,)\otimes A_i.
$$

一个秩一乘积的贡献秩至多 $\binom{t-1}{l}$。故此类检验给出的数为 $\operatorname{rank}\mathcal K_l(A)/\binom{t-1}{l}$。对固定 $t$，或任意 $t$ 且 $l$ 与 $t-1-l$ 的比例保持在正的常数区间内，该数在反例上至多

$$
n+\tfrac12\binom k9+O(k^8).
$$

关键在于追踪整个矩阵族中误差的支撑空间。逐对估秩再相加会产生随 $t$ 增长的损失。

## 1. 同时保留误差的三种形式

沿用有理提升附录的 $\mathcal B_i$，它是 $A_i$ 加 $b$ 个坐标后的矩阵，其中 $b=(M-\delta)/2$。记 $p=\sum_{j\le8}\binom kj+\delta$，$d_8=\binom k8$。其交换子 $F_{ij}=[\mathcal B_i,\mathcal B_j]$ 在整个矩阵族上可写成

$$
F_{ij}=U_iV_j-U_jV_i+L H_{ij}+G_{ij} R .
\tag{1}
$$

第一项中间维数至多 $w=p+2d_8$，后两项分别有**固定**的左因子和右因子，秩至多 $a=p+d_8$。各个家族中的因子可按直和拼接。

证明如下。经过被删 $p$ 个坐标的内部路径给第一类宽度 $p$。只涉及被删外部行或列的残差可分别放在后两类。对其余方块使用有理提升附录式 (6) 的替换。把其左外因子写成 $[X_i\ \ C]$，右外因子写成 $\binom{Y_j}{D}$，其中 $C,D$ 与标签无关。由原文式 (2)，替换前和替换后之差为

$$
\operatorname{Alt}_{ij}\big(
 X_i\varepsilon^-\partial^-Y_j
 +X_i L_j^-\partial^-D
 +C\varepsilon^- B_i^-Y_j
 -C L_i^- B_j^-D\big).
$$

末项仅需在交换相减后相等。首尾两项分别经过八层。中间两项有固定的右因子 $\partial^- D$ 和固定的左因子 $C\varepsilon^-$。替换后扩张交换子为零，故得式 (1)。所有因子均可在低层以零补齐。

## 2. 消去一张切片

只需考虑 $1\le l\le t-2$。两端的秩界直接由定义域或值域给出。$\mathcal K_l(A)$ 是 $\mathcal K_l(\mathcal B)$ 的压缩。给 $\mathcal B_0$ 临时加上一个形式变量乘单位阵，使它可逆。这不改变任何 $F_{ij}$。最后由子式特化回零。

按外幂基是否含 $e_0$ 分块。域中不含 $e_0$ 的部分到值域含 $e_0$ 的部分是 $\binom{t-1}l$ 份 $\mathcal B_0$。消去这一块，余下的 Schur 补从 $\bigwedge^{l-1}\mathbb Q^{t-1}$ 到 $\bigwedge^{l+1}\mathbb Q^{t-1}$，忽略共同符号为

$$
\sum_{1\le i<j<t} (e_i\wedge e_j\wedge\,\cdot\,)\otimes
(\mathcal B_i\mathcal B_0^{-1}\mathcal B_j-\mathcal B_j\mathcal B_0^{-1}\mathcal B_i).
$$

记 $Z_j=\mathcal B_0^{-1}\mathcal B_j$。矩阵系数左乘 $\mathcal B_0$ 后等于
$$
F_{ij}-F_{i0} Z_j+F_{j0}Z_i .
$$

由式 (1) 展开，其第一类因子为
$\operatorname{Alt}_{ij}\{U_i(V_j-V_0 Z_j)-G_{i0}R Z_j\}$，宽度至多 $w+a$。有固定左因子的部分落在 $[L\ U_0]$ 的列空间，维数至多 $a+w$。余下 $G_{ij}R$ 有固定右因子，秩至多 $a$。

## 3. 计秩

第一类的外幂映射能分解为先按右因子作一次外乘、再按左因子作一次外乘。中间经过 $\bigwedge^l\mathbb Q^{t-1}$ 与一个至多 $w+a$ 维的空间的张量积。固定左因子直接限制值域，固定右因子直接限制定义域。把三项分别除以 $\binom{t-1}l$，加回消去的块，得到

$$
\boxed{
\frac{\operatorname{rank}\mathcal K_l(A)}{\binom{t-1}l}
\le n+b+(w+a)+(w+a)\frac{t-1-l}{l+1}
+a\frac{l}{t-l}.
}
$$

例如取中间次数 $l=\lfloor(t-1)/2\rfloor$，两比值都不超过 1，误差为 $O(k^8)$，与切片数量无关。这个结论不涉及次数极端失衡且切片数量很大的情形，也未对逐轴非方形限制、其他类型的张量展平或原始乘积数给出上界。
