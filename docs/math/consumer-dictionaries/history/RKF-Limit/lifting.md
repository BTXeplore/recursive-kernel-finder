# 为什么直接把共同因子提升到整数会失败

本页给出两个检验。记号见[模型与下界](stronger.md)，$M=\binom{k}{9}$。均为纸面证明。第一条允许所有输出中的二元及更高切片任意变化，约束空切片和单点切片的提升方式。第二条约束一个二元切片，允许空切片和单点切片任意变化。

## 一、保留算子形式时已能推出 1

空切片保持 $D$。单点切片只在十层方块添加 $\lambda G_i$，假设其整数代表具有[共同构造式 (4)](common.md)的形式

$$
 G_i=L_i A\partial+\varepsilon B B_i+\varepsilon C_i\partial ,
$$

其中 $A,B$ 共用，$C_i$ 可变，全部是任意整数矩阵。无需对称，也不要求矩阵元素取 0 和 1。则

$$
 \boxed{s\ge M-O(k^8).}
$$

逐张单点切片再加入有理秩 $o(M)$ 的任意误差时，结论放宽为 $s\ge M-o(M)$。因此，在这个限制下，给配对矩阵换符号也无法把额外乘积数降到一半。

**证明。** 在有理数上计算，$\simeq$ 表示差的秩为 $O(k^8)$，可在固定项数的和与左右乘法中使用。固定三点 $i,j,\ell$，九层的恒等嵌入记为 $R$，取十层测试映射
$X=L_i-L_\ell,\ Y=L_j-L_\ell$。整数删位算子满足

$$
 \partial L_i=I+L_i\partial-2P_i .
$$

九层上 $P_i$ 的秩为 $\binom{k-1}{8}$，经过八层的矩阵秩至多 $\binom{k}{8}$，于是

$$
 \partial X\simeq\partial Y\simeq0,\quad
 B_iX\simeq B_jY\simeq I,\quad B_iY\simeq B_jX\simeq0 .
$$

例如 $B_iL_i=I-P_i$，而 $B_iL_\ell=L_\ell B_i$ 经过八层。故

$$
 X^\top G_i\simeq A\partial,\quad X^\top G_j\simeq0,\quad
 G_i X\simeq\varepsilon B,\quad G_j X\simeq0 .
$$

对调 $i,j$ 和 $X,Y$ 给出对侧公式。所有 $C_i$ 都只留低秩项。另有 $A_iX\simeq qR+hL_i,\ A_iY\simeq0,\ A_iR\simeq L_i$ 及交换式。把这些式子代入 $C_{ij}$，用 $[X,Y,2R]$ 双侧压缩后除以 $2\lambda$，得

$$
 \begin{pmatrix}
 0&J&A\\
 -J&0&-A\\
 -B&B&0
 \end{pmatrix}
 \quad\bmod\text{秩 }O(k^8),\qquad
 J=-I-3(A+B)+2A\partial\varepsilon B.
$$

在右上交叉项 $J$ 中，常数来自 $q^{11}/(2\lambda)=-1$，线性项来自 $h/2=-3$，二次项来自 $\lambda/(2q^{10})=2$。此处没有模 2 截断。把第一块行加到第二块行，再将第二块列加到第一块列，可见秩为

$$
 \operatorname{rank}[J\quad A]+\operatorname{rank}\binom JB .
$$

若 $u^\top J=u^\top A=0$，则 $u^\top(I+3B)=0$。由于 $B$ 整系数，$\det(I+3B)\equiv1\pmod3$，故 $u=0$。同样 $Jv=Bv=0$ 导致 $(I+3A)v=0$，只能有 $v=0$。两项都满秩。于是 $2s\ge 2M-O(k^8)$。额外低秩改动影响的每个乘积项至少有一个低秩因子，故仍适用渐近结论。

**限制。** 任意逐元素增加偶数可以破坏三项式的结构。上述模 3 可逆性用到了整数矩阵，不能直接用于任意带奇分母的代表。

## 二、哪怕只保留一个二元输出的低秩扰动

对任意 $i\ne j$，令 $b_{ij}$ 为 $G_{\{i,j\}}[10,10]$ 在模 4 下的最小整数代表有理秩。由[匹配定理 (B)](matching.md)取单边得

$$
 s\ge \binom{k-2}{9}-b_{ij}.
$$

因此只要每个充分大的 $k$ 都有一个二元输出的 $b_{ij}=o(M)$，就有 $s\ge M-o(M)$。这直接否决了把[一阶全输出构造](common.md)中的二元十层零块全部提升为整数零的方案。若对某固定 $\eta>0$ 有 $s\le(1-\eta)M$，则**每个**二元输出都必须满足 $b_{ij}\ge(\eta-o(1))M$。

一个能绕过单边检验的例子是 $G_{\{i,j\}}[10,10]=2(L_iB_j+L_jB_i)$。它模 2 为零，却能抵消下一位信号。[匹配定理第四节](matching.md)说明这个消去可以同时覆盖全部不相交匹配。这仍未给出原张量分解。
