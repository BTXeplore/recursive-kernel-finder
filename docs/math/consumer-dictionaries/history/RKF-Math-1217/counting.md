# 共享乘积数的两个下界

沿用 PR 33 的 SHARED.md 中的双读者 $(1,3),(3,1)$，做 $k\ge11$ 次张量积。输出为 32 位，容许分子加宽后精确右移。记最少共享乘积数为 $r$，令 $n=\sum_{d=0}^{10}\binom{k}{d}$。下面给出一个尚未形式化的证明。

$$
\boxed{\displaystyle r\ \ge\ n+\max\left\{
  \binom{k-4}{7},\quad
  \left\lceil\frac{9\binom{k-2}{9}}{k+16}\right\rceil
  \right\}.}
$$

例如 $k=12$ 得到 $4083+8=4091$，$k=64$ 得到 $184144458889+2282241518=186426700407$。这两个例子的上界仍可取 $2^k$。

## 从共享乘积到切片

令 $\lambda=2^{32}$，$q=-8$，$h=-6$。一次张量按三个输入输出比特的异或为 0 或 1 分别取 1 或 3。统一分子移位量 $d$ 后，将 $r$ 个秩一张量的和除以 $2^d$，逐系数同余保证得到与目标模 $\lambda$ 同余的整数张量，有理秩至多 $r$。每条轴的每一位代入整数基 $e_0,e_1-3e_0$，一次张量按三个比特的和依次取 $1,0,q,qh$。

左右两轴都只保留大小至多 10 的子集。未扰动的空输出切片为 $D_{S,S}=q^{|S|}$，其余位置为零。记输出子集 $a$ 的切片为 $M_a=DA_a=A_a^\top D$。单点记作 $i$，集合并入单点用 $Si$ 表示。完整空间上的算子为

$$
A_i e_S=\begin{cases}
e_{Si} & i\notin S,\\
q e_{S\setminus\{i\}}+h e_S & i\in S.
\end{cases}
$$

一般的 $A_a$ 先在完整空间上乘遍 $i\in a$ 的这些算子，再截取行列。这样每个 $A_a$ 的条目都是整数。

把扰动后切片的共用秩一分解写成 $r$ 项。将各项的左右向量清分母变为整数，把比例因子移入输出权重。若某项在空切片上的权重为 0，将该权重改为 $\lambda$。改动后的空切片 $D''=D+\lambda F$ 仍满足整数同余，其余切片 $M'_a=M_a+\lambda G_a$ 保持不变。这里 $F,G_a$ 无须对称。

在奇分母有理数环 $R=\mathbb Z_{(2)}$ 中，$\lambda D^{-1}F$ 的条目都被 4 整除。于是 $D''=D(I+\lambda D^{-1}F)$ 在有理数域可逆，逆矩阵的条目赋值至少为 $-30$。定义

$$
C_{ab}=M'_a (D'')^{-1}M'_b-M'_b (D'')^{-1}M'_a.
$$

代入 $M'_a=A_a^\top D''+\lambda(G_a-A_a^\top F)$ 和 $M'_b=D''A_b+\lambda(G_b-FA_b)$ 得

$$
M'_a(D'')^{-1}M'_b
\equiv A_a^\top D A_b+
\lambda(G_a A_b+A_a^\top G_b-A_a^\top F A_b)
\pmod {4\lambda}.
\tag{1}
$$

余项为 $\lambda^2(G_a-A_a^\top F)(D'')^{-1}(G_b-FA_b)$，条目赋值至少为 $64-30=34$。

## 共同的行空间和列空间

把非零的空切片权重吸入左向量，令 $D''=UV^\top$，$M'_a=U\Delta_a V^\top$，其中 $U,V$ 有 $r$ 列，$\Delta_a$ 对角。令 $s=r-n$。因 $D''$ 可逆，$V^\top (D'')^{-1}U$ 是秩 $n$ 的投影，故 $P=I_r-V^\top (D'')^{-1}U$ 秩为 $s$。对角阵彼此交换，因而

$$
C_{ab}=U\Delta_b P\Delta_a V^\top-U\Delta_a P\Delta_b V^\top.
\tag{2}
$$

特别地，$\operatorname{rank}_{\mathbb Q}C_{ab}\le 2s$。对任意固定索引表 $W$，令 $L_a$ 为 $P\Delta_a V^\top$ 限制到列 $W$ 后的有理行空间，$K_a$ 为 $U\Delta_a P$ 限制到行 $W$ 后的有理列空间。它们维数都至多 $s$。于是 $C_{ab}[\cdot,W]$ 的行落在 $L_a+L_b$，$C_{ab}[W,\cdot]$ 的列落在 $K_a+K_b$。

## 二元输出切片

固定不交的两个二元集 $I,J$。对剩余 $k-4$ 个位置中的每个七元集 $B$，取 $X_B=B\cup I,\ Y_B=B\cup J$。有 $A_J e_{X_B}=A_I e_{Y_B}=0$，因为新集合大小为 11。若 $I=\{u,v\}$，则

$$
 A_I e_{X_B}=q^2e_B+qh(e_{Bu}+e_{Bv})+h^2e_{X_B}
 \equiv 0 \pmod4.
$$

$A_J e_{Y_B}$ 同理。因此式 (1) 的一阶项在 $W=(X,Y)$ 上全消失。交叉内积只可能在共同的 $e_B$ 上非零，故

$$
 C_{IJ}[W,W]\equiv q^{11}
 \begin{pmatrix}0&\mathrm{Id}\\-\mathrm{Id}&0\end{pmatrix}
 \pmod {4\lambda}.
$$

因为 $q^{11}=-2\lambda$，除以 $2\lambda$ 再模 2 得可逆矩阵。有理秩至少为 $2\binom{k-4}{7}$。由式 (2) 得 $s\ge\binom{k-4}{7}$。

## 单点输出的局部等式

固定互异的 $i,j$。对其余 $k-2$ 个位置中的每个九元集 $B$，取 $X_B=Bi,\ Y_B=Bj$。令 $m=\binom{k-2}{9}$，$W=(X,Y)$，对 $x\in W$ 令 $a_x$ 为其中唯一的 $i$ 或 $j$。记 $B_x=x\setminus\{a_x\}$。

取 $x,y\in W$。模 4 有 $A_{a_x}e_x\equiv h e_x$，另一个单点算子作用在 $e_x$ 上为零。式 (1) 的常数差同类为零，交叉时为 $\pm q^{11}\mathbf1_{B_x=B_y}$。差的一阶项中两个偶因子使 $F$ 项消失，留下 $\lambda h(G_{a_x}[x,y]-G_{a_y}[x,y])$ 模 $4\lambda$。取 $R$ 中的矩阵 $C_{ij}[W,W]/(2\lambda)$ 并逐项模 2，记结果为 $E$。在 $\mathbb F_2$ 上得到

$$
\begin{pmatrix}0&\mathrm{Id}_m\\\mathrm{Id}_m&0\end{pmatrix}
= E+H+J,\qquad H_{xy}=G_{a_x}[x,y]\bmod2,\quad
J_{xy}=G_{a_y}[x,y]\bmod2 .
\tag{3}
$$

对**任意** $\ell\in B_x$，令 $p=x\setminus\{\ell\}$。则 $A_\ell e_p=e_x$，$A_{a_x}e_p\equiv0\bmod2$。两个算子在 $e_y$ 上都给出偶向量。常数差严格为零，因为未截取的单点算子彼此交换，且从大小 9 的 $p$ 出发一步不会越界。由式 (1)，

$$
 H_{x,\cdot}=\frac{C_{a_x,\ell}[p,W]}{\lambda}\bmod2,\qquad
 J_{\cdot,x}=\frac{C_{a_x,\ell}[W,p]}{\lambda}\bmod2 .
\tag{4}
$$

这里分别计算两个方向，模 2 后符号相同。

**先看固定一个 $\ell$ 的简证。** 在式 (3) 中只取行 $x=Bi$ 和列 $y=B'j$，要求 $B,B'$ 都含 $\ell$。由式 (4)，左边单位阵是三个有理矩阵分别约化后之和，每个矩阵都来自一个交换子子块的缩放。由式 (2) 每块有理秩至多 $2s$，模 2 约化不会增加秩，所以 $6s\ge\binom{k-3}{8}$。

## 同时利用每行的九个坐标

对 $\mathbb Q^N$ 的子空间 $L$，记 $\bar L$ 为饱和格 $L\cap R^N$ 在 $\mathbb F_2^N$ 中的像。它的维数恰为 $\dim_{\mathbb Q} L$。事实上，可把任一非零向量缩放到所有坐标都在 $R$ 且有一个坐标为单位，再归一到该坐标为 1。把这一坐标清零后在余下子空间递归，所得基向量生成整个饱和格，模 2 后仍有各自的主元。这个构造也说明包含关系在约化下保持。因此 $L\subseteq L'$ 时，约化后维数之差仍为 $\dim L'-\dim L$。以下始终先求有理空间的和再约化。

令 $L_0=L_i+L_j$。式 (2) 保证 $E$ 的每一行属于 $\bar L_0$。由式 (4)，$H$ 的第 $x$ 行同时属于所有 $\overline{L_0+L_\ell}$，其中 $\ell\in B_x$。每个 $\overline{L_0+L_\ell}/\bar L_0$ 的维数至多 $s$。

在 $\mathbb F_2^{2m}/\bar L_0$ 中，从 $H$ 的行像选出一组基，共 $t$ 行。对每个固定的 $\ell$，入选行中至多 $s$ 行满足 $\ell\in B_x$，否则它们在上述至多 $s$ 维的商空间内线性相关。每个入选行恰被九个坐标计数，故 $9t\le(k-2)s$。因此

$$
\operatorname{rank}(E+H)\le \dim \bar L_0+t
\le 2s+(k-2)s/9.
$$

对 $J$ 的列用 $K_0=K_i+K_j$ 及 $K_\ell$ 重复同一计数，得 $\operatorname{rank} J\le 2s+(k-2)s/9$。式 (3) 左边秩为 $2m$，所以

$$
2m\le 2\left(2+\frac{k-2}{9}\right)s,\qquad
s\ge\left\lceil\frac{9m}{k+16}\right\rceil.
$$

[标准库检查器](verify_gap.py) 可用 `python -B -S verify_gap.py` 重放。它逐个检查所有交集大小、两个方向及可选坐标对应的局部符号等式，也计算给定 $k$ 的数值。共同因子分解、饱和格与维数计数由上面的证明承担。
