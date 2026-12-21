# 用三角形覆盖和两个方向的秩改进下界

沿用[九次阶证明](../RKF-Math-1217/ninth.md)的双读者、32 位和逐系数同余模型。令 $k\ge 11$，$n=\sum_{j=0}^{10}\binom{k}{j}$，$s=r-n$。下文对允许加宽和无保护位两种模型都成立。取任意 $3\le t\le k$，则

$$
\boxed{\displaystyle
 s\ge \left\lceil
 \frac{\sum_{j=3}^{11}\binom{t}{j}\binom{k-t}{11-j}}{2\binom{t}{2}}
 \right\rceil .}
\tag{1}
$$

越界的二项式系数取零。取 $t/k\to4/25$ 得

$$
\liminf_{k\to\infty}\frac{s}{\binom{k}{9}}
 \ \ge\ \frac{3756419290258}{41961669921875}
 \ >\ 0.08952.
$$

这里给出下界，尚未证明该比值的极限存在。

## 最简单的三角形覆盖

以所有十一元集为基。在 $\mathbb F_2$ 上用 $D_{ij}$ 表示投影到同时含 $i,j$ 的集合。下文会构造每个坐标对应的矩阵 $E_i$，并证明

$$
H_{ij}=D_{ij}(I+E_i+E_j),\qquad
H'_{ij}=(I+E_i+E_j)D_{ij},\qquad
\operatorname{rank} H_{ij}+\operatorname{rank} H'_{ij}\le 4s .
\tag{2}
$$

先只用旧证明中的 $\operatorname{rank}H_{ij}\le4s$。在 $k$ 个坐标上画任意有边的简单图 $G$。记 $\nu(G)$ 为含有图中某个三角形的十一元集个数。对每个这样的集合 $S$，任选其中一个三角形，记三点为 $i,j,\ell$。取 $H_{ij},H_{j\ell},H_{\ell i}$ 的第 $S$ 行相加，单位阵该行出现三次，每个误差行出现两次，所以恰得单位阵的第 $S$ 行。每个边矩阵只做行投影，保留选中该边的行。将投影后的矩阵相加得到秩为 $\nu(G)$ 的对角阵。因此

$$
\nu(G)\le 4s\,|E(G)|.
$$

例如把坐标均分成五组，组大小相差至多一，每组内部连成完全图。每个十一元集至少有三个点在同组，故 $\nu(G)=\binom{k}{11}$。边数渐近为 $\binom{k}{2}/5$，单用旧秩界就把渐近常数从 $1/220$ 提高到 $1/44$。

现在对 $H'_{ij}$ 只做列投影，用同样的三角形得到第二份对角阵。由式 (2)，

$$
 2\nu(G)\le\sum_{\{i,j\}\in E(G)}
 \big(\operatorname{rank} H_{ij}+\operatorname{rank} H'_{ij}\big)
 \le 4s\,|E(G)|.
\tag{3}
$$

只把 $t$ 个点连成完全图，其余点孤立。此时含三角形等价于至少选中三个完全图中的点。式 (3) 给出式 (1)。若 $t/k\to\alpha\in(0,1)$，则

$$
\liminf_{k\to\infty}\frac{s}{\binom{k}{9}}\ \ge\
 \frac{\sum_{j=3}^{11}\binom{11}{j}\alpha^j(1-\alpha)^{11-j}}
 {110\alpha^2}.
$$

这里用到了 $\binom{k}{11}/\binom{k}{9}=(k-9)(k-10)/110$。取 $\alpha=4/25$ 即得开头的常数。

## 两个方向共用一次秩分解

令 $\lambda=2^{32},\ q=-8,\ h=-6$。沿用九次阶证明中的空切片 $D$、单点切片 $M_i=DA_i=A_i^\top D$ 和扰动 $D'=D+\lambda F,\ M'_i=M_i+\lambda G_i$。右移前的秩一分解除以统一移位因子后得到有理秩至多 $r$ 的整数提升。左右只保留大小不超过 10 的子集，$D_{SS}=q^{|S|}$。因此 $D'$ 可逆，逆元条目的 2 进赋值至少为 $-30$。

记 $C_{ij}=M'_i (D')^{-1}M'_j-M'_j (D')^{-1}M'_i$。有理秩至多 $2s$，由三切片反对称分块矩阵取 Schur 补得到。对奇分母有理数环上的同余，有

$$
 M'_i (D')^{-1}M'_j
 \equiv A_i^\top D A_j+
 \lambda(G_i A_j+A_i^\top G_j-A_i^\top F A_j)
 \pmod{4\lambda}.
\tag{4}
$$

余项赋值至少为 $64-30=34$。全程不假定 $F,G_i,G_j$ 对称。

对固定的 $i\ne j$，令 $P,Q,R$ 的列由避开 $i,j$ 的九元集 $U$ 标号，分别为 $e_{U\cup\{i\}}, e_{U\cup\{j\}}, e_U$。令 $Z$ 的列为避开 $i,j$ 的十元集基向量。设

$$
 X=P+2R,\qquad Y=Q+2R,\qquad B=[X\ \ Y\ \ Z].
$$

模 4 时，$A_iX=A_jY=0$，$A_jX=2Q$，$A_iY=2P$，$A_iZ=A_jZ=0$。故式 (4) 中压缩到 $B$ 的一阶差都被 $2\lambda$ 整除，$F$ 项都被 $4\lambda$ 整除。常数差在 $X,Y$ 和 $Y,X$ 两块分别为 $q^{11}I,-q^{11}I$，其余为零。这也可从精确等式 $A_iX=qR-4P,\ A_jY=qR-4Q$ 直接计算。因此可以对**整张压缩矩阵**作如下约化，

$$
 N=\left(\frac{B^\top C_{ij} B}{2\lambda}\right)\bmod 2,\qquad
 t_0=\operatorname{rank}_{\mathbb F_2} N\le 2s .
$$

有理矩阵缩放不改秩，奇分母矩阵模 2 后秩不增，后者可用子式验证。

用 $X,Y,Z$ 标记 $N$ 的分块，并用横线表示逐项模 2。式 (4) 给出

$$
\begin{aligned}
 N_{XY}=N_{YX}&=K=I+Q^\top\bar G_iQ+P^\top\bar G_jP,\\
 N_{XZ}&=Q^\top\bar G_i Z, &N_{YZ}&=P^\top\bar G_j Z,\\
 N_{ZX}&=Z^\top\bar G_i Q, &N_{ZY}&=Z^\top\bar G_j P .
\end{aligned}
\tag{5}
$$

其中 $X^\top C_{ij}Y$ 的一阶差是 $-2\lambda(Q^\top G_iQ+P^\top G_jP)$ 模 $4\lambda$，换向后为同一表达式去掉负号。两者约化后是**同一个 $K$**，未转置扰动矩阵。$Y^\top C_{ij}Z$ 的一阶差为 $2\lambda P^\top G_jZ$，与 $P^\top C_{ij}Z$ 的 $\lambda hP^\top G_jZ$ 模 $4\lambda$ 相同。列方向另算，未借助行方向的对称性。

令 $B_i$ 把含 $i$ 的十一元集删去 $i$，其余映零，定义 $E_i=B_i^\top\bar G_i B_i$。将十一元集按双含、仅含 $i$、仅含 $j$、都不含排序。去掉 $H_{ij}$ 的零行和 $H'_{ij}$ 的零列后，式 (5) 给出

$$
 H_{ij}\ \leadsto\ [K\ \ N_{XZ}\ \ N_{YZ}\ \ 0],\qquad
 H'_{ij}\ \leadsto\
 \begin{pmatrix}K\\N_{ZX}\\N_{ZY}\\0\end{pmatrix}.
$$

在 $\mathbb F_2$ 上取 $N=ST$ 的秩分解，中间维数为 $t_0$。按块行分 $S_X,S_Y,S_Z$，按块列分 $T_X,T_Y,T_Z$。由式 (5)，

$$
 [S_X\ \ S_Y]\begin{pmatrix}T_Y\\ T_X\end{pmatrix}
 =K+K=0 .
$$

$H_{ij}$ 的非零候选行块的列空间包含在 $[S_X\ \ S_Y]$ 的列空间中。类似地，$H'_{ij}$ 的非零候选列块的行空间包含在 $\binom{T_Y}{T_X}$ 的行空间中。因此两秩之和至多为中间空间的维数 $2t_0\le4s$，即式 (2)。
