# 进一步把三个方向的空、单点和全部双高层条目放进同一份有理对称分解

本页给出第三份提升。这里保留 [fill.md](fill.md) 的完整有理秩检验结论，又得到一项共同分解。使用 [RKF-Extension 的高层构造](../../RKF-Extension/construct/README.md) 和[单点延伸](../../RKF-Extension/construct/extend.md) 中的算子恒等式。本页新增的是三轴对称性、三个高层槽的填写，以及**把八元标签作为低层输入时，与它作为输出时的全部权重合并**。

记 $H=W_{10}\oplus W_9$，$L=\bigoplus_{j=0}^8 W_j$，$E=W_0\oplus W_1$。存在同一份完全对称整数提升 $\widehat{\mathcal T}$ 与一个有理对称三阶张量
$$
 Q=\sum_{j=1}^r \alpha_j v_j^{\otimes3},\qquad
 r=N+\tfrac32M+O(k^{6+\log_2 7}+k^8),
$$
使得 $Q$ 与 $\widehat{\mathcal T}$ 在下列位置**精确相等**，并包含全部排列。

1. 两个槽在 $H$，第三个槽任意。
2. 任一槽在 $E$，另两槽任意。

因此对所有空和单点切片，不仅模四或模八的秩检验全部同时通过，而且在完整输入空间有同一个半宽主项的有理对称分解。还可以在 $H$ 的固定余维 $O(k^8)$ 子空间上只保留 $N+M+\frac12 M+O(k^4)$ 个主项，覆盖全部标签。未覆盖部分在截断空间内至少有两槽的大小在 2 至 8 之间，且第三槽不是空或单点。不能由此推出整张量成本。

## 1. 高层公式和八元标签的微调

沿用 [README.md](README.md) 的尺度、$S_0,J,C_0,\gamma,F,R,d,c$。这一次按地面固定半数点的占用奇偶给九元集染色，大类记 $A$，小类记 $B$。两类大小之差是 $(1-z^2)^{\lfloor k/2\rfloor}(1+z)^{k\bmod 2}$ 的九次系数的绝对值，为 $O(k^4)$。仍任取从小类到大类的单射。置
$$
 a=1-2\gamma,\qquad
 \mathscr D[I]=\sum_{j\in I}[I\setminus j]-2|I|[I].
$$
对 $r=|I|\le8$，取
$$
 \sigma_I=\frac{\gamma}{a}\mathbf1_{r=1},\qquad
 y=(1+\gamma\mathscr D)^{-1}[I]+\sigma_I[\emptyset]
      +\mathbf1_{r=8}\big(a-(1-16\gamma)^{-1}\big)[I].
 \tag{10}
$$
最后一项被四整除，使八元标签在同层的系数**恰为 $a$**。单点则恰有 $y=[i]/a$。其余各层只出现子集，且所有分母奇。

令 $p_s=P_y[s,s]$，$\delta_s=cp_s-\sigma_I$，取 $t=8$。在剪切后的坐标中，使用以下三类列。为避免歧义，$\iota_s=(0,e_s)^\top$，$r_s=(0,Re_s)^\top$，$u_s=(-\gamma\varepsilon C_0e_s,0)^\top$。

| 列 | 对 $I$ 的切片权重 $w_j(I)$ | 三个高槽的三次权重 $\alpha_j$ |
|---|---|---|
| $z_b=(e_b,\partial e_b)^\top$，$b$ 为十元集 | $\gamma D_y[b,b]$ | $\gamma$ |
| $\iota_s+t(u_s-\gamma r_s)$，$s\in A$ | $p_s/t$ | $1/t$ |
| $\iota_s$，$s\in A$ | $\delta_s-p_s/t$ | $c-1/t$ |
| $\iota_s-\gamma r_s/c$，$s\in B$ | $\delta_s$ | $c$ |

所有三次权重均非零。记列为 $v_j^H$。在 $H^{\otimes3}$ 取 $\sum_j\alpha_j(v_j^H)^{\otimes3}$。撤销三次剪切后，这个张量模四仍等于 [fill.md 的式 (9)](fill.md)，因为 $s\in A$ 的差商在一阶提供 $u_s-\gamma r_s$，$s\in B$ 的三次项提供 $-\gamma r_s$，其余二阶项均含 $\gamma^2$。

对两个高槽和 $I\in L$，取表中列的加权外积和，再在九九块补
$$
 \mathcal J_I=
 \gamma F P_y^- F^\top
 -\frac{\gamma\sigma_I}{c}(R\Pi_B+\Pi_B R)
 -\mathbf1_{r\le2}\frac{\gamma^2}{c^2}R\Pi_B(cP_y-\sigma_I I_M)R . \tag{11}
$$
这里 $I_M$ 是单位阵。撤销两次剪切。其余位置先用原值，大于十元的槽统一置零。

**同余。** 对 (10) 略去最后一项时有 $P_y+\gamma N_y-\sigma_I I_M=P_I$。在主文式 (3) 将 $D_I,L_I$ 换成 $D_y,L_y$，九九块换成 $P_y+\gamma(N_y+T_y)-\sigma_I I_M$。$r=0$ 不变，$r=1$ 的 $L,D$ 系数只改四的倍数。$r\ge2$ 时 $y\equiv[I]\bmod2$，且 $r=2$ 时 $T_y=T_I/(1-4\gamma)$，足以使九九误差估值至少三。$r=8$ 的最后一项只增加估值至少二的误差。由此仍满足主文式 (2) 和统一至少两位的要求。

在剪切后的坐标展开表中各项，九层残量中的 $-\gamma(P_yR+RP_y)$ 恰由上下两类的单侧项和 (11) 的第二项合成。第三项校正小类的双侧项，$r\ge3$ 时其估值二已经足够。第一项对应主文的包含计数式 (4)。大类的差商残量为 $t p_s(u_s-\gamma r_s)(u_s-\gamma r_s)^\top$，估值至少五。剪切引入的十九误差为 $\gamma\varepsilon J(\gamma(N_y+T_y)-\sigma_I I_M)$，在空、单点、其余情形分别为零、估值至少三、至少二。十十误差仍如主文，空时用 $JJ^\top=2\Pi_B$。因此所有逐系数精度均足够。最后按主文清分母。

**(11) 的共同成本。** 第一项和含 $\sigma_I$ 的固定矩阵共需 $O(k^8)$ 项。末项只需对空、单点和二元标签合成 $F^\top\Pi_B P_I F$ 再线性换权。对角按八元集直接展开。非对角索引 $W+i,W+j$ 共享七元集 $W$，系数为 $\mathbf1_{W+i+j\in B}\mathbf1_{I\subseteq W+i+j}$。按 $W$ 的奇偶和 $i,j$ 两种颜色分常数类后，$I\setminus W$ 大小至多一时逐 $W$ 或逐 $(W,i)$ 求和，花 $O(k^8)$ 项，扣除 $i=j$ 也同量。大小二时按 $(i,j)$ 求和即 $k\times\binom k7$ 与 $\binom k7\times k$ 矩阵相乘，内维每 $k$ 个分块，用二阶七乘法递归花 $O(k^{6+\log_2 7})$ 项。详见[原分解第 4 节](../../RKF-Extension/construct/README.md)。将这些修正对三轴全部对称放置，有理数上由极化恒等式每个纯张量只增加常数个三次幂。修正仅支撑两个高槽一个低槽，不影响下节的两个低槽。

## 2. 同时交付三种方向的单点

把每个表中列的低层部分固定为
$$
 v_j^L[I]=w_j(I)/\alpha_j .
$$
于是 $\sum_j\alpha_j(v_j^H\oplus v_j^L)^{\otimes3}$ 精确产生全部三高槽及双高槽的主项。现在要估计其在两个低槽的误差。

令 $G:W_8\to W_{10}$ 为包含矩阵。在八层输入上，表中第一类列的低层延伸是 $aG^\top$ 加上一个秩 $O(k^7)$ 矩阵，另外三类则是 $aF^\top$ 的相应列加一个秩 $O(k^7)$ 矩阵。事实上 $r=8$ 时 $\sigma_I=0$，权重比恰是 $D_y$ 或 $P_y$，由 (10) 除了 $a[I]$ 外均经过大小至多七的标签。合成任何一个单点切片时，将这些八层延伸先换成 $aG^\top,aF^\top$，错误矩阵总秩每个单点为 $O(k^7)$，全部单点直接分解也只需 $O(k^8)$。若另一输入大小至多七，逐单点按该输入维数直接校正也只需 $O(k^8)$。

余下算式可逐项核对。令 $P_i^-$ 为八层包含投影，$L_i^-=P_i F-FP_i^-$。以高槽和八层为两个输入，第三槽为单点 $i$。剪切后真实目标为 $(\gamma\varepsilon J L_i^-,L_i^-)^\top$，表内各列配上述八层延伸给出的十层部分为
$$
 \gamma D_iG-\gamma\varepsilon C_0P_i F
 =\gamma\varepsilon J L_i^-+\gamma(G-\varepsilon C_0F)P_i^-,
$$
因为 $D_i G=G P_i^-+\varepsilon L_i^-$。九层部分为
$$
\begin{aligned}
 &\gamma\partial D_iG+cP_i F-\gamma F-\gamma R P_i F+\gamma^2 R\Pi_B F/c\\
 &=L_i^-+(\gamma\partial G+(cI_M-\gamma R)F)P_i^-
       -\gamma F+\gamma^2 R\Pi_B F/c .
\end{aligned}
$$
用到 $\partial\varepsilon=dI_M+R$。误差只是固定矩阵和固定矩阵乘 $P_i^-$，全部 $i$ 合计成本 $O(k^8)$。

八层对八层主项是 $a\gamma G^\top D_iG+a F^\top(cP_i-\gamma I_M)F$。对 $V=F,G$，$V^\top P_i^{\rm row}V$ 在 $(S,T)$ 处计数包含 $S\cup T\cup\{i\}$ 的指定大小集合数。因此可写成 $K_0+P_i^- K_1+K_1 P_i^--P_i^-K_1P_i^-$，两个固定矩阵由 $|S\cup T|$ 给出。前三项按八层行列展开，末项逐 $i$ 只需 $\binom{k-1}7$ 项。真实八层对八层切片在对角上，也只需 $O(k^8)$ 项。空标签剩下的任一低层行列整体按维数直接校正。

以上给出了一个指定位置为单点或空的全部必要残差，成本 $O(k^8)$。若多个槽都在 $E$，按恰有几个槽在 $E$ 分组，先用坐标投影限制其余槽在 $E$ 内或外，再对相应排列取平均即可避免重复。残差至少有两个低槽，故不会改动已完成的高层条件。对称化后再由有理极化写成常数倍数量的三次幂。撤销剪切和缩放并清分母，即得到所称共同分解。

## 3. 适用边界

因为 $F^\top$ 的核消去全部 $R$ 修正和 (11)，主文固定压缩和全部高精度秩界仍然成立，计入染色两类大小差 $O(k^4)$ 即可。以上是对固定提升的共同有理对称秩一分解。

**再选择一次提升可令单点扩张同时对角化。** 在清分母前，将 $Q$ 中每个为零的 $v_j[\emptyset]$ 改成 $2^D$。只有至少一槽为空的条目会改变。对每个固定 $k$，所有分母有限，取足够大 $D$ 即能保证改变后的这些条目与原值之差被 $2^{64}$ 整除。将提升对应位置同步换成新值，再统一清奇分母。空切片 $B_0$ 仍可逆，因为除以各行的 $q^{|S|}$ 后为模二单位阵。若 $B_i=V\Lambda_i V^\top$，则 $X=V\Lambda_0, Y=V^\top B_0^{-1}$ 满足 $XY=I_n$，且
$$
 B_i B_0^{-1}=X(\Lambda_0^{-1}\Lambda_i)Y .
$$
以 $Y$ 的列和 $\ker X$ 的一组基换基，这就是共同对角矩阵的左上压缩，扩张额外维数为 $M/2+o(M)$。这一变式只对空、单点断言完整共同对角化。对所有标签的任意三切片仍可只删去 $L$，由 $Q$ 给出 $M+o(M)$ 的 Schur 秩界。

本页没有交付任一槽为二元且另两槽至少有一个低层时的全部条目。尤其原先关于固定主项不能延伸到一颗二元星的障碍需要单独处理。
