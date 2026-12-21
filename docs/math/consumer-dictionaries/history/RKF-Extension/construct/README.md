# 两个输入都取九、十层时，全部输出的额外主系数是 1/2

设 $q=-8,\ h=-6,\ \gamma=q/h^2=-2/9,\ \lambda=2^{32}$，记 $N=\binom{k}{10},M=\binom{k}{9}$，$m=N+M$。在原问题的幺模基中，两输入只保留 $H=W_{10}\oplus W_9$，输出任意。记该任务的最小乘积数为 $r_H$。本节不对 $H\times H$ 以外的条目施加条件。

**定理。** 对纯字和允许任意统一精确加宽的两种成本，均有

$$
 r_H\le N+\tfrac32 M+O(k^{6+\log_2 7}+k^8),
 \qquad \lim_{k\to\infty}\frac{r_H-m}{M}=\frac12 .
$$

构造给出一个调整过的合法提升。可以取空输出作基，得到在 $\mathbb Q$ 上同时对角化的精确扩张，额外维数为 $M/2+o(M)$。没有固定原有理反例的辅助因子。这里全部输出都保留，但两个输入同时受限。没有得到原问题 $r_*$ 的新上界，也没有使三个方向的构造相容。

**另一方向也能闭合。** [延伸与一颗星的障碍](extend.md)将同一组主乘积补到两个完整输入，交付空输出和全部单点，成本 $n+M/2+O(k^8)$。再指定 $o(k)$ 个任意输出组合，额外主系数仍为 $1/2$。若坚持固定这批主乘积的一侧因子和输出权重，一颗完整二元星就迫使额外成本主系数回到至少 1。

## 1. 缩放和输出换权

以下所有矩阵是切片族，对输出标签线性。对 $r=|I|\le4$，暂将每个 $(S,T,I)$ 条目除以
$\gamma^9 h^{|S|+|T|+r}$，在 $\mathbb Q$ 上计算。最终对三个轴分别乘回标量及对角权重。缩放后每个方块所需的二进精度为

$$
\begin{array}{c|ccc}
 &10,10&10,9\ \text{及反向}&9,9\\\hline
\text{误差赋值至少}&3-r&4-r&5-r
\end{array}
\tag{1}
$$

用 $\varepsilon:W_9\to W_{10}$ 表示全添位，$\partial=\varepsilon^\top$，$F:W_8\to W_9$ 也为全添位，$R=FF^\top$。$D_I,P_I,P_I^-$ 分别表示十、九、八层的包含 $I$ 投影，$L_I=D_I\varepsilon-\varepsilon P_I$。在九层令 $N_I[S,S]=\mathbf1_{|I\setminus S|=1}-r\mathbf1_{I\subseteq S}$。令 $T_I$ 从 $S$ 交换一个已占和一个未占坐标，只有这两点均在 $I$ 且 $I$ 其余点都在共同八元集内时系数为 1。置 $d=k-18,\ c=1-\gamma d$，$c$ 为奇单位。

缩放后的目标在 (1) 精度内为

$$
 \begin{pmatrix}\gamma D_I&\gamma L_I\\
 \gamma L_I^\top&P_I+\gamma T_I\end{pmatrix}.
\tag{2}
$$

确实，非零原条目中每个坐标至少出现两次。若并集大小为 $a$，缩放后系数恰为 $\gamma^{a-9}$。十十块的非对角至少需要 $r\ge2,a\ge11$，十九块除了包含关系外至少需要 $r\ge3,a\ge11$，九九块换两位以上至少需要 $r\ge4,a\ge11$。均在精度之外。$r\ge5$ 的全部输出在本限制上为零模 $\lambda$，直接给零权重。

在标签空间定义线性算子
$$
 \mathcal D[I]=\sum_{i\in I}[I\setminus\{i\}]-2r[I].
$$
于是 $P_{\mathcal D[I]}=N_I$。实际构造采用
$$
 y=y(I)=(1+\gamma\mathcal D)^{-1}[I]+\sigma_I[\varnothing],\qquad
 \sigma_I=\frac{\gamma}{1-2\gamma}\mathbf1_{r=1}.
 \tag{3}
$$
只涉及 $I$ 的子集，对角系数为 $1/(1-2r\gamma)$，全是奇分母。专门补的空标签用于下一节十九块的精度。写 $Z_I=\gamma(N_y+T_y)-\sigma_I\mathrm{Id}$，则 $P_y+Z_I=P_I+\gamma T_y$。式 (2) 可以替换成

$$
 \mathcal H_y=\begin{pmatrix}\gamma D_y&\gamma L_y\\
 \gamma L_y^\top&P_y+Z_I\end{pmatrix}.
 \tag{4}
$$

当 $r=0$ 不变。$r=1$ 时 $y=[I]/(1-2\gamma)$，$D_y-D_I$ 被 4 整除，$L_y-L_I$ 被 4 整除，$T_y=0$。$r\ge2$ 时 $y\equiv[I]\pmod2$，足以处理十十和十九块以及 $r\ge3$ 的九九块。$r=2$ 时 $T_y=T_I/(1-4\gamma)$，故仍满足 (1)。

## 2. 两次剪切，把误差写成两项单侧和一项八层对角阵

九元集分成两类 $A,B$，$|A|\ge |B|$。将 $[k]$ 中的前 $\lfloor k/2\rfloor$ 点染色，按集合中染色点数的奇偶分成两类，大者作为 $A$。两类之差是 $(1-z^2)^{\lfloor k/2\rfloor}(1+z)^{k\bmod2}$ 的九次系数的绝对值，至多 $O(k^4)$。将 $B$ 单射配给 $A$，相应矩阵为 $U:\mathbb Q^B\to\mathbb Q^A$。在九层按 $A,B$ 排序，定义

$$
 J=\begin{pmatrix}0&0\\-U^\top&I\end{pmatrix},
 \qquad K=\begin{pmatrix}0&U\\0&I\end{pmatrix},
 \qquad
 C=\begin{pmatrix}I&0\\U^\top&0\end{pmatrix}=I-J,\quad
 E=\begin{pmatrix}I&-U\\0&0\end{pmatrix}=I-K .
$$

有 $JK=0$，$C$ 仅有 $A$ 列、$E$ 仅有 $A$ 行。定义
$$
 S=\begin{pmatrix}I&\gamma\varepsilon J\\0&I\end{pmatrix},\qquad
 T=\begin{pmatrix}I&0\\\gamma K\partial&I\end{pmatrix}.
$$

有精确计数恒等式
$$
 \partial D_y\varepsilon
 =dP_y+N_y+T_y+P_y R+R P_y-FP_y^-F^\top .
 \tag{5}
$$
逐个基标签 $I$ 检查。对不同九元集，只有相差一位才有贡献。此时左侧是并集含标签的指示数，右侧最后三项为两端包含标签的容斥和，缺少的正好是两交换点都要用到的 $T_I$。对角线上左侧为 $(k-9)P_I+\mathbf1_{\text{恰缺一点}}$，右侧最后三项是 $(9+r)P_I$，所以也相同。再对 $y$ 线性延拓。

从 $S\mathcal H_y T$ 中减去
$$
 \gamma\binom I\partial D_y (I\ \ \varepsilon).
 \tag{6}
$$

由 (5) 得到要实现的余量

$$
 \mathcal W_I=
 \begin{pmatrix}
 0&-\gamma\varepsilon CP_y\\
 -\gamma P_y E\partial&
 cP_y-\sigma_I\mathrm{Id}-\gamma(P_y R+R P_y)+\gamma FP_y^-F^\top
 \end{pmatrix}.
 \tag{7}
$$

这里按照 (1) 舍去三块误差。九九块完全精确。十九和九十误差恰为 $\gamma\varepsilon JZ_I,\gamma Z_I K\partial$。$r=0$ 时 $Z_I=0$，$r=1$ 时 $Z_I=-2\gamma P_y$，$r\ge2$ 时 $Z_I$ 被 2 整除，故都够精度。十十块误差有因子 $\gamma^2$，$r=0$ 时还因 $L_\varnothing=0$ 和 $JK=0$ 完全消失。最后用 $S^{-1},T^{-1}$ 回去时，低层向高层每走一步另乘 $\gamma$，不会破坏精度。

## 3. 每对三个乘积并同时吸收两项单侧误差

式 (6) 只需 $N$ 个乘积。令 $p_s=P_y[s,s]$，$\delta_s=cp_s-\sigma_I$，把九层基向量 $e_s$ 补零嵌入 $H$ 得 $x_s$。下式底部的 $R$ 也按九层嵌入。

对每个 $s\in A$，取
$$
 u_s=\binom{-\gamma\varepsilon C e_s}{-\gamma R e_s},
 \qquad v_s^\top=(-\gamma e_s^\top E\partial\ \ -\gamma e_s^\top R).
$$
需合成
$\delta_s x_s x_s^\top+p_s(u_s x_s^\top+x_s v_s^\top)$。
令 $t=8$，实际取两项
$$
 \frac{p_s}{t}(x_s+t u_s)(x_s^\top+t v_s^\top)
 +(\delta_s-p_s/t)x_s x_s^\top .
 \tag{8}
$$
差为 $t p_s u_s v_s^\top$，赋值至少 5，三块精度均够。这里已经选定有限有理数，没有用交换矩阵的可对角化猜想，也没有把极限退化当成精确等式。

对每个 $s\in B$，只取一项
$$
 \delta_s (x_s-\gamma R e_s/c)(x_s^\top-\gamma e_s^\top R/c).
 \tag{9}
$$
一共 $2|A|+|B|=\tfrac32M+O(k^4)$ 项。展开 (8)、(9)，十九和九十的主项已全部交付，九九的两个单侧项 $-\gamma(P_yR+RP_y)$ 也已同时交付。记 $\Pi$ 为 $B$ 的坐标投影，还需在九九块加上

$$
 \gamma F P_y^- F^\top
 -\frac{\gamma\sigma_I}{c}(R\Pi+\Pi R)
 -\frac{\gamma^2}{c^2} R\Pi(cP_y-\sigma_I\mathrm{Id})R .
 \tag{10}
$$

第一项为八层对角族的左右乘，成本 $\binom{k}{8}$。所有带 $\sigma_I$ 的项共用一个输出权重，各自矩阵秩至多 $\binom{k}{8}$，直接从 $R=FF^\top$ 分解即可。最后仅余 $-(\gamma^2/c)R\Pi P_y R$。$r\ge3$ 时已满足 (1)，可不做。$0\le r\le2$ 时需要同时处理
$$
 F^\top\Pi P_y F,
 \tag{11}
$$
两端还乘固定的 $F,F^\top$。由 (3)，只需处理空、一元和二元原标签，输出端再线性组合。

## 4. 八层双侧项的非对角部分

式 (11) 换回基标签 $[I]$ 后，所有对角元只需 $\binom{k}{8}$ 项。不同八元集对应的非零项必有形式 $W+a,W+b$，其中 $|W|=7$，$a,b\notin W$，$a\ne b$。其值为

$$
 \mathbf1_{W+a+b\in B}\ \mathbf1_{I\subseteq W+a+b}.
 \tag{12}
$$

按 $W$ 的染色奇偶和 $a,b$ 各自颜色分成常数种情形，在保留的情形里第一因子恒为 1。第二因子分四类。

* 若 $I\subseteq W$，每个 $W$ 只需一个行和乘一个列和。
* 若 $I\setminus W=\{a\}$，固定 $W,a$ 后只需一项。$I\setminus W=\{b\}$ 时同理。三类总数均为 $O(k^8)$ 以内，排除 $a=b$ 也可直接扣除至多 $O(k^8)$ 项。
* 若 $I\setminus W=\{a,b\}$，必有 $I=\{a,b\}$。把左输入重排为 $X_{a,W}$、右输入重排为 $Y_{W,b}$，不合法的颜色或 $a,b\in W$ 的相应位置填零。普通矩阵积的 $(a,b)$ 元正好给出对 $W$ 的求和。去掉对角、把两方向合给同一无序标签即可。

矩阵积的尺寸为 $k\times\binom k7$ 乘 $\binom k7\times k$。将内维每 $k$ 个一组，补齐至二次幂，用二阶七乘法递归，成本
$O(k^6 k^{\log_2 7})=O(k^{6+\log_2 7})=o(M)$。所有投影、结构性补零、两侧乘 $F$ 和输出换权均为线性操作。

## 5. 提升、对角化与下界

构造中除 (8) 的 $1/8$ 外全部系数都是奇分母数，统一的 $\gamma^9$ 可以吸收 $1/8$。式 (1) 已保证每个最终条目的误差都被 $\lambda$ 整除。先撤销剪切，再乘回三个轴的标量，把每一个秩一因子逐项按模 $\lambda$ 取整数代表，即得纯字算法。若希望明确一份**整数提升的精确有理分解**，也可以统一乘一个清除所有奇分母、且模 $\lambda$ 为 1 的整数。

若某项的空权重为零，在选整数代表后可把它改为 $\lambda$。去掉零因子，空切片仍然同余于 $\operatorname{diag}(q^{10}I,q^9 I)$，在 $\mathbb Q$ 上可逆。将所有空权重吸收后，右乘该切片的逆，得到 $X\Lambda_I Y$，$XY=I_m$，$\Lambda_\varnothing=I$。以 $Y$ 的列和 $\ker X$ 的一组基拼成 $Q$，则 $Q^{-1}\Lambda_I Q$ 的左上块正好是 $X\Lambda_I Y$。这给出了所有标签在同一基下的精确对角化扩张。

下界可直接复用[两组标记证明](../../RKF-Limit/stronger.md)，将基维数替换为 $m$。具体地，空切片和单点算子先限制在 $H$，仍有逆元赋值至少 $-30$ 的估计。近对角步骤只在十层测试，单点在十层输入上不会落到八层。标记步骤用的向量是避开全部标记的九元集乘 2、添一枚标记的十元集及避开标记的十元集的线性组合。每个被测标记的算子作用于这些九元集都只添位，因而常数项和所有一阶误差的压缩式完全不变。该文式 (7) 逐字适用于 $s=r_H-m$，给出下极限至少 $1/2$。

**范围。** 该定理闭合的是单一输出方向、两个输入仅取九十层的限制。对未限制的张量，不能因为缺少的输入坐标只有 $O(k^8)$ 个就把补齐成本计为 $O(k^8)$。例如九层到八层和单点输出的联合张量在九层方向已有满展平秩。原零块提升、仅重填其零块、同时改变单点与低层提升是不同问题。

## 6. 精确核验

[verify.py](verify.py) 使用 NumPy 的无符号八位运算，对八倍缩放后切片直接按模 256 核对，右边独立从三个集合中每点的出现次数生成。它实际合成 (6)、(8)、(9)、(10)，在 $r\ge3$ 省略允许省掉的双侧项，然后撤销两次剪切。$k=10,11$ 遍历 $0\le r\le4$ 的所有标签，$k=12$ 测试 25 个标签，三组合计 4,539,678 个条目。另在 $k=11,12$ 以固定随机整数输入验证八层双侧项的四类拆分和两种颜色，使用普通矩阵积检查重排。七乘法递归的复杂度、一般证明和基变换后的对角化没有由该检查器形式化。

[verify_extend.py](verify_extend.py) 用 SymPy 有理数从扩展后的主项直接乘出所有单点的八层新增列和行，验证两种方向的差额公式和星形换权。在 $k=10,11$ 分别做 20、22 组精确矩阵测试。可在本目录运行 `python -I -B -Werror verify.py` 和 `python -I -B -Werror verify_extend.py`。
