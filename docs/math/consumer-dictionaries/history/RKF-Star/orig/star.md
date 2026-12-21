# 自由重选主项后，一整颗二元星与全部单点可同时半宽交付

## 1. 问题与答案

在幺模子集基下，局部张量依次为 $1,0,-8,48$。若某点恰出现一次则条目为零，其余条目为
$$
 \mathcal T(S,T,I)=(-8)^{|S\cup T\cup I|}(-6)^{|S\cap T\cap I|}.
$$
模数为 $2^{32}$。记 $N=\binom k{10}, M=\binom k9, h=\binom k8,\ n=\sum_{d=0}^{10}\binom kd$。固定任意星心 $j$，要求交付的标签族是
$$
 \mathcal A_j=\{\varnothing\}\cup\{\{i\}:i\in[k]\}
                     \cup\{\{j,i\}:i\ne j\}.
$$
**定理。** 两输入完全自由，要求输出全部 $\mathcal A_j$ 时，纯字和允许任意精确加宽的最优乘积数均满足
$$
 \boxed{r_{\mathcal A_j}=n+\tfrac12 M+o(M).}
$$
上界可取 $n+M/2+O(h)$。还可用一份分解同时覆盖三个方向，即只要任一槽属于 $\mathcal A_j$，另外两槽均可任取。这三个方向用同一个星心。允许用有理数清分母后得到同一份对称整数提升，在所要求位置和构造精确相等。这里可以重选原来的提升与主项。

下界直接包含[两组标记的空和单点下界](../../RKF-Limit/stronger.md)。以下证明上界。由于这组标签向下封闭，原始 XOR 输出坐标与幺模子集基在此族内的换基互逆。

## 2. 星心的两项分解与十层变号

先去掉星心，余下 $p=k-1$ 个点叫做底集。给定三个底集标签，设并集大小为 $u$。令 $\mathcal T_p$ 为底集原表。定义两张底集张量
$$
 Z=\begin{cases}
 \mathcal T_p&u\le9,\\
 -\mathcal T_p&u=10,\\0&u>10,
 \end{cases}
 \qquad
 W=\mathbf1_{u\le9}\mathcal T_p .
$$
将星心是否出现作为一个二元坐标。置 $z=(1,-4),w=(1,-2)$，则有**整张量**同余
$$
 \boxed{\mathcal T_k\equiv -Z\otimes z^{\otimes3}
                       +2W\otimes w^{\otimes3}\pmod{2^{32}} .} \tag{1}
$$
当 $u\le9$，直接核对 $-z^{\otimes3}+2w^{\otimes3}$ 的四个局部值恰为 $1,0,-8,48$。$u=10$ 时底集非零系数被 $2^{30}$ 整除。星心不出现时，两次变号抵消。星心出现至少一次时，$z$ 给出至少两个额外的二因子，而原局部值是零或被 8 整除。$u\ge11$ 时底集非零系数本来就被 $2^{33}$ 整除。因此 (1) 包括临界的 $u=10$ 且星心只出现一次情形。

去掉 $j$ 后，$\mathcal A_j$ 的每个标签恰好变成空或单点。于是只需在底集求解两份空、单点任务。线性组合星心的两个输入分量、乘上对应标签上的星心系数，不增加秩一乘积数。这一步绕开了固定列证明所用的星标签换权，两张底集任务各自从头选择主项。

## 3. 两个底集任务的共用记号

以下 $T=W_{10}(p)$, $U=W_9(p)$, $L=W_8(p)$，$N'=\dim T,M'=\dim U,h'=\dim L$。暂以
$$
 \gamma^9 b^{|S|+|T'|+|I|},\qquad b=-6,\quad \gamma=-2/9
$$
除去系数，字母 $T'$ 在这里指第二个输入集合。若底集无孤立点，缩放后的原值是 $\gamma^{u-9}$。尤其并集大小为九时为 1，为十时在 $Z$ 中为 $\theta=-\gamma=2/9$。这里仅十层变号，低于九层的目标符号保持原样。

记 $\varepsilon:U\to T,\ F:L\to U$ 为全添位矩阵，$G:L\to T$ 为包含矩阵。写 $\partial=\varepsilon^\top,\ R=FF^\top,\ d=p-18$。令 $D_i,P_i,P_i^-$ 分别为十、九、八层含 $i$ 的投影，$L_i=D_i\varepsilon-\varepsilon P_i,\ L_i^-=P_i F-FP_i^-$。有
$$
 \partial\varepsilon=dI+R,\qquad
 D_iG=G P_i^-+\varepsilon L_i^- . \tag{2}
$$
第一式的对角为 $p-9$，非对角计一次交换。第二式按八元集已含或未含 $i$ 检查。

## 4. 截到九层的 $W$ 只需 $M'+O(h')$ 项

每个九元集 $s$ 取一个列，九层取 $e_s$，八层取 $F^\top e_s$。空输出的权重为 1，单点 $i$ 的权重为 $\mathbf1_{i\in s}$。两个输入用相同列。九九块准确，九八块对单点给出 $P_iF=L_i^-+FP_i^-$。误差列对每个 $i$ 只有 $\binom{p-1}7$ 个。全部合计 $O(h')$。八八块是 $F^\top P_i F$，其全部单点的共同修正见第 6 节。每个空标签的含低层误差直接花 $O(h')$ 项。十层全为零。

## 5. 变号后的 $Z$ 只需 $N'+3M'/2+O(h')$ 项

以下给出独立的单点核对，避免把低层的 $\gamma$ 也换成负号。使用[对称剪切](../../RKF-Lift2/orig/rational.md)和[单点延伸](../../RKF-Lift2/A/joint.md)的矩阵。将九元坐标任意配对，上半 $A$ 比下半 $B$ 多零或一个坐标，$V$ 为 $B$ 到 $A$ 的坐标嵌入。设
$$
 J=\begin{pmatrix}0&0\\-V^\top&I\end{pmatrix},\
 C=I-J,\quad S=\begin{pmatrix}I&\theta\varepsilon J\\0&I\end{pmatrix},\quad
 c=1-\theta d,\quad a=1-2\theta .
$$
$JJ^\top=2\Pi_B$，且 $C$ 仅在 $A$ 列非零。剪切只施于十、九层。令 $x_s=(0,e_s)^\top,\ r_s=(0,Re_s)^\top,\ u_s=(-\theta\varepsilon Ce_s,0)^\top$。下表先在剪切坐标工作，$p_s=P[s,s]$。

|十、九层列|八层延伸|空或单点权重|
|---|---|---|
|$\binom{e_t}{\partial e_t}$，每个十元 $t$|$aG^\top e_t$|$\theta D[t,t]$|
|$x_s+8(u_s-\theta r_s)$，$s\in A$|$aF^\top e_s$|$p_s/8$|
|$x_s$，$s\in A$|$aF^\top e_s$|$c p_s-\sigma-p_s/8$|
|$x_s-\theta r_s/c$，$s\in B$|$aF^\top e_s$|$c p_s-\sigma$|

空标签用 $D=I,P=I,\sigma=0$，单点用 $D=D_i/a,P=P_i/a,\sigma=\theta/a$。另在九九块加
$$
 \theta F P^- F^\top-\theta\sigma(R\Pi_B+\Pi_BR)/c
 -\theta^2R\Pi_B(cP-\sigma I)R/c^2 , \tag{3}
$$
其中 $P^-=I$ 或 $P_i^-/a$。这些修正仅支撑两个高输入。首项和含 $\sigma$ 的项有 $O(h')$ 成本。末项的非固定部分经过 $F^\top\Pi_B P_i F$。其对角每个八元集一项。非对角为 $S_7+b,S_7+c'$ 的位置，系数
$\mathbf1_{S_7+b+c'\in B}\mathbf1_{i\in S_7+b+c'}$。
若 $i\in S_7$，任意配对颜色产生的矩阵合计每个 $S_7$ 至多 $p$ 项。若 $i=b$ 或 $c'$，按该行或列展开每个 $S_7$ 也只需 $2p$ 项。因此总计 $O(h')$，不需要配对有特殊来源。

**两个高输入。** 原目标空标签为 $\operatorname{diag}(\theta I,I)$，单点为
$$
 \begin{pmatrix}\theta D_i&\theta L_i\\ \theta L_i^\top&P_i\end{pmatrix}.
$$
暂把单点左上、右上和左下同时除以 $a$。因为 $a\equiv1\bmod4$，此处差额赋值至少 3。令 $L_*=D\varepsilon-\varepsilon P$。对空、单点分别有
$$
 \partial D\varepsilon=dP+N_*+P R+R P-FP^-F^\top,\qquad
 N_*=0\ \text{或}\ (I-2P_i)/a .
$$
由一次交换计数可核对。目标右下为 $P+\theta N_*-\sigma I$。表中外积加 (3) 得到的九九块正是此值，另有一个赋值至少 5 的差商误差 $8\sum_{s\in A} p_s(u_s-\theta r_s)^{\otimes2}$ 的相应子块。十九块主值为 $\theta D\varepsilon-\theta\varepsilon CP$，与剪切目标差 $\theta\varepsilon J(\theta N_*-\sigma I)$，空时为零、单点时赋值至少 3。十十块除主项外的剪切误差含 $\theta^2$，空标签还因 $JJ^\top=2\Pi_B$ 多一位。故撤销剪切后各块都满足空标签所需 $3,4,5$ 位，单点所需 $2,3,4$ 位，次序为十十、十九、九九。

**一个高输入和一个八层输入。** 单点 $i$ 的真实目标在剪切后为 $(\theta\varepsilon J L_i^-, L_i^-)^\top$。表中外积和减该目标，十层、九层分别为
$$
 \theta(G-\varepsilon CF)P_i^- ,
 \qquad
 (\theta\partial G+(cI-\theta R)F)P_i^-
          -\theta F+\theta^2 R\Pi_B F/c .
$$
由 (2) 直接展开。全部单点的误差均为固定矩阵或固定矩阵乘 $P_i^-$，逐八元列展开即可。另一侧转置。

## 6. 低层与三个方向的共同实现

八八主块中只出现固定矩阵及 $H^\top P_i^{\rm row}H$，其中 $H=F$ 或 $G$。对八元集 $s,t$，后式数含 $s\cup t\cup\{i\}$ 的指定层超集，故可写成
$$
 C_0+P_i^-C_1+C_1P_i^--P_i^-C_1P_i^- .
$$
这里 $C_0$ 为 $i\notin s\cup t$ 的计数，$C_1$ 为两种计数之差。前三项各 $O(h')$，末项逐 $i$ 合计秩至多 $p\binom{p-1}7=8h'$。真实八八单点块只有对角。大小至多七的输入逐单点按这些行、列费用 $O(h')$。低层目标直接用原正确符号。空标签的一切剩余行、列也只需 $O(h')$。

单方向的纯字实现中，先只延伸八层，七层以下向量填零。表中唯一偶分母 $1/8$ 可由整体 $\gamma^9$ 吸收。包含低层真实目标的直接修正可在原坐标做。其余修正均为奇分母线性运算。

欲同时交付三轴，给每个主列的低标签 $I=\varnothing,\{i\}$ 分量赋为表中权重除以该列空权重，并取空权重为三次系数。$W$ 用同一办法。非零的四类空权重为 $\theta,1/8,c-1/8,c$，各比值均为奇分母数。这样只改变输入含低标签的块，其余已交付部分不变。对恰一个低标签槽，先限制另两槽不含低标签，使用上述修正及其全部排列。两个以上低标签槽时，按两个低标签坐标直接展开，成本 $O(p^2)$。这些修正先乘回缩放再做，差额为奇分母有理数。由此三个方向只付一份主项。修正如需三次幂形式，可在有理数域中对称化及极化。为得到纯字算法，保留已列出的有序秩一修正即可。

## 7. 合计与边界

两份核心成本相加为
$$
 N'+\tfrac52 M'+O(h')
   =N+\tfrac32M+O(h)=n+\tfrac12 M+O(h),
$$
这里 $N=N'+M'$，$M=M'+h'$。式 (1) 变换三轴后恰有要求的所有位置，恢复 $2^{32}$ 同余。在未要求的位置重新填写原目标，并可统一清除奇分母，得到同一份整数提升。没有要求该提升等于早先固定主列的代表。

该构造重选了主因子与输出权重。它不否定固定因子情况下的星障碍，也没有交付全部二元标签或完整张量。尤其底集含八个点再并上星心的九元输入，不能在任意其他标签下自动当作已完成的双高层输入。
