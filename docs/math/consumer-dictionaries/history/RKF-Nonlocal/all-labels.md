# 一份覆盖所有集合标签的非局部提升

## 结论与量词

沿用 [32 位逐系数模型](../RKF-Math-1217/ninth.md) 和 [三轴交替矩阵](../RKF-FreeLift/pencil.md)。令 $n=\sum_{d=0}^{10}\binom kd$，$M=\binom k9$，$h=\binom k8$，$s=r-n$。在三条边上保留大小不超过 10 的行、列。剩下的标签轴可选 **任意** $I\subseteq[k]$，用其切片除 $2^{|I|}$，各边再独立作任意线性组合。秩检验在特征零中消去泛型可逆主元，然后对整个 Schur 补除二取模二，见第 1 节。

**定理。** 对每个 $k$，存在同一份三轴对称整数同余提升，对一切上述标签组合和三个主元选择，首位矩阵都满足
$$
 \boxed{\operatorname{rank}_2 K\le M+O(h).} \tag{A}
$$
这里包括全部输入层。常数与使用的标签个数无关。先对泛型系数证明，再可专门化到任何二进整系数且主元归一算子模二仍可逆的情形。列数为 $2^k$ 的标签全集无需逐一列举。

由于任意 $r$ 项算法给出的这类约束为 $\operatorname{rank}K\le2s$，这些不等式同时成立也不能推出 $s\ge(1/2+\delta)M$（固定 $\delta>0$）。定理不构造小秩的有理分解。高精度消元、模二奇异的主元、另一套缩放、同时考察多个矩阵的共同核或更大的行列空间，都不在本结论内。

## 1. 缩放与遗漏的十一层

先取 $k$ 偶。令 $W_d$ 以 $d$ 元集为基，$T=W_{10}, U=W_9,\ \mathcal J=T\oplus U$，$\mathcal L=\bigoplus_{d=0}^8 W_d$。幺模基中的目标张量记为 $\mathcal T$，每位局部表为 $1,0,-8,48$。写
$$
 H_{SS}=(-1/2)^{10-|S|},\qquad
 B^0(S,T',I)=2^{-10-|S|-|T'|-|I|}\mathcal T(S,T',I).
$$
这是三轴对称的缩放，在标签 $I$ 上等价于将切片除 $2^{|I|}$ 后按前轮尺度左右乘 $R$ 再除 $(-8)^{10}$。尤其 $B^0_\emptyset=H$。我们要加的是 $2\Delta$，$\Delta$ 是二元对称张量的整数代表。只允许它在
$$
 |S|+|T'|+|I|\ge21 \tag{1}
$$
时非零。此时还原后改动为 $2^{11+|S|+|T'|+|I|}\Delta$，逐系数均为 $2^{32}$ 的倍数。空标签保持不变。

在完整的所有层上，单点归一算子 $H^{-1}B_i^0$ 缺位添入 $i$，含位时保留 $-3$、删位 $-2$。多点归一算子是在完整空间先相乘，再截断行列。它们在完整空间交换并关于 $H$ 自伴。截断后记
$$
 X=H^{-1}B_x,\qquad B_x=\sum_I x_I(B_I^0+2\Delta_I).
$$
$X$ 二进整，模二的理想作用为 $e_S\mapsto e_{S\cup I}$，越界则为零，改动不改变这一作用。所以 $\bar X,\bar Y,\bar Z$ 全部交换。

对于独立三边 $x,y,z$，取 $y$ 作主元。对称性给出
$$
 C=H(XY^{-1}Z-ZY^{-1}X),\qquad K=C/2\bmod2 .
$$
[原分块证明](../RKF-FreeLift/pencil.md)给出 $\operatorname{rank}C\le2s$。记
$$
 D(x,y)=H[X,Y]/2\bmod2 .
$$
它有定义。未改动张量的交换子等于被遗漏中间层的贡献取负，由自伴性，第 $d>10$ 层只需看两次从保留空间到该层的作用，中间权重为 $H_{dd}/2=(-2)^{d-10}/2$。故模二只剩十一层。改动后的一次项是 $\Delta_x\bar Y+\bar X^\top\Delta_y$ 及其转置，二次项消失。由 $YX Y^{-1}=X+[Y,X]Y^{-1}$ 及模二交换性，
$$
 Y^\top K Y\bmod2 =
 D(x,z)\bar Y+D(y,x)\bar Z+D(y,z)\bar X .\tag{2}
$$
左侧表示在约化后作合同。这个恒等式也直接证明 $C/2$ 整，因为归一主元及其逆均整。至此没有对有理秩一项逐项约化。

## 2. 在最高两层用集合包含关系换基

以下等式均在二元域或其有理函数域。$A\simeq B$ 表示差的秩为 $O(h)$，总是在任意组合完成后估计。令 $\varepsilon:U\to T$ 添入任一缺失点，$\partial=\varepsilon^\top$。写
$$
 Z_0=\begin{pmatrix}1&\varepsilon\\0&1\end{pmatrix},\quad
 W=(W_1\ \ W_2):\mathcal J\longrightarrow W_{11},
$$
其中 $W_1,W_2$ 分别为十、九到十一层的包含矩阵。$Z_0^2=1$。记
$$
 d_x(S)=\sum_{I\subseteq S}x_I,\qquad
 D_x=\operatorname{diag}(d_x|_{10},d_x|_9)
     =\operatorname{diag}(d,p),\qquad r_x=\operatorname{diag}(d_x|_{11}).
$$
$D_x$ 是坐标对角阵，勿与交换子 $D(x,y)$ 混用。按包含关系求和把并集乘法变成点乘。具体地，在九、十、十一层的输入上，这一求和矩阵为
$\left(\begin{smallmatrix}Z_0&0\\W&1\end{smallmatrix}\right)$，行列次序为 $\mathcal J,11$。因此 $\bar X Z_0=Z_0 D_x$（输入限于 $\mathcal J$），从同一换基输入到被遗漏十一层的矩阵为
$$
 S_x=r_xW+W D_x.
$$
对于支撑在 $\mathcal J$ 的标签 $x=Z_0 e_j$，相应十一层的值为 $W e_j$，因为 $W_1\varepsilon=0$。以上对包含任意大小标签的 $x$ 均成立，包括大于十的标签。

令 $V=W^\top W,\ C_x=W^\top r_x W,\ \Delta'_x=Z_0^\top\Delta_x[\mathcal J,\mathcal J]Z_0$。记 $\operatorname{alt}(A)=A+A^\top$。将 $S_x^\top S_y$ 与一次改动项合并得到精确式
$$
 \mathcal D(x,y):=Z_0^\top D(x,y)[\mathcal J,\mathcal J]Z_0
 =\operatorname{alt}\big(D_x V D_y+D_x(C_y+\Delta'_y)+D_y(C_x+\Delta'_x)\big). \tag{3}
$$
注意 $\bar X$ 将 $\mathcal J$ 映入自身。故对 (2) 也可先取 $\mathcal J$ 主块、再用对角阵 $D_y,D_z,D_x$ 右乘。最后加回其他行列，秩增加至多 $2\dim\mathcal L=O(h)$。

## 3. 用配对指定目标矩阵

$k$ 偶时 $M$ 偶（例如 $(1+t)^k$ 模二没有奇次项）。把九元集任意配为 $m=M/2$ 对，记上下两半的嵌入为 $g_0,f_0$，置 $E=g_0+f_0,\ A=E f_0^\top$，于是 $A+A^\top=1+EE^\top$。在 $\mathcal J$ 中置
$$
 P=\binom{\varepsilon E}{0},\qquad
 g=\binom0{g_0},\qquad
 R_*=\begin{pmatrix}\varepsilon A\partial&0\\\partial&0\end{pmatrix},\qquad
 a_x=g_0^\top p g_0 .
$$
本页的 $R_*$ 不用作缩放。由[包含矩阵引理](audit/incidence.md)，
$$
 V_{TT}=\varepsilon\partial,\quad
 V_{TU}\simeq\varepsilon,\quad V_{UU}\simeq c1,\quad c=\binom{k-9}2\bmod 2.
$$
因此 $V+R_*+R_*^\top\simeq PP^\top+\text{对角阵}$。

取一个对角阵值的线性函数 $\Gamma_x$。对 $\mathcal J$ 里的换基向量，规定
$$
 \Gamma_{Z_0 e_j}=\operatorname{diag}(P[j,:]).
$$
对原始单点标签取 $\Gamma_i=1_m$。对其余未定义的原始基向量（包括空、二元和十一层）取零。这是整组标签的一组基，没有互相冲突的线性条件。

希望在模去对角阵及秩 $O(h)$ 后实现
$$
 \Delta'_x\ \simeq\
 \underbrace{C_x+D_xR_*+R_*^\top D_x
       +P a_x P^\top+P\Gamma_x g^\top+g\Gamma_x P^\top}_{B_*(x)}
       +\text{对角阵}. \tag{4}
$$
**若 (4) 成立**，令
$$
 U_x=D_xP+P a_x+g\Gamma_x .
$$
将 (4) 代入 (3)，两份 $C_x$ 抵消，对角阵在交替化时消失。$D_xg=g a_x$ 且所有 $a,\Gamma$ 均为对角阵，逐项展开即得
$$
 \mathcal D(x,y)\simeq U_x U_y^\top+U_y U_x^\top,\qquad
 D_x U_y+D_y U_x=U_x a_y+U_y a_x .\tag{5}
$$
例如外积展开中含 $\Gamma$ 的项为 $D_xP\Gamma_y g^\top+P a_x\Gamma_y g^\top$、交换 $x,y$ 的两项以及它们的转置。它们正好来自 (4) 的最后两项。含两个 $\Gamma$ 的项相消。

再在 (2) 中用 (5)，所得 $\mathcal J$ 主块换基后仅差秩 $O(h)$ 就是
$$
 [\,U_x\ U_y\ U_z\,]\!
 \begin{pmatrix}0&a_z&a_y\\a_z&0&a_x\\a_y&a_x&0\end{pmatrix}
 [\,U_x\ U_y\ U_z\,]^\top .
$$
中间矩阵按配对拆成 $m$ 个三阶交替阵，秩至多 $2m=M$。所有误差先对整个线性组合计算，然后只作固定次数加法与左右乘。由此得到 (A)。

## 4. 把目标写入同一个对称张量

以下明确构造 (4)，特别检查三个方向指定同一条目时是否一致。所有填值都在二元域中，最终一起取对称的 0、1 整数代表。

### 4.1 三个槽都在最高两层

在三个槽同时取 $Z_0$ 基。对 $t,u,v\in\mathcal J$ 的基编号，若 $u\ne v$，把三线性表的 $(t,u,v)$ 取为 $B_*(Z_0e_t)[u,v]$。若三者互异，这一值完全对称，理由如下。

* $C$ 项是 $\sum_b W[b,t]W[b,u]W[b,v]$。
* 两个 $R_*$ 项为零，因为 $D_{Z_0e_t}$ 只有第 $t$ 位非零。
* 剩下三项恰好是逐列的 $g\otimes P\otimes P$ 的三种放置之和，因 $\Gamma_{Z_0e_t}$ 的定义而成立。

若恰有两个编号相等，可取相等的一个作标签，另两个位置不同，此时只有交换后两个位置的重复规定，矩阵本身对称。将尚未填写的对角槽按对称性补齐，全相等时取零。如此只改变每个 $B_*(Z_0e_t)$ 的对角线。再在三个槽同时用 $Z_0^{-1}=Z_0$ 还原。总大小至少 27，满足 (1)。这一步处理了同一个十元标签兼作行、列或消费者时的冲突。

### 4.2 一个槽在最高两层之外

这样的标签 $x=e_I$ 在三元条目中位置唯一。先取
$$
 \Delta_x^{\rm try}=Z_0^\top B_*(x) Z_0
$$
作为原始 $\mathcal J$ 块，另两个位置按转置对称填写。$|I|\ge3$ 时全部允许。$|I|>11$ 时 $B_*(x)=0$。对于空、单点和二元按下节调整。其余含不到两个 $\mathcal J$ 槽的三元条目全部取零。于是即使标签超过十层，也不会出现重叠赋值。

## 5. 检查真正被 32 位合同固定的位置

空标签要求整个改动为零。因 $C_\emptyset=V$，$D_\emptyset=1$，$a_\emptyset=1$，$\Gamma_\emptyset=0$，第 3 节已给出 $B_*(\emptyset)\simeq\text{对角阵}$。取零符合 (4)。

单点必须将原始 $TU,UT,UU$ 块清零，二元只需将 $UU$ 块清零。以下在合并所有单点或所有二元之后估算这项改动，排除“逐标签误差很小但合计很大”的漏洞。

以 $C_{TU},C_{UU}$ 表示 $C_x$ 的对应块，$\sigma$ 为全部单点系数之和。令 $J_*=\varepsilon A\partial,\ P_T=\varepsilon E$。由 (4) 的定义，
$$
 B_{TT}=C_{TT}+dJ_*+J_*^\top d+P_Ta_xP_T^\top,\quad
 B_{TU}=C_{TU}+\varepsilon p+P_T\Gamma_x g_0^\top,\quad B_{UU}=C_{UU}.
$$
使用 $W_1\varepsilon=0,\ C_{TT}\varepsilon=0,\ \partial C_{TU}=0$，以及
$\partial\varepsilon\simeq0$（它经过八层），得
$$
 \begin{aligned}
 \Delta^{\rm try}_{TU}&=B_{TU}+B_{TT}\varepsilon
   \simeq C_{TU}+\varepsilon p+P_T\Gamma_xg_0^\top
                   +\varepsilon A^\top\partial d\varepsilon,\\
 \Delta^{\rm try}_{UU}&=B_{UU}+\partial B_{TU}+B_{TU}^\top\varepsilon
                         +\partial B_{TT}\varepsilon\simeq C_{UU}.
 \end{aligned}\tag{6}
$$

仅取单点时，[包含矩阵引理](audit/incidence.md)给出 $C_{TU}\simeq\varepsilon p+\sigma\varepsilon$。又 $\partial d\varepsilon\simeq\sigma 1$，因为 $d\varepsilon=\varepsilon p+\sum_i x_iL_i$ 且 $\partial L_i=1+L_i\partial$，合计的余项经过八层。代回 (6)，用 $\Gamma_x=\sigma 1$ 和 $E g_0^\top+A^\top=1$ 得
$$
 \Delta^{\rm try}_{TU}\simeq \sigma\varepsilon(1+Eg_0^\top+A^\top)=0.
$$
仅取单点和二元时，同一引理给出 $C_{UU}\simeq\text{对角阵}$。所以清零所有这些不允许的块，在原始坐标中只损失秩 $O(h)$ 和一个 $UU$ 对角阵。$Z_0^\top\operatorname{diag}(0,D)Z_0=\operatorname{diag}(0,D)$，约化回换基坐标依旧满足 (4)。这里没有把一个任意低秩矩阵删去对角后仍当成低秩。

**偶数 $k$ 的精确十十结论。** $V_{TT}=\varepsilon\partial$ 没有误差，且清零单点、二元的低层块不影响换基后的十十块。空标签在十十块同样精确抵消。故 (5) 第一式的十十块精确成立，不含秩损失。因 $\bar X$ 保持十层，(2) 的十十块也有精确分解，原始十十读数的秩至多 $M$。这是将 [三边二元公式](orig/mixed-all.md) 的十十现象推广到所有集合标签。

## 6. 奇数 $k$ 和结论的边界

对奇数 $k$ 在 $k+1$ 构造，然后把额外点在三个槽都固定为缺失。原始表不变，改动仍为合法倍数。对不使用额外点的标签，理想算子保持“是否含额外点”的两块，$\bar X$ 也保持。第 1 节的 $D(x,y)$ 对改动 $\Delta$ 只有一次项，所以缩小后的 $D(x,y)$ 正是大问题对应主子块。式 (2) 的右侧也逐项压缩。大问题新增的模二主元特征值只是重复原来大小至多九的包含和，故不破坏可逆性。由 $\binom{k+1}9=M+h$ 得同样结论。

因此，一个具体的合法提升能使这个检验族的最大读数保持在半宽尺度，即使启用全体标签、所有层及三个主元。配对部分在 (5) 共用同一组列，但秩 $O(h)$ 的余项只对每个已合成的矩阵统一估计。若将越来越多的矩阵同时拼接，不能把这些余项免费合成一个 $O(h)$ 维空间。也没有从约化秩反推任何有理秩上界。
