# 九元分块后的剩余项

沿用 [双读者模型](../RKF-Math-1217/ninth.md)。下文证明一条分块归约，并标出归约仍缺的步骤。它尚未证明极限存在。

## 记号和分块

在 $R=\mathbb Z/2^{32}\mathbb Z$ 上用三个互不相干的变量族 $x_i,y_i,z_i$ 表示三条轴的子集基。每个变量的平方为零，不同变量交换。例如 $x_Sy_Tz_U$ 是三元下标 $(S,T,U)$ 的基张量。乘以 $f(x)g(y)h(z)$ 是三条轴各自的线性变换，不增加共享乘积数。

令 $q=-8,\ h=-6,\ c=-2/9$，分母 9 取字环逆元。写

$$
B_i=x_iy_i+y_iz_i+z_ix_i+h x_iy_iz_i,\quad A_i=q B_i,\quad
E_i=-c(1+h(x_i+y_i+z_i)),\quad
R_i=A_i-E_i=c(1+h x_i)(1+h y_i)(1+h z_i).
$$

用 $A_S$ 表示 $\prod_{i\in S}A_i$，其余下标同理。对任意坐标集 $V$，写 $A_j(V)=\sum_{S\in\binom Vj} A_S$，并以同样方式定义 $R_j(V)$。换基后目标为

$$
T(V)=\prod_{i\in V}(1+A_i)=\sum_{j=0}^{10}A_j(V).
$$

设 $\Omega=[k]$，先假定一族块 $\mathcal M$ 把九元集恰好覆盖一次。允许块大小不同，记 $m_M=|M|$。任意两个块的交集大小至多 8，因此每个十元集至多在一个块内。称没有落在任何块内的十元集为外部十元集，记其集合为 $\mathcal E$。于是

$$
|\mathcal E|=\binom{k}{10}-\sum_M\binom{m_M}{10}.
$$

这一步对十元集不容许任何重复计费。九元集打包留下的每个洞可单独加一个九元块。以下 $\simeq$ 指两边之差在纯字模型的乘积数至多为 $O(k^8+\sum_M m_M^8)$，常数与块大小无关。若主块大小均为 $m$，遗漏 $o(k^9)$ 个九元集，则误差为 $O(k^8+k^9/m)+o(k^9)$。

## 十层的展开

对任意 $W$ 记 $X(W)=\sum_{i\in W}x_i$，$Y,Z$ 同理。存在一个只依赖九元集 $S$ 的张量 $J_S$，使得在至多 $O(|V|^8)$ 个乘积的误差内，

$$
A_{10}(V)-R_{10}(V)
\simeq
\sum_{S\in\binom V9}
\left[
-c A_S\big(|V|-9+h(X(V\setminus S)+Y(V\setminus S)+Z(V\setminus S))\big)
+J_S
\right].
\tag{1}
$$

为证明此式，将 $R_i=A_i-E_i$ 代入。恰含 $b$ 个 $E$ 的项先固定 $10-b$ 个 $A$ 的位置 $U$，再对余下位置求 $b$ 阶基本对称和，符号为 $(-1)^{b+1}$。当 $b=1$ 时正是括号内的第一项。

当 $b=2$ 时，常数、只涉及一个轴的和都只需常数个纯张量。两个不同轴的项以 $x,y$ 为例，在 $W=V\setminus U$ 上是

$$
-c^2h^2 \sum_{i\ne j\in W} x_i y_j
=-c^2h^2 X(W)Y(W)+c^2h^2\sum_{i\in W}x_i y_i.
$$

第一项连同 $A_U$ 只需常数个纯张量。第二项合并三个轴对后，给出

$$
J_S=c^2 h^2\sum_{i\in S}A_{S\setminus\{i\}}\,(x_iy_i+y_iz_i+z_ix_i).
$$

当 $b\ge3$ 时，固定 $b$ 个位置中分别贡献常数、$x,y,z$ 的个数 $a,p,r,s$。只需对三个两两不交的子集 $I,J,K\subseteq W$ 求 $x_I y_J z_K$ 的和，集合大小分别为 $p,r,s$。常数位置只贡献一个二项式系数。用

$$
\mathbf1_{I\cap J=\varnothing}
=\sum_{L\subseteq I\cap J}(-1)^{|L|}
$$

及另外两对的同类公式展开。固定三对的见证子集后，三条轴独立求和，只需一个纯张量。每个出现在见证并集的坐标至少被两条轴占用，所以并集大小至多 $\lfloor b/2\rfloor$。连同 $U$ 的选择，所需乘积数为 $O(|V|^{10-b+\lfloor b/2\rfloor})=O(|V|^8)$。这里全程无偶数除法。

## 九元块的目标

把式 (1) 用于 $\Omega$，再减去各个块的同一式。每个 $J_S$ 恰好相消，$A_j(\Omega)$ 在 $j\le8$ 的部分也只需 $O(k^8)$ 项。简记 $X_M=X(\Omega\setminus M)$，$Y_M,Z_M$ 同理。令

$$
\gamma_M=1-c(k-m_M),\qquad \beta=-ch.
$$

得到

$$
T(\Omega)\simeq\sum_{T\in\mathcal E}R_T
+\sum_{M\in\mathcal M}
\left[A_{10}(M)+A_9(M)\big(\gamma_M+\beta(X_M+Y_M+Z_M)\big)\right].
\tag{2}
$$

每个外部十元集恰用一个纯张量。式 (2) 不对 $k,m_M$ 加奇偶条件。

## 直接嵌入块算法留下什么

先设 $k-m_M$ 为偶数，故 $\gamma_M\equiv1\bmod4$。用一份 $T(M)$ 的算法生成

$$
P_M T(M),\qquad
P_M=\gamma_M(1+t_M X_M)(1+t_M Y_M)(1+t_M Z_M),\qquad
t_M=\beta/\gamma_M .
$$

这里 $\gamma_M$ 是奇单位，$\nu_2(t_M)=2$。由于 $P_M\equiv1\bmod4$，它对 $A_{10}(M)$ 没有影响。九层的常数和三个一次项恰好吻合。三次项的系数赋值至少 $27+6=33$，消失。二次项的系数为 $q^9\beta^2/\gamma_M$，赋值恰为 $27+4=31$，在字环中等于 $2^{31}$。其符号也无关紧要。

因此，若全部块满足该奇偶条件，式 (2) 化为

$$
T(\Omega)\simeq
\sum_{T\in\mathcal E}R_T+\sum_M P_M T(M)+2^{31}\mathcal D,
\tag{3}
$$

其中只需在 $\mathbb F_2$ 中计算

$$
\boxed{\mathcal D=\sum_M
\left(\sum_{S\in\binom M9}\prod_{i\in S}(x_iy_i+y_iz_i+z_ix_i)\right)
(X_MY_M+Y_MZ_M+Z_MX_M).}
\tag{4}
$$

例外块也可按式 (2) 直接展开，每个九元块只需常数个乘积。若 $k-m_M$ 为奇数，直接乘 $P_M$ 还会改变十层，因 $\gamma_M-1$ 仅被 2 整除。

在式 (3) 中，除最后一项外的计数为 $\binom{k}{10}+\sum_M(r(m_M)-\binom{m_M}{10})$。这解释了为何次项极限问题取决于能否把最后一项吸收入现有算法，并同时处理奇偶条件。仅凭式 (3) 还不能推出极限。

## 剩余项单独计算需要九次量级

在式 (4) 中取 $z=0$，得到二元矩阵 $BB^\top$。矩阵 $B$ 以外部十元集为行，九元集为列，条目表示包含关系。事实上，一个九元集 $S$ 恰落在唯一的块 $M$ 内，外部十元扩张恰为 $S\cup\{i\}$，其中 $i\notin M$。

固定 $p\in\Omega$，只选含 $p$ 的行及对应列。写这些外部十元集为 $\{p\}\cup S$，数量记为 $N_p$。去掉 $p$ 的九元子集各自唯一，其余九元子集都含 $p$。故该主子矩阵为 $I_{N_p}+CC^\top$，其中 $C$ 只有 $\binom{k-1}{8}$ 列。于是

$$
\operatorname{rank}_{\mathbb F_2}(BB^\top)\ge N_p-\binom{k-1}{8},
\qquad
N_p=\binom{k-1}9-\sum_{M\ni p}\binom{m_M-1}9 .
$$

令 $m=\max_M m_M$。因 $\sum_{M\ni p}\binom{m_M-1}{8}=\binom{k-1}{8}$，上式给出 $\binom{k}{9}-O(mk^8)$ 的下界。对应非零子式乘 $2^{31}$ 后，各行生成同样多的独立二阶元素，故单独生成 $2^{31}\mathcal D$ 至少需要这么多个乘积，即使允许加宽也成立。

三个轴用不同的线性系数也不能直接消去它。若纯外因子写成 $\gamma_M(1+aX_M)(1+bY_M)(1+dZ_M)$，匹配第九层一次项就要求 $\gamma_M a\equiv\gamma_M b\equiv\gamma_M d\equiv\beta\bmod32$。三者的赋值都为 2，所以三个二次项依然存在。该障碍只针对分开嵌入和单独修补，不能排除联合构造。

## 固定外部纯张量的方案有不可突破的次项

实际上，只要规定每个外部十元集先付一个 $R_T$，就算剩余目标允许所有块联合计算，次项也不能降低。这个结论不需奇偶条件。

取式 (2) 右边第二个和，记为 $L$。在 $z=0$ 的切片中，行列依次取块内十元集、九元集、外部十元集。记 $n_{\rm in}=\sum_M\binom{m_M}{10}$，$\Gamma$ 为对角矩阵，九元集 $S\subseteq M$ 处的对角元为 $\gamma_M$。切片为

$$
\begin{pmatrix}
 q^{10}I_{n_{\rm in}}&0&0\\
 0&q^9\Gamma&q^9\beta B^\top\\
 0&q^9\beta B&0
\end{pmatrix}.
$$

每个 $\gamma_M$ 都是奇单位，故用行列变换消除交叉块只需 $\beta B\Gamma^{-1}$ 和其转置。最后一个对角块变为

$$
-q^9\beta^2B\Gamma^{-1}B^\top=2^{31}BB^\top \pmod{2^{32}}.
$$

前两块分别提供 $n_{\rm in}$ 和 $\binom{k}{9}$ 个非零对角元。第三块至少再提供 $\binom{k}{9}-O(mk^8)$ 个。即使允许先加宽 $d$ 位，整个矩阵和模数都放大 $2^d$，所有这些对角元仍非零。每个非零对角行倍乘后都能给出一个独立的二阶元素，而 $r$ 个生成元的有限阿贝尔群中二阶元素连同零至多有 $2^r$ 个，故相应数目也是乘积下界。

式 (2) 的误差可以用 $O(k^8+\sum_M m_M^8)$ 个额外乘积加回，从而得到**固定这些外部项的总成本下界**

$$
|\mathcal E|+\operatorname{cost}\!\left(T(\Omega)-\sum_{T\in\mathcal E}R_T\right)
\ \ge\ \binom{k}{10}+2\binom{k}{9}
-O\!\left(mk^8+\sum_Mm_M^8\right).
\tag{5}
$$

若 $m=o(k)$ 且 $\sum_Mm_M^8=o(k^9)$，式 (5) 达到[纯字上界](../RKF-Math-1217/word.md)的九次项。因此想用这类分块传递可能小于 1 的次项系数，就必须改变外部纯张量的选取，或使其与块内项一起变化。式 (5) 并不约束一般算法的外部项形状，不能当作 $r(k)$ 的无条件下界。[更一般的结构下界](rigid.md) 取消了分块要求，也允许通过指定切片的总和来验证条件。
