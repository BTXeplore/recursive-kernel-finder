# 跨轴混合交换子与共同例外空间

## 结论

取 $N=\binom k{10}$，$M=\binom k9$，$n=\sum_{u=0}^{10}\binom ku$。对 [有理构造](../prior/even/rational.md) 第 3、4 节，**只保留两个输出方向的空切片和单点切片在 $W_{10}\oplus V$ 上的方块**，其余所有条目可重新填写，甚至不要求同余。只要两组中共用的轴分别担任行轴和列轴，使用原文相同的配对及上下半次序，所得整个三阶张量的有理秩都满足

$$
 r\ge n+M-O(k^8).
$$

三轴采用原文同一个有序配对时总能选到这样的两组。把三轴作为三个点，每对由行轴指向列轴，总有一个点同时有入边和出边。这个结论允许把原文 $|X|,|Y|\ge9,|Z|\ge5$ 的精确零块全部重填，因而不使用该零块的核维数。也允许分解中的全部辅助因子自由选择。

若三边允许独立选择匹配和次序，[多组混合交换子](stars.md) 给出 $3/4$，进一步利用[三轴四块共用缺陷空间](triangle.md) 可得主系数至少 **$7/8$**。按循环方向选行列，或任意两边匹配相同而上下次序可以不同时，主系数下界为 **1**，损失 $O(k^8)$。

[进一步同时使用三条轴](triangle.md)可将独立配对的下界加强到 $7/8$。

下文给出适用于任意提升的必要条件、上述分支的有限下界及其推广。**自由改选单点方块时，尚未得到无限制主系数 1。** 只要求某一输出方向的切片族低秩，也不在这个跨轴下界的结论内。

## 1. 任意分解都有共同例外空间

设三阶张量有 $r$ 项秩一分解。固定公共行轴 $X$，在三轴上各选 $m$ 个坐标或 $m$ 个独立线性读出。用 $Z$ 轴的权重取 $X\times Y$ 方阵 $M_i$，用 $Y$ 轴的权重取 $X\times Z$ 方阵 $N_j$。切片权重可在被选的 $m$ 维空间以外。假设 $M_0,N_0$ 可逆，令

$$
 A_i=M_iM_0^{-1},\qquad B_j=N_jN_0^{-1},\qquad \tau=r-m.
$$

**共同例外空间引理。** 存在同一子空间 $D\subseteq\mathbb Q^m$，$\operatorname{codim}D\le\tau$，使下式对全部 $i,j$ 同时成立。

$$
 \boxed{\operatorname{rank}\big([A_i,B_j]|_D\big)\le2\tau.}
 \tag{1}
$$

$A_i,B_j$ 可以分别取各自族内的任意线性组合，$D$ 保持不变。

**证明。** 将三轴因子在已选读出上的矩阵记为 $X,Y,Z$，各为 $m\times r$。例如 $M_i=X\Lambda_iY^\top$，$N_j=X\Pi_jZ^\top$，其中中间矩阵对角。先假设 $\Lambda_0,\Pi_0$ 可逆。令

$$
 R=\Lambda_0Y^\top M_0^{-1},\quad S=\Pi_0Z^\top N_0^{-1},
 \quad L_i=\Lambda_i\Lambda_0^{-1},\quad P_j=\Pi_j\Pi_0^{-1}.
$$

于是 $XR=XS=I$，$A_i=XL_iR$，$B_j=XP_jS$。取 $D=\ker(R-S)$，因为 $\operatorname{im}(R-S)\subseteq\ker X$，余维至多 $\tau$。对 $u\in D$，

$$
 [A_i,B_j]u=
 XL_i(RX-I)P_jSu-XP_j(SX-I)L_iRu.
$$

两个被扣掉的主项相等，这是 $L_i,P_j$ 对角且 $Ru=Su$ 的结果。$RX-I,SX-I$ 的像都在 $\ker X$ 中，得到 (1)。

若基切片有某些零权重，先删去全张量中的零项。向两个基权重各加 $t$ 乘一个避开有限个超平面的权重，在 $\mathbb Q(t)$ 上作上面的证明。将 $R(t)-S(t)$ 的行空间取一个满行秩基。选取赋值最小的非零满阶子式，以对应列为主元化为单位阵。由 Cramer 法则，所得行基在 $t=0$ 正则且特化后仍独立。用自由变量写其核的基 $U(t)$，在 $t=0$ 也正则且满列秩。所有 $[A_i(t),B_j(t)]U(t)$ 的 $2\tau+1$ 阶子式恒为零，因原定的两个基切片可逆，均可直接特化。取 $D=\operatorname{im}U(0)$ 即可。行空间为零时直接取整个定义域。这里没有要求空权重逐项非零，也没有把固定基的扩张当成存在分解的必要条件。

若不限制 $D$，这段证明只能直接得到 $3\tau$，第三项为 $XL_iP_j(S-R)$。第 5 节给出 $3\tau$ 可达的小例子。

## 2. 只用两个方向的空切片和单点切片

取 $V\subseteq W_9$ 为任意九元坐标子空间，$\ell=\dim V$，$m=N+\ell$。两个方向都以 $W_{10}\oplus V$ 作行列限制。在 $W_{10}$ 上令 $D_i$ 为含 $i$ 的投影，$L_i:V\to W_{10}$ 添入 $i$，已含 $i$ 时为零。记

$$
 \varepsilon=\sum_i L_i,\qquad \partial=\varepsilon^\top,\quad
 q=-8,\quad h=-6,\quad a=-4/3 .
$$

设两个方向归一后的矩阵为

$$
 \begin{aligned}
 A_i&=\begin{pmatrix}
 hD_i+a(L_iK\partial+\varepsilon J L_i^\top+\varepsilon C_i\partial)&q L_i\\
 L_i^\top & *
 \end{pmatrix},\\
 B_j&=\begin{pmatrix}
 hD_j+a(L_jJ^\top\partial+\varepsilon K^\top L_j^\top+\varepsilon C'_j\partial)&q L_j\\
 L_j^\top & *
 \end{pmatrix}.
 \end{aligned}
 \tag{2}
$$

这里 $K,J$ 为 $V$ 上的任意两个有理幂等矩阵，$C_i,C'_j$ 和星号方块均可任取。星号方块甚至不用互为转置。

在有理构造中，$\ell=M-\delta$，其中 $k$ 偶数时 $\delta=0$，奇数时 $\delta=\binom{k-1}{8}$。单点标签有 $T_i=0$，所以该文 $X_i,Y_i$ 两修正项均为零。各自的空切片作基，右乘其逆，相当于对式 (4) 的单点方块右乘 $\operatorname{diag}(I,qI)$。行、列互换在右乘之前进行。两式中的 $K=Ev,\ J=fH$，满足 $vE=Hf=I$，故均幂等。统一的奇数乘因子在右乘逆时已经消去。原文中带 $\alpha$ 的系数合并为 $a=4\alpha$。

### 精确压缩恒等式

把 $x,y\in W_{10}$ 在九层补零，并令 $\partial x=\partial y=0$。写

$$
 F(P)=P+P^\top-I+\frac29 P\partial\varepsilon P^\top .
$$

则

$$
 \boxed{\frac18 y^\top[A_i,B_j]x=
 y^\top\left(L_iF(K)L_j^\top-L_jF(J^\top)L_i^\top\right)x .}
 \tag{3}
$$

证明时用 $D_i\varepsilon=L_i+\varepsilon P_i$，其中 $P_i$ 是 $V$ 上的含位投影。于是 $y^\top D_i\varepsilon=y^\top L_i$，$\partial D_jx=L_j^\top x$。在 $y^\top A_iB_j x$ 中，$h^2 D_iD_j$ 之外的项合计为

$$
 y^\top L_i\big(qI+ha(K+K^\top)+a^2 K\partial\varepsilon K^\top\big)L_j^\top x .
$$

$B_jA_i$ 中把 $K$ 换成 $J^\top$ 并对调 $i,j$。由于 $ha=8$，$a^2/8=2/9$，得到 (3)。整个计算保留 $\partial\varepsilon$，未作低秩替换。

**满秩的原因。** 恒等式

$$
 F(P)=P(I+\tfrac29\varepsilon^\top\varepsilon)P^\top
       -(I-P)(I-P)^\top
$$

表明，若 $P^2=P$，右侧两个半正定矩阵的像依次为 $\operatorname{im}P$ 和 $\operatorname{im}(I-P)$，它们互补。核的交为零，故 $F(P)$ 在实数上可逆，也在有理数上可逆。不需要 $P$ 对称。特别地，(3) 的两个系数都有秩 $\ell$。同方向相乘时，出现的配对为 $K,J$，不再有这个正定性论证。

## 3. 固定的例外空间只损失低阶项

记

$$
 \beta_k=1-\frac{(k-10)(k-11)}{k(k-1)},\qquad
 a_k=2\binom{k-1}{8}+\binom{k-2}{8}.
$$

对 $k\ge11$，有

$$
 \boxed{(2+\beta_k)(r-N-\ell)\ \ge\
               2\ell-2a_k-2\beta_k\ell .}
 \tag{4}
$$

**证明。** 取 (1) 的 $D$。令 $T$ 为十层中满足 $\partial x=0$ 且 $(x,0)\in D$ 的向量空间，$U=\ker\partial\subset W_{10}$。两者余维分别至多 $\ell+\tau,\ell$。同名大写字母也表示它们的列基。取

$$
 L=[L_i\ \ L_j],\qquad
 Z=\begin{pmatrix}0&F(K)\\-F(J^\top)&0\end{pmatrix}.
$$

$Z$ 在 $2\ell$ 维上可逆。由 (1)、(3) 及乘积秩不等式得

$$
 2\tau\ge \operatorname{rank}(U^\top LZ L^\top T)
 \ge\operatorname{rank}(U^\top L)+\operatorname{rank}(T^\top L)-2\ell .
 \tag{5}
$$

$L_i,L_j$ 各自至多有 $\binom{k-1}{8}$ 个零列，非零列均为各自互异的标准基向量。共同输出行至多 $\binom{k-2}{8}$ 个，故 $\operatorname{rank}L\ge 2\ell-a_k$。

令 $E_{ij}$ 为含 $i$ 或 $j$ 的十元集张成的坐标空间。投影 $U^\top$ 在 $\operatorname{im}L$ 上造成的秩损失至多 $\dim(U^\perp\cap E_{ij})$，$T$ 同理。对任一固定子空间 $W\subseteq W_{10}$，选出 $\dim W$ 个主元坐标，使限制到它们为单射。则 $W\cap E_{ij}$ 的维数至多为落入 $E_{ij}$ 的主元数。均匀抽取不同的 $i,j$，任一主元被命中的概率为 $\beta_k$。因此两份投影损失的期望和至多 $\beta_k(2\ell+\tau)$。将 (5) 取平均即得 (4)。

当 $\ell=M-O(k^8)$ 时，$\beta_k=O(1/k)$，$a_k=O(k^8)$，故 (4) 给出 $r\ge n+M-O(k^8)$。这一步使用的是**对所有标记对固定不变**的例外空间。若每对可单独换空间，主元平均不再成立。

## 4. 适用范围与可复用检验

**任意两套修正。** 若 (2) 的正向参数为 $K_1,J_1$，另一个方向为独立参数 $K_2,J_2$，不要求幂等，定义

$$
 F(P,Q)=P+Q-I+\tfrac29 P\partial\varepsilon Q,\quad
 \rho=\operatorname{rank}F(K_1,J_2)+\operatorname{rank}F(K_2,J_1).
$$

同一计算中 $Z$ 的秩为 $\rho$。用三因子秩不等式代替 (5)，得到

$$
 (2+\beta_k)\tau\ge \rho-2a_k-2\beta_k\ell .
 \tag{6}
$$

若实际的 $A_i,B_j$ 还分别多出任意秩 $e_i,f_j$ 的误差，在 (6) 右端再扣除 $2\sum_i(e_i+f_i)/k$ 即可。因为
$[A_i,B_j]-[A_i^0,B_j^0]=[A_i-A_i^0,B_j]+[A_i^0,B_j-B_j^0]$。因此两个方向平均只改 $o(M)$ 秩的归一单点矩阵，仍不能降低该分支的主系数。若某一方向的基切片也改变，可以在归一后再估秩，可逆矩阵及其逆的差具有相同的秩。

**未限定形状的提升。** (1) 对任意提升有效。另有一个方便直接求值的版本。给定任意公共行轴和两组归一化切片，固定一个列基 $T_0$，任取测试矩阵 $U_{ij}$。若

$$
 C_{ij}=U_{ij}^\top[A_i,B_j]T_0
$$

的行空间含有子空间 $H_{ij}$，这些子空间都在 $\mathbb Q^{\dim T_0}$ 的同一套坐标里，并且每个 $H_{ij}$ 支撑在指标集 $S_{ij}$ 上，标记对按任意给定分布抽取时，每个指标的命中概率至多 $\eta$，则

$$
 \boxed{(2+\eta)\tau \ \ge\ \mathbb E_{i,j}\dim H_{ij}.}
 \tag{7}
$$

事实上 $D_0=T_0^{-1}(D)$ 余维至多 $\tau$。将 $H_{ij}$ 限制到 $D_0$，损失为 $\dim(H_{ij}\cap D_0^\perp)$，用固定主元控制其期望至多为 $\eta\tau$。其余秩受 (1) 控制。还可以在一个固定的低维行空间模掉后才要求稀疏支撑，代价只需把该固定空间的维数加到主元预算中，具体如第 3 节直接对 $T^\perp$ 计数。这里 (7) 本身没有假定近优算法的任何单项性质。

**边界。** 在模 2 的配对模型中，$H=(-I\ \ I)$ 和 $E^\top=(I\ \ I)$ 相同。本证明用到有理数上两种方向的差，还用到共享行轴的同一个分解。它不否定一阶模 2 半宽因子，亦不排除仅针对一套切片的可交换扩张。对于原问题，任意同余提升可以改变式 (2) 的方向关系或单点的精确值。不同方向若可各选配对、半边次序或更一般参数，应使用 (6) 重新计算。尚未证明 (6) 或 (7) 对任意此类选择必有近满的信号。

## 5. 精确核验

[verify_cross.py](verify_cross.py) 使用 Python 和 SymPy 的有理数。运行命令为 `python -B verify_cross.py`。

* 取 $m=4,r=5$，三因子矩阵为 $[I_4\mid x],[I_4\mid y],[I_4\mid z]$，其中 $x=(1,1,1,1)^\top$，$y=(5,4,2,3)^\top$，$z=(5,3,5,2)^\top$。两基方向均取全一，$Z$ 轴权重取 $(1,3,2,4)^\top$，$Y$ 轴取 $(5,5,2,2)^\top$。$\operatorname{rank}(R-S)=1$，混合交换子的秩为 3，限制到 $\ker(R-S)$ 后为 2。
* 缩小为 $k=10$ 的一、二层，以前五个点对后五个点配对。逐项生成两方向归一化矩阵，直接压缩乘积与 (3) 完全一致。两个系数行列式均为 $-437500000/59049$。取零起点的 $(0,1)$ 和 $(0,5)$，混合压缩秩均为 15，同方向压缩秩依次为 8 和 7。这里只核对线性代数恒等式。
* 对实际九、十层，$k=1000$ 时 (4) 向上取整后给出 $r-n\ge2484238724975917809318$，除以 $M$ 约为 $0.9346208$。$k=10000$ 时该比例约为 $0.9934063$。这些数值直接由二项式和有理公式算出，未构造庞大的全矩阵。
