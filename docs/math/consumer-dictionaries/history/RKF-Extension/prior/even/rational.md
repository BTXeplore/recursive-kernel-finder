# 固定空切片时，精确有理交换子的半宽反例

本文给出一个整数张量提升。对三个轴分别作输出轴，都可以固定空切片作基，在其余输出中任取两组有理线性组合。所得**精确有理交换子**的秩至多 $\binom{k}{9}+O(k^8)$。同一份提升对全部选择同时有效。

这限制了单个交换子秩下界的能力。本文没有构造出乘积数为 $n+\tfrac12\binom{k}{9}+O(k^8)$ 的算法，也没有证明所有低秩余项可经同一个小空间分解。

## 1. 模型与结论

取 $k\ge 10$，$q=-8$，$h=-6$，$\lambda=2^{32}$。在三个轴上用子集作坐标，目标张量为

$$
 \mathcal T_{S,T,I}=
 \begin{cases}
 q^{|S\cup T\cup I|}h^{|S\cap T\cap I|},
 &\text{每个出现的坐标都至少出现两次},\\
 0,&\text{其余情形}.
 \end{cases}
$$

这也可直接由局部系数 $1,0,-8,48$ 按坐标相乘得到。任一集合大小大于 10 时，条目被 $\lambda$ 整除，可以统一置零。以下三个轴都保留大小至多 10 的集合。记 $d_j=\binom{k}{j}$，$n=\sum_{j=0}^{10}d_j$，$M=d_9$，$W_j$ 为以 $j$ 元集为基的有理向量空间。任一轴作输出轴时，空输出切片是

$$
 D=\operatorname{diag}_{0\le j\le10}(q^j I_{d_j}).
$$

**命题。** 存在同一份整数张量 $\widehat{\mathcal T}\equiv\mathcal T\pmod\lambda$，三轴的空输出切片均为 $\widehat D=mD$，其中 $m$ 为同一个非零奇整数。任取输出轴，令 $\widehat M_x,\widehat M_y$ 为该轴切片的任意两个有理线性组合。设 $\delta=0$（$k$ 偶）或 $\delta=\binom{k-1}{8}$（$k$ 奇），$p=\sum_{j=0}^8d_j+\delta$。则

$$
 \operatorname{rank}_{\mathbb Q}
 \big(\widehat M_x\widehat D^{-1}\widehat M_y
      -\widehat M_y\widehat D^{-1}\widehat M_x\big)
 \le M-\delta+4p+8d_8.
 \tag{1}
$$

对秩一项数 $r$ 的共同分解，通常通过三切片分块矩阵的 Schur 补得到 $2(r-n)\ge\operatorname{rank} C_{xy}$。例如以 $D,M_x,M_y$ 为三个上三角块、相反数为下三角块、主对角为零的三阶反对称分块矩阵，每一项贡献秩至多 2，消去可逆的 $D$ 块后总秩为 $2n+\operatorname{rank} C_{xy}$。式 (1) 说明仅取这种秩检验的最大值，无法对所有整数提升证明主系数超过 $1/2$ 的下界。

## 2. 添删算子与精确关系

先固定一组有序输入轴。记 $\varepsilon:W_9\to W_{10}$ 为把每个九元集添入任一缺失坐标再求和，$\partial=\varepsilon^\top$。对非空输出 $I$，令 $r=|I|$。本构造只需 $1\le r\le4$ 的下列算子。

* $D_I$ 和 $P_I$ 分别是十层和九层上的对角投影，对角值为 $\mathbf1_{I\subseteq S}$。
* $L_I=D_I\varepsilon-\varepsilon P_I$，$B_I=L_I^\top$。从 $S$ 添入 $i$ 时，系数为 $\mathbf1_{I\setminus S=\{i\}}$。
* $T_I$ 在九层上把 $S$ 中的 $j$ 换成 $i\notin S$，只在 $i,j\in I$ 且 $I\setminus\{i,j\}\subseteq S\setminus\{j\}$ 时贡献 1。该矩阵对称。十层的同类矩阵记为 $T_I^{10}$。
* $N_I$ 是九层对角矩阵，值为 $\mathbf1_{|I\setminus S|=1}-r\mathbf1_{I\subseteq S}$，置 $W_I=N_I+T_I$。

上标 $-$ 表示向下移一层的添删算子，例如 $L_I^-:W_8\to W_9$。下标 $x,y$ 表示对标签 $I$ 作线性组合。以下 $\operatorname{Alt}F(x,y)=F(x,y)-F(y,x)$，只交换标签，不转置。置 $d=k-18$。有

$$
\begin{aligned}
 \partial\varepsilon&=dI+\varepsilon^-\partial^-,\\
 \partial L_x&=W_x+L_x^-\partial^-,
 & B_x\varepsilon&=W_x+\varepsilon^- B_x^-,\\
 \operatorname{Alt}(D_xL_y+L_xP_y)&=0,\\
 \operatorname{Alt}(B_xL_y+P_xT_y+T_xP_y+L_x^-B_y^-)&=0.
\end{aligned}
\tag{2}
$$

第一式的两个往返路径在不同九元集之间系数相同，对角差是 $(k-9)-9$。第二式考察 $\partial L_I-L_I^-\partial^-$。对角差是 $N_I$，换位的差恰为 $T_I$，转置得另一式。第三式可由 $L_x$ 的定义展开。

最后一式可在完整布尔立方体上验证。临时把 $q,h$ 当作独立变量。令 $A_i$ 在缺 $i$ 时添入 $i$，含 $i$ 时以 $h$ 原地保留并以 $q$ 删去 $i$。不同位置的算子交换，故 $\prod_{i\in I}A_i/h^{r-1}$ 两两交换。每个算子的九层方块为 $hP_I+(q/h)T_I+O(q^2)$，从九到十的常数项为 $L_I$，从十到九的一次项为 $qB_I$，九八之间同理。九层出发再返回时，穿过更远层至少删两次。取交换子九层方块的 $q^1$ 系数即得式 (2) 最后一行。这里使用形式多项式系数，不涉及极限。

## 3. 配对和切片

若 $k$ 偶，把坐标等分为两半并用一个对合互换两半。九元集个数为偶数，因为上述对合没有固定九元集。若 $k$ 奇，暂时剔除所有含最后一位的九元集，在余下的 $k-1$ 个坐标上同样配对。记保留的九层为 $V$，维数 $M-\delta=2b$。十层全部保留。

从这里起，对九层取 $V$ 的坐标限制。特别地，$\varepsilon,L_x$ 限制定义域，$\partial,B_x$ 限制值域，$P_x,N_x,T_x$ 取主方块。式 (2) 仍成立，因为用作中间层的十层和八层都完整保留，九层的 $P_x$ 为对角矩阵。第三式仅限制了右侧的九层输入。

按配对把 $V$ 写成两个 $b$ 维空间，所有不带下标的单位矩阵大小按上下文确定。置

$$
 E=\binom{I}{I},\qquad f=\binom{0}{I},\qquad
 H=(-I\ \ I),\qquad v=(0\ \ I).
$$

有 $HE=0$，$Hf=vE=vf=I$，$I=Ev+fH-EH$。写 $P_x=\operatorname{diag}(a_x,b_x)$，令 $t_x=b_x-a_x$，$\nu_x$ 为 $N_x$ 的下半对角块。于是

$$
 P_x E=E a_x+f t_x,\quad H P_x=a_x H+t_x v,\quad
 P_x f=f b_x,\quad vP_x=b_xv.
$$

引入常数和 $b$ 阶矩阵

$$
\begin{aligned}
 \alpha&=-1/3,& \gamma&=q/h^2=-2/9=-2\alpha^2,&
 c&=1-\gamma d=(2k-27)/9,\\
 J_x&=HT_xE,&\tau_x&=t_x-\gamma J_x,&
 u_x&=\tau_x-\gamma\nu_x/c .
\end{aligned}
$$

$c$ 对整数 $k$ 不为零。定义

$$
\begin{aligned}
 A&=\alpha Ev,\qquad B=\alpha fH,\qquad C_x=\alpha f\tau_xv,\\
 G_x&=L_x A\partial+\varepsilon B B_x+\varepsilon C_x\partial,\\
 X_x&=-\gamma fH T_x,\qquad Y_x=-\gamma T_x E v .
\end{aligned}
\tag{3}
$$

这里 $B$ 与带下标的删位矩阵 $B_x$ 不同。所有带标签的矩阵均对标签线性。一般 $G_x$ 不对称。

先在奇分母有理数中选取切片 $M_I^*$。对 $1\le r\le4$，在 $W_{10}\oplus V$ 上指定

$$
 R_I=\frac{M_I^*}{q^{10}h^{r-1}}=
 \begin{pmatrix}
 hD_I+4G_I & L_I+\varepsilon X_I\\
 B_I+Y_I\partial & q^{-1}(hP_I+(q/h)T_I)
 \end{pmatrix}.
\tag{4}
$$

这里只给出相应方块。其余条目及不同输出轴之间的兼容性见下一节。

## 4. 逐系数同余与三个轴

在奇分母有理数环中取模 $\lambda$。在十层和九层的原始方块内，输出 $I$ 的精确切片等于 $D\prod_{i\in I} A_i$ 在相应行列的限制。这里算子先在完整空间相乘，然后才限制行列。该式也可以从局部张量直接逐位核对。

* **十乘十。** $r=1$ 时新值与原值相差 $\lambda G_I$。$r=2$ 时原值为 $q^{10}(h^2 D_I+qT_I^{10})$，新旧之差为 $\lambda(hG_I+2T_I^{10})$。一般十层原项若有 $j$ 个删位，也有 $j$ 个添位，系数为 $q^{10+j} h^{r-2j}$，二进赋值 $30+r+j$。$r\ge3$ 时全部消失，新值也被 $\lambda$ 整除。
* **十乘九及其反向。** 原值无删位的主项为 $q^{10}h^{r-1}L_I$ 及转置。另有 $j\ge1$ 个删位时赋值为 $30+r-1+j$，且 $r\ge 2j+1$。这类项全部消失。新增加的 $X_I,Y_I$ 在 $r=1$ 时为零，在 $r\ge2$ 时至少含一个因子 2，故新旧差被 $\lambda$ 整除。
* **九乘九。** 式 (4) 保留原值中 $j=0,1$ 的项。省略项 $j\ge2$ 要求 $r\ge4$，赋值 $27+r+j\ge33$。
* **至少两个轴大小不小于 9，余轴大小不小于 5。** 这些条目全部置零。原值非零时，记三轴集合大小之和为 $l$，并集大小为 $a$。三重交集大小是 $l-2a$，故二进赋值为 $a+l\ge9+9+9+5=32$。

据此同时填写整个张量。若恰有两个轴大小不小于 9，第三轴大小在 1 到 4 之间，以唯一的这个第三轴作输出轴，其余两轴按固定顺序作行、列。在两轴均落于 $W_{10}\oplus V$ 时使用式 (4)。上面最后一类条目置零。其余条目使用原值。三套规则互不冲突。换用另一个输出轴时，其他方向的式 (4) 所改条目至少有一个输入轴大小至多 4。它们都在下一节将要删除的行列中。三个轴的空切片都保持为 $D$。

式 (3) 中 $G_I$ 的分母整除 27，$X_I,Y_I$ 的分母整除 9。式 (4) 恢复原缩放后，九层方块在 $r=1$ 时 $T_I=0$，其余情况均为整数。取一个 $27\mid m,\ m\equiv1\pmod\lambda$ 的正整数，这由 $\gcd(27,\lambda)=1$ 保证。将所有切片统一乘 $m$，即得到所需整数张量 $\widehat{\mathcal T}$。空切片变为 $mD$。统一乘数只让交换子也乘上同一非零常数。

## 5. 交换子的主项与误差预算

固定任一输出轴。空切片在交换子中贡献零，可先删去输出组合中的空项。将各非空切片按 $q^{10}h^{r-1}$ 除回只会改变线性组合的系数。在有理数域内这是可逆的。写 $\Gamma=q^{10}D^{-1}$，则忽略共同非零因子后，所要估计的是

$$
 \operatorname{Alt}(R_x\Gamma R_y).
$$

这里 $R_x$ 暂指包括低层的全矩阵。删除 $W_{10}\oplus V$ 之外的行列至多损失 $2p$ 秩，再把两项中间经过这些坐标的路径删除至多损失 $2p$ 秩。留下的矩阵中，大小 $\ge5$ 的输出在主方块全为零，故只需考虑式 (4)。置 $\Theta=\operatorname{diag}(I,2I)$，要估计的方块可改写为

$$
 \mathcal C_{xy}=\frac18
 \operatorname{Alt}\left(\Theta R_x
 \begin{pmatrix}I&0\\0&qI\end{pmatrix}R_y\Theta\right).
\tag{5}
$$

左右乘 $\Theta$ 和除 8 均保持有理秩。在式 (5) 的十层路径中，用下式分别展开两个因子：

$$
\begin{aligned}
 \Theta R_x[:,10]
 &=\binom{hD_x}{0}+
 \begin{pmatrix}
 4(L_x A+\varepsilon C_x)&4\varepsilon B\\
 2Y_x&2I
 \end{pmatrix}
 \binom{\partial}{B_x},\\
 R_y[10,:]\Theta
 &=(hD_y\ \ 0)+
 (\varepsilon\ \ L_y)
 \begin{pmatrix}
 4(B B_y+C_y\partial)&2X_y\\
 4A\partial&2I
 \end{pmatrix}.
\end{aligned}
$$

仅在两个非对角修正项相乘时，作以下中间矩阵替换：

$$
 \begin{pmatrix}
 \partial\varepsilon&\partial L_y\\
 B_x\varepsilon&B_xL_y
 \end{pmatrix}
 \longmapsto
 \begin{pmatrix}
 dI&W_y\\
 W_x&-P_xT_y-T_xP_y
 \end{pmatrix}.
\tag{6}
$$

右下格只在 $\operatorname{Alt}$ 后替换。它的左外因子 $\binom{4\varepsilon B}{2I}$ 和右外因子 $(4A\partial\ \ 2I)$ 都不依赖标签。由式 (2)，四格每个方向各至多损失 $d_8$ 秩。共计 $8d_8$。下文的等式都在替换后的表达式中计算，余下步骤不再收取秩误差。

## 6. 精确分解替换后的表达式

令

$$
 U_x=\binom{L_x E+\varepsilon f u_x}
                  {\alpha f\nu_x/c+\alpha T_x E},
 \qquad
 V_y=\big(c(H B_y+u_y v\partial)\quad
          \alpha(\nu_y v+c H T_y)\big).
\tag{7}
$$

我们证明式 (5) 经式 (6) 替换后恰为 $\operatorname{Alt}(U_x V_y)$。每个乘积的中间维数为 $b$。以下给出四个方块的核算，特别保留 $T_x,T_y$ 的非交换项。

### 6.1 十乘十

展开后为

$$
 \operatorname{Alt}\big(
 -(L_x+\varepsilon X_x)(B_y+Y_y\partial)
 -3(G_xD_y+D_xG_y)+2G_xG_y\big).
$$

用 $D_x\varepsilon=L_x+\varepsilon P_x$ 及其转置，并用式 (2) 第三行消去 $\operatorname{Alt}(D_xL_y)$ 中的 $D_x$。对 $L_x(\cdot) B_y$、$L_x(\cdot)\partial$、$\varepsilon(\cdot) B_y$，所得三个系数依次为

$$
\begin{aligned}
 -I-3(A+B)+2dAB &= cEH,\\
 -Y_y-3([A,P_y]+C_y)+2A W_y A+2d A C_y &= cE u_y v,\\
 -X_x-3([P_x,B]+C_x)+2B W_x B+2d C_x B &= c f u_x H.
\end{aligned}
$$

这里 $[A,P]=AP-PA$。例如第二式用 $vW_yE=\nu_y+vT_yE$ 和 $T_yE=E(v-H)T_yE+fJ_y$ 即化为 $E(c\tau_y-\gamma\nu_y)v$。

余下 $\varepsilon(\cdot)\partial$ 的系数为 $fS_{xy}v$，其中

$$
\begin{aligned}
 S_{xy}={}&-\gamma^2HT_xT_yE+\tau_xb_y+b_x\tau_y\\
 &-\gamma\{\tau_x(\nu_y+vT_yE)+(\nu_x+HT_x f)\tau_y
                 +d\tau_x\tau_y\}\\
 &+\gamma H(P_xT_y+T_xP_y)E .
\end{aligned}
$$

最后一行来自式 (6) 的右下格。由 $I=Ev+fH-EH$ 有
$HT_xT_yE=J_xvT_yE+HT_x fJ_y-J_xJ_y$。再用
$HP_x=a_x H+t_xv$、$P_yE=Ea_y+ft_y$ 展开，得到

$$
 S_{xy}-c u_xu_y
 =t_x b_y+b_x t_y-t_x t_y-\gamma^2\nu_x\nu_y/c .
$$

右边在交换 $x,y$ 后不变，因为全是对角矩阵的乘积。故这一块等于式 (7) 的对应块。

### 6.2 十乘九

设 $\beta=q/h$。展开式 (5) 并消去
$\operatorname{Alt}(D_xL_y+L_xP_y)$ 后，得到

$$
 \operatorname{Alt}\left(
 G_x(L_y+\varepsilon X_y)
 +\tfrac h4(D_x\varepsilon X_y+\varepsilon X_x P_y)
 +\tfrac\beta4(L_x+\varepsilon X_x)T_y\right).
$$

$L_x$ 的右系数是

$$
 \tfrac h4 X_y+A(W_y+dX_y)+\tfrac\beta4 T_y
 =\alpha E(\nu_yv+cH T_y).
$$

余下部分写成 $\varepsilon\alpha f Q_{xy}$。用式 (6) 后

$$
\begin{aligned}
 Q_{xy}={}&b_x H T_y+H T_x P_y
 +\tau_x(\nu_yv+vT_y)-H(P_xT_y+T_xP_y)\\
 &-\gamma d\tau_xH T_y-\gamma(\nu_x+HT_x f)H T_y
   +\gamma H T_x T_y.
\end{aligned}
$$

代入 $HT_xT_y=J_xvT_y+(HT_x f-J_x)HT_y$，化成

$$
 Q_{xy}=\tau_x\nu_yv+(c\tau_x-\gamma\nu_x)H T_y
 =u_x(\nu_yv+cH T_y)+\gamma\nu_x\nu_yv/c .
$$

最后一项在 $\operatorname{Alt}$ 后为零。

### 6.3 九乘十

转置时把 $E,f,H,v$ 换成 $H^\top,v^\top,E^\top,f^\top$。这四个新矩阵满足第三节中的全部乘法关系和关于 $P_x$ 的关系，同时 $J_x,\tau_x,u_x$ 变为各自的转置。由于 $T_x$ 对称，新的 $G_x$ 等于原来的 $G_x^\top$，新的 $X_x$ 等于原来的 $Y_x^\top$。于是将上一小节结果转置并交换 $x,y$，恰得

$$
 \alpha\operatorname{Alt}
 \big((f\nu_x+cT_xE)(HB_y+u_yv\partial)\big).
$$

### 6.4 九乘九

原式中 $P_xP_y$ 的交错和为零。式 (6) 右下格抵消来自九层路径的 $P_xT_y+T_xP_y$。剩下

$$
\begin{aligned}
 &\tfrac12\operatorname{Alt}
 (W_xX_y+Y_xW_y+dY_xX_y+\gamma T_xT_y)\\
 &\quad=\alpha^2\operatorname{Alt}
 (f\nu_x HT_y+T_xE\nu_yv+cT_xEH T_y).
\end{aligned}
$$

这正是式 (7) 的右下块，因为多出的 $f\nu_x\nu_yv/c$ 交错和恒为零。四块核算完成。

综上，式 (5) 的秩至多 $2b+8d_8$。恢复删去的行列与中间层，得到式 (1)。所有运算在有理数上精确成立，没有把模 2 的秩上界当作有理秩上界。

## 7. 适用范围

* 该提升的空切片是 $mD$。归一回 $D$ 后会出现奇分母，不能对这些有理扰动使用要求整系数的模 3 可逆性论证。
* 同一份提升同时覆盖三轴及任意两组输出组合。式 (7) 给出共同主因子，但式 (6) 和删除低层的预算是逐个交换子计算的。没有证明所有误差可经同一 $o(M)$ 维中间空间同时分解。
* 正文固定空切片。下方研究附录另行讨论其他可逆基切片。本文没有给出原张量的低成本秩一分解，因而不排除最优额外乘积数的渐近主系数为 $1$。

## 研究附录　可逆基切片的推广

这一附录给出进一步的纸面推导。保留正文的整数提升，允许把基切片换成任意可逆的输出线性组合。记 $e=4p+8d_8$。加强结论为

$$
 \operatorname{rank}
 \big(\widehat M_x\widehat M_z^{-1}\widehat M_y
       -\widehat M_y\widehat M_z^{-1}\widehat M_x\big)
 \le 2b+3e = M-\delta+12p+24d_8 .
 \tag{8}
$$

证明分两步。先给整数提升的每个切片同时增加 $b$ 行和 $b$ 列，控制所有扩张矩阵的交换子秩。再从大矩阵的逆回到原空间中的逆。这仍然只约束单个交换子的秩。

### A. 扩张矩阵

在原 $n$ 维空间上，$\Theta$ 在 $W_{10}\oplus V$ 外补单位阵。将所有切片右乘 $\widehat D^{-1}$，再用 $\Theta$ 共轭。对于 $|I|=r>0$，还除以 $h^{r-1}$。得到

$$
 \mathcal A_I=\Theta R_I\Gamma\Theta^{-1}.
$$

空输出对应单位阵。对任一实际切片组合，按相反方向调整各标签的标量系数，即可得到矩阵 $\Theta\widehat M\widehat D^{-1}\Theta^{-1}$。所有非空标签的以下数据仍按线性组合延拓。

写 $K=\operatorname{diag}(I,qI/4)$ 作用于 $W_{10}\oplus V$。令

$$
 \theta_x=a_x+\gamma(\nu_x+J_x+d u_x)
          = b_x-c u_x-\gamma^2 d\nu_x/c.
 \tag{9}
$$

这里 $a_x,b_x$ 是 $P_x$ 的上下半对角块，$b$ 仍表示配对个数。取正文式 (7) 的因子，定义

$$
 \mathcal B_x=
 \begin{pmatrix}
 \mathcal A_x & U_x\\
 -8V_xK & h\theta_x
 \end{pmatrix}.
 \tag{10}
$$

右上与左下块在其余 $p$ 个坐标补零。非空标签大小至少 5 时，全部新增块为零。空输出扩张为整个 $n+b$ 维单位阵。我们将验证

$$
 \operatorname{rank}[\mathcal B_x,\mathcal B_y]\le e .
 \tag{11}
$$

空输出不影响式 (11)。先如正文删去 $p$ 个低层或未配对坐标的行列及中间路径，代价至多 $4p$。新增加的 $b$ 个坐标必须保留。考虑十层中间路径时，式 (6) 左右的外因子现在分别为

$$
 \begin{pmatrix}
 4(L_x A+\varepsilon C_x)&4\varepsilon B\\
 2Y_x&2I\\
 -8c u_x v&-8cH
 \end{pmatrix},
 \qquad
 \begin{pmatrix}
 4(B B_y+C_y\partial)&(q/2)X_y&f u_y\\
 4A\partial&(q/2)I&E
 \end{pmatrix}.
$$

这是直接将 $\mathcal B_x[:,10]$ 和 $\mathcal B_y[10,:]$ 各自摘去十层 $hD_x,hD_y$ 后的分解，仍以 $\binom{\partial}{B_x}$ 和 $(\varepsilon\ \ L_y)$ 相接。左外因子的第二块列和右外因子的第二块行均不依赖标签。因此在**整个扩张矩阵**上只需一次式 (6) 的替换，代价至多 $8d_8$。剩下要核对替换后四块的交错和都为零。

### B. 左上块

在 $W_{10}\oplus V$ 上有 $\mathcal A_x=\Theta R_x\Theta K$ 和 $\Theta K\Theta=\Gamma$。故

$$
 \operatorname{Alt}(\mathcal A_x\mathcal A_y-8 U_xV_yK)
 =8\big(\mathcal C_{xy}-\operatorname{Alt}(U_xV_y)\big)K .
$$

经同一替换后这就是正文第六节的恒等式。

### C. 右上块

要计算 $\operatorname{Alt}(\mathcal A_xU_y+U_x h\theta_y)$。使用缩写

$$
 m_x=vT_xE,\qquad n_x=HT_x f .
$$

由 $I=Ev+fH-EH$ 可得

$$
 T_yE=E(m_y-J_y)+fJ_y,\qquad
 HT_xT_yE=J_x m_y+(n_x-J_x)J_y .
 \tag{12}
$$

十层输出行除以 $h$，用式 (2) 第三行消去交错和中的 $D_x L_y$。所得 $L_x$ 的右系数为

$$
 -P_yE+fu_y-\gamma E(\nu_y+m_y+d u_y)
 +\gamma(f\nu_y/c+T_yE)+E\theta_y .
$$

把式 (12) 代入，$E$ 与 $f$ 的右系数分别化为
$\theta_y-a_y-\gamma(\nu_y+J_y+d u_y)$ 和
$u_y-t_y+\gamma(\nu_y/c+J_y)$，均为零。

十层输出行余下部分是 $\varepsilon f$ 乘以下矩阵的交错和：

$$
\begin{aligned}
 Z_{xy}={}&b_xu_y+u_x\theta_y
 -\gamma\tau_x(\nu_y+m_y+d u_y)
 +\gamma H(P_xT_y+T_xP_y)E\\
 &-\gamma(\nu_x+n_x)u_y
 -\gamma^2(n_x\nu_y/c+HT_xT_yE).
\end{aligned}
$$

由式 (12) 以及 $HP_x=a_xH+t_xv$、$P_yE=Ea_y+ft_y$，
含 $m_y$ 和 $n_x$ 的项分别消去，得到

$$
 Z_{xy}=b_xu_y+u_x\theta_y-\gamma\tau_x(\nu_y+d u_y)
 +\gamma(a_xJ_y+J_xa_y)-\gamma\nu_xu_y+\gamma^2J_xJ_y .
$$

再代入式 (9) 第二个表达式及 $u_x=t_x-\gamma J_x-\gamma\nu_x/c$，得

$$
 Z_{xy}=b_xt_y+t_xb_y-t_xt_y
 -(\gamma/c)(b_x\nu_y+\nu_xb_y)
 +\gamma^2(1/c^2-1/c)\nu_x\nu_y .
$$

这是对称的对角表达式，交错和为零。

九层输出行除以 2，式 (6) 的右下格抵消一项 $P_xT_yE$ 后，需取交错和的矩阵为

$$
\begin{aligned}
 &-T_xP_yE+(f\nu_x+T_xf)u_y
 -\gamma T_xE(\nu_y+m_y+d u_y)+f b_x\nu_y/c\\
 &\qquad +\gamma T_x(f\nu_y/c+T_yE)+(f\nu_x/c+T_xE)\theta_y .
\end{aligned}
$$

再次用式 (12)，$T_xE$ 与 $T_x f$ 的右系数恰是本节十层计算中已经为零的两个系数。剩下 $f$ 右边的矩阵是
$\nu_xu_y+b_x\nu_y/c+\nu_x\theta_y/c$。由式 (9) 化成
$(b_x\nu_y+\nu_x b_y)/c-\gamma^2d\nu_x\nu_y/c^2$，交错和为零。

### D. 左下块

按正文第 6.3 节作对偶，新的 $\mathcal A_x$ 是 $K^{-1}\mathcal A_x^\top K$，新的 $U_x$ 是 $V_x^\top/c$，新的 $\theta_x$ 是 $\theta_x^\top$。对偶保留式 (6) 的替换规则，因为 $W_x$ 对称，第二个非对角格与第一个互为转置，右下格在转置时交换两个标签。因此把上一节所得右上块恒等式左乘 $cK$ 再转置，交换标签并乘 $-8$，即得所需左下块恒等式。

### E. 右下块

除以 $h^2$ 后，右下块是下式的交错和：

$$
\begin{aligned}
 &\gamma c\big\{-H(P_xT_y+T_xP_y)E
       +(\nu_x+n_x)u_y+u_x(\nu_y+m_y)+d u_xu_y\big\}\\
 &\quad+\gamma^2\big\{\nu_x\nu_y/c+\nu_x m_y+n_x\nu_y+cHT_xT_yE\big\}
       +\theta_x\theta_y .
\end{aligned}
$$

用式 (12) 后，$m_y$ 的左系数为
$\gamma c(-t_x+u_x+\gamma J_x+\gamma\nu_x/c)=0$，$n_x$ 的右系数同理。余式为

$$
 \gamma c\big\{-a_xJ_y-J_xa_y+\nu_xu_y+u_x\nu_y
                   +d u_xu_y-\gamma J_xJ_y\big\}
 +\gamma^2\nu_x\nu_y/c+\theta_x\theta_y .
$$

令 $s_x=t_x-\gamma\nu_x/c$ 和 $z_x=a_x+\gamma(\nu_x+d s_x)$，两者均对角。展开
$u_x=s_x-\gamma J_x$ 和 $\theta_x=z_x+\gamma cJ_x$。$J_y$ 的左系数为 $\gamma c(-a_x-\gamma\nu_x-\gamma d s_x+z_x)=0$，$J_x$ 的右系数同理。$J_xJ_y$ 的系数是 $\gamma c(d\gamma^2-\gamma)+\gamma^2c^2=0$。余下的
$\gamma c(\nu_xs_y+s_x\nu_y+d s_xs_y)+\gamma^2\nu_x\nu_y/c+z_xz_y$
有零交错和。式 (11) 得证。

### F. 将基切片换成任意可逆组合

令 $\iota$ 是原 $n$ 维空间到扩张空间的嵌入，$\pi$ 是对应投影。记 $A_w=\pi\mathcal B_w\iota$。在这一节中，标签系数已按附录 A 的说明调整，所以 $A_w=\Theta\widehat M_w\widehat D^{-1}\Theta^{-1}$。

给定可逆 $A_z$，先临时把 $\mathcal B_z$ 换成 $\mathcal B_z+tI$，同时把 $A_z$ 换成 $A_z+tI$。在有理函数域 $\mathbb Q(t)$ 上两者均可逆，式 (11) 不变。下面暂时省略这个 $tI$。置 $F=\iota A_z^{-1}\pi$，则

$$
 (F-\mathcal B_z^{-1})\mathcal B_z\iota=0 .
$$

$\mathcal B_z\iota$ 有 $n$ 个独立列，故 $\operatorname{rank}(F-\mathcal B_z^{-1})\le b$。于是

$$
 \operatorname{Alt}(A_x A_z^{-1}A_y)
 =\operatorname{Alt}(\pi\mathcal B_x F\mathcal B_y\iota)
$$

中的 $F$ 换成 $\mathcal B_z^{-1}$ 至多增加 $2b$ 的秩预算。再用

$$
 [\mathcal B_w,\mathcal B_z^{-1}]
 =-\mathcal B_z^{-1}[\mathcal B_w,\mathcal B_z]\mathcal B_z^{-1}
$$

分别换过两项中的逆矩阵，最后使用一次 $[\mathcal B_x,\mathcal B_y]$，总计再用 $3e$。左侧矩阵在 $t=0$ 处定义良好，故超过该秩的所有子式在 $t=0$ 仍为零。撤去共轭和共同的右乘可逆矩阵，得到式 (8)。

这一步没有要求扩张后的基切片在 $t=0$ 可逆。式 (11) 只控制两两交换子的秩，尚未给出精确交换的扩张或一组共同的对角化因子。

### G. 与偶数扰动的关系及复核范围

式 (4) 对二元输出给出 $K_I=2T_I^{10}+hG_I$，所以模 2 为零。统一乘数 $m$ 的改动不改变这一点，因为原二元十层方块已经被 $\lambda$ 整除。此例属于一般偶数分支。$hG_I$ 通常不能在模 4 下抛去，因而与[两星定理](README.md)并不矛盾。

扩张四个块的系数经另一组独立的非交换符号计算复核。另见 [verify_rational.py](verify_rational.py) 的有理矩阵检验。该脚本在式 (6) 替换后，将顶层方向写为 $(\varepsilon,L_x,L_y)$ 三个形式槽，另加九元层与扩张层。对作用在 $L_y$ 上的 $D_x$，可用 $L_yP_x$，因为式 (2) 使省略项在交错后消失。清去公因子分母后，关于 $d$ 的系数次数至多 5。测试采用六个 $d$ 值，标签取零及两个对角阵和一个对称阵的全体基。以上复核没有取代逐项同余及秩损失的纸面推导。如何将多组误差同时计秩见[外幂检验](koszul.md)。
