# 同一个对称分解同时交付三个方向的全单点与整颗二元星

设 $k\ge11$，$j$ 是指定星心，$\mathscr C=\{\varnothing,\{j\}\}\cup\{\{i\},\{j,i\}:i\ne j\}$。记
$$
 n=\sum_{s\le10}\binom ks,\quad M=\binom k9,\quad h=\binom k8 .
$$

**定理。** 在原始 $2^{32}$ 逐系数模型，存在同一份合法的完全对称整数提升和一个有理对称分解
$$
 Q=\sum_{\ell=1}^r\alpha_\ell v_\ell^{\otimes3},\qquad
 r\le n+M/2+O(h),
$$
使 $Q$ 在**任意一个槽属于 $\mathscr C$、另外两槽任意**的全部条目都与该提升精确相等。结合已有的[空和单点下界](../../RKF-Limit/stronger.md)，这个消费者问题的额外主系数恰为 $1/2$。第 7 节还证明可以不用精确加宽。先在幺模基中构造，因 $\mathscr C$ 对取子集封闭，结论也适用于原始 XOR 坐标的相同集合族。

本页允许重新选取主列和提升。前轮 [A 的全单点构造](../../RKF-Lift2/A/joint.md) 给出了普通点上的剪切和低层延伸方法，[已知固定主项的星形障碍](../../RKF-Extension/construct/extend.md) 说明若固定该文指定的左右部分和输出权重，直接延伸会付出额外主项。本页把星心独立出来，在九层使用两个共同谱方向，把一个方向和差商相连。未要求保留 [B 的固定模四模板](../../RKF-Lift2/B/README.md)，也未给出全部标签的半宽乘法算法。

## 1. 普通点分层与逐项精度

将星心 $j$ 以外的 $l=k-1$ 个点称为普通点。普通点上的十、九、八层分别为 $T,U,V$，维数 $N_0,M_0,h_0$。用下标 $0,1$ 表示是否含星心。全部行列先按下列空间排列
$$
 \mathcal H=T_0\oplus U_0\oplus U_1,\qquad
 \mathcal V=V_0\oplus V_1,\qquad
 \mathcal L=\{\text{普通点数至多七的坐标}\}.
$$
大小超过十的坐标可以统一置零，因为原表非零时并集每点至少出现两次，赋值至少 $3\cdot11$。$\dim\mathcal L=O(k^7)$。每个消费者在含有一侧 $\mathcal L$ 的位置可逐片按行列分解修正，合计 $O(h)$ 项。

对原坐标 $3^{|x\oplus y\oplus z|}$ 在每一点的三个槽都取 $e_0,e_1-3e_0$，其单点表为 $1,0,q,qb$，$q=-8,b=-6$。置 $\gamma=q/b^2=-2/9$。把每个条目除以
$\gamma^9 b^{|S|+|S'|+|I|}$。在该尺度上目标为零或 $\gamma^{|S\cup S'\cup I|-9}$，取决于是否有只出现一次的点。**误差所需的二进赋值**为
$$
 23-|S|-|S'|-|I|.                                             \tag{1}
$$
记星心的两个局部矩阵为
$$
 K_0=\begin{pmatrix}1&0\\0&\gamma\end{pmatrix},\qquad
 K_1=\begin{pmatrix}0&\gamma\\\gamma&\gamma\end{pmatrix}.
$$
消费者记作 $(i,\alpha)$，其中 $i$ 为一个普通点或空号 $*$，$\alpha=0,1$ 为星心状态。

沿用包含矩阵 $\varepsilon:U\to T,\ F:V\to U,\ G:V\to T$，$\partial=\varepsilon^\top,\ R=FF^\top$。普通点的含位投影为 $D_i,P_i,P_i^-$，依次作用在 $T,U,V$，空号取单位阵。记
$$
 L_i=D_i\varepsilon-\varepsilon P_i,\qquad
 B_i=P_i F-FP_i^- .
$$
这两者各只添加指定点，空号均为零。对 $\mathcal H,\mathcal H$，真实目标是
$$
 \begin{array}{c|c}
 \text{块}&\text{目标}\\\hline
 T_0,T_0&\gamma(K_\alpha)_{00}D_i\\
 T_0,U_b&\gamma(K_\alpha)_{0b}L_i\\
 U_b,U_e&(K_\alpha)_{be}P_i .
 \end{array}                                                  \tag{2}
$$
对 $\mathcal H,\mathcal V$，真实目标在 $T_0,V_e$ 为零，在 $U_b,V_e$ 为 $(K_\alpha)_{be} B_i$。均直接按逐点表核对。设消费者为 $*$ 时，带 $\mathcal V$ 的全部残差只有两张，按低层维数直接处理。

## 2. 两个谱方向与主列

按某个固定的 $\lfloor l/2\rfloor$ 元点集的占用奇偶给普通九元集分色。较大类记为 $A$，较小类记为 $B$。类差为 $(1-x^2)^{\lfloor l/2\rfloor}(1+x)^{l\bmod2}$ 的九次系数的绝对值，所以 $|A|=M_0/2+O(k^4)$。把 $B$ 单射至 $A$，对应矩阵为 $U_*$。依 $A,B$ 分块置
$$
 J=\begin{pmatrix}0&0\\-U_*^\top&I_B\end{pmatrix},
 \quad C=I-J,\quad JJ^\top=2\Pi_B,\quad C[:,B]=0 .
$$
$\Pi_B$ 是 $B$ 上的坐标投影。其余标量为
$$
 d=l-18,\quad c=1-\gamma d,\quad a=1-2\gamma,\quad
 \theta=-\gamma/c,\quad \kappa=c/(1-\theta),\quad
 \nu=-\theta\kappa,\qquad t=8 .
$$
$c,a,1-\theta$ 都是二进单位。两条谱行取 $u=(1,\theta)^\top,v=(1,1)^\top$，有
$$
 \kappa uu^\top+\nu vv^\top=\begin{pmatrix}c&0\\0&\gamma\end{pmatrix},
 \qquad
 \theta\kappa uu^\top+\nu vv^\top=
 \begin{pmatrix}0&\gamma\\\gamma&\gamma(1+\theta)\end{pmatrix}.   \tag{3}
$$
后一式仅右下角和 $K_1$ 相差赋值二，恰好符合后面的精度。取同一高层剪切
$$
 S=\begin{pmatrix}
 I&\gamma\varepsilon J&-\theta\varepsilon C\\
 0&I&0\\0&0&I
 \end{pmatrix}.                                               \tag{4}
$$
下面在剪切后写列。使用时只对高层行向量所在的三个分块乘 $S^{-1}$，八层两块保持原样。

**十层列。** 对 $b\in T$ 取
$$
 Z_b=(e_b,\partial e_b,0\,;\ aG^\top e_b,0).
$$
**九层列。** 对 $s\in U,\ w\in\{u,v\}$ 取
$$
 Y_s(w)=(0,w_0e_s,w_1e_s\,;\ aw_0 F^\top e_s,aw_1 F^\top e_s),\qquad
 r_s=(0,Re_s,0\,;\ 0,0).
$$
定义
$$
 X_s=(-\gamma\varepsilon C e_s,0,0\,;\ 0,0)-(\gamma\kappa/c)r_s .
$$
对消费者 $x$ 记 $p=P_i[s,s]$，使用以下系数，其中 $\zeta_x$ 是十层的对角权重阵。
$$
\begin{array}{c|cccc}
 x&\zeta_x&\rho_x(s)&\sigma_x(s)&\tau_x(s)\\\hline
 (*,0)&\gamma I&1&1&1\\
 (i,0)&\gamma D_i/a&(p-\gamma/c)/a&(p-\gamma/c)/a&p/a\\
 (*,1)&0&\theta&1&\theta\\
 (i,1)&0&\theta p&p&\theta p
\end{array}                                                    \tag{5}
$$
表中 $(i,0)$ 和 $(i,1)$ 的 $i$ 均指普通单点。下表给出全部固定列及其平方权重。记 $Y=Y_s(u)$。
$$
\begin{array}{c|l|l}
 \text{指标}&\text{列}&\text{权重}\\\hline
 b\in T & Z_b &\zeta_x[b,b]\\
 s\in U &Y_s(v)-(\gamma/c)r_s &\nu\sigma_x(s)\\
 s\in B &Y-(\gamma/c)r_s &\kappa\rho_x(s)\\
 s\in A &Y+tX_s&\tau_x(s)/t\\
 s\in A &Y&\kappa\rho_x(s)-\tau_x(s)/t
\end{array}                                                    \tag{6}
$$
共有 $N_0+2M_0+|A|=n+M/2+O(h)$ 列。差商在合并后提供
$\tau_x(s)(Y X_s^\top+X_s Y^\top)+t\tau_x(s)X_s X_s^\top$。
最后一项只在高层上出现，逐项赋值至少五，满足 (1)。在 $A$ 的 $u$ 行上把 $R$ 修正放在差商里，可避免十乘九块多出 $\gamma^2\varepsilon C P_iR$。

## 3. 合并计算和小成本等价

下文 $A_x\simeq B_x$ 表示差族作为两输入和消费者三个槽的张量，**总有理秩**为 $O(h)$。因此可以在相应分块上精确校正。乘固定矩阵、转置、有限次加法保留该关系。固定的秩 $O(h)$ 矩阵乘同一个消费者标量函数可以删去。$P_i^-$ 对应的整个对角矩阵族只有 $h_0$ 项。逐普通点秩 $O(k^7)$ 的误差也可删去。没有把任意逐点秩 $O(h)$ 的误差直接合并。

一个需要的特殊式是
$$
 R P_i R\simeq0.                                               \tag{7}
$$
只要看 $F^\top P_i F$。在八层对角上逐坐标展开。非对角只有形为 $W+x,W+y$ 的位置，$|W|=7,\ x\ne y$，系数为 $i\in W+x+y$ 的指示数。对每个 $W$，分别按 $i\in W,\ i=x,\ i=y$ 分解，第一类是全一矩阵扣掉对角，第二三类逐 $x$ 或逐 $y$ 展开并扣去相等位置。每个 $W$ 至多 $O(k)$ 项。带 $\Pi_A$ 或 $\Pi_B$ 的 $R\Pi_A P_i R,R\Pi_B P_iR$ 也成立，只需按 $x,y$ 是否属于固定染色点集再分常数类。等价地，可以从一开始把 $A$ 类缺少的二次项按此式添回。

设 $\mathcal B=\operatorname{diag}(I-\gamma R/c,I)$ 作用在 $U_0,U_1$，简记 $Q_i=P_i-\gamma I/c$。规约 (6) 时可采用如下三步。

1. 十层贡献照常保留。
2. 两条谱行都先按 $Y_s$ 作平方，在 $U_0,U_1$ 端用 $\mathcal B$，在 $V_0,V_1$ 端保持 $aF^\top$ 不动。这样在 $B$ 的 $u$ 行和所有 $v$ 行上完全一致。在 $A$ 的 $u$ 行上，差商的 $r_s$ 一次项本该按 $\rho_x$ 计，实际按 $\tau_x$ 计。两者只在 $(i,0)$ 相差与 $s,i$ 无关的常数，所乘矩阵经过 $R\Pi_A$，秩 $O(h)$。二次项差按 (7) 校正。
3. 补上差商的十层交叉项，高层对九层以及高层对八层分别是
$$
 -\gamma\varepsilon C\operatorname{diag}(\tau_x)\,(I\ \theta I),
 \qquad
 -a\gamma\varepsilon C\operatorname{diag}(\tau_x)\,(F\ \theta F).
                                                               \tag{8}
$$
交叉项另一侧是原始 $Y_s$，这里不乘 $\mathcal B$。舍去的 $t\tau_x X_s X_s^\top$ 仅按赋值处理。

因此谱行部分在高层的 $U,U$ 块为 $\mathcal B\mathcal K_x\mathcal B^\top$，在 $U,V$ 块为 $a\mathcal B\mathcal K_x\operatorname{diag}(F,F)$。由 (3) 有
$$
 \begin{array}{c|c}
 x&\mathcal K_x\\\hline
 (*,0)&\operatorname{diag}(cI,\gamma I)\\
 (i,0)&\operatorname{diag}(c Q_i,\gamma Q_i)/a\\
 (*,1),(i,1)&
 \begin{pmatrix}0&\gamma\\\gamma&\gamma(1+\theta)\end{pmatrix}
 \otimes P_i .
 \end{array}                                                   \tag{9}
$$

## 4. 逐块核对高层

记“达到精度”表示允许先作 $\simeq$ 意义下的校正，再按 (1) 比较。撤销剪切时 $U_0$ 进入 $T_0$ 多乘一份 $\gamma$，$U_1$ 进入 $T_0$ 多乘一份 $\theta$，所以各块已达到的精度不会下降。可以在剪切后的坐标与 $S$ 作用于 (2) 两边的目标比较。

### 4.1 空片

空片 $UU$ 给出 $\gamma\partial\varepsilon+cI\simeq I$ 和 $\gamma I$，混合块为零。这里
$\partial\varepsilon=dI+R$。$TU_0$ 给出 $\gamma\varepsilon-\gamma\varepsilon C=\gamma\varepsilon J$，$TU_1$ 为 $-\gamma\theta\varepsilon C$，恰好是剪切后的目标。$TT$ 的目标额外有
$\gamma^2\varepsilon JJ^\top\partial+\gamma\theta^2\varepsilon CC^\top\partial$，赋值至少三，使用了 $JJ^\top=2\Pi_B$。这满足空片十十块精度三。

### 4.2 普通单点

需要的包含计数为
$$
 \partial D_i\varepsilon
 =dP_i+I-2P_i+P_i R+R P_i-FP_i^-F^\top .                     \tag{10}
$$
在两个九元集相等时按是否含 $i$ 计其含 $i$ 的十元超集，在相差一次换点时只需检查并集是否含 $i$，其余条目为零。由 (7)、(9)、(10)，$U_0U_0$ 的总和为
$$
 \frac1a\left[\gamma\partial D_i\varepsilon+
  c(I-\gamma R/c)Q_i(I-\gamma R/c)\right]\simeq P_i .
$$
$U_0 U_1$ 精确为零，$U_1 U_1$ 为 $\gamma Q_i/a$，与 $\gamma P_i$ 的差赋值至少二，正合 (1)。

$TU_0$ 为 $\gamma(D_i\varepsilon-\varepsilon C P_i)/a$，目标是 $\gamma(L_i+\varepsilon J P_i)$。两者之差赋值至少三，因为 $a-1=-2\gamma$。$TU_1$ 为 $-\gamma\theta\varepsilon C P_i/a$，目标为 $-\gamma\theta\varepsilon C P_i$，精度二足够。$TT$ 为 $\gamma D_i/a$，目标中剪切附加项均有赋值至少二，精度也只要求二。

### 4.3 星心单点及二元星

统一令 $P_*=I$。$UU$ 的左上块为零。交叉块为
$\gamma(I-\gamma R/c)P_i$，目标为 $\gamma P_i$。对星心单点，额外项为固定低秩矩阵，直接精确修正。对二元星，额外项有赋值二，要求正好为二。右下块的额外项 $\gamma\theta P_i$ 也合格。

$TU_0$ 为 $-\gamma\theta\varepsilon C P_i$，恰等于剪切后目标。这个等式同时使用了 (3) 的第一坐标和 (4) 的最后一列。$TU_1$ 为 $-\gamma\theta^2\varepsilon C P_i$，目标为
$$
 \gamma^2 L_i+\gamma^2\varepsilon J P_i-\gamma\theta\varepsilon C P_i .
$$
每项赋值至少二，星心单点要求二，二元星只要求一。$TT$ 为零，剪切后目标各项赋值至少三。高层所有情况核对完毕。

## 5. 八层不能逐片花 $O(h)$，这里统一抵消

仅需处理普通单点 $i$ 和二元星 $ji$。下式均是整个消费者族的低成本等价
$$
 P_i F\simeq B_i,\qquad D_i G\simeq\varepsilon B_i,\qquad
 R B_i\simeq0,\qquad \partial D_i G\simeq d B_i .               \tag{11}
$$
前两式来自 $P_iF=B_i+FP_i^-$ 和 $D_iG=\varepsilon B_i+GP_i^-$。第三式由 $F^\top B_i$ 直接得到。在八元列 $S$ 上若 $i\notin S$，删去刚添的点得到 $S$，或删去一个旧点得到含 $i$ 的八元行。若 $i\in S$ 则列为零。故 $F^\top B_i-I$ 只支撑含 $i$ 的八元行，逐点秩至多 $\binom{l-1}7$。这就证明第三式，第四式再用 $\partial\varepsilon=dI+R$。

### 5.1 普通单点

在 $\mathcal H,\mathcal V$ 块，(6) 的十层列产生 $T_0,V_0$ 上的 $\gamma D_iG$ 和 $U_0,V_0$ 上的 $\gamma\partial D_iG$。合并 (8)、(9)、(11)，得到
$$
 \begin{pmatrix}
 \gamma\varepsilon J B_i&-\gamma\theta\varepsilon C B_i\\
 (\gamma d+c) B_i&0\\
 0&\gamma B_i
 \end{pmatrix}
 =
 S\begin{pmatrix}0&0\\ B_i&0\\0&\gamma B_i\end{pmatrix}
 \qquad\text{模 }\simeq .
$$
此处 $\gamma d+c=1$。因此两种八层输入都可精确校正。

### 5.2 二元星

十层列的权重为零。按 (8)、(9)、(11)，主项模 $\simeq$ 为
$$
 \begin{pmatrix}
 -a\gamma\theta\varepsilon C B_i&-a\gamma\theta^2\varepsilon C B_i\\
 0&a\gamma B_i\\
 a\gamma B_i&a\gamma(1+\theta)B_i
 \end{pmatrix}.
$$
剪切后目标为
$$
 \begin{pmatrix}
 -\gamma\theta\varepsilon C B_i&
 (\gamma^2\varepsilon J-\gamma\theta\varepsilon C)B_i\\
 0&\gamma B_i\\
 \gamma B_i&\gamma B_i
 \end{pmatrix}.
$$
左上差赋值至少四，需要三。右上差赋值至少二，需要二。中右和左下差赋值至少三，需要三。右下差赋值至少二，需要二。中左恰为零。这里必须让 $a=1-2\gamma$ 保留到八层，且星心两个谱方向的斜率要同时用于高层和八层。

### 5.3 八层对八层

八层部分在差商中不变，故所有主项均为固定矩阵、$F^\top P_i F$ 或 $G^\top D_i G$ 的常数倍，分别置于四个块内。后二者均有总成本 $O(h)$。事实上其 $(S,S')$ 条目是包含 $S\cup S'\cup\{i\}$ 的指定大小集合数。按 $i\in S\cup S'$ 是否成立，可写成
$$
 K_0'+P_i^- K_1'+K_1'P_i^--P_i^- K_1'P_i^-
$$
的形式，$K_0',K_1'$ 仅依赖 $|S\cup S'|$。前三项逐行列只需 $O(h)$，最后一项逐点秩至多 $\binom{l-1}7$。真实目标在普通八层坐标上为对角阵，四个块也合计 $O(h)$。因此整张残差可精确补齐。

## 6. 三个方向共用一套列

先把 (6) 每个固定列撤销剪切，填到 $\mathcal H\oplus\mathcal V$。在 $\mathcal L$ 中属于 $\mathscr C$ 的坐标上，填入该列对应的切片权重，其他 $\mathcal L$ 坐标取零。对每列取一次三次幂。这样无需复制主列，就在三个方向上同时产生 (6) 的所有指定主块。

前文按总成本 $\simeq$ 得到的每个修正都放在恰好一个槽属于 $\mathscr C$ 的位置，三个方向按置换对称填入。若修正只在两个输入槽合计后才对称，先与其转置平均。含 $\mathcal L$ 的其余行列中，只要有槽属于 $\mathscr C$，逐消费者按行列直接将差额补至理想值，每个消费者 $O(k^7)$ 项。为避免重叠，可按三个槽分别落在 $\mathscr C,\mathcal L\setminus\mathscr C,\mathcal H\oplus\mathcal V$ 的哪一类划分，先限制到一个有序块，再对其相异置换补入，最后对同类槽平均。这里类别数固定。每个对称化纯张量由有理极化恒等式展开为常数个三次幂。这样附加总成本仍是 $O(h)$。

还原三个槽的缩放。已覆盖位置由 (1) 保证逐系数满足原合同，均为二进整。未覆盖位置的提升独立采用原值。选一个公共正奇数，清去提升的全部奇分母且自身模 $2^{32}$ 为一，将提升和有理分解一同乘以它。还原幺模基后就得到定理中的整数提升与有理对称分解。在算法记账时，有理分解中各项余下的奇分母也可用同一方式清除，二分母用统一精确加宽处理。

**边界。** 这里对 $\mathscr C$ 没有压缩行列，三个方向按同一星心交付。剩余位置独立采用原值这一操作用于构造完整合法提升，未证明 $Q$ 在这些位置等于该提升。尤其多个不同星心的全部二元标签、全标签共同分解和指定旧配对模板下的同一问题仍未由此解决。

## 7. 去掉精确加宽

这里给一个更强的记账方式。记 $\mathcal O=\mathbb Z_{(2)}$。将第 6 节的主项改为每个三次幂系数取 $1/2$，该列在 $\mathscr C$ 上的切片权重全部翻倍。已经核对的平方读出逐项不变。每列在 $\mathscr C$ 上的分母至多含 $2^2$，其他坐标都在 $\mathcal O$。把每个槽的 $b^{|S|}$ 放入线性型，再将线性型乘四，同时把总标量改成 $\gamma^9/(2\cdot4^3)$。于是每个线性型在 $\mathcal O$ 中，每个主项的标量还被四整除。

检查附加项时直接在还原后的幺模坐标中计数。第 3 至第 5 节的所有 $\simeq$ 校正，均由 $\mathcal O$ 上的固定矩阵、包含矩阵和有整数条目的行列展开而成。乘回尺度时标量 $\gamma^9$ 足够提取四。以八层为小端的整块直接修正，或者消费者切片中有 $\mathcal L$ 端的整块直接修正，则逐行列使用真实差额。除三个空集的位置外，理想表条目要么为零，要么含至少一份 $-8$，主项之和被四整除。因此这些直接差额也可先提取四再按行列展开。三个空集同时出现的位置单独用一个纯三次幂处理。

可先把各有序修正分块做成一个总和，令每个块只填一次。该总和是对称张量，除已单独处理的空空空外，它写成了 $O(h)$ 个 $4\,u\otimes v\otimes w$ 之和，其中向量均在 $\mathcal O$ 中。将整个总和作一次六置换平均。每个纯项变成 $4/6$ 乘以六种排列之和，而六种排列之和由 $(u+v+w)^{\otimes3}$ 减去三个两项和的三次幂、再加三个单项三次幂得到。$4/6=2/3\in\mathcal O$，故权重和因子都能在 $\mathcal O$ 中实现。高高修正在作此处理前确实可取对称的有序矩阵，直接使用第 3 节两项互转置的线性修正及对称二次修正即可，避免额外平均。

最后给每个线性型单独清奇分母，并给整个提升和分解选取模 $2^{32}$ 为一的公共奇数倍，清除剩下所有奇分母。这样在已交付条目上拥有真正的整数分解。也可直接逐因子取模 $2^{32}$，无需保护位。

## 8. 脚本核对范围

运行 `python -B -X utf8 -W error check_star.py`。该脚本用八倍缩放值模 $4096$ 计算，先从 (6) 的实际列和权重形成平方，扣除第 3 至第 5 节给出的低成本校正，再撤销剪切与原始逐点表直接比较。没有用 (2) 代替逐点目标。

| $k$ | 检查的主列数 | 实际核对系数数 | 范围 |
|---:|---:|---:|---|
| 11 | 26 | 47,502 | 全部 $\mathcal H,\mathcal H$ 和普通点非空的 $\mathcal H,\mathcal V$ |
| 12 | 151 | 1,229,844 | 同上 |
| 13 | 616 | 85,050 | 每个消费者均测试，按行列分块抽样 |
| 14 | 2,081 | 91,800 | 同上 |

另外在 $k=11,12,13$ 对每个普通点检查了 (7) 所用的染色非对角公式、(10)、(11) 的支撑断言和第 5.3 节的八层双侧计数恒等式。直接按维数补齐的空号八层块、更低输入块及渐近总秩由正文证明。脚本没有枚举整张 $2^k$ 维三阶表，也没有假定各差商项单独可先模二约化。
