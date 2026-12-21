# 二元输出的两星检验

**结论。** 对每个二元输出，若十元层扰动满足 $K_{ij}\equiv2T_{ij}\pmod4$，则

$$
r-n\ge\binom{k-2}{9},\qquad
n=\sum_{j=0}^{10}\binom kj.
$$

这个分支在纯字与允许任意精确加宽的模型中都存在匹配上界。因此，**在此分支内最小化**所得的 $(r-n)/\binom k9$ 收敛到 1。第 5 节给出一个更宽的偶数分支，在那里二元交换子的这一位会全部消失。无限制最优值仍未确定。

| 问题 | 这份研究草稿得到的结果 |
|---|---|
| 一对共享叶点的二元输出 | 给出八次规模的秩信号 |
| 两个中心的全星求和 | 对 $2T_z$ 分支给出精确极限 1，允许第 3 节列出的更宽误差 |
| 加上 $2\varepsilon L_z^\top$ 或统一转置 | [单点与二元共用补空间](shadow.md)给出下极限至少 $19/32$ |
| 任意偶数扰动，尝试最大化一个交换子的秩 | [同一个有理提升反例](rational.md)表明即使允许换可逆基切片，靠这条秩界也不能把常数推过 $1/2$ |
| 同时使用大量输出切片 | [外幂秩检验](koszul.md)对固定数量切片或居中外幂次数也有相同限制 |

最后两项限制的是证明方法。反例仍可能需要很多秩一乘积，不代表已经把原问题上界降至 $1/2$。

## 1. 模型与记号

取 $k\ge11$，$\lambda=2^{32}$，$q=-8$，$h=-6$。目标张量为 $3^{|x\oplus y\oplus z|}$。计数模型要求秩一整数张量的和逐系数同余于 $2^d$ 倍目标，模数为 $2^d\lambda$。纯字取 $d=0$。除以 $2^d$ 得到目标的整数提升，有理秩不超过乘积数 $r$。取每位每轴上的幺模基 $e_0,e_1-3e_0$ 后，按三个比特的和，本地系数为 $(1,0,q,qh)$。

左右保留大小至多 10 的子集，记第 $u$ 层为 $W_u$。取未扰动的空切片 $D[S,S]=q^{|S|}$，输出切片 $M_z=DA_z=A_z^\top D$。单点算子 $A_i$ 在缺 $i$ 时添位，在含 $i$ 时以系数 $q$ 删位、以系数 $h$ 原地保留。$A_{\{i,j\}}$ 必须先在完整空间乘两次再截断。对二元切片按整数边权 $z_{ij}$ 线性组合，记为 $A_z$。

同一提升给出 $D'=D+\lambda F$，$M'_z=M_z+\lambda G_z$，定义 $K_z=G_z[10,10]$。这些矩阵不要求对称。记 $s=r-n$，$M=\binom k9$。奇分母有理数环记为 $\mathcal R=\mathbb Z_{(2)}$。

令 $Q_z^{(u)}$ 在 $W_u$ 上取对角值 $\sum_{\{i,j\}\subseteq S}z_{ij}$，简记 $Q_z=Q_z^{(10)}$。$T_z$ 是十元层上按边权交换一个已占端点与一个未占端点的矩阵。定义 $L_z:W_9\to W_{10}$ 为

$$
L_z e_S=\sum_{a\notin S}\left(\sum_{u\in S}z_{au}\right)e_{S+a}.
$$

由两次添删位直接得到

$$
A_z[10,10]=h^2Q_z+qT_z,\quad A_z[10,9]=hL_z.
$$

## 2. 交换子用到模 64

$D'$ 可逆，因为 $\lambda FD^{-1}$ 的条目被 4 整除。左乘 $D(D')^{-1}$ 把空切片化为 $D$，记新切片为 $\widehat M_z=M_z+\lambda\widehat G_z$。则

$$
\widehat G_z=(I+\lambda FD^{-1})^{-1}(G_z-FA_z).
$$

$A_z$ 的所有十层输入列均被 4 整除，包括落入九层的 $qh$ 项和八层的 $q^2$ 项。因此 $\widehat G_z[10,10]\equiv K_z\pmod4$。

对任意两个组合 $x,y$，设
$$
C_{xy}=\widehat M_xD^{-1}\widehat M_y-
        \widehat M_yD^{-1}\widehat M_x .
$$
有 $\operatorname{rank}_{\mathbb Q} C_{xy}\le2s$。证明用块矩阵
$$
\begin{pmatrix}
0&D&\widehat M_x\\
-D&0&\widehat M_y\\
-\widehat M_x&-\widehat M_y&0
\end{pmatrix}.
$$
每个纯张量贡献的秩至多为 2。左上两层块可逆，Schur 补给出 $C_{xy}$ 或其相反数，故 $2n+\operatorname{rank} C_{xy}\le2r$。这一论证允许空切片权重为零。

令 $R_z=\widehat M_z/q^{10}$。只需其第一块行和第一块列，它们都在 $\mathcal R$ 中。若 $K_z$ 为偶数，写
$$
E_z=K_z/2-T_z\pmod2.
$$
任选 $E_z$ 的整数代表，则
$$
R_z[10,10]\equiv36Q_z+8E_z\pmod{16},\quad
R_z[10,9]\equiv hL_z,\quad
R_z[9,10]\equiv hL_z^\top\pmod4.
$$

计算 $C_{xy}[10,10]/q^{10}$，中间第 $u$ 层的权重为 $q^{10-u}$。

* $u\le8$ 的权重均被 64 整除。
* $u=9$ 的主系数为 $qh^2=-288\equiv32\pmod{64}$。任何一侧改动一个 4 的倍数后，含误差的项都被 64 整除。
* $u=10$ 的两个主对角阵交换。只留下 $36\cdot8\equiv32\pmod{64}$ 的交叉项。

因此下式是整个十元层的精确约化，先除再模 2 合法。
$$
\boxed{\mathcal B_{xy}:=
 \frac{C_{xy}[10,10]}{32q^{10}}\bmod2
 =L_xL_y^\top+L_yL_x^\top+[Q_x,E_y]+[Q_y,E_x].}
\tag{1}
$$
右侧在 $\mathbb F_2$ 上，$[A,B]=AB-BA$。由子式可知 $\operatorname{rank}\mathcal B_{xy}\le2s$。这里取到了 $2^{35}$ 这一位，计算使用的是提升矩阵，并未假定目标本身规定了第 35 位。

## 3. 先看共享一个坐标的输出，再固定两个中心

取中心 $a,b$，叶集 $V=[k]\setminus\{a,b\}$，每个 $S\in\binom V9$ 给出
$$
P_S=e_{S+a},\qquad R_S=e_{S+b}.
$$
先假设 $E_x=E_y=0$。对单对输出 $\{a,u\},\{b,u\}$，在 $P,R$ 交叉块上读到对角值 $\mathbf 1_{u\in S}$。这一块给出 $s\ge\binom{k-3}8$。若只看固定的两条边，这个检验给出的规模是八次。

现在令
$$
x=\sum_{u\in V}\{a,u\},\qquad y=\sum_{u\in V}\{b,u\}.
$$
这是先取两张线性组合切片，再对它们作一次交换子。秩预算仍然只有 $2s$。

$L_x$ 的 $S+a$ 行在九集 $S$ 处系数为 9。其余非零位置都含 $a$ 且不含 $b$。$L_y$ 的 $S'+b$ 行同理，其余非零位置都含 $b$ 且不含 $a$。两者唯一可能的共同位置是 $S=S'$。同时 $L_x$ 在 $S+b$ 行、$L_y$ 在 $S+a$ 行恒零。因此，记 $m=\binom{k-2}9$，
$$
[P\ R]^\top\mathcal B_{xy}[P\ R]
=\begin{pmatrix}0&I_m\\I_m&0\end{pmatrix}.
$$
若按叶点展开，交叉对角元中共有 9 个同叶项和 $9\cdot8=72$ 个异叶项。异叶项合计为偶数，单个异叶项可以非零。直接删除所有不相交边对没有一般性依据。

故
$$
\boxed{s\ge m,\qquad \frac{s}{M}\ge\frac{(k-9)(k-10)}{k(k-1)}.}
\tag{2}
$$

### 实际需要的更弱条件

只需上述两个组合的 $K_x,K_y$ 为偶数。$Q_x,Q_y$ 在 $P,R$ 上分别为 $\operatorname{diag}(I,0),\operatorname{diag}(0,I)$ 模 2。令
$$
U=P^\top(E_x+E_y)R,\qquad V'=R^\top(E_x+E_y)P.
$$
由式 (1) 精确得到
$$
\boxed{2s\ge \operatorname{rank}(I+U)+\operatorname{rank}(I+V')
\ge 2m-\operatorname{rank}U-\operatorname{rank}V'.}
\tag{3}
$$
两个方向分别算秩，不要求互为转置。仅这两块的总秩为 $o(M)$ 就足够推出 $s\ge M-o(M)$。特别地，若每条边的 $K_{ij}$ 是偶矩阵，且模 4 的非对角条目只允许在**交换该边两端**时出现，取值可以随背景和方向改变，则 $U=V'=0$。因为两星都没有边 $\{a,b\}$。这包含任意偶对角改动及 $2T_z$。

还可允许每条边 $e$ 自行指定一个坐标集合 $D_e$。设 $E_e$ 的非零非对角位置 $(T,T')$ 都满足 $e\subseteq T\cup T'$ 且 $T\triangle T'\subseteq D_e$。若 $\sum_e |D_e|=o(k^3)$，仍有 $s\ge M-o(M)$。事实上，对有序中心 $a,b$，把 $b\in D_{\{a,u\}}$ 或 $a\in D_{\{b,u\}}$ 的叶点 $u$ 标为例外。例外数平均至多 $4\sum_e|D_e|/(k(k-1))$。选例外数 $l=o(k)$ 的一对中心，只在行列索引中保留避开例外点的九元集。非例外边无法改变另一个中心，例外边则缺少端点 $u$，故两类都无交叉贡献。式 (3) 在此子块给出 $s\ge\binom{k-2-l}9$。

## 4. 受限类确实具有匹配上界

分支条件是指**同一份整数提升**，仅对模 $2^{32}$ 的输出值谈 $K_z\bmod4$ 不够。下面给出纯字上界并指定代表。允许加宽的模型包含纯字方案。

取 $v=e_0,\ u=e_0+h e_1,\ c=q/h^2=-2/9$。以 $z$ 作为本节的形式变量，置 $\delta=cz$。局部张量为
$$
v^{\otimes3}+zq(011+101+110+h\,111)
=(1+2\delta)v^{\otimes3}-\delta(uvv+vuv+vvu)+\delta u^{\otimes3}.
$$
把右侧写为
$$
d(v+\delta a u)^{\otimes3}+\delta b(u+w v)^{\otimes3}.
$$
整数幂级数 $d,a,b,w$ 由下列四式确定
$$
d+\delta bw^3=1+2\delta,\quad da+bw^2=-1,\quad
\delta da^2+bw=0,\quad \delta^2 da^3+b=1.
$$
常数项为 $(d,a,b,w)=(1,-1,1,0)$。每阶新增系数在四式中的贡献为 $d_j,a_j-d_j,w_j,b_j$，故递推可解。

对 $k$ 个位置取张量积，整式截至 $\delta^{10}$ 再代入 $c$。原式每个 $z^j$ 系数含 $q^j$，故截断模 $\lambda$ 正确。选第二项的位置集合记为 $S$，$|S|=m$。提走 $\delta^m$ 后，余下三轴均只需 $10-m$ 阶。按左、右轴次数 $p,q'$ 合并所有输出，每组至多 $\binom{12-m}{2}$ 项。

$m=10$ 时每组只用 $c^{10}L_S^{\otimes3}$，其中 $L_S$ 在 $S$ 内选 $u$，在外选 $v$。$m=9$ 时，由 $a_0=w_1=-1,d_1=2,b_1=0$，单轴的一阶项为 $-kL_S+2Z_S$，其中 $Z_S\bmod2$ 恒为 $z_0=\sum_i e_{\{i\}}$。该组的目标为
$$
c^9\left(A L_S^{\otimes3}+\beta(Z_S L_S L_S+L_S Z_S L_S+L_S L_S Z_S)\right),
\quad A=1-(k+18)c,\quad \beta=2c.
$$
令 $p=1024,\ t=-\beta p/(\beta-Ap)$，取
$$
r_1=c^9(\beta-At)/(p-t),\qquad r_2=c^9(Ap-\beta)/(p-t).
$$
两项 $r_1(L_S+pZ_S)^{\otimes3}+r_2(L_S+tZ_S)^{\otimes3}$ 的零至二阶矩正确，三阶多出 $-c^9\beta pt Z_S^{\otimes3}$。因 $v_2(p)=v_2(t)=10,\ v_2(p-t)=11$，$r_1,r_2$ 只有奇分母，三阶误差系数赋值 31。所有组至多合用一次 $2^{31}z_0^{\otimes3}$ 修正。

**检查提升的额外两位。** 对上述奇分母向量及已合并的系数，选模 $2^{34}$ 的整数代表。实际纯字执行只需模 $2^{32}$，选择代表不增加乘积。任意两轴都取十元集时，$m<10$ 的原截断项均为零，因为每轴至少需要 $10-m$ 阶，总次数超过预算。$m=9$ 的三阶误差在这两轴上又各增加至少 9 位赋值，原因是 $Z_S$ 在十元集上的非零坐标为 $\pm3h^9$。全局修正也没有十元分量。

故在模 $2^{34}$ 下，二元切片的十层方块只来自 $m=10$。它等于 $c^{10}h^{22}Q_z=q^{10}h^2Q_z$，与目标 $q^{10}(h^2Q_z+qT_z)$ 相差 $-q^{11}T_z=2\lambda T_z$。于是所有二元输出同时满足 $K_z\equiv2T_z\pmod4$。

总数上界为
$$
\binom k{10}+2\binom k9+
\sum_{m=0}^{8}\binom km\binom{12-m}2+
\left(\binom k9\bmod2\right)=n+M+O(k^8).
$$
与式 (2) 合用，得到这一受限最优值的极限为 1。

## 5. 一般偶数修正的反例

在 $\mathbb F_2$ 上令 $\varepsilon:W_9\to W_{10}$ 为全添位，取
$$
E_z=\varepsilon L_z^\top,\qquad
K_z\equiv 2T_z+2E_z\pmod4.
$$
这对所有边同时线性成立。由于 $Q_x\varepsilon+\varepsilon Q_x^{(9)}=L_x$，
$$
[Q_x,\varepsilon L_y^\top]=L_xL_y^\top+
\varepsilon(Q_x^{(9)}L_y^\top+L_y^\top Q_x).
$$
括号的 $(S,S+u)$ 元是 $L_x[S+u,S]L_y[S+u,S]$，关于 $x,y$ 对称。交换相加，两项相消，故式 (1) 的整个矩阵对所有 $x,y$ 都为零。转置方案 $E_z=L_z\varepsilon^\top$ 同理。

这给出了一族能通过二元十层检验的扰动。它没有给出原始张量的低秩算法。利用单点与二元的联合约束，还能对这个特定修正得到[更强限制](shadow.md)。

## 6. 核验范围

* [verify_stars.py](verify_stars.py) 仅用 Python 标准库。从完整逐位乘法开始，在所有保留层上用非对称扰动计算正规化交换子，包含 $k=11,12$ 的十元层样本。另检验边对消去、共享叶点计数、上界的有理矩及附录中两个方向的混合块。
* [Star.lean](Star.lean) 用 Lean 4.36.0 的 Std 验证模 64 的顶层和九层算术、带辅助项的交换块、求和约化及其逆矩阵。算子分层、秩传递、上界和附录仍依赖纸面证明。

* [verify_rational.py](verify_rational.py) 使用 SymPy 的精确有理数，检查有理反例中式 (6) 替换后的系数恒等式。结合扩张矩阵检查 28 个随机样本及 6,936 组有序基测试。它不检查式 (6) 本身的低秩损失、张量的逐项同余或实际算法成本。
* [verify_words.py](verify_words.py) 独立地把扩张矩阵分成 9 行 9 列的形式块。对角因子仅允许彼此交换，其他字母保持顺序。用整数、分数和 NumPy 对象数组归并每个非交换单项式，在六个参数值上检查所有系数。清分母后关于参数的次数至多为 5。

在本目录用 Python 逐项执行上面的三个脚本，另用 Lean 4.36.0 运行 `lean -DwarningAsError=true Star.lean`。有限核验不能替代一般证明。
