# 三轴空标签给出的共同核与加权星

沿用[两星检验](../../RKF-Extension/prior/even/README.md)的符号。在任一选定方向上，记左右轴为 $Y,Z$，输出轴为 $X$。取 $n=\sum_{d\le10}\binom kd$、$M=\binom k9$、$s=r-n$、$q=-8$、$\lambda=2^{32}$。$D$ 是保留层上以 $q^{|T|}$ 为对角元的矩阵，$W$ 是十元层。以下使用同一份整数提升的三组空切片，不要求整数提升的其余切片对称。结论适用于纯字和精确加宽。

**结果。** 第 1 节给出任意提升都满足的共同核判据，包括奇数扰动。第 2 节证明，在每条二元边独立选择正向、反向、双向或不作修正的分支上，
$$
 s\ge M-O\big(k^{81/10}(\log k)^{9/10}\big).
$$
这包含[单侧修正](../../RKF-Extension/prior/even/shadow.md)。在纯单侧修正中有更精确的 $s\ge\binom{k-2}9$。第 3 节给出偏离这些形式时的估计。[三边逐背景推广](background.md)还允许系数随背景变化并给出同步方向差时的 $8/9$ 下界。总体仍是结构性下界。

## 1. 三张空切片使全部方向差共享一个核

设 $M'_{XY},M'_{XZ}$ 是对应两轴的空切片，$M'_f$ 是 $YZ$ 上标签 $f$ 的切片，写 $M'_f=DA_f+\lambda G_f$。$DA_f$ 对称。可以令 $Y,Z$ 两轴的每个空权重都非零。若有零权重，将相应有理秩一项写成 $d^{-1}x\otimes y\otimes z$，其中 $d$ 为正整数，三个向量均为整数向量。把需补的空坐标填入 $2^{34}d$。这样给各条目带来的改变均在 $2^{34}\mathbb Z$ 内，所有待检验的 $G_f\bmod4$ 保持原值。若保留分解的全轴长度，只在变换基下的空坐标作此操作。

在 $Y,Z$ 轴左乘基变换，使它们与 $X$ 的空配对同时变成 $D$。变换后的 $YZ$ 切片为
$$
 \widetilde M_f=D(M'_{XY})^{-\top}M'_f(M'_{XZ})^{-1}D.
$$
设 $F=(M'_{XY}{}^\top-D)/\lambda$，$F'=(M'_{XZ}-D)/\lambda$，则左右两因子分别为 $(I+\lambda FD^{-1})^{-1}$ 和 $(I+\lambda D^{-1}F')^{-1}$。$\lambda D^{-1}$ 各项均在 $4\mathbb Z$ 内。在奇分母有理数环 $\mathcal R$ 中展开即可得
$$
 (\widetilde M_f-DA_f)/\lambda\equiv G_f-FA_f-A_f^\top F'\pmod4.
$$
单点的十层输入列被 2 整除，二元边的十层输入列被 4 整除。因此在十十块，单点 $G_i\bmod2$ 与二元 $K_e=G_e[10,10]\bmod4$ 都未改变。

将三轴各项向量的空权重按项记为 $a,b,c$，轴向量矩阵记为 $X,Y,Z$，后两者已变换。令 $U=Y\operatorname{diag}(b)^{-1}$，$V=Z\operatorname{diag}(c)^{-1}$。两张空配对给出
$$
 X\operatorname{diag}(bc)U^\top=X\operatorname{diag}(bc)V^\top=D.
$$
所以 $\operatorname{rank}(U-V)\le r-n=s$。各 $\widetilde M_f=U\Lambda_fV^\top$ 都用对角系数 $\Lambda_f$。在 $W$ 内取
$$
 H=\ker((U-V)^\top|_W).
$$
则 $\operatorname{codim}_W H\le s$，且每个 $\widetilde M_f-\widetilde M_f^\top$ 在 $H\times H$ 上恒为零。

取 $H$ 的有理列基，在二进赋值最小的非零最大子式上化为单位阵，得到奇分母列基 $J$，约化后仍满列秩。故在同一 $J$ 上有
$$
 \boxed{J^\top(G_i-G_i^\top)[10,10]J\equiv0\pmod2,\qquad
 J^\top(K_e-K_e^\top)J\equiv0\pmod4.} \tag{1}
$$
这一结论可以用在所有单点和二元边上。三个输出轴可以分别选取 $J$。

特别地，若某整数线性组合 $K_z-K_z^\top$ 为偶数，令 $S_z=(K_z-K_z^\top)/2\bmod2$，则 $\operatorname{rank} S_z\le2s$。也可以对每一条此类组合分别除以 2 后，再在 $\mathbb F_2$ 的任意扩域里作线性组合。因为式 (1) 使用同一 $J$，所得矩阵仍在同一个余维至多 $s$ 的子空间上双侧消失。相同论证也允许把单点方向差一并线性组合。

若不满足偶性，定义 $\rho_4(C)$ 为模 4 Smith 形的非零对角元个数，包括取值 2 的元。按式 (1) 把 $J$ 扩成可逆基，所得方向差仅在至多 $s$ 行或 $s$ 列上非零，故 $\rho_4(K_z-K_z^\top)\le2s$。这里 $\rho_4$ 是像模的最少生成元个数，具有次可加性，且左右复合不会增大它。最后一条也可用像模中被 2 消去的子群的二元维数等于 $\rho_4$ 证明对子模的单调性。若 $P,R$ 是两组不交坐标，$C=K_z-K_z^\top$，在二元域中把 $R,R$ 块改成零后的矩阵秩至少为两倍交叉块秩。由秩的次可加性，
$$
 2s\ge2\operatorname{rank}_2(C[P,R]\bmod2)-\operatorname{rank}_2(C[R,R]\bmod2).\tag{2}
$$
若整个受检主子块为偶数，先除 2 再约化也给出相同的域上估计。后文只使用域上的秩。

## 2. 所有边可各自选方向

对每条边 $e$，取任意两个二元标量 $u_e,v_e$，假设
$$
 K_e\equiv 2T_e+2u_e\varepsilon L_e^\top+2v_e L_e\partial+2D_e\pmod4,\tag{3}
$$
其中 $D_e$ 是任意对角阵，$\partial=\varepsilon^\top$。记 $E_e=K_e/2-T_e\bmod2$。式 (1) 给出 $S_e=E_e+E_e^\top$ 的共同约束。把 $u_e\ne v_e$ 的边画成无向图 $G$。下述两个检验相互补充。

### 加权方向差

任取中心集 $A$ 和一个不同于所有中心的备用点 $b$，叶集为 $V=[k]\setminus(A\cup\{b\})$。仅给 $G$ 中中心到叶子的边赋独立变量 $z_{au}$。在 $\mathbb F_2(z)$ 中，$S_z=\varepsilon L_z^\top+L_z\partial$。行块 $P$ 为全部 $S+a$，列块 $R$ 为全部 $S+b$，其中 $a\in A$，$S\in\binom V9$。$L_z$ 在 $R$ 行为零，因此 $S_z[R,R]=0$，且
$$
 S_z[S+a,S'+b]=\mathbf1_{S=S'}\sum_{u\in S:\,au\in G}z_{au}.
$$
事实上添入的点必须是 $a$，否则删去后还含中心，不可能落在 $S'+b$ 内。故交叉块的秩就是命中 $A$ 的邻域的九元集数。对域上的分块阵 $\left(\begin{smallmatrix}* & B\\B^\top&0\end{smallmatrix}\right)$，投影到下方、再看投影核给出秩至少 $2\operatorname{rank}B$。由 (1)，
$$
 \boxed{s\ge \binom{|V|}9-\binom{|V\setminus N_G(A)|}9.} \tag{4}
$$
事实上这一步只需所用边的方向差符合 (3)。若全图都取单侧修正，选一个中心即得 $s\ge\binom{k-2}9$，方向可逐边任意颠倒。

### 多中心交换子

现取 $m$ 个中心组成 $J_*$，令 $V=[k]\setminus J_*$。取两套独立变量 $x_a,y_a$。每个中心 $a$ 给出到 $V$ 的完整星，在两套边权中分别以 $x_a,y_a$ 加权。由[两星检验的式 (1)](../../RKF-Extension/prior/even/README.md)，
$$
 \mathcal B_{xy}=L_xL_y^\top+L_yL_x^\top+[Q_x,E_y]+[Q_y,E_x],\qquad
 \operatorname{rank}\mathcal B_{xy}\le 2s. \tag{5}
$$
这里的多项式秩界可直接由特征零有理函数域的三切片界传递，逐个子式在奇分母系数环中模 2 即可。

保留各 $S+a$，$S\in\binom V9$、$a\in J_*$。$Q_x[S+a]=x_a$，因为 $|S|=9$。当中心相同，两个 $L$ 行分别带相同的标签系数，所以交换相加后为零，对角交换项也为零。中心不同，唯一可能的共同九元集是同时删去两个中心留下的 $S=S'$。其余情形也无法在 $E_y$ 的两类项中发生，因为 $S+a$ 与 $S'+b$ 要共含某个九元集。于是矩阵按 $S$ 分块。设
$$
 U_a(S)=\sum_{u\in S}u_{au},\qquad V_a(S)=\sum_{u\in S}v_{au}
$$
为模 2 的和。不同中心 $a,b$ 的有向条目恰为
$$
 (x_a y_b+x_b y_a)\big(1+V_a(S)+U_b(S)\big). \tag{6}
$$
这是因为 $E_y[S+a,S+b]=y_b U_b(S)+y_a V_a(S)$，$E_x$ 类似。

只要某个 $S$ 有三个中心与 $S$ 之间完全没有图 $G$ 的边，这三个中心都满足 $U_a(S)=V_a(S)$，其中两个取相同的值。它们给出一个可逆的二阶子式。因此
$$
 \boxed{s\ge\#\{S\in\tbinom V9:\ |J_*\setminus N_G(S)|\ge3\}.} \tag{7}
$$
更精确地，使用 (6) 各块的实际秩总和除以二也成立。在全图没有异常边时，三个中心已经给出 $s\ge\binom{k-3}9$。

### 图的二选一

固定整数 $t>12$。若存在一个九集 $A$ 满足 $|[k]\setminus N_G(A)|\le t$，式 (4) 立即给出
$$
 s\ge\binom{k-10}9-\binom t9.
$$
否则每个 $S$ 皆有超过 $t$ 个非邻点。独立有放回采三组点，每组 $l=\lceil 12k\log k/(t-12)\rceil$ 个，取三组并集作 $J_*$。对固定 $S$，在每组中找一个避开 $S$ 且不同于先前所选点的非邻点。每步失败概率至多 $\exp(-(t-12)l/k)\le k^{-12}$。联合界保证存在一组 $|J_*|\le3l$ 的中心，使每个 $S$ 都有三个这样的中心。由式 (7)，$s\ge\binom{k-3l}9$。取 $t=\lceil k^{9/10}(\log k)^{1/10}\rceil$ 即得所述估计。小参数下只需采用 (4)、(7) 本身。

## 3. 偏离分支时的必要误差

允许所有偶数 $K_e$，将实际 $E_e$ 与 (3) 给出的代表的差记为 $F_e$。对选定的 (4) 测试，设
$$
 d_1=\operatorname{rank}\sum_{a,u}z_{au}(F_{au}+F_{au}^\top).
$$
对选定的 (7) 测试，设
$$
 d_2=\operatorname{rank}([Q_x,F_y]+[Q_y,F_x]).
$$
两者都可仅在实际受检的主子块上取秩，变量与受检边沿用对应测试。由秩的次可加性，(4)、(7) 的右侧各减去 $d_1/2,d_2/2$ 仍然成立。第二种测试的误差还可上界为 $2\operatorname{rank}F_x+2\operatorname{rank}F_y$。因此对任意逐边拟合 (3)，若 $s\le(1-\delta)M$，相应图的二选一至少有一项测试必须付出 $(2\delta-o(1))M$ 维误差。这一结论着眼于取过权重和限制后的方向差或交换子。逐边很小的误差仍可能在合并后达到此量级。

对于奇数扰动，第一种测试只要求所用方向差为偶数。第二种测试可在所选星的 $K$ 的加权和为偶数时使用，须先在整数上作和，再除 2。式 (1) 不受这些额外条件限制。
