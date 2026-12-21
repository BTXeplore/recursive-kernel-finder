# 从单轴乘积子集到单侧九层泄漏

固定同一份逐系数合法的整数提升。只看其中一轴的一组乘积因子，就能用删位计数约束分解长度。由此得到一个只依赖提升的判据。若九层行、十层列的切片按输出轴展开后在有理数上秩为 $o(N)$，则 $s\ge M-o(M)$。另一方向和九乘九块均可任意变化。即使展开秩很大，逐切片的矩阵秩仍可给出同样的结论。以下是纸面证明，尚未形式化。

## 1. 一轴任意项子集

取 $k\ge10$，记 $W_j$ 为以 $j$ 元集为基的坐标空间，$W_{\le j}=\bigoplus_{a=0}^jW_a$。令
$$
 N=\binom{k}{10},\qquad M=\binom k9,\qquad
 p=\sum_{j=0}^8\binom kj,\qquad n=N+M+p,\qquad r=n+s .
$$
三轴都保留大小至多 10 的集合。设 $q=-8,\ \lambda=2^{32}$。在每位基 $e_0,e_1-3e_0$ 下，局部张量按出现次数 $0,1,2,3$ 的值为 $1,0,-8,48$。记三轴的空坐标为 $x_0,y_0,z_0$。固定任一轴为空时，另外两轴上的矩阵都是
$$
 D+\lambda F,\qquad D_{JJ}=q^{|J|},\quad D_{IJ}=0\quad(I\ne J),
$$
其中三个 $F$ 来自同一提升，可为不同的整数矩阵。每个这样的空切片和它的任意坐标主子矩阵都可逆，因为抽出对应的 $D$ 后余因子在 $R=\mathbb Z_{(2)}$ 上模 4 为单位矩阵。

写输出向量 $z$ 的切片为
$$
 M_z=X\Lambda_zY^\top,\qquad
 X,Y\in\mathbb Q^{n\times r},\qquad
 \Lambda_z=\operatorname{diag}(\omega_1(z),\ldots,\omega_r(z)).
$$
这里每个 $\omega_a$ 是有理线性泛函。$D'=M_{z_0}$ 可逆，故 $X,Y$ 都满行秩。$z\mapsto(\omega_a(z))_a$ 单射，因为 $z\mapsto x_0^\top M_z$ 已单射。下文不需要各项在空输出上的权重非零。

对任意项子集 $S\subseteq[r]$，定义
$$
 U=\operatorname{im} X[:,S],\qquad h=\dim_{\mathbb Q} U,\qquad
 E=(U\cap R^n)\bmod 2\subseteq\mathbb F_2^n .
$$
用次数优先、同次按字典序的次序，在 $E$ 中取最大非零坐标作首项。记阶梯基的首项集合族为 $\mathcal F$，其中九元集数为 $d_9$，大小至多 9 的集合数为 $d$。记
$$
 b(\mathcal F)=\sum_{J\in\mathcal F}
 \#\{i\in J:J\setminus\{i\}\notin\mathcal F\}.
$$
**定理 1** 对每一个 $S$ 都有
$$
 \boxed{\displaystyle
 k(s-|S|+h)\ \ge\ b(\mathcal F)\
 \ge\ 10(h-d)-(k-9)d_9\ \ge\ 10h-(k+1)d .}
 \tag{1}
$$
各轴可分别使用。只要某一轴有 $|S|=N-o(N)$ 且 $d=o(M)$，就有 $s\ge M-o(M)$。事实上 $h\le|S|$，故式 (1) 给出 $ks\ge10|S|-(k+1)d$。这里用到 $10N/k=(1-9/k)M$。

### 证明

**有理数上的上界。** 令 $M_i$ 是实际的单点输出切片，$L_i=M_i(D')^{-1}$，$\pi$ 是模掉 $U$ 的商映射，$C=[r]\setminus S$。由
$$
 \pi D'=\pi X[:,C]\Lambda_{z_0,C}Y[:,C]^\top
$$
可知 $\pi X[:,C]\Lambda_{z_0,C}$ 的秩是 $n-h$，核维数为 $s-|S|+h$。对每个 $u\in U$，$Y[:,C]^\top(D')^{-1}u$ 都落在这个核里。用 $\pi X[:,C]\Lambda_{i,C}$ 左乘便得
$$
 \operatorname{rank}_{\mathbb Q}(\pi L_i|_U)\le s-|S|+h .
 \tag{2}
$$
即使 $X[:,S]$ 的列相关，或某些空权重为零，等式与上界仍成立。

**饱和约化。** $R$ 是主理想整环，$U\cap R^n$ 在 $R^n$ 中饱和，商无挠而自由，故这组格基可补成 $R^n$ 的基。其秩为 $h$，因为可对 $U$ 的有理基逐个清分母。因此 $\dim E=h$，且 $d=\dim(E\cap W_{\le9})$。以下约化空间中 $W_j$ 的标量域为 $\mathbb F_2$。对任意 $R$ 矩阵 $L$，在上述补全基中看从前 $h$ 列到后 $n-h$ 行的块，用子式约化即有
$$
 \operatorname{rank}_{\mathbb Q}(\pi L|_U)
 \ge \dim_{\mathbb F_2}((\bar L E+E)/E).
 \tag{3}
$$
直接把给定的有理因子逐项模 2 可能没有定义，甚至把整数生成元直接模 2 也可能掉维。这里先取有理列空间，再取饱和格。

按局部系数，$M_i=A_i^\top D+\lambda G_i$。$A_i$ 对缺 $i$ 的集合添入 $i$，越界则为零，对含 $i$ 的集合以权重 $q$ 删掉 $i$、以权重 $-6$ 原地保留。于是
$$
 L_i=A_i^\top+(G_i-A_i^\top F)\lambda(D')^{-1}.
$$
由于 $\lambda(D')^{-1}\in4R^{n\times n}$，$\bar L_i$ 就是删位算子 $\partial_i$，只在含 $i$ 的集合上删除 $i$，其他列为零。

**删位计数。** 对首项为 $J$ 且 $i\in J$ 的阶梯基向量，$\partial_i$ 作用后的首项为 $J\setminus\{i\}$。这是因为在所有含 $i$ 的集合之间删去同一个 $i$ 保序。固定 $i$，这些首项互异。保留其中不在 $\mathcal F$ 的首项，所得向量模 $E$ 线性无关，因为它们的任意非零线性组合仍有一个不在 $\mathcal F$ 中的首项。对 $i$ 求和，用式 (2)、(3) 得第一个不等式。十元首项共有 $10(h-d)$ 条删位边，每个九元首项至多接住 $k-9$ 条。其余边只会增加计数。这证明式 (1)。

## 2. 只观察一侧的九层块

令 $\operatorname{pr}_j$ 取第 $j$ 层坐标。任选列坐标集 $J$，记 $t=n-|J|$，并记 $H=W_{10}\oplus W_9$。允许如下剪切
$$
 C_P=\operatorname{pr}_9-P\operatorname{pr}_{10},
 \qquad P\in R^{M\times N}.
$$
令 $W$ 是输出轴上的任意有理子空间，$a=\dim W$。可以对每个 $z$ 重新选择 $P$，定义
$$
 \delta=\max_{z\in W}\min_{P\in R^{M\times N}}\operatorname{rank}_{\mathbb Q}
              (C_P M_z[:,J]).
$$
**定理 2** 对同一提升的每个长度 $n+s$ 的有理分解，
$$
 \boxed{\displaystyle
 (k+10)s\ \ge\ 10(a-t-p)-(k+1)\delta .}
 \tag{4}
$$
也可把所有切片同时转置，或者轮换三轴。若 $a=n-o(N)$、$t=o(N)$ 且 $\delta=o(M)$，则 $s\ge M-o(M)$。

**证明。** 对 $D'[J,J]=X[J,:]\Lambda_{z_0}Y[J,:]^\top$ 应用 Cauchy–Binet 公式。左边行列式非零，故存在同一组 $|J|$ 项 $B$，使 $X[J,B],Y[J,B]$ 都可逆。只要求这组项的空权重非零，且这已由选中的非零行列式项保证。

在 $W$ 内令 $B$ 外的输出权重全部为零，得到 $W'$。附加的方程只有 $s+t$ 个，所以 $\dim W'\ge a-s-t$。取 $S\subseteq B$ 为在 $W'$ 上不恒为零的权重指标。由权重映射单射，$|S|\ge\dim W'$。在无限域 $\mathbb Q$ 上可取 $z\in W'$ 使这些权重同时非零，若 $W'=0$ 就取 $S=\varnothing,z=0$。选定 $z$ 后才取对该 $z$ 达到最小值的 $P$。于是
$$
 C_PM_z[:,J]=(C_P X[:,S])\Lambda_{z,S} Y[J,S]^\top .
$$
后两因子的乘积满行秩，故 $\operatorname{rank}(C_P X[:,S])\le\delta$。同时 $X[J,S]$ 列独立，所以式 (1) 中 $h=|S|\ge a-s-t$。

对 $U=\operatorname{im}X[:,S]$ 取饱和格基约化，得 $\dim(\bar C_P E)\le\delta$。$\bar C_P$ 在 $E\cap W_{\le9}$ 上等于九层投影，因此
$$
 d_9=\dim\operatorname{pr}_9(E\cap W_{\le9})\le\delta,\qquad d\le p+d_9.
$$
代入式 (1) 得
$$
 ks\ge10(h-p)-(k+1)\delta\ge10(a-s-t-p)-(k+1)\delta .
$$
移项即式 (4)。证明也解释了为何允许整剪切。$P$ 只需分母为奇数。若容许 $1/2$ 一类系数，$\bar C_P$ 可能不存在，此步就不能用。

**内层最小值的等价表述。** 令 $U_z=\operatorname{im} M_z[H,J]$，$E_z$ 为它的饱和模 2 约化。则
$$
 \min_P\operatorname{rank}(C_P M_z[:,J])=\dim(E_z\cap W_9).
$$
任意剪切在纯九层向量上都是恒等，约化给出下界。反过来，选取 $U_z$ 的饱和格基，使前 $\dim E_z-\dim(E_z\cap W_9)$ 个向量的十层投影模 2 线性无关。这些投影有单位子式，可以补成十层的 $R$ 基。在它们上指定 $P$ 的值为相应的九层分量，再线性延拓。这样 $C_P$ 消去了选出的全部向量，给出上界。此处 $\delta$ 取遍 $W$ 中的每个 $z$，因为取到的 $W'$ 可能恰好落在特殊的切片集合里。

### 单侧展开秩小

固定同一个 $P$，设 $\ell_{P,J}$ 为线性映射 $z\mapsto C_P M_z[:,J]$ 的秩，即将各基切片的这个矩阵块拉直作列后的矩阵秩。取 $W$ 为它的核，式 (4) 给出
$$
 \boxed{\displaystyle (k+10)s\ge10(n-\ell_{P,J}-t-p).}
 \tag{5}
$$
特别地，取 $P=0$。若 $J$ 只含全部十元集，则 $t=M+p$，只需考察九乘十块，有
$$
 (k+10)s\ge10(N-p-\ell_{0,J}).
$$
若 $J$ 恰由九、十两层组成，则 $t=p$，有
$$
 (k+10)s\ge10(n-2p-\ell_{0,H}).
$$
此处下标 $H$ 代表相应的坐标集。将九乘九、九乘十、十乘九三块一起展开所得秩 $\ell$ 至少为 $\ell_{0,H}$，代入上式仍成立。单侧版本还允许在取核之前逐轴、逐方向选择 $J$ 和 $P$。若 $s\le(1-\eta)M$，其中 $\eta>0$ 固定，则对每一个这样的选择，只要 $t=O(M)$ 就必须有 $\ell_{P,J}\ge\eta N-O(M)$。

### 展开秩大，逐切片秩小

式 (4) 可以直接取 $W$ 为所有大小至少 5 的输出所张成的空间，余维只有 $\sum_{j\le4}\binom kj$。它只要求这个空间里**任意线性组合**的矩阵秩小。只检查每个基切片都低秩不够。反过来，若这些块都形如 $u v(z)^\top$，其中 $u$ 固定非零且 $v$ 是高秩线性映射，则展开秩可达 $\Theta(N)$，逐切片秩却至多 1。这个线性代数例子说明两种条件的差异，没有声称构造了低成本算法。

还能组合两条条件。若 $C_PM_z[:,J]=A(z)+B(z)$，其中 $A$ 是展开秩 $\ell_A$ 的线性族，而 $B$ 在 $\ker A$ 上的最大矩阵秩为 $\delta_B$，取 $W=\ker A$ 即得
$$
 (k+10)s\ge10(n-\ell_A-t-p)-(k+1)\delta_B .
$$
因此，剪切后的泄漏可以同时含有少数独立切片方向和低秩矩阵族。

## 3. 只掌握一个切片时

式 (4) 使用共同分解，要求在整个 $W$ 上控制一侧的块。下面的检验只需一个 $z$，要同时考察行、列空间。它也给出允许剪切随 $z$ 改变的版本。

对任意有理矩阵 $A$，分别约化 $\operatorname{im}A$ 和 $\operatorname{im}A^\top$ 的饱和格，记所得首项族为 $\mathcal F_X(A),\mathcal F_Y(A)$。对 $H$ 上的矩阵将删位计数限制在 $H$ 内，即九元集向下的边不计，记为 $b_H$。若 $A=M_z$，则
$$
 2ks\ge b(\mathcal F_X(A))+b(\mathcal F_Y(A)).
 \tag{6}
$$
若 $A=M_z[H,H]$，则
$$
 2k(s+p)\ge b_H(\mathcal F_X(A))+b_H(\mathcal F_Y(A)).
 \tag{7}
$$

**证明。** 令 $R_i=(D')^{-1}M_i$，则 $R_i^\top$ 和 $L_i$ 在模 2 下同为删位算子。对
$$
 C_{iz}=L_i M_z-M_z R_i
$$
有 $\operatorname{rank} C_{iz}\le2s$。将 $D',M_i,M_z$ 依次置于三阶反对称分块矩阵的上三角，下面对应块只改符号。每个简单张量贡献的矩阵秩至多 2，消去含 $D'$ 的可逆二阶主块后，剩余块为 $\pm C_{iz}$，故 $2n+\operatorname{rank} C_{iz}\le 2r$。

一般地，设 $U=\operatorname{im} A$，$V=\operatorname{im} A^\top$。有
$$
 \operatorname{rank}(LA-AR)\ge
 \dim((LU+U)/U)+\dim((R^\top V+V)/V).
 \tag{8}
$$
将 $LA-AR$ 的像投到模 $U$ 的商，得到第一项。把定义域限制到 $\ker A$，所得像 $-AR(\ker A)$ 位于 $U$ 内，可以另计。由于 $\ker A=V^\perp$，$AR|_{\ker A}$ 的秩正是 $R^\top V$ 模 $V$ 的维数。这样两个贡献可以相加。用式 (3) 和删位计数即得式 (6)。

对式 (7)，先把 $C_{iz}$ 压到 $H,H$，再换成 $L_i[H,H]A-A R_i[H,H]$。只删除两条经过 $W_{\le8}$ 的中间路径，秩损失各至多 $p$。压缩算子模 2 仅保留从十到九的删位。再次应用式 (8) 并求和即得结论。

### 整剪切与小秩余项

按十层在前、九层在后排列 $H$。对某个 $z$，设 $A=M_z[H,H]$ 可写成
$$
 A=\begin{pmatrix}I\\P\end{pmatrix}T
       \begin{pmatrix}I&Q\end{pmatrix}+E_0,\qquad
 P\in R^{M\times N},\quad Q\in R^{N\times M},
 \quad e=\operatorname{rank}_{\mathbb Q}E_0 .
$$
$T$ 可以是任意有理矩阵。此处 $P,Q$ 可以随所选的 $z$ 变化。则
$$
 \boxed{\displaystyle k(s+p+e)\ge10\operatorname{rank}_{\mathbb Q}T .}
 \tag{9}
$$
事实上，在式 (7) 的两个乘积中各删去一次 $E_0$，各付至多 $e$ 的秩。剩余矩阵的列空间在图 $v\mapsto(v,Pv)$ 内，行空间转置后在图 $w\mapsto(w,Q^\top w)$ 内。由于两个图的系数都在 $R$ 中，饱和约化后仍在相应的图内，所以没有九元首项。两个首项族各有 $\operatorname{rank}T$ 个十元集，故各贡献 $10\operatorname{rank}T$ 条边。这样即使 $T$ 的所有元素均为偶数，结论也成立。

若 $\operatorname{rank}T=N-o(N)$ 且 $e=o(M)$，式 (9) 给出 $s\ge M-o(M)$。这里要求一个切片有大的有理矩阵秩。这个条件不能仅凭权重空间的维数对指定的 $z$ 作出判断。

## 4. 各种秩和问题层次

对任意 $a$ 维输出子空间 $W$，$M_z$ 在 $W$ 上的泛型有理秩至少为 $a-s$。取式 (4) 证明中的 $J$ 为全体坐标，选出的 $z$ 只有 $B$ 内的项活跃，行、列因子在这些项上均独立，故存在秩至少 $a-s$ 的切片。最大秩在有理数域的非空开集上达到。取 $J=H$ 时，同理可直接得 $M_z[H,H]$ 的泛型秩至少为 $a-s-p$。若大子空间上整个 $H,H$ 块为零，这一条本身就给 $s\ge a-p$，与[零块消元](zero-lean/README.md)相符。

以上论证区分四类问题。

| 层次 | 可作出的判断 |
|---|---|
| 模 2 的一阶共同因子 | 只保留指定精度的交换子信息。这样的因子不直接提供 $X,Y,\Lambda_z$ 或饱和格。 |
| 固定提升的精确有理交换子 | 若所有相关交换子秩至多 $2s$，式 (6) 至 (9) 即成立。单个交换子秩小不保证存在共同分解。 |
| 固定提升的有理张量秩 | 同一组 $r$ 个简单张量给出式 (1) 至 (5) 及泛型秩界。若从扩张出发，共同有理对角化能给出共同分解，仅有两两可交换还须排除非对角化情形。 |
| 原始逐系数同余算法 | 整数乘积和除去公共移位因子后得到同一份整数提升，故上述有理下界全部适用。纯字实现还须满足逐项的整数条件。 |

定理 1、2 的不等式对所有合法分解都成立。由它们推出主系数 1 需要满足所列的附加条件。这里尚未证明每个近最优分解都能选出所需的项子集，或每份合法提升都能选出满足条件的单侧块。
