# 逐背景自由方向的三边检验

沿用[共同核与加权星](README.md)的设置。取 $n=\sum_{d=0}^{10}\binom kd$、$M=\binom k9$、$s=r-n$。在每个有向轴对 $PQ$、二元输出 $e$ 上允许
$$
 E_e^{PQ}=K_e^{PQ}/2-T_e
 =L_e A_e^{PQ}\partial+\varepsilon A_e^{QP} L_e^\top+D_e^{PQ}\pmod2. \tag{1}
$$
其中 $K_e^{PQ}$ 为偶数，$A_e^{PQ}$ 为任意九层对角，方向 $PQ,QP$ 分别选择，$D_e^{PQ}=D_e^{QP}$ 为任意十层对角。$K_e^{QP}$ 为 $K_e^{PQ}$ 的转置。

**结论。** 若每条边 $e$ 和每个背景 $S$ 上的方向差 $A_e^{PQ}[S]+A_e^{QP}[S]$ 对三条无向轴对一致，则
$$
 \boxed{s\ge\tfrac89 M-O(k^{17/2}).}
$$
不要求各方向本身一致。不作上述同步假设时，下面的表格给出两个加权下界。若在 (1) 内达到 $s/M\to1/2$，必须有两类特定颜色各占 $(1/2+o(1))$。

第 1 节的两个秩上界对一般提升成立。第 2 节只需全星组合的扰动为偶数。第 3 节才用式 (1)。

## 1. 一个核内的四个交换子

固定轴的排序 $X,Y,Z$。按[三轴空配对正规化](README.md)令三轴空权重全部非零，逐项除以自己的空权重，将三者之积记入公用对角阵 $\Gamma$。得到 $X_0,U,V$ 三个 $n\times r$ 因子，满足
$$
 X_0\Gamma U^\top=X_0\Gamma V^\top=D,\qquad D'=U\Gamma V^\top=D+\lambda F.
$$
$F$ 在奇分母环内。令 $X_*=D'D^{-1}X_0$，于是 $X_*\Gamma V^\top=X_*\Gamma U^\top=D'$。在 $A=U,X_*$ 与 $B=V,U$ 上，设
$$
 P=V^\top(D')^{-1}X_*\Gamma-I_r,\qquad
 P_{BA}=B^\top(D')^{-1}A\Gamma-I_r .
$$
$P$ 的像是 $\ker(X_*\Gamma)$，维数 $s$，包含 $\operatorname{im}(V-U)^\top$。$U-X_*$ 与 $U-V$ 的秩均不超过 $s$，因为前者右乘 $\Gamma V^\top$ 为零，后者的转置左乘 $X_*\Gamma$ 为零。$P_{B X_*}$ 是秩 $s$ 的负投影，故 $\operatorname{rank}P_{BA}\le2s$。

记 $T_f^A=A\Gamma\Lambda_f^A V^\top$ 为 $YZ$ 或 $XZ$ 上的标签 $f$，$N_g^B=X_*\Gamma\Theta_g^B B^\top$ 为 $XZ$ 或 $XY$ 上的固定标签 $g$。四种 $\Lambda,\Theta$ 都是来自相应第三轴的对角权重。直接展开
$$
 \begin{aligned}
 C_{f,g}^{AB}&=T_f^A(D')^{-1}N_g^B-N_g^B(D')^{-1}T_f^A\\
 &=A\Gamma\Lambda_f^A P\Theta_g^B B^\top
 -X_*\Gamma\Theta_g^B P_{BA}\Lambda_f^A V^\top\\
 &\quad +(A-X_*)\Gamma\Lambda_f^A\Theta_g^B B^\top+
 X_*\Gamma\Theta_g^B\Lambda_f^A (B-V)^\top.
 \end{aligned}
$$
另有
$$
 T_f^U-(T_f^U)^\top=
 U\Gamma\Lambda_f^U(V-U)^\top+(U-V)\Gamma\Lambda_f^U U^\top.
$$
取固定列空间
$$
 \mathcal E_g=\operatorname{im}(U-X_*)+\operatorname{im}(U-V)
 +\sum_{A,B}\operatorname{im}(X_*\Gamma\Theta_g^B P_{BA}),
 \qquad\dim\mathcal E_g\le10s.
$$
左乘 $R_f$ 消掉 $\mathcal E_g$，右乘 $H$ 使 $(U-V)^\top H=0$。得到
$$
 R_f C_{f,g}^{AB}H=R_f A\Gamma\Lambda_f^A P\Theta_g^B B^\top H,
 \quad R_f(T_f^U-(T_f^U)^\top)=R_f U\Gamma\Lambda_f^U(V-U)^\top.
$$
由此有两项独立的秩上界，均为 $s$。

1. 行块按 $(f,A)$，列块按 $B$，把四个 $R_f C_{f,g}^{AB}H$ 排成矩阵，对所有 $f$ 纵拼。
2. 仅取第一项中 $A=U$ 的行块，再横拼 $R_f(T_f^U-(T_f^U)^\top)$，后者无须右乘 $H$。对所有 $f$ 纵拼。

两种排列都通过同一 $\ker(X_*\Gamma)$。第二种不能保留 $A=X_*$ 的行再把未给出的块当零。即使存在秩 $s$ 的有理补全，未知块仍可能有偶分母。这是分开使用两个矩阵的原因。

## 2. 模 2 的混合交换子

用 $z_a$ 表示从 $a$ 到其余所有点的全星，取 $f=z_i$、$g=z_j$。若三条边上所有这些星的 $K$ 都为偶数，$E_{z_a}$ 按对应星和定义。十层方向差除以 $2\lambda$ 再模 2 得 $E_{z_i}^{YZ}+(E_{z_i}^{YZ})^\top$。十层交换子除以 $8\lambda=32q^{10}$ 再模 2 得
$$
 \overline C_{i,j}^{AB}=L_{z_i}L_{z_j}^\top+L_{z_j}L_{z_i}^\top
 +[Q_{z_i},E_{z_j}^{XB}]+[Q_{z_j},E_{z_i}^{AZ}].\tag{2}
$$
这里上标 $A=U,X_*$ 对应 $Y,X$，$B=V,U$ 对应 $Z,Y$。

为核对精度，所有输入切片相对 $DA_z$ 都相差 $\lambda$ 的奇分母倍数。左、右正规化矩阵每个都形如 $I+\lambda F_1D^{-1}$、$I+\lambda D^{-1}F_2$。$X_*$ 新增的左乘 $D'D^{-1}$ 也符合这一形式。二元输入 $A_z$ 在十层的列被 4 整除，故十十扰动模 4 全部保留。交换子中把 $(D')^{-1}$ 换成 $D^{-1}$ 引入的十十差为 $16\lambda$ 的倍数，因为
$$
 (D')^{-1}-D^{-1}=-\lambda D^{-1}F(I+\lambda D^{-1}F)^{-1}D^{-1},
$$
左右的 $T_f^A D^{-1}$ 十层行和 $D^{-1}N_g^B$ 十层列均被 4 整除，反向同理。之后逐项使用[两星公式](../../RKF-Extension/prior/even/README.md)即可。标签来自不同边仍然成立，因为只用到各自十十块模 $16q^{10}$ 和十九、九十块模 $4q^{10}$ 的信息。

## 3. 读取六种方向

固定 $j$，另选 $m$ 个中心组成 $I$。取背景 $S\in\binom{[k]\setminus(I\cup\{j\})}9$。对中心 $a$，定义
$$
 c_{PQ}(a,S)=\sum_{u\in S} A_{\{a,u\}}^{PQ}[S,S]\in\mathbb F_2.
$$
六种有向轴对给出至多 64 色的向量 $c(a,S)$。两种检验都取 $S+j$ 为列，对每个 $i\in I$ 取 $S+i$ 为行。先不施加 $R_f,H$。由式 (1)、(2)，在 $S+i$ 行上，各块对背景 $S$ 为对角阵，值为
$$
 \overline C_{i,j}^{AB}[S+i,S+j]=1+c_{AZ}(i,S)+c_{BX}(j,S),\quad
 \overline{\mathrm{skew}}_i[S+i,S+j]=c_{YZ}(i,S)+c_{ZY}(i,S).
$$
确实，$Q_{z_i}$ 在十层模 2 等于含 $i$ 投影。$S+i$ 和 $S'+j$ 只有在 $S=S'$ 时才会共含九集，此时各自删去中心得到系数 9。$E_{z_i}[S+i,S+j]$ 仅有 $L_e A_e\partial$ 贡献，$E_{z_j}[S+i,S+j]$ 仅有转置型贡献。

对两端都不含 $i$ 的位置，方向差与交换子均为零。原因是这两端的 $L_{z_i}$ 行、$Q_{z_i}$ 及 $E_{z_i}$ 非对角项全为零。两端都不含 $j$ 时交换子也为零。

下面估计实际施加 $R_f,H$ 的损失。假定 $s\le M$，否则结论已得。

* 在 $\mathcal E_g$ 限于十层的列空间选二进赋值最小的非零最大子式，固定主元集 $D_g$。由 Cramer 法则，每个非主元行都可减去奇分母主元行组合而消掉 $\mathcal E_g$。对当前 $i$ 丢弃主元上的 $S+i$ 行，损失至多 $d_i=\#\{T\in D_g:i\in T\}$ 行。其余行的操作中主元不含 $i$ 时，对原 $S+j$ 列的约化贡献均为零，剩余误差每块秩至多 $d_i$。
* 在 $U-V$ 的十层列空间取类似主元集 $D_0$，与 $i,j$ 无关。丢弃主元中的 $S+j$ 列，对其余列减去主元列组合，构成 $H$。令 $d_0$ 为 $D_0$ 中碰到 $I\cup\{j\}$ 的十集数。未碰到标记的主元列对原行的贡献为零，因为两端都不含 $j$。它们对左乘消元中不含 $i$ 的主元行也无贡献，因为两端都不含 $i$。若左乘主元含 $i$，把这部分的整个贡献按行计入 $d_i$，无须判断其是否含 $j$。碰到标记的其余主元列在所有纵拼块中使用同一套列系数，故误差每个 $B$ 至多 $d_0$。方向差栏不用 $H$。

因此两项检验在约化后，与原坐标检验的秩差均为 $O(d_0+\sum_{i\in I}d_i)$，这里常数与 $m$ 无关。均匀选 $j$ 后均匀选 $I$，由 $|D_0|\le s, |D_g|\le10s$，这个误差期望为 $O(mM/k)$。

## 4. 两种秩的权重表

给定 $S$，若有 $i\in I$ 满足 $c(i,S)=c(j,S)$，只保留相应的行。每个 $S$ 可以独立选择。对均匀 $S$ 及其外均匀选取的 $m+1$ 个点，在其中均匀标一个为 $j$，其颜色未在其余点出现的概率至多 $64/(m+1)$，因为单例颜色至多 64 个。标记撞到原背景的损失为 $O(mM/k)$。下文的 $c$ 即 $c(j,S)$。

对每种轴排序，写
$$
 x=c_{XZ},\quad y=c_{YZ},\quad z=c_{ZX},\quad w=c_{YX},\quad v=c_{ZY}.
$$
第一项检验按背景给出的秩是
$$
 r_1=\operatorname{rank}_2\begin{pmatrix}
 1+y+z&1+y+w\\ 1+x+z&1+x+w
 \end{pmatrix}
 =1+\mathbf1_{x\ne y,\ z\ne w}-\mathbf1_{x=y=1-z=1-w}.
$$
第二项检验给出
$$
 r_2=\operatorname{rank}_2\begin{pmatrix}1+y+z&1+y+w&y+v\end{pmatrix}
 =1-\mathbf1_{y=v=1-z=1-w}.
$$
对六个轴排序分别相加，记为 $R_1,R_2$。令 $p$ 为三条无向轴对上两种方向颜色不同的对数。将六个二元颜色逐项枚举得到下表，独立算术见[检查器](verify_colors.py)。

| $R_1$ | $R_2$ | $p$ | 颜色数 |
|---:|---:|---:|---:|
|2|4|2|6|
|4|2|1|6|
|4|6|3|6|
|6|6|0|2|
|6|6|1|12|
|8|4|0|6|
|8|6|2|18|
|12|6|1|6|
|12|6|3|2|

取 $m=\lfloor\sqrt k\rfloor$。对均匀九元集 $S$ 和其外均匀一点 $j$，两种秩检验给出
$$
 \boxed{\frac{s}{M}\ge\frac16\max\{\mathbb E R_1,\ \mathbb E R_2\}-O(k^{-1/2}).} \tag{3}
$$
方向差同步时，模 2 求和保持同步性，故 $p\in\{0,3\}$，表中 $R_1+2R_2\ge16$，代入即得 $8/9$。事实上只需全星颜色的六个方向中满足 $p\in\{0,3\}$。

一般情形下，设 $\eta$ 为颜色落在表的前两行以外的概率。因其余行 $R_1+R_2\ge10$，故
$$
 \frac{s}{M}\ge\frac12+\frac\eta3-O(k^{-1/2}).
$$
若 $s/M\to1/2$，必有 $\eta\to0$，再用两条单独的不等式得前两行的概率都趋于 $1/2$。这一结构约束仍需 (1)。自由选择全部同余高位时，第 1 节中的秩约束继续有效，但上述颜色计数不再自动适用。
