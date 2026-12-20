# 多组标记迫使任意半宽扩张的补空间近乎直和

本页与 [重建](reconstruction.md) 使用 [consumer-stars 的 lower.md](../../lower.md) 的符号。允许任意同余提升、非对称算法、任意精确加宽。只需要一个输出轴的空和全部单点。若还要求图边或全部输出，它们可同时参加后面的检验。没有固定任何主列。

写 $M=\binom k9,n=\sum_{j=0}^{10}\binom kj,\ s=r-n$。在左右输入各截到大小至多十的集合。保留输出空间 $\mathcal Z$ 上的一份合法整数提升 $B_z$，线性依赖于标签系数 $z$，记 $B_0$ 为空片。下标 0 在这里专指空标签。取泛型主元

$$
 D=B_0+\eta B_y,\qquad A_z=D^{-1}B_z,\qquad K_{ab}=[A_a,A_b].
$$

$y,\eta$ 为独立变量。这样可避免一些乘积在空输出上的系数为零。所有有理秩可在特征零有理函数域上取。泛型单点组合取独立变量作各单点系数。

## 1. 任意算法都有扩张

若有 $r$ 个乘积，消掉加宽的共同分母后在有理数域写
$B_z=X\operatorname{diag}(w_z)Y$。先删去在全部所看标签上恒零的项。$D$ 可逆，因为 $\eta=0$ 时已可逆。令

$$
 P=D^{-1}X\operatorname{diag}(w_0+\eta w_y),\quad Q=Y.
$$

则 $PQ=I_n$，$\mathbb F^r=\operatorname{im}Q\oplus\ker P$。用这个固定分解表示对角算子
$\operatorname{diag}(w_z/(w_0+\eta w_y))$，得

$$
 \widehat A_z=\begin{pmatrix}A_z&U_z\\V_z&H_z\end{pmatrix},\qquad
 \boxed{K_{ab}=U_bV_a-U_aV_b}. \tag{1}
$$

补空间维数为 $s$，各块线性依赖 $z$。若先删零使补空间变小，可补回零块。除构造外，第一篇只用 (1)，不需要对角化或交换扩张的其他方程。

令 $\alpha_j$ 为 $j$ 个泛型单点组合 $a_i$ 的 $U_{a_i}$ 横拼秩，$\beta_j$ 为相应 $V_{a_i}$ 纵拼秩。设 $t\ge2,m\ge1,tm\le k-9$，$C$ 是 lower.md 第 1 节近对角分解的常数。定义

$$
 L=M(1-9tm/k-7/(m+1))-
       \frac{20C(t-1)m^2}{k-(t-1)m}\,s,\qquad
 \Delta=2s-(1-1/t)L .
$$

对 $1\le j\le t$，有

$$
 \boxed{(js-\alpha_j)+(js-\beta_j)\le j\Delta .} \tag{2}
$$

且泛型两单点组合满足 $2s-\operatorname{rank}K_{ab}\le\Delta$（若 $L<0$ 直接用非负秩）。$s\le M$ 时取 $t=m=\lfloor k^{1/4}\rfloor$，可在所有结论中把 $\Delta$ 换成

$$
 \Delta_*=2s-M+O(Mk^{-1/4}),
$$

其中只需在 $L$ 的扣除项中用 $M$ 代替 $s$。因此任何 $s=M/2+o(M)$ 的分解，在每侧每固定个数的泛型方向上都必须有接近直和的像或行空间。这是对真实补空间的限制。下文给出只用切片的版本。

## 2. 以同一个中心组同时检测其余所有组

先在空主元处用未归一化交换子

$$
 C_{ab}=B_a B_0^{-1}B_b-B_b B_0^{-1}B_a .
$$

取两两不交、各有 $m$ 个点的随机组 $I_1,\ldots,I_t$，令 $a_i$ 只在 $I_i$ 上有独立变量。取 $I_1$ 为公共组。令 $R$ 为避开全部 $tm$ 点的九元集基矩阵，$P_i$ 为把该背景分别加上 $I_i$ 中每一点再求和的十元列矩阵，$Z$ 为避开全部标记的十层基矩阵。

沿用 lower.md 式 (2) 的 $H_j=D_j+E_j$，对每组分别选取左、右补向量

$$
 T_i=P_i+Z f_i,\qquad S_i=P_i+Z g_i
$$

使 $T_i^\top E_j=0,\ E_j S_i=0$，对所有其余组的标记点 $j$ 同时成立。这里的映射限制到各自的可行子空间，余维记为 $d_i^L,d_i^R$。先固定其余 $t-1$ 组。把这些 $E_j$ 的列空间限到避开其余组的十层后相加，维数至多 $(t-1)mCs$。投影到碰到 $I_i$ 的坐标时，正交补像的余维等于该列空间与命中坐标空间的交维数。固定一组主元，每个主元命中概率至多 $10m/(k-(t-1)m)$。转置同理。因此

$$
 \mathbb E d_i^L,\mathbb E d_i^R\le
 \frac{10C(t-1)m^2}{k-(t-1)m}s. \tag{3}
$$

以下所有公式中的九层 $R$ 在左右各自相同的可行域上使用。例如 $[S_i,2R]$ 中两块都取右侧可行域的同一组基。
把各基提升至整数。置 $X_i=T_i+2R,\ Y_i=S_i+2R$。由 lower.md 式 (4)，对每个 $i\ne1$，

$$
 X_i^\top C_{a_i a_1}Y_1/(2\lambda)\bmod2
$$

是对角好边多项式矩阵限到左右可行域，故秩至少为被该对命中的背景数减去 $d_i^L+d_1^R$。同样用 $X_1,Y_i$ 得到反方向的秩下界。背景命中数期望至少 $M(1-9tm/k-7/(m+1))$。这是因为碰到任一标记的概率至多 $9tm/k$，避开时所看的两组和背景的边际分布与 lower.md 第 5 节相同。

这里后续也要把列拆开约化。对 $T_i,S_j,2R$ 单独作用理想算子，结果均为偶，因而 lower.md 式 (1) 的一次项可除 $2\lambda$，空片误差项约化为零。理想交换子由先添一位越界、再删一位的缺项给出，只支撑十十块；缺项的每个系数含 $q^{11}=-2\lambda$。因此单独取块均可先除 $2\lambda$ 再模二，不依赖分块间的抵消。

**新增的零块。** 若 $l\notin\{1,i\}$，则

$$
 T_l^\top C_{a_i a_1}Y_1/(2\lambda)\equiv0,\qquad
 X_1^\top C_{a_i a_1}S_l/(2\lambda)\equiv0\pmod2. \tag{5}
$$

用 lower.md 的理想单点算子记号，$A^0_{a_i}T_l=A^0_{a_1}T_l=0$ 精确成立，因十层已经满且避开两个组。另一侧 $A^0_{a_1}Y_1\equiv0,\ A^0_{a_i}Y_1\equiv2P_{a_i}\pmod4$，其中 $P_{a_i}$ 是带变量的添位和。故展开式只剩 $T_l^\top\bar G_{a_1}P_{a_i}$，对应的低秩项已由左核消掉，对角项支撑不交。另一式用右核。同样

$$
 (2R)^\top C_{a_i a_1}(2R)/(2\lambda)\equiv0\pmod2
$$

因为理想两组添位支撑不交，一阶扰动多出两个二因子。

## 3. 公共九层不能重复计费

记 $\mathcal C$ 为公共组与各其余组的交换子所张的矩阵族。对每个 $i>1$ 定义

$$
 p_i=\operatorname{rank}_2(T_i^\top C_{a_i a_1}[S_1,2R]/(2\lambda)),\qquad
 q_1^{(i)}=\operatorname{rank}_2([T_i,2R]^\top C_{a_i a_1} S_1/(2\lambda)).
$$

所有块可约化。把 $X_i^\top C_{a_i a_1}Y_1$ 拆开，因 $R,R$ 块为零，给出 $p_i+q_1^{(i)}\ge$ 命中数减去 $d_i^L+d_1^R$。这里公共组的 $q_1^{(i)}$ 不能逐次相加。为此取所有有序组对，定义 $p_i^{(j)},q_j^{(i)}$ 如上相应替换下标。对任一指定公共组 $j$，由 (5) 对 $S_j,2R$ 分别成立，得到

$$
 \operatorname{rank}_{\mathbb Q(\mathbf a)}
     \operatorname{hcat}_{i\ne j} C_{a_i a_j}\ge\sum_{i\ne j}p_i^{(j)},\quad
 \operatorname{rank}_{\mathbb Q(\mathbf a)}
     \operatorname{vcat}_{i\ne j} C_{a_i a_j}\ge\sum_{i\ne j}q_i^{(j)} .
$$

这里逐块右乘或左乘，再用所有非公共组的相应基作另侧投影，取模二后成为分块对角。式 (5) 拆成两块时，$S_j$ 给 $T_l^\top\bar G_{a_j}P_{a_i}$ 或交换组名，$2R$ 给同类两项，各项都由补向量和异组支撑消失。

把 $j$ 在全部组间平均，$\sum_{j}\sum_{i\ne j}(p_i^{(j)}+q_i^{(j)})=\sum_{i\ne j}(p_i^{(j)}+q_j^{(i)})$。再对标记取期望，存在一个公共组和一次选择，使**横拼秩加纵拼秩至少为 $(t-1)L$**。有理数域秩不会小于约化秩。对泛型单点组合及泛型主元，上述两个秩也不会减小，因为刚才只是一次正则专门化，且把 $C$ 换成 $K$ 只需共同左乘一个可逆阵。

由 (1)，两种拼接的秩至多分别为 $\alpha_t,\beta_t$。更少的 $j$ 组用子空间维数的次模性。泛型组合的任意 $j$ 个子集都给出同样维数，所以 $\alpha_j/j,\beta_j/j$ 分别不增。这证明 (2)。单个泛型对的下界直接取一对组的命中下界。
