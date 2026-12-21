# 三轴切片差的联合秩引理

下面只用共同秩一分解和一个公共读出空间。所有矩阵均在有理数域上。记 $\operatorname{diag}(u)$ 为向量 $u$ 对应的对角矩阵，记 $\operatorname{col}_{i} B_i$ 为各矩阵的纵向拼接。

## 引理

在三个轴上各取 $s$ 个读出，三组读出的坐标按同一顺序对应。设 $r$ 项共同分解在这些读出上的因子矩阵分别为 $X,Y,Z\in\mathbb Q^{s\times r}$。另在三轴取同一组标签 $i\in I$ 的切片权重，包含一个基标签 $0$。这些权重在 $r$ 项上的值分别记为 $a_i,b_i,c_i\in\mathbb Q^r$。切片权重可以取自读出空间以外。定义

$$
\begin{aligned}
 E_{X,i}&=\operatorname{diag}(c_i)Y^\top-\operatorname{diag}(b_i)Z^\top,\\
 E_{Y,i}&=\operatorname{diag}(a_i)Z^\top-\operatorname{diag}(c_i)X^\top,\\
 E_{Z,i}&=\operatorname{diag}(b_i)X^\top-\operatorname{diag}(a_i)Y^\top.
\end{aligned}
$$

假定基切片满足

$$
 X\operatorname{diag}(c_0)Y^\top
 =X\operatorname{diag}(b_0)Z^\top
 =Y\operatorname{diag}(a_0)Z^\top=H,\tag{1}
$$

其中 $H$ 是对称正定或负定矩阵。又假定对所有 $i$ 都有

$$
 XE_{X,i}=YE_{Y,i}=ZE_{Z,i}=0.\tag{2}
$$

那么

$$
 \boxed{\operatorname{rank}
 \operatorname{col}_{P\in\{X,Y,Z\},\,i\in I} E_{P,i}
 \ \le\ 3(r-s).}\tag{3}
$$

**用法。** 条件 (2) 只在左右两侧都用这 $s$ 个读出时检验。若保留右侧的读出，把左侧换成各轴的更大读出 $\widehat X,\widehat Y,\widehat Z$，所得三族实际切片差 $\widehat P E_{P,i}$ 可以非零。它们纵拼的秩仍受 (3) 控制，因为每一行都是对应 $E_{P,i}$ 的行的线性组合。

## 1. 每轴取一个线性组合

对标签系数 $u\in\mathbb Q^I$，用 $E_X(u)=\sum_i u_i E_{X,i}$，其余记号同理。固定分解项 $j$，把 $X,Y,Z$ 的第 $j$ 列转置后记为 $x,y,z$。把三轴在该项上的全部标签值记为线性形式

$$
 a(u)=\sum_i u_i(a_i)_j,\quad b(u)=\sum_i u_i(b_i)_j,\quad
 c(u)=\sum_i u_i(c_i)_j .
$$

以下的 $a=0$ 指这个线性形式恒为零。单个基标签上的值为 $(a_0)_j=a(e_0)$，其中 $e_0$ 是基标签的单位向量。把 $u,v,w$ 当作三组彼此独立的参数，考虑

$$
 B=\begin{pmatrix}E_X(u)\\E_Y(v)\\E_Z(w)\end{pmatrix}.
$$

三个块在位置 $j$ 的行依次为

$$
 c(u)y-b(u)z,\qquad a(v)z-c(v)x,\qquad b(w)x-a(w)y.\tag{4}
$$

若 $a,b,c$ 都非零且不全成比例，三行对 $x,y,z$ 的系数行列式为

$$
 c(u)a(v)b(w)-b(u)c(v)a(w).
$$

这是非零多项式。否则两个非零的纯张量 $c\otimes a\otimes b$ 与 $b\otimes c\otimes a$ 相等，各位置的因子必分别成比例。因此一般选择下这三行张满该位置的全部行。若 $a,b,c$ 合计张成至多一维，每个块的一般一行就已张满本块的行。

剩下三类位置为

$$
 A=\{j:a=0,\ b,c\text{ 线性无关}\},\quad
 B_0=\{j:b=0,\ c,a\text{ 线性无关}\},\quad
 C=\{j:c=0,\ a,b\text{ 线性无关}\}.
$$

在 $A$ 上，后两行张成 $\langle x\rangle$，首行所在族至多二维，至多再补一行即可。循环地处理 $B_0,C$。令 $h=|A|+|B_0|+|C|$，便有

$$
 \operatorname{rank}\operatorname{col}_{P,i}E_{P,i}
 \le \operatorname{rank}B+h.\tag{5}
$$

上述选择只要求有限个非零多项式同时非零，包括每个非零线性形式在三组参数上的取值均非零。由于有理数域无限，可以先取有理系数 $u_*,v_*,w_*$ 满足它们，再令

$$
 u=e_0+t(u_*-e_0),\quad v=e_0+t(v_*-e_0),\quad
 w=e_0+t(w_*-e_0).
$$

在 $\mathbb Q(t)$ 上这些要求仍然成立，因为 $t=1$ 时成立。原纵拼矩阵的秩在扩域后不变。

## 2. 零权重给出的约束恰好够用

由 (1) 各因子矩阵满行秩。由 (2)，$B$ 的每一列都在

$$
 \mathcal K=\ker X\oplus\ker Y\oplus\ker Z,\qquad
 \dim\mathcal K=3(r-s)
$$

内。再由 (4)，任一列 $(\xi,\eta,\zeta)$ 还满足以下逐位置约束

$$
 \begin{array}{ll}
 j\in A:   & b(w)\eta_j+c(v)\zeta_j=0,\\
 j\in B_0: & a(w)\xi_j+c(u)\zeta_j=0,\\
 j\in C:   & a(v)\xi_j+b(u)\eta_j=0 .
 \end{array}\tag{6}
$$

证明这 $h$ 个约束限制在 $\mathcal K$ 上仍线性无关。若某个约束的两个系数在 $t=0$ 同时为零，先把该约束除以 $t$。两个系数均为次数至多为一的多项式，且在 $t=1$ 处非零，故处理后每个约束在 $t=0$ 至少有一个非零系数。取 $\mathcal K$ 的固定有理基，只需证明特化后无关，对应的非零子式即可保证在 $\mathbb Q(t)$ 上无关。

设特化后的约束有某个线性组合在 $\mathcal K$ 上为零。它在整个空间的系数向量必形如

$$
 (\alpha,\beta,\chi)=(X^\top p,Y^\top q,Z^\top l).
$$

三分量分别支撑在 $B_0\cup C,\ A\cup C,\ A\cup B_0$。在 $C$ 上有

$$
 (b_0)_j\alpha_j=(a_0)_j\beta_j.
$$

这是 (6) 第三行的两个系数给出的等式。即使这一行曾除以 $t$，等式两边也同为零。于是由 (1) 与支撑限制，

$$
 Hp=Z\operatorname{diag}(b_0)\alpha
   =Z\operatorname{diag}(a_0)\beta=Hq ,
$$

因为中间两个乘积都只有 $C$ 上的项可能非零。故 $p=q$。另一方面

$$
 p^\top Hq=\alpha^\top\operatorname{diag}(c_0)\beta=0,
$$

因为两个支撑的交仅在 $C$，那里 $c$ 恒为零。由于 $H$ 正定或负定，必有 $p=q=0$。循环同理得 $l=0$。各位置的约束支撑互不重叠，且特化后各自非零，因此原线性组合的系数全部为零。

由此 $\operatorname{rank}B\le 3(r-s)-h$。代入 (5) 得 (3)。整个证明允许任意数量的分解项在基标签上取零，也允许某一轴的整组标签在某些项上恒为零。
