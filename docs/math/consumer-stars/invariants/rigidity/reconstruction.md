# 由提升本身重建补空间，并比较任意两份分解

沿用 [多组标记](independence.md) 的 $D,A_z,K_{ab},s,L,\Delta$。取 $t\ge3$。定义中的泛型单点组合可统一升级为整个所要求标签空间的独立泛型组合，因为泛型秩至少是单点专门化的秩。下文同一组锚点 $a,b,c$ 对所有消费者同时使用。所有运算先在主元及锚点的有理函数域上进行，允许任意偶分母。令 $E=\mathbb F^n$。

## 1. 可观测的商空间检验

由同一提升计算

$$
 W_a=\operatorname{im}K_{ab}\cap\operatorname{im}K_{ac},\qquad
 Z_a=\operatorname{row}K_{ab}\cap\operatorname{row}K_{ac}.
$$

它们完全不使用未知主列。记 $\pi_a:E\to E/W_a$，$J_a=Z_a^\perp$。下式是对任何分解的必要条件，

$$
 \boxed{\quad
 \min_{T\subseteq J_a}
 \left(\operatorname{codim}_{J_a}T+
   \dim\sum_{z}\pi_a K_{az}T\right)\le4\Delta .
 \quad} \tag{1}
$$

其中 $T$ 是线性子空间，$z$ 可同时遍历全部要求的标签。尤其对任意阶 $d$ 和任意 $d$ 阶矩阵 $F_z$，

$$
 \operatorname{rank}\sum_z F_z\otimes
  (\pi_a K_{az}|_{J_a})\le 4d\Delta .\tag{2}
$$

若在某个合法提升上找到左边为 $\rho d M$ 的检验，则该提升的成本满足
$s\ge(1/2+\rho/8)M-O(Mk^{-1/4})$。[联合检验上限](../ceiling.md)排除了对**每一份**合法提升给出统一的正 $\rho$。

证明记 $\mathcal U_a=\operatorname{im}U_a,\ \mathcal V_a=\operatorname{row}V_a$。因任意泛型对的 $K_{ab}$ 秩至少 $2s-\Delta$，其像在 $\mathcal U_a+\mathcal U_b$ 中余维至多 $\Delta$。故

$$
 \dim \mathcal U_a/(\mathcal U_a\cap W_a)\le2\Delta.
$$

另一方面，在模去 $\mathcal U_a$ 后，另两个像的交维数不超过
$\dim\mathcal U_a+\dim\mathcal U_b+\dim\mathcal U_c-\alpha_3\le3\Delta$。
所以 $\dim W_a/(W_a\cap\mathcal U_a)\le3\Delta$。行空间同理。特别地 $s-3\Delta\le\dim W_a,\dim Z_a\le s+3\Delta$。取 $T=J_a\cap\ker V_a$，余维至多 $2\Delta$。在这个子空间上 $K_{az}=U_zV_a-U_aV_z$ 的像属于 $\mathcal U_a$，投影后维数至多 $2\Delta$，且与 $z$ 无关。由此得 (1)。在 $\mathbb F^d\otimes T$ 及其补空间上分别计秩即得 (2)。

只用三个泛型锚点时还可直接检查

$$
 \dim(\operatorname{im}K_{ab}+\operatorname{im}K_{ac})\ge3s-5\Delta .
$$

这是因为两处像分别漏掉至多 $\Delta$ 维，三组 $\mathcal U$ 的和至少 $3s-3\Delta$。行空间同理。近半宽时，两个维数均为 $3M/2+o(M)$，两个交均为 $M/2+o(M)$。

## 2. 同一提升的两个算法必须有接近的二阶乘积

比较任意两套分解，撇号指第二套。它们在所要求的切片上必须给出同一份**精确**提升。允许分解的全部列、权重和逐项分母不同。将较小的一套用零块扩到同一宽度。则对所有 $x,y$ 有

$$
 \boxed{\ \operatorname{rank}(U_x V_y-U'_x V'_y)\le12\Delta.\ }\tag{3}
$$

由第 1 节，$\mathcal U_a$ 在 $W_a$ 外至多 $2\Delta$ 维，而 $W_a$ 在 $\mathcal U'_a$ 外至多 $3\Delta$ 维，故 $\dim(\mathcal U_a+\mathcal U'_a)\le s+5\Delta$。对泛型 $a,b$，(3) 的差由交换子相同可改写成 $U_bV_a-U'_bV'_a$。故其像同时落在这两个分别以 $a,b$ 标记的和空间中，二者之和又包含至少 $2s-2\Delta$ 维。交维数至多 $12\Delta$。所有相应子式对 $a,b$ 是多项式，故同一界对任意 $x,y$ 成立。

## 3. 一次换基同时对齐全部标签的扩张

存在一份与消费者无关的补空间换基，使

$$
 \boxed{\ \operatorname{rank}(\widehat A_z-\widehat A'_z)\le177\Delta
           \quad\text{对所有 }z.\ }\tag{4}
$$

这里 $\widehat A_z$ 是多组标记第 1 节中的完整交换扩张。证明取一个新的泛型 $b$，取 $T:\mathbb F^s\to E$ 使 $\operatorname{rank}(I-V_bT)\le\Delta$，这由 $V_b$ 秩至少 $s-\Delta$ 保证。令 $P=V'_b T$。由 (3)

$$
 \operatorname{rank}(U_x-U'_xP)\le13\Delta .
$$

取泛型 $x$ 得 $P$ 的秩亏至多 $14\Delta$，故可将它改至可逆阵 $P_0$，改动秩至多 $14\Delta$。把第二套扩张用 $\operatorname{diag}(I,P_0)$ 作右换基，左乘逆阵。换基后的块仍记为撇号。对所有 $x$，
$\operatorname{rank}(U_x-U'_x)\le27\Delta$。代入 (3)，再用一个泛型 $x$ 的 $U_x$ 核维至多 $\Delta$，得对所有 $y$，

$$
 \operatorname{rank}(V_y-V'_y)\le40\Delta .
$$

两套扩张分别交换。由右上块

$$
 A_xU_y-A_yU_x+U_xH_y-U_yH_x=0 .
$$

两式相减，记 $J_z^*=H_z-H'_z$，得到 $U_xJ_y^*-U_yJ_x^*$ 秩至多 $4\cdot27\Delta$。对泛型独立的 $x,y$，$[U_x,U_y]$ 的核维至多 $2\Delta$。故 $J_y^*$ 秩至多 $110\Delta$。在选择换基所用的变量之外再取泛型 $x,y$，就能专门化到任何 $y$。三个块秩相加证明 (4)。

**共同的低维例外。** 还有固定的子空间 $E_0,E_1\subset\mathbb F^{n+s}$，使

$$
 \operatorname{codim} E_0,\ \dim E_1\le177\Delta,\qquad
 (\widehat A_z-\widehat A'_z)E_0\subset E_1\quad\forall z .
$$

确实，取线性差空间中最大秩的一员 $R$，令 $E_0=\ker R,E_1=\operatorname{im}R$。在使 $R$ 具有单位主块的基下，对 $R+tB$ 考察主块外多添一行一列的子式，其一次系数必为零，所以 $B$ 的右下块为零。这一步使用无限域。结论只给出一个公共压缩，并不声称所有差矩阵的像都落入同一小空间。

因而同一提升的两套半宽算法，其交换扩张可在删去两端各 $o(M)$ 个方向后，对全部标签同时相等。这没有要求各个秩一因子一一接近，也没有比较不同提升。即使 $o(M)$ 的例外也可能吞掉整个八元层。
