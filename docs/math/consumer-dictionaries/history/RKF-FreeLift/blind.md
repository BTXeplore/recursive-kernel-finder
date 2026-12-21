# 同一份提升能同时躲过所有泛型单点主元

**界限。** [三轴交替矩阵](pencil.md) 的检验对各轴独立、所有单点均可出现。仍存在同一份合法对称同余提升，使它的首位读数对所有这些选择都满足
$$
 \operatorname{rank} K_p \ \le\ M+O\big(\tbinom k8\big).
$$
而 $\operatorname{rank}K_p\le 2s$ 是该检验施加的条件。故只凭这些秩不等式，不能迫使 $s/M$ 的渐近下界超过 $1/2$。这项构造没有给出该提升的低秩分解。它可以在下一位、其他标签或特征零的秩检验中被排除。

## 1. 从三个有理矩阵降到二元三项式

本页对三条边用相同的对称单点提升。空切片取理想值，单点只在十十块加 $\lambda G_i$，$G_i$ 取下文的对称二元阵的整数代表。其他位置保持目标值。单点与两个十元集的位置在三个方向互不冲突，故这确实是一份三轴对称的整数提升。

三条边的系数向量分别记 $x,y,z$，包括空系数 $x_0,y_0,z_0$。按前页令 $X=H^{-1}B_x$，$Y=H^{-1}B_y$，$Z=H^{-1}B_z$。矩阵均整且关于 $H$ 自伴，即 $X^\top H=HX$ 等。小写系数既用于特征零也用于其模二代表，矩阵上的横线表示约化。定义
$$
 D_{xz}=H[X,Z]/2\bmod2 .
$$
整性由理想交换子是偶数及 $B_x-B_x^0$ 偶得到。三个约化算子两两交换。以 $y$ 作主元，$C=H(XY^{-1}Z-ZY^{-1}X)$。于是
$$
 \boxed{\quad K' =Y^\top C Y/2\bmod2
 = D_{xz}\bar Y+D_{yx}\bar Z+D_{yz}\bar X.\quad} \tag{1}
$$
这是因为 $YX Y^{-1} ZY=XZY+[Y,X]Y^{-1}ZY$，对调 $X,Z$ 相减，最后 $\bar Y^{-1}\bar Z\bar Y=\bar Z$。$K'$ 与 $K_p$ 等秩。此法不需要把有分母的秩一分解逐项约化。

## 2. 一份同时适用于全部单点的配对

本节采用[前轮共同因子](../RKF-Limit/common.md)的记号，$L_i$ 专指添位，$B_i=L_i^\top$ 专指删位，$P_i=L_i B_i$，$\partial=\sum B_i$，$\varepsilon=\partial^\top$，算子按所在层取定义域。先设九层维数 $M=2m$。任意配成 $m$ 对，按每对的上、下坐标排列，定义
$$
 E=\binom{\mathbf1}{\mathbf1},\quad f=\binom0{\mathbf1},
 \quad H_0=E^\top,\quad v=f^\top,\quad
 P_i^{(9)}=\operatorname{diag}(a_i,c_i),\quad t_i=a_i+c_i.
$$
$a_i,c_i,t_i$ 都是 $m$ 阶对角阵。用以下同一份对称扰动
$$
 G_i=L_i E v\partial+\varepsilon f H_0 B_i+\varepsilon f t_i v\partial .
$$
定义 $m$ 行的二元矩阵
$$
 V_i=(H_0 B_i+t_i v\partial,\ v,\ 0)
$$
列按十、九、更低层排列，$V_x=\sum_{i\ge1}x_i V_i$。以后 $\simeq$ 表示差的秩为 $O(\binom k8)$，常数与用到的标记数无关。以下证明只在完成任意线性组合后估秩。

**双线性式。** 有
$$
 D_{xz}\simeq V_x^\top V_z+V_z^\top V_x . \tag{2}
$$
事实上 $\bar X$ 的非空部分在十、九层上的块为
$\left(\begin{smallmatrix}P_x&L_x\\0&P_x^{(9)}\end{smallmatrix}\right)$，其余输入共 $O(\binom k8)$ 维。直接展开得 $D_{ij}$ 的十十块为
$$
 L_i B_j+L_j B_i+[G_i,P_j]+[G_j,P_i],
$$
十九块为 $G_iL_j+G_jL_i$，九十块为转置，九九及更低的块为零。十十块恰等于 (2) 右侧，这是[共同因子式 (3) 至 (5)](../RKF-Limit/common.md)的恒等式。亦可直接使用
$\mathbf1+Ev+fH_0=EH_0$ 和 $[Ev,P_j^{(9)}]+ft_jv=Et_jv$ 及其转置展开，配对无需与点的排列相容。
对十九块，用 $B_xL_z=(\sum_i x_i z_i)\mathbf1+L_zB_x$ 和
$\partial L_z=(\sum_{i\ge1}z_i)\mathbf1+L_z\partial$。第一式的内积限于非空标签。内积项交换后相消，其余含 $L_zB_x$ 或 $L_z\partial$ 的部分经过八层，留下
$(\sum_{i\ge1}z_i)(V_x^{10})^\top v$ 及其对换项。九九块在右侧也相消。故 (2) 成立。

## 3. 第三条边没有再买到一份独立空间

令 $A_x=x_0\mathbf1+\sum_{i\ge1}x_i a_i$，同理定义 $A_y,A_z$。关键的额外恒等式是
$$
 \boxed{V_x\bar Z+V_z\bar X\simeq A_z V_x+A_x V_z.} \tag{3}
$$
空系数两边完全相等，先略去。十层输入用
$$
 B_iP_j=P_j^{(9)}B_i+\delta_{ij} B_i,\quad
 \partial P_j=P_j^{(9)}\partial+B_j,\quad
 H_0P_j^{(9)}=a_j H_0+t_jv,\quad vP_j^{(9)}=c_j v.
$$
对调求和后 $\delta$ 项和交叉的 $t_j v B_i$ 消去。余下系数 $t_i c_j+t_j c_i=a_j t_i+a_i t_j$，故十层**精确相等**。对九层输入，令 $\sigma_z=\sum_{i\ge1}z_i$。左侧是
$$
 (H_0B_x+t_x v\partial)L_z+\sigma_x vP_z^{(9)}+(x\leftrightarrow z).
$$
同上消去内积项，舍去经八层的矩阵后变为
$\sigma_z t_x v+\sigma_x c_z v+(x\leftrightarrow z)
=(\sigma_z a_x+\sigma_x a_z)v$，正是右侧。这里 $a_x,c_x,t_x$ 是相应非空线性组合。低层输入的总维数即为可容许误差。

将 (2)、(3) 代入 (1)，得到
$$
 K'\simeq
 \begin{pmatrix}V_x^\top&V_y^\top&V_z^\top\end{pmatrix}
 \begin{pmatrix}
 0&A_z&A_y\\ A_z&0&A_x\\ A_y&A_x&0
 \end{pmatrix}
 \begin{pmatrix}V_x\\V_y\\V_z\end{pmatrix}. \tag{4}
$$
中间矩阵按背景对拆成 $m$ 个三阶交替阵，秩至多 $2m=M$。上式证明了开头的结论，三个主元都包括在内。即使 $k$ 个标记全部启用，经过八层的只有固定多个矩阵乘积。若 $M$ 为奇数，留下一个未配对坐标，在该坐标把配对算子置零。式 (2) 的十十块只增加 $L_x P_* B_z+L_z P_* B_x$，$P_*$ 为未配对点的投影，秩损失至多 2，其余证明不变。

## 4. 这项反例的精确范围

式 (4) 控制的是整个泛型单点检验的首个偶数系数。任何可在同一赋值环中取值且主元仍可逆约化的专门化也适用。若故意取模二奇异主元、读取更高位或读二元标签，就不能由此推出同一上界。特别地，不能从本页推出存在 $n+M/2+o(M)$ 项算法。它解释了为何 [跨背景秩损失](pencil.md) 不可直接删去。
