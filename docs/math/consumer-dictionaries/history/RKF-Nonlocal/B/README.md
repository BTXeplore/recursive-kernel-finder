# 同一份提升同时通过任意单点、二元的三轴泛型首位检验

## 1. 结论

记 $M=\binom k9,\ N=\binom k{10},\ d_j=\binom kj,\ p=\sum_{j\le8}d_j$，$n=N+M+p$。使用 [pencil.md](../../RKF-FreeLift/pencil.md) 的三轴交替矩阵。三条边各自独立选取

$$
 B_x=\frac R{q^{10}}\left(x_0\widehat M_0+
 \frac12\sum_i x_i\widehat M_i+\frac14\sum_{i<j}x_{ij}\widehat M_{ij}\right)R,\quad
 R_{SS}=2^{10-|S|},\quad H_{SS}=(-1/2)^{10-|S|}.
$$

这里 $q=-8,\ h=-6,\ \lambda=2^{32}$，故 $q^{10}=2^{30}$。三条边的标签系数可全部为独立变量，在二进高斯赋值下约化。

**定理。** 存在同一份三轴对称的整数提升，保留 [blind.md](../../RKF-FreeLift/blind.md) 的单点配对。任意三组上述组合，以 $B_y$ 为主元，令
$$
 C=B_x B_y^{-1}B_z-(B_x B_y^{-1}B_z)^\top.
$$
则 $C$ 逐项可先除 2 再模 2，且在整个 $n$ 维空间有
$$
 \boxed{\operatorname{rank}_2\overline{C/2}
 \le M+60d_8+6d_7+9p+24=M+O(k^8).}
 \tag{1}
$$
可循环选择任意主元。任一专门化只要下面的归一化主元模二仍可逆，也满足 (1)。十十压缩满足更强的**精确**秩界 $M+O(1)$，见第 6 节。这里既包括所有完整星、逐边二元组合，也包括 [mixed.md](../../RKF-FreeLift/mixed.md) 中完整星除四减去同中心单点除二，消费者仍可自由选择。

这说明上述全部首位检验在同一个提升上均只给出至多半宽主项。它不构成半宽乘法算法。式 (1) 控制的是每个泛型矩阵的秩，主项使用统一因子，低阶余项暂按每组线性组合计秩。第 8 节进一步证明，在同一个余维 $O(k^8)$ 的子空间上，全部单点和二元交换子存在精确共同因子，最小宽度为 $M/2+O(k^8)$。奇星的另一种构造见[附页](odd.md)。

## 2. 算子与提升

把十层、九层、八层分别记为 $T,U,W_8$。对每个单点或二元标签 $I$，$D_I,P_I$ 分别是十层、九层上包含 $I$ 的对角投影。$\varepsilon:U\to T$ 是全添位，$\partial=\varepsilon^\top$。置
$$
 L_I=D_I\varepsilon-\varepsilon P_I,\qquad B_I^{\rm del}=L_I^\top.
$$
以下为避免与切片混淆，删位直接写 $L_I^\top$。$T_I$ 是九层按二元标签交换一个已含端点和一个缺失端点的矩阵，$T_I^{10}$ 是相应十层矩阵。单点时两者为零。$N_I$ 为九层对角阵
$$
 N_I[S,S]=\mathbf1_{|I\setminus S|=1}-|I|\mathbf1_{I\subseteq S}.
$$
上标 $-$ 表示整个算子下移一层，例如 $L_x^-:W_8\to U$。$J_I:W_8\to T$ 对二元标签添入两个均缺失的位，单点时为零。$J_I^-:W_7\to U$ 同理。所有带标签对象按权重线性延拓。

先取 $M=2b$，九元集任意配对。按上下半排列，在二元域内置
$$
 E=\binom II,\quad f=\binom0I,\quad H_0=E^\top,\quad v=f^\top,\quad
 P_x=\operatorname{diag}(a_x,c_x),\quad t_x=a_x+c_x.
$$
$\nu_x$ 是 $N_x$ 的下半对角阵。定义
$$
 \begin{aligned}
 G_x&=L_x E v\partial+\varepsilon f H_0 L_x^\top
               +\varepsilon f t_x v\partial,\\
 F_x&=\varepsilon f H_0 T_x,\\
 U_x&=L_xE+\varepsilon f t_x,\qquad
 W_x=\nu_x v+H_0T_x,\qquad
 V_x=(U_x^\top\ \ W_x\ \ 0).
 \end{aligned}
 \tag{2}
$$
特别地，$G_x$ 对称。$F_x$ 只在二元标签时需要。令 $G_I,F_I$ 的整数代表取 $0,1$，在原始幺模基的理想整数张量上加 $\lambda$ 倍如下矩阵：

| 单个标签 | 十十块 | 十九块 | 九十块 | 其他块 |
|---|---|---|---|---|
| 单点 $I$ | $G_I$ | $0$ | $0$ | $0$ |
| 二元 $I$ | $2(T_I^{10}+G_I)$ | $F_I$ | $F_I^\top$ | $0$ |

空标签不改。对三个输出轴同时填入相同规则，因为改动都是恰好两个大轴和一个小轴，不存在冲突。互换大轴也相容。所得整数张量满足原同余，三轴对称。

## 3. 分层缩放和奇偶性

令 $X=H^{-1}B_x$，其余 $Y,Z$ 同理。对单点，未改时局部算子在缺位时添位，含位时以 $-3$ 保留、以 $-2$ 删位。对二元标签，先在完整空间相乘再截断。设 $I$ 的大小为 $r=1,2$，$p_I=(-3)^{r-1}$。由第 2 节的整数代表，单标签的实际方块为
$$
 \begin{array}{lll}
 X_{TT}=(-3)^r D_I+2G_I,&
 X_{TU}=p_I L_I+2F_I,& X_{UT}=-2X_{TU}^\top,\\
 X_{UU}=(-3)^r P_I-2T_I,&
 X_{U8}=p_I L_I^-,&X_{8U}=-2p_I(L_I^-)^\top,\\
 X_{T8}=J_I,& X_{8T}=4J_I^\top,&
 X_{U7}=J_I^-,\quad X_{7U}=4(J_I^-)^\top .
 \end{array}
 \tag{3}
$$
二元理想十十块原有 $-2T_I^{10}$，被新增的 $2T_I^{10}$ 精确抵消。十九块的 $2F_I$ 来自 $R$ 在九层的 2。此处不能沿用只把所有低层统一乘 2 的另一套缩放。

有 $X^\top H=HX$，$X$ 整，模二按层上三角。三者模二两两交换，因为模二后理想局部算子只添位或留在原处，截断不会形成返回路径。理想满空间的 $H$ 可延拓到十层以上，十一层为 $-2$，其后各层仍偶。故理想 $H[X,Z]$ 由穿越十层的遗漏路径给出，每项都偶。实际改动 $H(X-X^0)$ 逐项偶，结合自伴性及整算子，实际 $H[X,Z]$ 仍偶。

定义 $D_{xz}=\overline{H[X,Z]/2}$。下文 $\operatorname{Alt}_{xz}$ 在二元域内对调标签相加，空系数在交换子中先略去。使用以下恒等式：
$$
 \begin{aligned}
 \partial L_x &=N_x+T_x+L_x^-\partial^-,\\
 L_x^\top\varepsilon&=N_x+T_x+\varepsilon^-(L_x^-)^\top,\\
 \operatorname{Alt}_{xz}(D_x L_z+L_x P_z)&=0,\\
 \operatorname{Alt}_{xz}\big(L_x^\top L_z+P_x T_z+T_xP_z+
                         L_x^-(L_z^-)^\top\big)&=0 .
 \end{aligned}
 \tag{4}
$$
前两式按九元集间的添删路径计数，第三式代入 $L$ 即得。最后一式在整数上也成立。将局部保留权取 1，添位权取 1，删位权取形式变量 $w$，在完整空间计算不同标签的交换子九层方块。取 $w$ 的一次系数即得该式，穿越两层的路径至少删两次。整数版本用交换相减。

## 4. 双线性式及全部顶两层余项

令 $\mathcal E_{xz}=D_{xz}-V_x^\top V_z-V_z^\top V_x$。由 (3) 和 (4) 得下列**精确二元恒等式**：
$$
 \begin{aligned}
 \mathcal E_{xz}^{TT}&=0,\\
 \mathcal E_{xz}^{TU}
 &=\operatorname{Alt}_{xz}
 \left(U_x v L_z^-\partial^-
       +(\varepsilon f H_0 L_x^-+J_x)(L_z^-)^\top\right),\\
 \mathcal E_{xz}^{UU}
 &=\operatorname{Alt}_{xz}
 \left(\varepsilon^-(L_x^-)^\top f H_0 T_z
       +T_x E v L_z^-\partial^-+J_x^-(J_z^-)^\top\right).
 \end{aligned}
 \tag{5}
$$

**十十块。** 经九层返回的因子为 $-2$，更低层含 4。除二后得到
$$
 D_{xz}^{TT}=\operatorname{Alt}_{xz}
        (L_xL_z^\top+D_xG_z+G_xD_z).
$$
代入 (2)，用 $D_x\varepsilon=L_x+\varepsilon P_x$、(4) 第三式及
$$
 I+Ev+fH_0=EH_0,\quad
 [Ev,P_x]+ft_xv=Et_xv,\quad
 [P_x,fH_0]+ft_xv=ft_xH_0.
$$
依次得到 $L_x EH_0L_z^\top,\ L_xEt_zv\partial,\ \varepsilon ft_x H_0 L_z^\top$ 的交替和，正是 $U_xU_z^\top$ 的交替和。剩余对角乘积 $t_xt_z$ 的交替和为零。

**十九块。** 理想对角与一次添位的项精确相消，因为其系数为 $-3p_Ip_J$，可用 (4) 第三式。余下
$$
 D_{xz}^{TU}=\operatorname{Alt}_{xz}
 (G_x L_z+D_x F_z+F_xP_z+L_xT_z+J_x(L_z^-)^\top).
$$
写 $G_x=U_x v\partial+\varepsilon f H_0 L_x^\top$。将 $\partial L_z$ 及 $L_x^\top L_z$ 按 (4) 替换。带 $L_x$ 的 $T_z$ 项有系数 $Ev+fH_0+I=EH_0$。带 $\varepsilon f$ 的对应系数是
$t_xv+c_x H_0+H_0P_x=t_x H_0$。另由 $vN_z=\nu_z v$ 得到 $U_x\nu_z v$。主项正是 $U_x W_z$ 的交替和，剩余即 (5)。若删去二元的 $F_z$，这里的系数关系不再成立。

**九九块。** 此处 $H_{UU}/2=-1/4$，须在整数上消去只含一个 2 的项。它们合起来是 (4) 末式的整数交替和乘 $-2p_Ip_J$，故精确为零。例如 $P_I T_J$ 的系数为 $-2(-3)^{|I|}$，只在 $J$ 为二元时需要，这时 $p_J=-3$，故系数恰为 $-2p_Ip_J$。剩下
$$
 D_{xz}^{UU}=\operatorname{Alt}_{xz}
 (L_x^\top F_z+F_x^\top L_z+T_x T_z+J_x^-(J_z^-)^\top).
$$
按 (4) 前两式展开，主项为
$$
 \operatorname{Alt}_{xz}
 (f\nu_x H_0T_z+T_x E\nu_z v+T_x EH_0T_z).
$$
它等于 $W_x^\top W_z$ 的交替和，多出的 $f\nu_x\nu_zv$ 对称。由此得到 (5)。

记 $d_8=\binom k8,\ d_7=\binom k7$。十九块及其转置各至多损失 $6d_8$，九九块至多损失 $4d_8+2d_7$。其余外部行列直接扣去 $2p$，所以
$$
 \operatorname{rank}\mathcal E_{xz}\le16d_8+2d_7+2p .
 \tag{6}
$$

## 5. 第三条边

令 $A_x=x_0 I+a_x$，其中 $a_x$ 只含非空标签。设
$$
 \mathcal Q_{xz}=V_x\bar Z+V_z\bar X+A_z V_x+A_x V_z.
$$
有
$$
 \mathcal Q_{xz}^{T}=0,\qquad
 \mathcal Q_{xz}^{U}
   =\operatorname{Alt}_{xz}
     \big(H_0 L_x^-(L_z^-)^\top+t_x v L_z^-\partial^-\big).
 \tag{7}
$$
在此 $T,U$ 表示输入列块。空标签贡献自行抵消。对十层输入，使用 $L_x^\top=\partial D_x+P_x\partial$ 及 $H_0P_x=a_x H_0+t_x v$，有
$$
 U_x^\top=H_0\partial D_x+a_xH_0\partial .
$$
所以 (7) 第一式直接来自 $D_x,D_z$ 及 $a_x,a_z$ 的交换。九层输入时展开
$$
 \operatorname{Alt}_{xz}
 \big(H_0 L_x^\top L_z+t_x v\partial L_z+W_xP_z+a_z W_x\big).
$$
用 (4) 后 $H_0 T_xP_z$ 抵消，$H_0 P_xT_z$ 中的 $t_x v T_z$ 也抵消。剩余对角系数为
$t_x\nu_z+\nu_xc_z+a_z\nu_x$ 的交替和，因 $t_x=a_x+c_x$ 而为零。由此 (7) 得证，且
$$
 \operatorname{rank}\mathcal Q_{xz}\le4d_8+p .
 \tag{8}
$$

## 6. 三轴泛型矩阵

$\bar Y$ 按层上三角，各层对角含独立空系数，故泛型可逆。由 $Y^\top H=HY$，
$$
 Y^\top C Y
 = H\big([X,Z]Y+[Y,X]Y^{-1}ZY-[Y,Z]Y^{-1}XY\big).
$$
因此 $C$ 偶，且 $\bar X,\bar Y,\bar Z$ 交换给出
$$
 \overline{Y^\top C Y/2}=D_{xz}\bar Y+D_{yx}\bar Z+D_{yz}\bar X .
 \tag{9}
$$

将 (5)、(7) 代入 (9) 并按左因子 $V_x^\top,V_y^\top,V_z^\top$ 收集，主项恰为
$$
 [V_x^\top\ V_y^\top\ V_z^\top]
 \begin{pmatrix}
 0&A_z&A_y\\ A_z&0&A_x\\ A_y&A_x&0
 \end{pmatrix}
 \begin{pmatrix}V_x\\ V_y\\ V_z\end{pmatrix}.
$$
中间按每对九元坐标各拆成三阶交替矩阵，秩至多 $2b$。误差由三份 (6) 和三份 (8) 组成，得到 (1)。十十压缩没有这些误差，因为 $\bar Y$ 和其逆把十层输入仍送回十层，且 (5)、(7) 在相应位置精确。故 $M$ 偶时**十十压缩秩至多 $M$**。

当 $M$ 奇数时，只留下一个未配对坐标，所有配对矩阵在该处补零。$I+Ev+fH_0=EH_0$ 多出单坐标投影 $P_*$，其余涉及对角的关系保持成立。每个 $D_{xz}$ 的十十、十九、九十、九九块各多至多二秩，对应 $L_xP_*L_z^\top,\ L_xP_*T_z$ 及转置、$T_xP_*T_z$ 的交替项。(7) 不变。三份合计至多 24 秩，已计入 (1)。

## 7. 复核与边界

[verify.py](verify.py) 在小层实例中先从完整空间的一步、两步算子生成理想切片，再加入实际修正。用精确整数和有理数核对 (5)、(7) 包括所有显示余项。二层例枚举全部 45 个不同的非空标签对。另在二、三、四层上各做三次任意混合整数测试。二、三层还用满足 $t^2+t+1=0\bmod2$ 的对称整数矩阵实现四元域主元，直接取有理逆核对 (9)。小例的完整秩可大于主项，这是低层代价在小参数下仍很大的结果。

本检验只取单点除二、二元除四和指定分层缩放后的首位。若故意取模二奇异主元，或对已消去的余项另读下一位，或要求对所有标签给出共同的低阶扩张，还需要额外论证。本页没有从约化矩阵反推出共同对角化或低成本分解。

## 8. 去掉同一个低维方向后，全部标签有精确共同因子

式 (1) 逐次计秩没有直接给出全空间的标签共同因子。不过式 (5) 还保留了足够的信息，给出以下精确加强。取固定嵌入 $P$，其像为
$$
 \mathcal L=W_{10}\oplus\ker(\partial^-:W_9\to W_8)
$$
并在其他层补零。此处 $\partial^-$ 为全删位，$P$ 可选任一二元列基。余维至多 $p+d_8$，不依赖标签。

定义两个具有 $d_8$ 列的矩阵和一个具有 $d_7$ 列的矩阵
$$
 C_x=\begin{pmatrix}\varepsilon f H_0 L_x^-+J_x\\0\\0\end{pmatrix},
 \qquad Q_x=\begin{pmatrix}0\\L_x^-\\0\end{pmatrix},
 \qquad R_x=\begin{pmatrix}0\\J_x^-\\0\end{pmatrix}.
$$
令
$$
 Z_x=P^\top[\,V_x^\top\ \ C_x\ \ Q_x\ \ R_x\,],
 \qquad
 S=\begin{pmatrix}
 I_b&0&0&0\\
 0&0&I_{d_8}&0\\
 0&I_{d_8}&0&0\\
 0&0&0&I_{d_7}
 \end{pmatrix}.
$$
则对全部标签及其组合，同时成立
$$
 \boxed{P^\top D_{xz}P=Z_x S Z_z^\top+Z_z S Z_x^\top.}
 \tag{10}
$$
因为 (5) 中含 $\partial^-$ 或其转置的项均被这同一个投影消去，余下的正是上式对应块。若有未配对的一个九元坐标 $e_*$，再在 $Z_x$ 加一列 $P^\top\operatorname{col}(L_x e_*,T_x e_*,0)$，在 $S$ 补一阶单位块即可。故精确共同宽度至多
$$
 \lfloor M/2\rfloor+2d_8+d_7+(M\bmod2).
$$
这里未把 $P$ 当成每个 $\bar X$ 的不变子空间。式 (10) 对象是空主元的压缩交换子，不能用它替代第 6 节的三轴推导。

### 半宽界确有同阶下界

取 $y$ 为空主元，$x,z$ 分别为不同单点 $i,j$。此时 (9) 化为 $D_{ij}$。在十层输入端，$U_i=L_iE+\varepsilon f t_i$ 与 $L_iE$ 的秩距离至多 $\binom{k-1}8$，因为只有至少一个端点含 $i$ 的配对才会改变 $t_i$。$L_i$ 的零列至多同一数量，$L_i,L_j$ 共同的非零行至多 $\binom{k-2}8$ 个。于是
$$
 \operatorname{rank}[U_i\ \ U_j]\ge
 2b-4\binom{k-1}8-\binom{k-2}8.
$$
十十块主项是此横拼矩阵右乘交换两个 $b$ 维分量的可逆矩阵再乘横拼矩阵的转置。由乘积秩不等式，其秩至少为 $2b-8\binom{k-1}8-2\binom{k-2}8$，未配对点至多另损失 2。故泛型上界的主项 $M$ 不能再下降，(10) 的最小宽度也至少为 $M/2-O(k^8)$。这两个夹逼都只描述特定检验。

## 9. 针对原先完整星减单点的直接读数

对同中心 $a$，完整星在十层的对角模二为 $D_a$，在九层的对角模二为零。因此
$$
 L_{z_a}+L_a=\varepsilon P_a,\quad
 G_{z_a}+G_a=\varepsilon
 \big(P_a Ev+f H_0 P_a+f t_a v\big)\partial .
$$
这里 $P_a$ 是九层含位投影，$t_a$ 是该单点在配对两半的差。中间矩阵的秩至多 $3\binom{k-1}8$，因为九层含 $a$ 的坐标数如此受限。故对 $t$ 个中心，旧混合读数中差项 $D$ 的秩至多 $3t\binom{k-1}8$，添位项 $J$ 的秩至多 $t\binom{k-1}8$。由 [mixed.md 式 (1)](../../RKF-FreeLift/mixed.md)，无论消费者怎么选，所得秩至多 $8t\binom{k-1}8$。当 $t=o(k)$ 时这一项甚至是 $o(M)$。若中心数不受限，仍有第 6 节的统一上界。

[verify.py](verify.py) 还在所有被测标签对上直接验证了式 (10) 的投影后恒等式。对于 [odd.md](odd.md) 的修改，在二层和三层例中各取三组混合切片、以对称二阶矩阵模拟四元域主元，检查奇数 Schur 补的整性及切开小点集后两份 Schur 补完全相等。记录中的奇数秩是模二秩，没有把它当作两位秩。
