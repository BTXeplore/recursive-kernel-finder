# 非局部修正能避开所有星与单点相减的十层检验

**更强结论见 [cube.md](cube.md)**。改用九维立方体上的自对偶码后，三边同时任意混合空、单点、二元标签，十十块读数的一半至多为 $(893/1024)M+o(M)$。星减单点时至多为 $(291/512)M+o(M)$。[sharp.md](sharp.md) 证明两个上界对该构造均渐近可达。下文先给出较短的构造，并证明两个版本共用的公式。

沿用前轮 [mixed.md](../../RKF-FreeLift/mixed.md) 与 [blind.md](../../RKF-FreeLift/blind.md)。本页只谈三轴斜对称矩阵以可逆主元消元后，**十十主块除二模二**的秩 $K$。若同一份整数同余提升在有理数上有 $r=n+s$ 项共同秩一分解，则 $\operatorname{rank}K\le 2s$。记 $M=\binom k9$，$b=\lceil M/2\rceil,\ g=\lfloor b/2\rfloor$。

存在一份对称整数提升，保留前轮任意给定的单点配对，同时对**所有二元标签**使用同一个 $U$。它有以下性质。

* 三边只取空与任意二元标签的组合时，$K=0$，不限于完整星。
* 一边是任意中心权重 $w$ 的完整星减对应单点，另外两边任取空、单点、二元标签的线性组合，只要用其中一条可逆约化的边作主元，就有
$$
 \operatorname{rank}K\le 2(b+g)=\tfrac32 M+O(1).
$$
  这包括任意单点消费者、各中心同时启用、各轴变量独立以及相减不在主元边的任意轮换。若中心数为 $t$，还可取上界 $4g+2t\binom{k-1}8$。故 $t=o(k)$ 时只到 $M+o(M)$。
* 三边中至多一条含单点，其余任意空与二元组合时，若能以一条无单点的边为主元，同样有第一条非零上界。

因此上述相减测试单独或同时施加，不能从这些秩上界推出 $s/M\ge1-o(1)$。这不提供低秩算法，也没有控制全矩阵、更高位或一般的联合切片。

## 1. 在配对后的空间上再做一次分组

下文在特征二计算，所有构造矩阵本身定义在 $\mathbb F_2$ 上。令 $\varepsilon:W_9\to W_{10}$ 为无权添位，$\partial=\varepsilon^\top$。把九元集任意配对，余者单列。令 $E$ 每列是一个配对的两个单位向量之和，余者一列为其单位向量。每对按上、下排序，$A_0$ 在此对上的块为 $\left(\begin{smallmatrix}0&1\\0&1\end{smallmatrix}\right)$，余者取零。对于单点权重 $w$，记 $P_w,p_w$ 分别为十层、九层的含位对角权重，$a_w$ 为各对上端及余者的九层权重组成的 $b$ 阶对角阵。$C_w$ 仅在各对下端的对角填这一对两端的权重之和。逐对核对有
$$
 I+A_0+A_0^\top=EE^\top,\qquad
 p_w A_0+A_0^\top p_w+C_w+p_w=E a_w E^\top. \tag{1}
$$
取 $F=\varepsilon E=(f_1,\ldots,f_b)$。每个十元集有十个九元子集，所以 $\sum f_j=0$。定义
$$
 y_i=f_{2i-1}+f_{2i},\qquad x_i=f_{2i-1}+\sum_{j<i}y_j,\qquad
 V=\sum_{i=1}^g x_i y_i^\top,\qquad U=\varepsilon A_0\partial+V.
$$
从 $V+V^\top$ 展开得到
$$
 \sum_{i\le 2g} f_i f_i^\top+
 (\sum_{i\le g} y_i)(\sum_{i\le g} y_i)^\top=FF^\top .
$$
最后一项在 $b$ 偶数时为零，奇数时为 $f_b f_b^\top$。由 (1)，$U+U^\top=\varepsilon\partial$。同时 $\operatorname{rank}V\le g$，$V$ 和 $V^\top$ 的像均在 $\operatorname{im}F$ 中。

## 2. 同一份提升及其剩余项

$Q_z,q_z$ 是二元标签权重在十层、九层的对角阵，每个集合取完全包含的各边权重之和。单点、二元添位矩阵分别为 $L_w=P_w\varepsilon+\varepsilon p_w$，$L_z=Q_z\varepsilon+\varepsilon q_z$，下标按标签类型区分。取前轮的单点配对
$$
 G_w=L_w A_0\partial+\varepsilon A_0^\top L_w^\top+\varepsilon C_w\partial
$$
及全部二元修正
$$
 E_z=\varepsilon L_z^\top+[Q_z,U]=Q_zU+U^\top Q_z+\varepsilon q_z\partial .
$$
每个单点在十十位置加 $\lambda G_i$，每个二元标签在十十位置加 $\lambda\,2(T_z+E_z)$，其中 $T_z$ 为二元交换矩阵，$\lambda=2^{32}$。对基标签分别取对称整数代表。三轴都用这套值，未涉及的位置不动。轴上集合大小的三元组分别是 $(10,10,1)$ 或 $(10,10,2)$ 的排列，故不会重叠冲突。

对于混合标签 $\eta=(c,w,z)$，定义
$$
 D_\eta=cI+P_w+Q_z,\qquad d_\eta=cI+p_w+q_z,\qquad
 J_\eta=D_\eta\varepsilon+\varepsilon d_\eta,\qquad E_\eta=G_w+E_z.
$$
由 (1) 直接展开，
$$
 \boxed{E_\eta=D_\eta U+U^\top D_\eta+\varepsilon d_\eta\partial+\Delta_w,\qquad
 \Delta_w=P_w V+V^\top P_w+F a_w F^\top.} \tag{2}
$$
空标签的贡献自动为零。$\Delta_w$ 对称，且
$$
 \operatorname{im}\Delta_w\subseteq\operatorname{im}F+\operatorname{im}(P_wV),\qquad
 \operatorname{rank}\Delta_w\le \min\{b+g,\ 2g+\operatorname{rank}a_w\}. \tag{3}
$$
若 $w$ 只涉及 $t$ 个点，$a_w$ 的非零位置至多 $t\binom{k-1}8$。

## 3. 任意二元消费者与可逆主元

按 [stars.md](../../RKF-FreeLift/stars.md) 的十、九、八及以下分块及 $H,R$ 缩放，单点除二、二元除四。以 $\alpha,\beta,\gamma$ 标记三边，$\beta$ 为主元，字母 $w_\eta$ 专指单点部分。主元按模二可逆选择，例如用独立的空系数。置 $A=D_\alpha D_\beta^{-1},\,B=D_\gamma D_\beta^{-1}$，记 $\operatorname{Sym}(T)=T+T^\top$。有
$$
 K=\operatorname{Sym}\left(E_\alpha B+A E_\beta B+A E_\gamma+
 (J_\alpha+A J_\beta)d_\beta^{-1}(J_\gamma+B J_\beta)^\top\right). \tag{4}
$$
为核对这一步，在特征零先用 $D_\eta^\sharp=cI-3P_w+9Q_z$ 记录精确对角项。归一算子 $X_\eta=H^{-1}B_\eta$ 的十十块是 $D_\eta^\sharp+2E_\eta\bmod4$，因为理想二元交换项 $-2T_z$ 已抵消。十九块模二为 $J_\eta$，九十块模四为 $-2J_\eta^\top$，九九块模二为 $d_\eta$。八及以下行到十、九列分别被四、二整除。各项由单点的添位、删位、保留系数 $1,-2,-3$ 逐位相乘后截断得到。消去低层时，主元逆的十十块修正为
$2D_\beta^{-1}(E_\beta+J_\beta d_\beta^{-1}J_\beta^\top)D_\beta^{-1}\bmod4$，十九、九十分别为 $D_\beta^{-1}J_\beta d_\beta^{-1}\bmod2$、$2d_\beta^{-1}J_\beta^\top D_\beta^{-1}\bmod4$。乘入两边得到 (4)，对角主项在反对称化时消失。这里主元的原始缩放切片对称。秩界来自 [pencil.md](../../RKF-FreeLift/pencil.md) 的三轴交替矩阵，每个共同秩一项贡献至多二，消去主元耗去 $2n$。

由 $J_\alpha+A J_\beta=\varepsilon d_\alpha+A\varepsilon d_\beta$ 及 $\gamma$ 的同式，(2) 代入 (4) 后所有非 $\Delta$ 项合为
$$
 U^\top D_\alpha B+A D_\gamma U+\varepsilon d_\alpha d_\beta^{-1}d_\gamma\partial .
$$
这是对称阵。因此
$$
 \boxed{K=\operatorname{Sym}\left(\Delta_{w_\alpha}B+
 A\Delta_{w_\beta}B+A\Delta_{w_\gamma}\right).} \tag{5}
$$
本式对于任意满足 $U+U^\top=\varepsilon\partial$ 的 $U$ 也成立，只须把 $V$ 定义为 $U+\varepsilon A_0\partial$。

完整星对应的十层、九层投影分别为 $P_i,0$，因为包含中心时可用叶数分别为九、八。故相减探针 $\alpha$ 满足 $D_\alpha=0$，即 $A=0$。这使 (5) 化为 $K=\Delta_{w_\alpha}B+B\Delta_{w_\alpha}$，秩至多 $2\operatorname{rank}\Delta_{w_\alpha}$。式 (3) 给出所有宣称的界。若只有一条非主元边含单点，(5) 也同样只剩一项及其转置。三边均无单点时恒为零。
