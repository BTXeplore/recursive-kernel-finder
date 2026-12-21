# 同一份提升能通过全部单点、二元混合的十十首位秩检验

令 $k\ge 10$，$W_d$ 以 $[k]$ 的 $d$ 元集为基，$n=\sum_{d=0}^{10}\binom kd$，$M=\binom k9$，$m=\lceil M/2\rceil$。在[三轴交替矩阵](../../RKF-FreeLift/pencil.md)中，允许每条边**独立**选择空标签、所有单点除二及所有二元标签除四的任意线性组合。三个主元轮流使用。

**结论。** 存在同一份对称整数同余提升，使上述每个泛型 Schur 补 $C$ 都满足
$$
 K=C[10,10]/2\bmod 2,\qquad \operatorname{rank} K\le 2m .
 \tag{1}
$$
式 (1) 对主元归一算子模二可逆的所有整系数特化也成立。若提升有 $r=n+s$ 项有理秩一分解，则检验要求 $\operatorname{rank}K\le 2s$。因此只凭这批十十首位秩不等式，同时取 $s=m$ 即可通过。这里没有构造这样的秩一分解。证明不舍弃任何低秩余项。

## 1. 两层对角阵和同一组配对

以下先在特征二计算。对权向量 $w=(w_\varnothing,w_i,w_{ij})$ 置
$$
 d_w(S)=\sum_{I\subseteq S,\ |I|\le 2} w_I,\qquad
 Q_w=\operatorname{diag}_{|S|=10} d_w(S),\qquad
 q_w=\operatorname{diag}_{|S|=9} d_w(S).
$$
令 $\varepsilon:W_9\to W_{10}$ 为添入任一缺位的关联矩阵，$\partial=\varepsilon^\top$。置
$$
 L_w=Q_w\varepsilon+\varepsilon q_w .
$$
其 $(S+i,S)$ 元为 $w_i+\sum_{j\in S}w_{ij}$，空权没有贡献。

把九元集任意分成有序对，至多留下一个单点。若 $k$ 偶，可在 $[k]$ 上两两换位，以此诱导九元集的配对，因为不动集合必为偶数大小。若 $k$ 奇，直接按 $M$ 的奇偶处理即可。每个组给 $M\times m$ 的 $E,f$ 各贡献一列，仅支撑在本组。在二元组上取
$$
 E=\binom11,\quad f=\binom01,\qquad
 q_w=\operatorname{diag}(a_w,c_w),\quad t_w=a_w+c_w .
$$
在剩下的单点上取 $E=1,f=0,a_w=q_w,t_w=0$。以下 $a_w,t_w$ 表示各组数值组成的 $m$ 阶对角阵。令 $v=f^\top$，$A_0=Ev$。照[单点配对](../../RKF-FreeLift/blind.md)定义对称修正
$$
 E_w=L_w A_0\partial+\varepsilon A_0^\top L_w^\top+
              \varepsilon f t_w v\partial .
 \tag{2}
$$
这是对所有标签权重的线性式，$E_\varnothing=0$。记
$$
 P=\varepsilon E,\qquad J=\varepsilon A_0\partial .
$$
关键是把九层对角权并入修正，得到
$$
 \boxed{S_w:=E_w+\varepsilon q_w\partial
        =Q_w J+J^\top Q_w+P a_w P^\top .} \tag{3}
$$
确实，展开 $L_w$ 后只需核对
$q_w+q_w A_0+A_0^\top q_w+f t_w v=E a_w E^\top$。
每个二元组上两边都是四项全为 $a_w$ 的矩阵，单点上都是 $a_w$。特别地，取纯空权得到 $J+J^\top+PP^\top=\varepsilon\partial$。

## 2. 实现为整数提升

使用逐位基 $e_0,e_1-3e_0$，按三个标签中该位出现次数，局部表为 $1,0,-8,48$。令 $\lambda=2^{32}$，$q=-8$。在目标张量上按以下方式增加 $\lambda$ 的倍数。

* 单点标签 $i$ 对应的十十块加 $\lambda E_i$。
* 二元标签 $p$ 对应的十十块加 $2\lambda(T_p+E_p)$，其中 $T_p$ 在十元集恰含一个端点时交换这两个端点，其余送零。

这里 $E_i,E_p$ 取式 (2) 的对称零一整数代表。三轴循环使用同一规定，其他位置保持原值。被改动的条目恰有两个十元指标，第三个指标唯一，且修正对称，因此不同方向的指定相容。逐位换基幺模，故逆换基后仍是整数同余提升。

对独立的 $w=x,y,z$ 分别在边 $12,23,31$ 取
$$
 B_w=\frac{R}{q^{10}}\left(w_\varnothing\widehat M_\varnothing+
        \tfrac12\sum_i w_i\widehat M_i+
        \tfrac14\sum_{p:\,|p|=2} w_p\widehat M_p\right)R,\qquad
 R_{SS}=2^{10-|S|},\quad H_{SS}=(-1/2)^{10-|S|}.
$$
$\widehat M_I$ 表示在边外的轴上固定指标 $I$ 的提升切片，行列轴按边的顺序选取。以二进高斯赋值计算，剩余域为各权重的二元有理函数域。仍用同一字母表示约化后的权重。记 $X_w=H^{-1}B_w$，简写 $X,Y,Z$。各 $B_w$ 对称，故主元 $B_y^\top=B_y$。Schur 补为
$$
 C=HXY^{-1}Z-(HXY^{-1}Z)^\top .
$$
确实，三阶块交替矩阵在位置 $(1,2),(2,3),(3,1)$ 取 $B_x,B_y,B_z$，对面取负转置。每个秩一项对它贡献的秩至多为 2，因为三个轴的向量提出后中间只剩三阶斜对称阵。消去第 2、3 轴贡献秩 $2n$，所以 $\operatorname{rank}C\le 2s$。取主块、除二、在整的情况下约化，秩均不会增加。

## 3. 一般主元须保留九层逆

用 $T,U,V$ 表示十层、九层、其余低层。定义特征零对角阵
$$
 D_w[S,S]=w_\varnothing-3\sum_{i\in S} w_i+
                     9\sum_{p\subseteq S,\ |p|=2} w_p,\quad |S|=10.
$$
则 $X_w$ 整，模二按层上三角，且
$$
 \begin{array}{ll}
 (X_w)_{TT}=D_w+2E_w\bmod4,&(X_w)_{TU}=L_w\bmod2,\\
 (X_w)_{UT}=-2L_w^\top\bmod4,&(X_w)_{UU}=q_w\bmod2,\\
 (X_w)_{VT}=0\bmod4,&(X_w)_{VU}=0\bmod2 .
 \end{array}\tag{4}
$$
因归一化的折半单点算子添、删、留系数分别为 $1,-2,-3$，二元标签要在完整空间先乘两个这样的算子再截断。同层交换项是 $-2T_p$。又 $\lambda/q^{10}=4$，故二元标签的提升贡献 $2(T_p+E_p)$，抵消交换项。每降一层至少多一个因子 2，且 $HX_w$ 对称，这给出其余各块。

$Y$ 在每一层的模二对角元是 $d_y(S)$，泛型时均非零。消去 $U,V$ 时，低层子矩阵逆在 $UU$ 块的约化为 $q_y^{-1}$，在 $VU$ 块模二为零。因此
$$
 \begin{aligned}
 (Y^{-1})_{TT}
 &\equiv D_y^{-1}+2D_y^{-1}(E_y+L_yq_y^{-1}L_y^\top)D_y^{-1}\pmod4,\\
 (Y^{-1})_{TU}&\equiv Q_y^{-1}L_yq_y^{-1}\pmod2,\\
 (Y^{-1})_{UT}&\equiv2q_y^{-1}L_y^\top Q_y^{-1}\pmod4 .
 \end{aligned}
$$
此处乘 2 的约化式可任取整代表。对逆矩阵仍有 $(Y^{-1})_{VT}=0\bmod4$ 和 $(Y^{-1})_{VU}=0\bmod2$，由按层上三角及 $(Y^{-1})^\top H=HY^{-1}$ 即得。故从十层经 $V$ 返回十层的项模四全消失。

置 $A=Q_x Q_y^{-1},\ B=Q_z Q_y^{-1}$。乘回得
$(XY^{-1}Z)_{TT}=D_xD_y^{-1}D_z+2F\bmod4$，其中
$$
 F= E_x B+A E_y B+A E_z+
       (L_x+A L_y)q_y^{-1}(L_z+B L_y)^\top .\tag{5}
$$
对角主部 $D_xD_y^{-1}D_z$ 在减转置时消失，故十十块可除二，$K=F+F^\top$。这一步无需假定整个 $C/2$ 都整。

## 4. 所有标签同时经过同一组列

由 $A Q_y=Q_x$ 有 $L_x+A L_y=\varepsilon q_x+A\varepsilon q_y$，另一边同理。展开 (5) 的末项得到
$$
 \varepsilon q_x q_y^{-1}q_z\partial+
 \varepsilon q_x\partial B+
 A\varepsilon q_y\partial B+
 A\varepsilon q_z\partial .
$$
第一项对称，后三项恰将 $E_x,E_y,E_z$ 改成式 (3) 的 $S_x,S_y,S_z$。因此
$$
 K=G+G^\top,\qquad G=S_xB+A S_yB+A S_z .
$$
代入 (3)，含 $J$ 或 $J^\top$ 的项合计为 $J^\top Q_x B+A Q_z J$，因 $Q_xB=A Q_z$ 也对称。于是有精确分解
$$
 \boxed{\displaystyle
 K=
 [\,P\ \ AP\ \ BP\,]
 \begin{pmatrix}
 0&a_z&a_x\\
 a_z&0&a_y\\
 a_x&a_y&0
 \end{pmatrix}
 [\,P\ \ AP\ \ BP\,]^\top .}\tag{6}
$$
中间矩阵逐组拆成 $m$ 个三阶交替阵，每个秩至多为 2，即得 (1)。轮换三条边时仅交换权向量的角色，无需改动提升。分解先对整组权重成立，秩损失不随启用的标签个数增长。

取纯空主元 $y$，$a_y=I$。由 (4) 和 (6) 还得到共同因子
$$
 \begin{aligned}
 U_w&=Q_w P+P a_w,\\
 L_x L_z^\top+L_z L_x^\top+[E_x,Q_z]+[E_z,Q_x]
 &=U_x U_z^\top+U_z U_x^\top .
 \end{aligned}
$$
展开右侧时 $a_xa_z=a_za_x$，所以末项相消。这个恒等式给所有标签对共用 $m$ 维，包含单点对二元的交叉项。

**范围。** 对完整星，九层每个含中心的集合有八个已占叶点，故 $q_w=0$。式 (3) 给出 $E_w=Q_w J+J^\top Q_w$，但 $J+J^\top=\varepsilon\partial+PP^\top$。这就解释了与[原来的星零读数构造](../../RKF-FreeLift/stars.md)的区别。这里只要求所有检验同时满足 (1)，并不要求纯星读数为零。[原混合检验](../../RKF-FreeLift/mixed.md)所用的逐相邻位置取向条件在本构造中也未假定。若使用含九层行列的整个 Schur 补、模二奇异的主元或更高精度，式 (6) 本身不给出相同保证。

**有限核验。** [检查器](../compute/verify_top.py)冻结部分公共背景，从原始局部表构造缩小实例，在有理数上消元后比较二元矩阵。三组实例共核对 642 个含重复的无序标签对，并在各组中轮换三个混合主元。缩小后的九层维数为 5 时，该例空主元读数的最大秩为 6，达到这里的奇数上界。此数值仅描述该缩小实例。
