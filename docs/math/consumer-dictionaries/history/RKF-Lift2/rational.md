# 把三边检验的半宽上界推进到有理数

## 1. 定理与量词

用 [RKF 的 32 位逐系数模型](../RKF-Math-1217/ninth.md)。按位换成幺模基后，三个标签在一个位置出现 $0,1,2,3$ 次的局部值为 $1,0,-8,48$。记
$$
 N=\binom k{10},\quad M=\binom k9,\quad b=\binom k8,\quad
 p=\sum_{i=0}^8\binom ki,\quad n=N+M+p,\quad \lambda=2^{32}.
$$
令 $\mathcal H=W_{10}\oplus W_9$，$W_i$ 以 $i$ 元子集为坐标。对 $k\ge 10$，存在**同一份三轴对称整数提升** $\widehat T\equiv T\bmod\lambda$，有以下性质。

1. 对任意标签线性组合 $z$，令 $B_z=\widehat T(-,-,z)$。在 $\mathcal H$ 内有与 $z$ 无关的余维至多 $b$ 的子空间。在这个子空间上，所有 $B_z$ 有同一组至多 $N+M+a$ 个对称秩一矩阵作为生成元，其中 $a=\frac12 M+O(k^4)$。在整个 $\mathcal H$ 上，生成元数至多 $N+M+a+O(k^{6+\log_2 7}+k^8)$。
2. 任意三条边独立选标签 $x,y,z$，取 [三轴循环矩阵](../RKF-FreeLift/pencil.md) 或同轴三切片检验。即使保留所有输入行列，在**有理数上**也有
$$
 \boxed{\operatorname{rank}\mathcal F\le
      2(N+M+a)+6(b+p).} \tag{A}
$$
特别地，在保留 $n$ 维且主元可逆时，Schur 补的有理秩至多 $2a+6b+4p=M+O(k^8)$。主元无需模二可逆。任意可整除的模 2、4、8 读数均受这项上界约束。
3. 可以要求 $\mathcal H^3$ 的高层块沿任意一个轴展开都满秩 $N+M$。因此结论没有依赖高层立方块为零。

这是在整数同余类里**重新选择代表**。不要求逐项保留 [上一轮全标签提升](../RKF-Nonlocal/all-labels.md) 的首位。性质 1 只对两个输入都限制在高层时给出共同因子。性质 2 可对完整输入测试，却只约束单个测试矩阵的秩。这两个量词不能合并成完整张量的低成本算法。

## 2. 从单侧构造改出对称剪切

本证明使用[前轮受限构造](../RKF-Extension/construct/README.md)的标签换权和计数式。关键修改是让右剪切恰等于左剪切的转置。以下给出完整核对，说明原来用到的精确零可以放宽到偶数。

令 $q=-8,h=-6,\gamma=q/h^2=-2/9$。先在奇分母环中计算。对标签 $I$，$r=|I|\le4$，在高层两输入 $S,T'$ 上暂除去 $\gamma^9 h^{|S|+|T'|+r}$。十十、十九及九十、九九块分别要求误差的二进赋值至少为
$$
             3-r,\qquad 4-r,\qquad 5-r . \tag{1}
$$
非零原始条目中每个点至少出现两次，归一值为 $\gamma^{|S\cup T'\cup I|-9}$。对 $r\ge5$，每个非零条目的原始赋值至少为 $9+9+9+r\ge32$，可以全取零。任何含大于十元的标签的原始条目也为零模 $\lambda$，因为非零时并集至少为十一元且每点贡献至少三个二因子。

令 $D_I,P_I,P^-_I$ 为十、九、八层包含 $I$ 的对角投影。$\varepsilon$ 在九到十层、$F$ 在八到九层作全添位，$\partial=\varepsilon^\top$，$R=FF^\top$。定义 $L_I=D_I\varepsilon-\varepsilon P_I$。在九层令 $N_I$ 的对角为 $\mathbf1_{|I\setminus S|=1}-r\mathbf1_{I\subseteq S}$。$T_I$ 表示交换一位，要求换入与换出的点均属于 $I$，且其余标签点均在共同八元集中。按 (1) 精度，目标为
$$
 \begin{pmatrix}\gamma D_I&\gamma L_I\\
 \gamma L_I^\top&P_I+\gamma T_I\end{pmatrix}.
$$
这由按并集大小计数得到。比如十十非对角至少有两处标签点且并集至少十一，已不影响 (1)。其余块的省略项逐项见[原构造第 1 节](../RKF-Extension/construct/README.md)。

用 $\mathcal D[I]=\sum_{i\in I}[I\setminus\{i\}]-2r[I]$，
$$
 \sigma=\frac{\gamma}{1-2\gamma}\mathbf1_{r=1},\qquad
 y=(1+\gamma\mathcal D)^{-1}[I]+\sigma[\emptyset],\qquad
 Z=\gamma(N_y+T_y)-\sigma 1 .
$$
所有下标按标签线性延拓。$P_y+Z=P_I+\gamma T_y$。于是可改用
$$
 \mathcal B=\begin{pmatrix}\gamma D_y&\gamma L_y\\
 \gamma L_y^\top&P_y+Z\end{pmatrix}.
$$
空标签不变，单点有 $y=[I]/(1-2\gamma)$，$Z=-2\gamma P_y$。二元有 $T_y=T_I/(1-4\gamma)$。其他标签用 $y\equiv[I]\pmod2$ 即足够。

将九元集按落在前 $\lfloor k/2\rfloor$ 个点中的个数奇偶分组，大组称 $A$，小组称 $B$，$a=|A|$。两组大小之差是 $(1-z^2)^{\lfloor k/2\rfloor}(1+z)^{k\bmod2}$ 的九次系数的绝对值，故为 $O(k^4)$。将小组单射到大组，矩阵为 $U$。置
$$
 J=\begin{pmatrix}0&0\\-U^\top&1\end{pmatrix},\qquad
 C=1-J,\qquad
 S=\begin{pmatrix}1&\gamma\varepsilon J\\0&1\end{pmatrix}.
$$
$C$ 仅在 $A$ 列非零，且 $JJ^\top=2\Pi_B$，$\Pi_B$ 是小组投影。

写 $d=k-18,c=1-\gamma d$。计数得
$$
 \partial D_y\varepsilon=dP_y+N_y+T_y+P_yR+RP_y-FP_y^-F^\top .
$$
对不同九元集，只有相差一位时才有贡献。最后三项是两端及共同八元集的容斥，遗漏的双端点标签由 $T_y$ 补齐。对角按可添的 $k-9$ 个点计数。

在 $S\mathcal B S^\top$ 中减去
$$
 \gamma\binom1\partial D_y(1\ \varepsilon). \tag{2}
$$
余量在规定精度内是
$$
 \begin{pmatrix}
 0&-\gamma\varepsilon C P_y\\
 -\gamma P_y C^\top\partial&
 cP_y-\sigma 1-\gamma(P_y R+R P_y)+\gamma F P_y^- F^\top
 \end{pmatrix}. \tag{3}
$$
九九块精确。十九块省略 $\gamma\varepsilon JZ$，九十块同理。空时为零，单点时被 8 整除，其余时被 4 整除。十十块省略
$$
 \gamma^2\{\varepsilon J L_y^\top+L_y J^\top\partial+
 \varepsilon J(P_y+Z)J^\top\partial\}.
$$
当 $r\ge1$ 时已有足够精度。当 $r=0$，$L_y=0$，$Z=0$，这只剩 $2\gamma^2\varepsilon\Pi_B\partial$，被 8 整除。**这就是可以同时使用两侧同一套列的原因。** 逆剪切每从低一层到高一层都多乘 $\gamma$，保持 (1)。

## 3. 共同列与整数化

下文构造一份确定的代表。式 (2) 用 $N$ 个固定列的平方。对九元集 $s$，记 $x_s=(0,e_s)^\top$（即把 $e_s$ 嵌入九层），$p_s=P_y[s,s]$，$\delta_s=cp_s-\sigma$。令 $t=8$。

对 $s\in A$ 定义
$$
 u_s=\binom{-\gamma\varepsilon C e_s}{-\gamma R e_s}.
$$
取两个平方的线性组合
$$
 \frac{p_s}{t}(x_s+t u_s)(x_s+t u_s)^\top+
      (\delta_s-p_s/t)x_s x_s^\top .\tag{4}
$$
这比需要的交叉项多 $t p_s u_s u_s^\top$，赋值至少为 5。对 $s\in B$ 取一个平方
$$
 \delta_s (x_s-\gamma R e_s/c)(x_s-\gamma R e_s/c)^\top, \tag{5}
$$
$R$ 的输出始终嵌入九层。为恢复 (3)，再在九九块加
$$
 \gamma FP_y^-F^\top
 -\frac{\gamma\sigma}{c}(R\Pi_B+\Pi_B R)
 -\frac{\gamma^2}{c^2} R\Pi_B(cP_y-\sigma1) R .\tag{6}
$$
最后一项在 $r\ge3$ 时省去，其赋值至少为 2。直接展开 (4)、(5) 即得上述误差账。这样一共用 $N+M+a$ 列，加上 (6)。把 $r>4$ 的系数全设为零。

对 (6) 有两种不同的用途。

* 在高层输入中做一次统一限制，令剪切坐标的九层分量在 $\ker F^\top$ 中，(6) 精确为零。还原坐标时对这个子空间作同一逆向变换即可。余维至多 $b$。
* 不作限制时，(6) 仍可同时分解成 $o(M)$ 个对称平方。这一步沿用[受限算法第 4 节](../RKF-Extension/construct/README.md)。第一项至多 $b$ 个平方，含固定权重 $\sigma$ 的矩阵总秩 $O(b)$。余下只需对 $r\le2$ 同时处理 $F^\top\Pi_B P_yF$。按两个八元集的公共七元集分组，除掉对角、一个端点及无端点的标签，总计 $O(b)$ 项。双端点标签对应三种允许的颜色组合中的一部分，按公共集和端点的颜色拆成固定多次 $k\times\binom k7$ 与 $\binom k7\times k$ 的矩阵乘法。按内维分块、用二阶七乘法，成本 $O(k^{6+\log_2 7})$。若先得到一般秩一项，可整体和转置取平均，再用 $(v+w)(v+w)^\top-(v-w)(v-w)^\top=2(vw^\top+wv^\top)$ 改成平方，至多损失常数因子。此处只对有理生成元计数，先合成矩阵再整数化。

撤销剪切和缩放时，每个共同列左乘
$$
 G=\operatorname{diag}(h^{10}1_N,h^9 1_M)S^{-1},
$$
输出权重乘 $\gamma^9 h^r$。矩阵条目仅有奇分母，因为 (4) 的 $1/8$ 已被 $\gamma^9$ 吸收。**统一**取全部条目奇分母的公倍数，再乘一个奇数，使其模 $\lambda$ 为 1。将整族矩阵同时乘这个常数。由 (1) 得到整数同余提升，且保持共同有理分解和全部秩估计。逐条取最小余数可能破坏这个结论。

## 4. 三个方向如何装进一份提升

对三个槽中恰有两个属于 $\mathcal H$、余下一个大小至多 4 的位置，按第 3 节填写。由于两个高槽的矩阵对称，六种排列相容。其他非高层立方位置保留幺模基目标值，允许模 $\lambda$ 为零的高阶条目直接取零。特别把含大于十元标签或恰有两个高槽且另一标签大于 4 的条目取零。重合赋值只剩 $\mathcal H^3$，这里每个原始条目已经是 $\lambda$ 的倍数。

有两种选择。其一直接填零。其二，在 (2) 的 $N$ 个列、(4) 的 $x_s$ 列、(5) 的小组列上统一作用 $G$，逐列清分母得到整数列 $v_j$，令
$$
 \widehat T|_{\mathcal H^3}=\lambda\sum_{j=1}^{N+M}v_j^{\otimes3}. \tag{7}
$$
剪切还原前，这些列按十、九两层组成块下三角阵。第一对角块为单位阵，第二块为 $1-\gamma R\Pi_B/c$，模二为单位阵，因此在有理数上可逆。清分母和左乘 $G$ 不改变独立性。故 (7) 全对称且沿任意轴展开满秩，所有高标签切片仍使用同一批平方。本文默认取第二种。

此外可使九十交叉块沿标签轴展开的有理秩至少 $N$。用对偶标签逐一读取 (7) 中来自 (2) 的列。去掉非零标量后，其十层部分组成 $1-\gamma\varepsilon J\partial$，模二为单位阵；九层部分是 $\partial$ 的对应非零列。故这些交叉外积线性无关。这个版本同时避开了[低展开秩条件](../RKF-Extension/incidence.md)。

## 5. 完整三边检验的有理秩

记 $B_x,B_y,B_z$ 为完整切片的有理线性组合。三轴对称，故循环检验和同一轴的三切片检验都可写成（至多调换标签、改变符号）
$$
 \mathcal F=\begin{pmatrix}
   0&B_x&-B_z^\top\\
   -B_x^\top&0&B_y\\
   B_z&-B_y^\top&0
 \end{pmatrix}.
$$
先除去八层以下及八层，并按第 3 节在三轴取同一个高层限制。每个轴共去掉至多 $p+b$ 个坐标，整个矩阵比其压缩的秩至多高 $6(p+b)$。大于十层的行列本来为零。剩下每个平方列对 $\mathcal F$ 只贡献一个三阶斜对称阵的秩，至多 2。由此得 (A)。不同的标签、不同的有理组合、不同主元、任意有理行列变换及其子矩阵均不能增大该上界。若缩小主元维数，扣除的主元秩也必须相应缩小。

这里的标签可以是三张任意大的混合，甚至随 $k$ 改变。不能据此把任意多张矩阵纵拼后的秩也上界为相同数字。若用 $n$ 维可逆主元消元，则秩精确减去 $2n$。空主元可逆，因为它在幺模基中是 $\operatorname{diag}(q^{|S|})+\lambda F_0$，除以各行的原始对角后模二为单位阵。

## 6. 推出的精确极限

在[首位极值问题](../RKF-Nonlocal/sharp.md)的同一行列范围，令检验可用任意有理切片和精确有理秩，保留两类三切片检验，记
$$
 b^{\mathbb Q}_k=\frac1{2M}\min_{\mathcal A}
    \max_{\mathcal F}\big(\operatorname{rank}_{\mathbb Q}\mathcal F-2n\big).
$$
若只允许可逆主元，或另以 Schur 补的整化后模 $2^j$ 非零 Smith 因子数计数，也可作同样定义。标准首位测试属于其中且每个可约化矩阵的秩不超过有理秩，故前轮的 $\liminf\ge1/2$ 沿用。这里较强检验必须包含标准首位的缩放和空主元，随意乘一个偶数再取余没有相同含义。第 5 节给出反向上界，所以
$$
 \boxed{\lim_k b^{\mathbb Q}_k=\tfrac12,\qquad
        \lim_k b^{(2^j)}_k=\tfrac12\quad(j\ge1).}
$$
实际上任取 $j=j(k)\ge1$ 同样成立。三轴对称提升时只需保留循环测试即可。结论是**一张测试矩阵的最强秩证据**的精确极限，并非原算法的最优值。对原始乘积数仍只有 $1/2\le\liminf\le\limsup\le1$。

高层共同对角扩张可以在有理数上精确构造。令高层切片为 $W\Lambda_xW^\top$，删去权重恒零的列，选取可逆且所有权重非零的一般基切片。右归一化后得到 $U\Lambda'_x V$ 且 $UV=1$。以 $V$ 的列与 $\ker U$ 的基拼成方阵，每个对角 $\Lambda'_x$ 在这一基下的左上块就是归一化矩阵。整个高层的额外宽度为 $M/2+o(M)$。这不保证低层输入与同一批因子相容，也不保证该有理换基可逐项模二约化。
