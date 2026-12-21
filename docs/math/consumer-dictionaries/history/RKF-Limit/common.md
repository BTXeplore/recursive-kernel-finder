# 同一补空间可以同时实现所有单点交换子

## 结论与边界

[两组标记点下界](stronger.md)给出的归一化下极限是 $1/2$。下文给出一族**约化矩阵的精确分解**。所有坐标对同时经过一个维数为

$$
 s_*=\frac12\binom{k'}9+4\binom{k'}8+2\binom{k'}7,\qquad
 k'=2\lceil k/2\rceil
$$

的共同空间。因此 $s_*=\tfrac12\binom{k}9+O(k^8)$。即使保留单点输出在九、十两层上的全部一阶交换子和共同因子条件，也无法仅凭这些条件把主系数提高到 $1$。下文的 $s_*$ 只计这个矩阵分解的中间维数。没有构造原始读者任务的 $n+s_*$ 个乘积。

记 $W_d$ 为 $\mathbb F_2$ 上以 $d$ 元集为基的空间。$L_i$ 表示添入 $i$，已有 $i$ 时为零，$B_i=L_i^\top$ 表示删去 $i$，缺 $i$ 时为零。按所在层使用

$$
 P_i=L_iB_i,\qquad \partial=\sum_i B_i,\qquad \varepsilon=\sum_iL_i.
$$

因子由右向左作用，$P_i$ 是含 $i$ 的投影。对不同坐标有 $B_iL_j=L_jB_i$，此外

$$
 \partial L_i=I+L_i\partial,\qquad B_i\varepsilon=I+\varepsilon B_i,\qquad
 [\partial,P_i]=B_i,\qquad [\varepsilon,P_i]=L_i .
$$

特征为 2，所以 $[A,B]=AB+BA$。

沿用 [peer.md 第三节](peer.md)，令 $G_i$ 为十层扰动模 2 的矩阵。在 $W_{10}\oplus W_9$ 上考察

$$
 \mathcal M_{ij}=
 \begin{pmatrix}
 L_i B_j+L_j B_i+[G_i,P_j]+[G_j,P_i] & G_i L_j+G_j L_i\\
 B_i G_j+B_j G_i & 0
 \end{pmatrix}.
\tag{1}
$$

这是对交换子两侧的九层各乘 2、十层不变，再除以 $2^{33}$ 并模 2 的结果。十层方向上的单点算子模 4 对应 $2P_i$，在两倍九层上对应 $2L_i$。常数差只在十层出现，来自被截去的十一层。所有 $G_i$ 可以独立给定。

我们证明存在具体的 $G_i$ 以及同一组矩阵 $U_i,V_i$，对所有 $i\ne j$ 都有

$$
 \mathcal M_{ij}=U_i V_j+U_j V_i,\qquad
 U_i:\mathbb F_2^{s_*}\longrightarrow W_{10}\oplus W_9,\quad
 V_i:W_{10}\oplus W_9\longrightarrow\mathbb F_2^{s_*}.
\tag{2}
$$

这也同时给出任意两组线性组合的秩上界 $2s_*$，以及固定 $j$ 时的共同核和像条件 $\mathcal M_{ij}(\ker V_j)\subseteq\operatorname{im} U_j$。这里直接在 $\mathbb F_2$ 上实现了分解。一般有理分解逐项约化可能遇到偶分母，本文不假设每个字算法都自动给出式 (2) 的逐项约化。

## 一、用互换坐标配对九元集

先取 $k$ 为偶数，把坐标等分为左右两半，令 $\sigma$ 把两半逐点互换。一个九元集在左半的点数与其像在左半的点数奇偶相反。将左半点数为偶的九元集列在前面，再将其像按同样次序列在后面。记 $h=\dim W_9/2$。以下的单位阵为 $h$ 阶，置

$$
 E=\begin{pmatrix}I\\I\end{pmatrix},\quad
 f=\begin{pmatrix}0\\I\end{pmatrix},\quad
 H=(I\ \ I),\qquad v=(0\ \ I).
$$

在 $W_9$ 上令 $A=Ev,\ B=fH,\ \Pi=fv$。这里 $B$ 不带坐标下标，与删位算子 $B_i$ 区分。若 $P_i$ 在九层按上述次序写作 $\operatorname{diag}(a_i,b_i)$，令 $t_i=a_i+b_i$，并置 $C_i=f t_i v$。每个 $t_i$ 都是对角阵，所有 $C_i$ 均与 $P_j$ 交换。直接乘两个分块可得

$$
 I+A+B=EH,\qquad
 [A,P_i]+C_i=E t_i v,\qquad
 [B,P_i]+C_i=f t_i H .
\tag{3}
$$

定义十层扰动

$$
 \boxed{G_i=L_i A\partial+\varepsilon B B_i+\varepsilon C_i\partial .}
\tag{4}
$$

## 二、主因子只用 $h$ 维

将 $U_i$ 的主因子分为上下两块，$V_i$ 的主因子分为左右两块，数字表示对应的集合大小。取

$$
\begin{aligned}
 U_i^{10}&=L_i E+\varepsilon f t_i,&
 V_i^{10}&=H B_i+t_i v\partial,\\
 U_i^9&=(I+\varepsilon B_i)f,&
 V_i^9&=v(I+L_i\partial).
\end{aligned}
\tag{5}
$$

记 $\operatorname{Sym}_{ij}F(i,j)=F(i,j)+F(j,i)$，只交换坐标标签，不对块作转置。

**十层主块。** 代入式 (4)，式 (1) 的左上块为

$$
 \operatorname{Sym}_{ij}\left(
 L_i (I+A+B) B_j+
 L_i([A,P_j]+C_j)\partial+
 \varepsilon([B,P_i]+C_i)B_j
 \right).
$$

这恰等于 $\operatorname{Sym}_{ij}U_i^{10}V_j^{10}$。用式 (3) 代入即可比较，乘积中多出的 $\varepsilon f t_i t_j v\partial$ 在交换后成对消去。

**两个交叉块。** 用 $\partial L_j=I+L_j\partial$ 和 $B_i\varepsilon=I+\varepsilon B_i$ 分别展开，得到

$$
\begin{aligned}
 G_i L_j&=U_i^{10}V_j^9+\varepsilon B L_j B_i,\\
 B_i G_j&=U_i^9 V_j^{10}+L_j B_i A\partial .
\end{aligned}
\tag{6}
$$

两个余项交换求和后各自经过一个 $W_8$ 空间。第一式中的 $B_i$ 先把九元集降到八层；第二式中的 $B_i A\partial$ 先把十元集降到八层。

**九层方块。** 式 (1) 右下块为零，而式 (5) 贡献

$$
 \operatorname{Sym}_{ij}
 \big(\varepsilon B_i\Pi+\Pi L_j\partial+
       \varepsilon B_i\Pi L_j\partial\big).
\tag{7}
$$

前两项各经一个 $W_8$。第三项需要用配对的特殊性质。$\Pi$ 恰为九层左半点数的奇偶投影。记八层的同一投影为 $\Pi_8$，$\chi_j$ 为 $j$ 位于左半的指示数。则

$$
 \Pi L_j=L_j(\Pi_8+\chi_j I),\qquad
 \varepsilon B_i\Pi L_j\partial
 =\varepsilon L_j B_i\Pi_8\partial
   +\chi_j\varepsilon L_j B_i\partial
 \quad (i\ne j).
\tag{8}
$$

这里 $B_i\Pi_8\partial$ 和 $B_i\partial$ 都输出七层向量，从而只需两个 $W_7$。

## 三、一次性补齐所有坐标对

将下表的六组因子与主因子作中间空间直和。每行只填指定的输出层和输入层，其他位置补零。表中左因子统一用 $i$，右因子统一用 $j$，最后按式 (2) 交换相加。

| 输出层、输入层 | 左因子 | 右因子 | 中间空间 |
|---|---|---|---|
| 10、9 | $\varepsilon B L_i$ | $B_j$ | $W_8$ |
| 9、10 | $L_i$ | $B_j A\partial$ | $W_8$ |
| 9、9 | $\varepsilon$ | $B_j\Pi$ | $W_8$ |
| 9、9 | $\Pi L_i$ | $\partial$ | $W_8$ |
| 9、9 | $\varepsilon L_i$ | $B_j\Pi_8\partial$ | $W_7$ |
| 9、9 | $\chi_i\varepsilon L_i$ | $B_j\partial$ | $W_7$ |

表中前两行补齐式 (6)，末四行消去式 (7)。每个因子只依赖自己的一个坐标，故对所有坐标对同步成立，且总维数为 $h+4\dim W_8+2\dim W_7$。

若 $k$ 为奇数，先对 $k+1$ 做构造，再删掉所有含最后一个坐标的行、列，并丢弃最后一个单点输出。其余坐标的 $L_i,B_i,P_i$ 都保持“含最后一位”和“不含最后一位”两个空间，所以式 (1) 的压缩恰等于使用压缩后 $G_i$ 计算的式 (1)。同一行列限制作用于式 (2) 即可，给出开头的 $s_*$。

## 四、这项反例排除了什么

式 (1) 的约化矩阵可以由整数提升逐项实现。令空切片等于未扰动目标，对每个单点切片只在十层方块添加 $2^{32}$ 乘式 (4) 的任意整数代表。这样逐系数同余成立，得到的约化交换子确实是式 (1)。这只指定了整数张量，**并未把这个整数张量分解为 $n+s_*$ 个秩一项**。从字算法出发的共同因子还须满足原张量各切片的整体系数条件。有理数域的秩和更高精度也可能给出更强的限制。

对所有单点输出，若把其余更低输入层也按 2 倍缩放，则本例在这些层上的新增约化块为零，因为单次添位从八层或更低到不了十层。对九、十层输入，若再加多点输出且把其扰动选零，模 4 下相应算子作用于十层和二倍九层的保留结果均为零，遗漏十一层的奇偶贡献也为零。两类扩展各自可以补零。**同时**加入更低输入层和多点输出会产生新约束。例如单点 $i$ 与二元输出 $J$ 的十层乘八层块中，一般含 $G_i[10,10]L_J$ 及 $G_J[10,9]L_i$。不能从上表直接断言这些约束也满足。

## 五、加入多点输出和所有低层

下面进一步把式 (2) 推广到**同一缩放及模 2 精度下的所有输出对**。取全部输入层 $\mathcal H=W_{10}\oplus\mathcal L$，其中 $\mathcal L=\bigoplus_{d=0}^9 W_d$。把每个交换子的低层行和低层列各乘 2，十层保持，再除以 $2^{33}$ 并模 2。对这些矩阵，有一组共同因子，中间维数满足

$$
 s_{\rm all}\le \tfrac12\binom{k}{9}
       +O\!\left(\frac{k^9}{\log k}+k^8\right).
\tag{9}
$$

先设 $k$ 为偶数。以下所有添位、删位算子按所需层限制，并在取和时对其余层补零。$\operatorname{pr}_r$ 表示到 $W_r$ 的投影，$\operatorname{pr}_{\le r}$ 同理。记 $L_I=\prod_{i\in I}L_i$，$B_I=L_I^\top$，空乘积为恒等。下标为集合的 $B_I$ 与配对矩阵 $B=fH$ 含义不同。

### 5.1 全部约化矩阵的公式

令空切片的扰动为零。对每个非空输出 $I$，令 $G_I$ 是作用于 $\mathcal H$ 的**对称**二元扰动，单点时取式 (4) 并在低层补零。这里只为构造实例选取对称性。式 (4) 的确对称，因为 $A^\top=B$ 且 $C_i$ 对称。对于较大的输出，我们令其十层至十层块为零。记

$$
 Z_I=\operatorname{pr}_{10}G_I .
$$

按上述缩放，交换子的十层主块仍为式 (1) 的左上块，仅在两标签均为单点时可能非零。其余三个块为

$$
 \mathcal M_{I,J}^{10,\mathcal L}
   =\operatorname{Sym}_{IJ}Z_I L_J|_{\mathcal L},\qquad
 \mathcal M_{I,J}^{\mathcal L,10}
   =(\mathcal M_{I,J}^{10,\mathcal L})^\top,\qquad
 \mathcal M_{I,J}^{\mathcal L,\mathcal L}=0 .
\tag{10}
$$

这是对实际字张量的交换子作一阶展开得到的。完整空间上，不同位置的单点算子相乘给出输出 $I$ 的算子。截取保留层后，该算子模 2 等于 $L_I$。在十层输入上，若 $|I|\ge2$，保留部分模 4 为零，因删位含 $q=-8$ 而无删位的保留项至少含两个 $h=-6$。完整空间的算子彼此交换，常数差只来自遗漏层。除以 $2^{33}$ 后只须看十一层的奇偶性，只有从十层单次添位可见，低层输入还另乘了 2。一阶项中有两个低层端点时因额外的 $4$ 消失。仅一个低层端点时，保留式 (10) 中的项。二阶余项的赋值至少为 $64-30=34$。含空输出的交换子恒为零。

### 5.2 选取多点扰动

定义次数为 $|I|-2$ 的算子

$$
 T_I=\sum_{a\in I} L_{I\setminus\{a\}}B_a .
$$

单点时 $T_i=B_i$。用 $B_aL_J=L_J B_a+\mathbf1_{a\in J} L_{J\setminus\{a\}}$ 得

$$
 T_I L_J+T_J L_I=L_I T_J+L_J T_I .
\tag{11}
$$

等号两边差出的两份交集求和相同。这里可先在完整外代数上计算。下文左侧取到九层时，先做 $L_J$ 到达的层为 $11-|I|\le10$，所以截断并不改变结果。

对 $2\le |I|\le9$，只填

$$
 G_I[10,11-|I|]=\varepsilon B T_I,\qquad
 G_I[11-|I|,10]=T_I^\top A\partial .
$$

对 $|I|=10$，只填 $G_I[10,1]e_i=G_i e_I$ 及其转置。这里 $e_i$ 为单点基向量，$e_I$ 为十元集基向量。由式 (10)，十元输出与单点的交叉块在零层输入上两项相同，故相消。与大小至少 2 的输出配对也为零，因为 $G_I[10,1]$ 只能从一层接收，而那些输出的十层方块均为零。对 $|I|>10$ 直接取零。因此以下构造只需考虑 $1\le |I|,|J|\le9$。

### 5.3 主块和交叉块的共同因子

保留式 (5) 的单点十层因子，非单点的十层因子取零。把各标签的低层主因子改成

$$
 U_I^{\mathcal L}=B_I\varepsilon f,\qquad
 V_I^{\mathcal L}=v\partial L_I|_{\mathcal L}.
$$

左边的像落在 $W_{10-|I|}$，右边只使用这个输入层。对任意 $I$ 有

$$
 Z_I=U_I^{10} v\partial+\varepsilon B T_I ,
$$

其中第一项只有单点标签才用，$\partial$ 在这一项把十层送到九层。在 $T_I$ 后隐含投影到九层。因而式 (10) 的右上块，扣除主因子后只剩

$$
 \operatorname{Sym}_{IJ}\varepsilon B T_I L_J|_{\mathcal L}
 =\operatorname{Sym}_{IJ}\varepsilon B L_I
    \operatorname{pr}_{\le8}T_J|_{\mathcal L}.
$$

中间层为 $9-|I|\le8$。右上和左下各用一个 $\bigoplus_{d=0}^8W_d$ 即可。特别地，单点 $i$ 与二元集 $J$ 的十层乘八层块同时保留了 $G_iL_J$ 和 $G_J[10,9]L_i$。这两个项缺一不可。

### 5.4 低层块的消去

还须消去主因子产生的低层块

$$
 \operatorname{Sym}_{IJ} B_I\varepsilon\Pi\partial L_J .
\tag{12}
$$

用 $B_I\varepsilon=\varepsilon B_I+\sum_{i\in I} B_{I\setminus\{i\}}$ 和它的转置展开。每项形如

$$
 \varepsilon^\alpha B_D\Pi L_F\partial^\beta ,
 \qquad \alpha,\beta\in\{0,1\}.
$$

若 $\alpha=1$ 则 $D=I$，否则 $D$ 遍历从 $I$ 删去一位的集合。右边的 $F,J,\beta$ 同理。固定 $d=|D|,\ e=|F|,\alpha,\beta$，则 $|I|,|J|$ 也已固定。记 $\Pi_b$ 为 $b$ 层的左半点数奇偶投影，$\chi(F)$ 为 $F$ 的左半点数模 2。于是

$$
 B_D\Pi L_F
 =\sum_{S\subseteq D\cap F}
 L_{F\setminus S} B_{D\setminus S}
 (\Pi_{9-e}+\chi(F)I)
 \quad\text{作用于 }W_{9-e}.
\tag{13}
$$

这是逐个交换删位与添位的结果，每个公共坐标可选一次标量项。若 $u=|S|$，删位后的中间层为 $9-d-e+u$，负数时该项为零。

**没有完全匹配的项。** 针对每个固定 $S$，左因子使用 $F$，右因子使用 $D$。两端分别加上固定的 $\varepsilon^\alpha,\partial^\beta$。标量 $\chi(F)$ 放在左因子上，故两份中间空间就足够。若标签中不含 $S$，相应因子取零。对同一标签下的各个删位选择先在线性因子中求和，展开乘积正好得到所有组合。由于式 (12) 最后还交换 $I,J$ 求和，左右标签反向放置也给出式 (2) 要求的形式。对给定的 $d,e,u,\alpha,\beta$，中间维数至多为

$$
 2\binom{k}{u}\binom{k}{9-d-e+u}=O(k^{9-d-e+2u}).
$$

除 $d=e=u$ 外，这都是 $O(k^8)$。层数固定，故只有常数种参数。

**完全匹配的项。** 若 $d=e=u=r$，则 $D=F=S$。需实现的核心是

$$
 \mathbf1_{D=F}\,(\Pi_{9-r}+\chi(F)I).
\tag{14}
$$

$r=0$ 时，只有两个单点标签各被删去一位，结果与标签无关，交换后相消。$r=9$ 时，由于已单独处理十元输出，只能有 $I=D=F=J$，也不需付费。

对 $1\le r\le8$，令 $b=\binom{k}{9-r}$，$p=\binom{k}r$，$u_0=\lfloor\log_2 k\rfloor$。把 $p$ 个标签分成每组至多 $u_0$ 个。对一组内各标签赋予不同的局部坐标，在 $u_0$ 位完整外代数上有

$$
 B_aL_c+L_cB_a=\mathbf1_{a=c}I .
$$

此式中的 $a,c$ 是局部坐标。将这套算子作直和复制到维数 $b'=2^{u_0}\lceil b/2^{u_0}\rceil$，再在**整个乘积的两端**嵌入和投影回维数 $b$。因此在一组中，

$$
 \mathbf1_{D=F}I_b=X_DY_F+Z_F W_D
$$

可用两个相反方向的乘积表示，每个中间维数为 $b'$。不同组取直和，组外因子为零。右乘 $\Pi_{9-r}$ 只需在每个右因子上合成投影。第二份标量项的 $\chi(F)$ 放在带有 $F$ 标签的因子上。两端固定的 $\varepsilon^\alpha,\partial^\beta$ 和删位选择仍按上一段处理，得到式 (14) 对式 (12) 的修正。注意仅在最后交换相加，原来两个相反方向的乘积分开使用不同的中间直和分量。

因为 $b\ge k\ge2^{u_0}$，每种参数的成本至多

$$
 4\left\lceil p/u_0\right\rceil b'
 =O\!\left(\frac{k^9}{\log k}\right).
$$

于是式 (12) 可以用 $o(\binom{k}{9})$ 维精确消去。结合主因子和两个交叉修正即得式 (9)。奇数 $k$ 仍可按第三节先多放一个坐标再压缩。对于不含新增坐标的输出，添位算子保持两个坐标子空间，故压缩后仍满足式 (10)。

这个结论只针对所有低层统一乘 2 后、再模 2 的这套必要条件。若改变不同输入层的缩放，或保留更高的 2 进精度，还需重新检验。

## 本地重放

第五节使用四层上限的缩小实例核对所有 63 个非空输出的 1,953 个标签对，包含十层乘八层公式在缩小实例中的对应块。另核对 1,764 个正规排序恒等式及 707 个含补齐的局部坐标恒等式。低层修正按式 (13) 求和，分组压缩式 (14) 单独检验。没有在内存中构造十层上限的全部输出对。

[标准库检查器](verify_common.py) 按式 (1) 与式 (2) 两条独立路径计算完整二元矩阵，逐个比较每个有序方向的所有条目。因式 (1) 在特征 2 下对交换 $i,j$ 不变，枚举无序对已覆盖两种方向。脚本同时检验降一维的奇数情形，以及较小的奇数背景层。可在 Python 3.10 及更新版本运行，也可直接把脚本放在普通 Python 单元中执行。

~~~sh
python -I -B -S verify_common.py
~~~
