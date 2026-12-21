# 只看十层即可。两种有理代表与允许误差

记 $N=\binom{k}{10},M=\binom{k}{9}$，保留的九层维数为 $\ell=M-O(k^8)$，$k\ge19$。设所选十层的公共行轴展平至少有秩 $N$。本页中的 $s=r-N$。所用 [两次组合引理](README.md) 不要求两组基切片相同，更不要求分解中的基权重逐项非零。

## 1. 对比的精度

只在十乘十的单点切片上比较两个方向。允许对每个方向各自选一次非零的有理数整体缩放。设两个方向在缩放后的精确形式为
$$
 B_{e,i}=D_i+L_i K_e\partial+\varepsilon J_e L_i^\top+
       \varepsilon C_{e,i}\partial .
 \tag{1}
$$
更一般地，只要求差满足
$$
 B_{1,i}-B_{2,i}=U_i\partial+\varepsilon H L_i^\top .
 \tag{2}
$$
这里 $U_i$ 没有形状限制。令 $p=\operatorname{rank}H$。主证明直接给出
$$
 \boxed{2s\ \ge\ \frac{k-9}{10}p-\ell-2(\ell+p).}
 \tag{3}
$$
因为任意组合的第一项秩至多 $\ell$，第二项秩至多 $p$。在 $p\ge\ell/4$ 且 $k\ge29$ 时，这还给出 $s\ge(k-9)\ell/80-7\ell/4$。粗估 $d\le2\ell$ 对所有 $k\ge19$ 给出 $s\ge(k-9)p/20-5\ell/2$。

## 2. 旧反例和新构造都适用

[旧有理反例](../../RKF-Extension/prior/even/rational.md)对任一方向，单点十层方块提出共同系数后，(1) 中的 $J_e$ 是非零常数乘 $f_eH_e$ 或 $f_e E_e^\top$，只需按边方向区分；主文已给出证明。特别地本页不需要检查任一九乘九、十乘九或九乘十方块。

[新构造](../../RKF-Extension/construct/README.md)要使用撤去剪切后的**精确有理主项与修正项之和**，不能把逐项模约化后的某个整数代表自动视为这个有理张量。设 $\gamma=-2/9$，$a=1-2\gamma$。该文式 (6) 的单点十乘十方块在撤销剪切后恰为
$$
 \frac{\gamma}{a}
 (I-\gamma\varepsilon J\partial)D_i(I-\gamma\varepsilon K\partial).
 \tag{4}
$$
这里沿用该文的缩放。其余各项在十层上，不论 (8) 中的有限步长误差、(9) 还是 (10)，左因子都在 $\operatorname{im}\varepsilon$，右因子都在 $\operatorname{row}\partial$。这是因为剪切之前它们已有此性质，撤销剪切只再从九层加进这些方向。利用
$\partial D_i=L_i^\top+P_i\partial$ 和 $D_i\varepsilon=L_i+\varepsilon P_i$，将 (4) 提出 $\gamma/a$，得到
$$
 D_i-\gamma L_i K\partial-\gamma\varepsilon J L_i^\top
    +\varepsilon C_i'\partial .
$$
反向时 $J$ 换成 $K^\top$，配对核分别是相等和相反关系。$k$ 为奇数时未配对的 $O(k^4)$ 个坐标可改成任意补全，每个 $J$ 只增加 $O(k^4)$ 秩的误差；精确地说，可在比较时删去至多一个公共坐标，再将两套次序内失配的孤点两两补全，即改变 $O(k^4)$ 行列，剩余的 $\varepsilon C_i'\partial$ 不用改。因此 $p\ge M/4-O(k^4)$，仍得 $r\ge9N/8-O(M)$。两种代表归一主项后，旧式的系数 $(-4/3)/(-6)=2/9$ 等于新式的 $-\gamma$，所以也允许在不同边混用。

## 3. 邻域中的量化判据

若实际切片差为 (2) 加 $E_i$，定义
$$
 e_*=\max_x\operatorname{rank}\sum_i x_i E_i,\quad
 e_{\rm v}=\operatorname{rank}\begin{pmatrix}E_1\\\vdots\\ E_k\end{pmatrix}.
$$
则 (3) 的右端再扣除 $2e_*+e_{\rm v}$ 即可。也可仅将 $\ker\partial$ 上的 $E_i$ 纵拼来计 $e_{\rm v}$。尤其
$$
 \sum_i\operatorname{rank} E_i=o(N)
 \quad\Longrightarrow\quad r\ge 9N/8-o(N)
$$
在指定三边混合点成立。这包括**平均每个单点改动 $o(M)$ 秩**，因为 $kM=O(N)$。若所有误差有共同的 $o(N)$ 维行空间，结论也成立。

还有一种较大的可控误差。若所有 $E_i$ 之像都落在一个固定子空间 $P$ 内，则在 (D) 前先左投影模去 $P$，把 $p$ 换成
$$
 p'=\operatorname{rank}\big(\operatorname{pr}_{/P}\varepsilon H\big).
$$
此时 $e_{\rm v}$ 不再收费，$e_*$ 可用 $\dim P$。例如 $\dim P=o(M)$ 时 $p'\ge p-o(M)$。类似地可先在输入端去掉 $o(N)$ 个共同约束。该估计允许误差任意相关。

## 4. 一条不要求指定形状的二选一

对任意允许提升，先选两个公共行轴的方阵族，不改变秩地独立作右归一。若两组差的纵拼秩至少为 $\eta N$ 而 $r=N+O(M)$，那么必须有某个共同标签组合使两组差的秩至少 $\eta N/2-O(M)$。若所有组合差秩为 $O(M)$，则两组切片必在一个**同一**余维 $O(M)$ 的右子空间上逐张相等。这是无条件的共同分解约束。原模同余允许给十层加入任意高位扰动，所以还不能无条件保证有某一对方向违反这一二选一。

## 5. 每张误差都可满秩的两类邻域

**低维标签依赖。** 在 (2) 外加任意 $E_i$，只要求
$$
 t=\dim\operatorname{span}\{E_i:1\le i\le k\}.
$$
取标签映射 $u\mapsto\sum u_i E_i$ 的核，在核的一组基上用两组合引理。对理想纵拼先限制到 $\ker\partial$，再做可逆标签换基，最后删掉其余 $t$ 个标签。每个删掉的组合的秩至多 $p$，因为都只剩 $\varepsilon H L_u^\top$。故 (3) 右端只须再扣 $tp$，上影改进的纵拼下界也只扣 $tp$。特别地，$t=o(k)$ 时，主系数仍为 $1+(1-(3/4)^{10/9})/2$。这里每个 $E_i$ 的有理秩都可等于 $N$。这一结论还可和第 3 节组合，只需在消去低维标签依赖之后控制其他误差的纵拼和组合秩。

**主对角可按背景变化。** 在两个方向上设精确矩阵为
$$
 B_{e,i}=\mathcal D_{e,i}+U_{e,i}\partial+\varepsilon J_e L_i^\top ,
$$
其中两个 $J_e$ 是混合点的配对矩阵，即一个为 $f_1H_1$，另一个为 $f_2 E_2^\top$，共同非零系数可提前除去。假定存在十层可逆对角矩阵 $C$，使
$\mathcal D_{1,i}=\mathcal D_{2,i}C$ 对每个 $i$ 成立。$C$ 的所有对角值要求同号，或者都是奇分母单位且模 4 同余于同一个单位。主项本身只需满足这个右乘关系，甚至不要求对角。

比较 $B_{1,i}-B_{2,i} C$。这是合法的共同分解检验，任意组合差的秩至多 $3\ell$。限制输入到 $\ker\partial\cap\ker(\partial C)$ 损失至多 $2\ell$。令 $C_i[S,S]=C[S+i,S+i]$ 对 $i\notin S$ 成立，其他坐标补一个满足同条件的非零数。剩下的块恰为
$$
 \varepsilon(J_1-J_2 C_i)L_i^\top .
$$
对每个 $i$ 都有 $\operatorname{rank}(J_1-J_2 C_i)\ge\ell/4$。事实上第一核要求匹配端点相等，第二核要求乘上各自 $C_i$ 系数后相反。长度 $2u$ 的交替环上，绕行一周的乘数为 $(-1)^u$ 乘 $u$ 个对角元比值之积。$u$ 为奇数时该乘数为负，或模 4 为 $-1$，不可能为 1。故仍只有长度为四的倍数的环能提供自由度。若两个方向顺序相反，取 $C^{-1}$ 并交换它们。

每个 $i$ 至多因 $L_i^\top$ 损失 $\binom{k-1}8$ 个方向。即使各块的九层矩阵不相同，主文 (D) 用于纵拼行支撑的十重计数仍然成立。因此
$$
 2(s+3\ell)\ge\frac{k}{10}\left(\frac{\ell}{4}-\binom{k-1}8\right)-2\ell,
 \qquad r\ge 9N/8-O(M).
$$
这次没有假设行空间有共同主元，故未直接宣称更高的上影常数。这里同样可允许额外 $o(k)$ 维的标签误差，以及平均每个标签 $o(M)$ 秩的另一组误差。
