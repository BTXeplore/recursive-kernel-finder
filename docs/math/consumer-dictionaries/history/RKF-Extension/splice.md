# 同一套半宽构造能沿三个方向复用吗

从共同扩张问题出发，这里把 [A 的有限有理构造](construct/README.md) 与 [B 的四块投影](obstruction/triangle.md) 合在一起。A 的空切片已改变。直接套用 B 针对旧提升计算出的数值界会漏掉一个主阶项。下面保留这项，再消去它。

**定理。** 三轴每一对只指定 $H\times H$ 上空和单点切片。取 A 的式 (6)、(8)、(9)、(10) 的精确有理和，撤销剪切，用同一缩放规则。允许三边采用不同的有序匹配，甚至可以分别转置。其余条目任意重填，分解的因子也任意。任何与所指定条目相容的共同有理秩一分解都满足
$$
 r\ \ge\ n+\tfrac78 M-O(k^8).
$$
若三边循环定向，或有两边采用同一个无向匹配，则
$$
 r\ \ge\ n+M-O(k^8).
$$
若只规定两边，公共轴在一边作行、一边作列，两边用相同有序配对，第二个下界也成立。

这里 $N=\binom k{10},M=\binom k9,n=\sum_{j=0}^{10}\binom kj$。三个方向对应的指定条目互不重叠。只要求这些条目，不指定高层的零块。定理也适用于各边整体清分母后得到的切片，及各单点乘任意非零标量，因为可分别归一。**任意重选同余代表**可能改变这些指定矩阵，超出了定理的范围。

## 1. 两个精确读出和一个低秩估计

以下在有理数上，用 A 的共同坐标缩放。每轴除去 $h^{|S|}$，全张量除去 $\gamma^9$。令
$$
 \gamma=-2/9,\quad t=8,\quad d=k-18,\quad g=\gamma d,\quad c=1-g,\quad
 \kappa=(1-2\gamma)^{-1}.
$$
沿用 A 的矩阵 $\varepsilon,\partial=\varepsilon^\top,D_i,L_i,J,K,C=I-J,E=I-K$。对每条有向边 $e$，记其空和单点矩阵为 $D_e,M_{e,i}$，并置 $Z_e=(I-J_e)(I-K_e)$。读反方向时用 $J\gets K^\top,K\gets J^\top,Z\gets Z^\top$。每对坐标按上、下排序时，正方向有
$$
 J=\begin{pmatrix}0&0\\-1&1\end{pmatrix},\qquad
 K=\begin{pmatrix}0&1\\0&1\end{pmatrix},\qquad
 Z=\begin{pmatrix}1&-1\\1&-1\end{pmatrix}.
$$

写 $A\simeq B$ 表示二者之差在有理数上秩为 $O(k^8)$，各标记下统一。用 $\bar x=(x,0)$ 将十层向量嵌入 $H$。对 $x,y\in\ker\partial$ 有
$$
 \bar x^\top D_e=\gamma\bar x^\top,\qquad D_e\bar y=\gamma\bar y,\qquad
 \begin{aligned}
 \bar x^\top M_{e,i}&=\kappa\gamma
 \big(x^\top(D_i-\gamma L_iK_e\partial),\ x^\top L_i\big),\\
 M_{e,i}\bar y&=\kappa\gamma\binom{(D_i-\gamma\varepsilon J_eL_i^\top)y}{L_i^\top y}.
 \end{aligned}\tag{1}
$$
确实，A 的 (8)–(10) 在撤销剪切后，十层左因子都经过 $\varepsilon$，右因子都经过 $\partial$。对剩下的 (6) 直接乘逆剪切，用 $D_i\varepsilon=L_i+\varepsilon P_i$ 即得 (1)。

空切片在 (8) 展开多出的交叉项为 $t\sum_{s\in A}u_s v_s^\top$。由于 $C\Pi_A E=CE$，其十十块为 $t\gamma^2\varepsilon Z_e\partial$。其他块以及撤销剪切时由它们引入的项都经过 $R=FF^\top$，秩至多 $O(k^8)$。未加交叉项前空切片由 $JK=0$ 及 A 的式 (7)、(10) 精确恢复。因此
$$
 D_e\simeq\operatorname{diag}\big(\gamma(I+t\gamma\varepsilon Z_e\partial),I\big).
$$
空切片可逆性来自逐项同余。乘回缩放、清除奇分母后，可从每行抽出 $(-8)^{|S|}$，剩下的矩阵模 4 为单位阵。

每条边的落单坐标只有 $O(k^4)$ 个，按需补配到偶数维，若总数为奇数则保留一个公共例外坐标。原有配对至多改动 $O(k^4)$ 个端点，所有秩估计都可吸收这项。若要求两边匹配相同，选同一补配。下文在配满的部分 $Z_e^2=0$。由 $\partial\varepsilon=dI+R$ 有 $(\varepsilon Z_e\partial)^2\simeq0$，将候选逆右乘到原矩阵上即得
$$
 D_e^{-1}\simeq \operatorname{diag}\big(\gamma^{-1}(I-t\gamma\varepsilon Z_e\partial),I\big).
 \tag{2}
$$

## 2. 先看一对相反角色

一边取 $A_i=M_iD^{-1}$，另一边取 $B_j=M_j^\top D^{-\top}$。把 $[A_i,B_j]$ 的两侧限制到上述 $\ker\partial$，用 (1)、(2) 展开，除以 $\kappa^2\gamma$，得
$$
 L_i\Phi(K,Z)L_j^\top-L_j\Phi(J^\top,Z^\top)L_i^\top
 \quad\bmod\text{秩 }O(k^8),
$$
其中
$$
 \Phi(X,Y)=I-X-X^\top+gXX^\top-t(I-gX)Y(I-gX^\top).
$$
两个 $D_iD_j$ 项相消。每个配对块对两种选择的行列式都是
$2(g-1)(gt-t+1)$，整数 $k$ 时均非零。因此两块各有秩 $M-O(k^8)$。由 [B 的共同例外空间与主元平均](obstruction/README.md) 式 (5)，$2(r-N-M)\ge 2M-O(k^8)-O((r-N-M)/k)$。移项即得两边结论。

## 3. 三条不同的边

选中心边 $a=XY$。令 $e\in\{XY,ZY\}$，$f\in\{XY,XZ\}$。四块投影引理的矩阵为
$$
 A_i^e=D_a D_e^{-1} M_{e,i}D_a^{-1},\qquad
 B_j^f=M_{f,j}D_f^{-1}.
$$
这一步保留了不同空切片间的基变换。按 [B 的式 (15)、(16)](obstruction/triangle.md) 先投影，取 $x,y\in\ker\partial$，并使左侧 $x^\top L_j=0$。于是
$$
 \bar x^\top A_i^e B_j^f\bar y
 =\gamma^{-1}\bar x^\top M_{e,i}D_a^{-1} M_{f,j}\bar y .
$$
反向乘积只剩 $\kappa^2 x^\top D_jD_i y$，因为 $\partial D_j x=L_j^\top x=0$。相减除以 $\kappa^2\gamma$ 后，代入 (2) 得 $x^\top L_i F_{ef}L_j^\top y$，整体矩阵意义下误差秩 $O(k^8)$，其中
$$
 F_{ef}=(I-K_e)(I-J_f)-cK_eJ_f
 -t(I-gK_e)Z_a(I-gJ_f).\tag{3}
$$
第一项和第二项来自逆的对角主部，第三项包含空切片的改变。四块共用同一个 $Z_a$。因此原投影与主元计数原样给出
$$
 r-N-M\ \ge\ \operatorname{rank}[F_{ef}]_{e,f}-O(k^8).
$$
具体地，若 $\tau=r-N-M$，两次投影损失之和为 $O(k^8+\tau/k)$。可先按 $\tau\le2M$ 证明，另一种情形结论已成立。

## 4. 保留公共边，消去空切片引入的新项

沿用 [B 第 3 节](obstruction/triangle.md) 的端点空间记法。设配满部分的维数 $\ell=2b=M-O(k^8)$，$U_Y,U_X$ 分别为入选的两条边在对应端的列空间之和，也用矩阵表示其列基。记 $c_P=\ell-\dim U_P$，$f_a$ 表示公共边的下半坐标嵌入。

对每个块行，以 $I-K_e$ 与 $K_e$ 的互补像换基。它们的行因子分别为端点 $Y$ 的向量转置和下半坐标转置，整体符号可吸收进基。对每个块列，用 $I-J_f$ 与 $J_f$ 的互补行空间同样换基。因 $I-gK=(I-K)+cK$，$I-gJ=(I-J)+cJ$，在第一类因子保留列空间基，在第二类只保留公共边的 $b$ 个下半坐标，得到子矩阵
$$
 \begin{pmatrix}U_Y^\top U_X&0\\0&-cI\end{pmatrix}
 -t\binom{U_Y^\top}{c f_a^\top}Z_a
       \begin{pmatrix}U_X&c f_a\end{pmatrix}.
$$
由二阶配对块直接读出
$$
 f_a^\top Z_a f_a=-I,\qquad
 Z_a f_a f_a^\top Z_a=-Z_a,\qquad \operatorname{im} Z_a\subseteq U_X .
$$
右下块 $-c(1-tc)I$ 可逆，因为 $c=(2k-27)/9$，$t=8$，且 $k$ 为整数。取 Schur 补得到
$$
 U_Y^\top\left(I-\frac{t}{1-tc}Z_a\right)U_X .
$$
中间因子将 $U_X$ 双射到自身，因为 $Z_a^2=0$ 且其像已在 $U_X$ 中。公共边两端正交互补，故 $U_Y^\perp\subseteq U_X$，子矩阵的秩恰为
$$
 b+\ell-c_X-c_Y .
$$
对三点选最小的两个 $c_P$，由 [B 的交替环计数](obstruction/triangle.md) 得其和至多 $5b/4$，循环定向或两匹配相同时至多 $b$。代回便分别得到 $7\ell/8$ 和 $\ell$，证毕。

[精确脚本](verify_splice.py)检查二阶符号行列式、25 个约化算子对、72 种配对与定向以及其中 11 组包含基变换的四块乘法。小模型取 $\partial\varepsilon=dI$，实际布尔格中还要用第 1 节的低秩估计。这个结论约束特定有理切片的共同分解。单方向扩张仍可达到 $1/2$，一般同余问题仍然开放。
