# 四块检验升到 1 的独立方法

本页回答两个秩 7 的四块检验如何共用缺陷。采用 [triangle.md](../../RKF-Extension/obstruction/triangle.md) 的指定独立配对、统一空切片和单点形式，令 $m=N+\ell,\ \ell=2b=M-O(k^8),\ \tau=r-m$。结论为
$$
 r\ge n+M-O(k^8).
$$
这里使用一个带未知方块的矩阵补全下界。两个秩 7 的矩阵直接纵拼成秩 10 时，不能把 10 直接放入一次 $\tau$ 预算。实际共用的是其中同一输出标签的那一行。更强的额外十次项下界已由[纵拼与上影](README.md)给出，本页另保留四块结构的处理方式。

## 1. 真分解提供三块已知、第四块任意的补全

取三轴 $X,Y,Z$，也用它们表示 $m\times r$ 因子矩阵。由 $Y,Z$ 轴的空权重分别构成对角矩阵 $B,C$，则
$$
 XCY^\top=XBZ^\top=D_0,
$$
其中三个方向的共同基切片 $D_0$ 为对称可逆对角矩阵。令 $R=CY^\top D_0^{-1},\ S=BZ^\top D_0^{-1}$，则 $XR=XS=I$。以下所有有向切片 $A_{PQ,i}$ 均是取第三轴的单点 $i$ 后右乘 $D_0^{-1}$。各轴的单点权重对角阵记为 $T_i^X,T_i^Y,T_i^Z$。

固定中心 $j$，两张中心切片的行轴为 $X$，列轴依次为 $Y,Z$，横拼成 $B_j=XQ_j$，其中
$$
 Q_j=[T_j^Z Y^\top D_0^{-1}\ \ T_j^Y Z^\top D_0^{-1}].
$$
我们可以统一选取左测试矩阵 $P^\top$，只损失 $O(M+\tau)$ 个方向，与叶 $i$ 无关，包含以下消去条件。

* 消去 $ZB-YC$ 的像，因为 $X(BZ^\top-CY^\top)=0$，其秩至多 $\tau$。
* 消去 $X,Y,Z$ 在 $B$ 或 $C$ 的零权重位置上的列。每种零权重至多 $\tau$ 个，因为两基切片可逆。
* 消去 $X,Y,Z$ 在 $T_j^Y,T_j^Z$ 支撑上的列空间。事实上，对任一支撑集 $I$，某个对应单点切片分解为 $U[:,I]\,T_j[I,I]\,V[:,I]^\top$，两个因子各自的任一组列至多损失 $\tau$ 秩，故 $|I|\le\operatorname{rank}M_j+2\tau$。指定单点矩阵的秩为 $O(M)$，这是由于 $D_j$ 只在含 $j$ 的十元集上非零，其余修正均经九层。因此两个支撑的总大小为 $O(M+\tau)$。

对角矩阵上标 $\dagger$ 表示非零元取倒数，零元保持为零。于是
$$
 P^\top Z C^\dagger=P^\top Y B^\dagger.
$$
逐项看，两个权重均非零时由第一条推出，有零时由第二条推出。令
$$
 P_i=P^\top X C^\dagger T_i^Z,\qquad
 H_i=P^\top Z C^\dagger T_i^X=P^\top Y B^\dagger T_i^X.
$$
由于第三条，$P_iQ_j=H_iQ_j=0$ 且 $P^\top A_{Xv,j}=0$。所以对每个叶 $i$，下列三个块正好是对应的横拼交换子经左投影后的结果。
$$
 \begin{aligned}
 \mathcal A&=P^\top A_{XY,i}B_j=P_i(RX-I)Q_j,\\
 \mathcal B&=P^\top A_{ZY,i}B_j=H_i(RX-I)Q_j,\\
 \mathcal C&=P^\top A_{YZ,i}B_j=H_i(SX-I)Q_j.
 \end{aligned}
$$
两个中间因子的像都在 $\ker X$ 中。故下式左边的未知块可用 $P_i(SX-I)Q_j$ 填出，使整矩阵秩至多 $\tau$。于是
$$
 \boxed{\tau\ge
 \operatorname{rank}\binom{\mathcal A}{\mathcal B}
 +\operatorname{rank}[\mathcal B\ \mathcal C]
 -\operatorname{rank}\mathcal B.}
 \tag{1}
$$
这是因为左侧块列已经给出第一项，右侧块列仅在下方模掉 $\operatorname{im}\mathcal B$ 后就至少增加后两项之差。任意统一的右测试也保持此结构。以上直接对真实分解操作，尤其没有对含减号的秩差作特化。

## 2. 从单点矩阵读出系数

对有向边 $PQ$，十层到十层块为
$$
 hD_i+a(L_iK_{PQ}\partial+\varepsilon J_{PQ}L_i^\top+
                     \varepsilon C_{PQ,i}\partial),
$$
交叉块为 $q L_i,L_i^\top$，其中 $a=-4/3,h=-6,q=-8$。取 $P$ 的列在十层、满足 $\partial P=0,\ L_j^\top P=0$，并保留第 1 节的消去条件。右测试为十层上的 $T=\ker\partial$ 的列基。写 $G=I+\tfrac29\varepsilon^\top\varepsilon$，$F(K,J)=KGJ-(I-K)(I-J)$，$F_K=[F(K,J_{XY})\ F(K,J_{XZ})]$。定义
$$
 A=F_{K_{XY}},\quad B_*=F_{K_{ZY}},\quad C_*=F_{K_{YZ}}.
$$
此处 $B_*,C_*$ 与基权重无关。由 $D_i\varepsilon=L_i+\varepsilon P_i^{(9)}$，在压缩交换子中，反向项被 $P^\top L_j=0$ 消去，$h^2D_iD_j$ 项相消，正向项给
$$
 8(P^\top L_i)[A,\ B_*,\ C_*]_{\rm each}
              (I_2\otimes L_j^\top T).
$$
这里表示对三个系数矩阵各自做相同的左右乘。该式也直接由[原两轴压缩恒等式](../../RKF-Extension/obstruction/README.md)展开得到。

可假设 $\tau\le M$，否则结论已得。先选 $j$ 使 $L_j^\top T$ 秩至少 $\ell-O(k^8)$，再固定 $P$，选 $i\ne j$ 使 $P^\top L_i$ 秩至少 $\ell-O(k^8)$。这是因为两个测试空间在十层中余维均为 $O(M)$，每个固定主元被均匀标记命中的概率至多 $10/(k-1)$，而 $L_i$ 自身至多 $\binom{k-1}8$ 个零列。详见原四块式 (16)。故 (1) 的两个正项分别至多损失 $O(k^8)$，负项只需用未压缩秩作上界。
$$
 \tau\ge d_{XY}+\operatorname{rank}[B_*\ C_*]-\operatorname{rank}B_*
           -O(k^8),\qquad d_{XY}=\operatorname{rank}\binom A{B_*}.
 \tag{2}
$$

## 3. 补全恰好补足缺口

对边 $e$ 记上、下半坐标嵌入为 $g_e,f_e$，两个端点的矩阵 $V_{Pe},V_{Qe}$ 分别取 $f_e+g_e,f_e-g_e$，根据方向决定对应次序。它们的像正交互补，且
$$
 K_{PQ}=V_{Pe}f_e^\top,\qquad J_{PQ}=f_e V_{Qe}^\top .
$$
记 $U_P$ 为两相邻边在点 $P$ 上的端点像之和，$c_P=\dim U_P^\perp$。由[原四块式 (18)](../../RKF-Extension/obstruction/triangle.md) 有
$$
 d_{XY}\ge b+\ell-c_X-c_Y .
 \tag{3}
$$
简要地，$KGJ$ 与 $-(I-K)(I-J)$ 在每行块、每列块的两组互补基上分别作用。前者包含公共边下半坐标上的正定主块，后者是 $U_Y,U_X$ 的配对矩阵，而 $U_Y^\perp\subseteq U_X$。

现在固定 $e=YZ$，简写 $g=g_e,f=f_e$。令 $L_Y=\operatorname{im} V_{Ye},L_Z=\operatorname{im} V_{Ze}$。先把 $G$ 换成 $\gamma I$，$\gamma=1+\tfrac29(k-18)\ne0$。因为 $\partial\varepsilon=(k-18)I+F_8 F_8^\top$，每个矩阵秩变化至多 $O(k^8)$。对任一 $J=J_{XY},J_{XZ}$，
$$
 F(K_{ZY},J)-F(K_{YZ},J)
 =\pm2g f^\top(I+(\gamma-1)J).
$$
$J$ 幂等，最右因子可逆，因此 $\operatorname{im}[B_*\ C_*]$ 含整个 $\operatorname{im}g$。

另一方面，$B_*$ 的 $KGJ$ 部分在 $L_Z$ 内，$-(I-K)(I-J)$ 部分落在 $g V_{Ye}^\top U_X$。由于 $L_Z$ 与 $\operatorname{im}g$ 互补，$B_*$ 在 $\operatorname{im}g$ 内至多有 $\dim(V_{Ye}^\top U_X)$ 个独立方向。于是
$$
 \operatorname{rank}[B_*\ C_*]-\operatorname{rank}B_*
 \ge b-\dim(V_{Ye}^\top U_X)-O(k^8)
 =\dim(L_Y\cap U_X^\perp)-O(k^8).
$$

将 $U_X^\perp$ 正交投影到 $L_Z$。因为 $U_Y^\perp\subseteq L_Z$ 且 $U_X^\perp\perp U_Y^\perp$，投影秩不超过 $b-c_Y$。投影核恰为 $L_Y\cap U_X^\perp$，维数至少 $c_X+c_Y-b$。加到 (3)，代回 (2)，得到
$$
 \boxed{\tau\ge\ell-O(k^8).}
$$
此论证对任意轴次序都成立。上次的八点例中 $d_{21}=7$，共用的下行再提供至少一维，因此补全秩至少 8。它没有把两张纵拼的秩 10 全部计入 $\tau$。

[verify_completion.py](verify_completion.py) 对八点例的全部六种轴次序核验 (2)，三项秩分别为 $(7,8,7)$ 或 $(6,8,6)$，下界均为 8。另设 $m=12,r=14$，两基右逆中有一组来自含零权重的基切片，验证共用行因子的三块恒等式及补全矩阵。这个小例只验证补全所用的代数等式。
