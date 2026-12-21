# 正反向单点之差与两个交换子共用一个核

本页给出纵拼问题的一条独立解法。两次纵拼要面对不同投影之间的差额。改用同一个投影和两个读出，把右逆差本身也作为同一核中的输入，就能免付该差额。只需要一条边的自交换子、一个混合交换子和相邻边的单点正反向之差。

在 [逐行引理](rows.md) 的适用范围内，那里给出的下界更强。本页保留交换子路线的独立证明，特别是处理含零权重的部分矩阵补全。

## 1. 条件与结果

在有理数域上，三阶张量有 \(r\) 个共同秩一项。在三轴 \(X,Y,Z\) 上各选相同维数的读出，以 \(M_{PQ,i}\) 表示 \(P\) 为行、\(Q\) 为列、余下轴标签为 \(i\) 的切片。三张空切片是相同的可逆对称矩阵 \(B\)。设
\[
 W_s=\mathbb Q^{\binom ks},\quad N=\binom k{10},\quad M=\binom k9,
 \quad V\subset W_9,\quad \ell=\dim V=2b=M-O(k^8),
 \quad m=N+\ell,\quad \tau=r-m .
\]
这里 \(V\) 为坐标子空间。行列都读 \(W_{10}\oplus V\)。令 \(L_i:V\to W_{10}\) 添位 \(i\)，已含 \(i\) 时给零。令 \(\varepsilon=\sum_i L_i,\ \partial=\varepsilon^\top\)，\(D_i\) 为含 \(i\) 坐标的投影。在三种读法 \(PQ=XY,ZY,YZ\) 上，假定
\[
 A_i^{PQ}=M_{PQ,i}B^{-1}
 =\begin{pmatrix}
 hD_i+a(L_i K_{PQ}\partial+\varepsilon J_{PQ}L_i^\top+
 \varepsilon C_i^{PQ}\partial)&qL_i\\
 L_i^\top&*
 \end{pmatrix},\qquad (h,a,q)=(-6,-4/3,-8).
\]
\(C_i^{PQ}\) 和星号块可任取。令 \(e=XY,\ d=YZ\)，每条边有自己独立的配对与次序，\(g_t,f_t\) 分别为上下半坐标嵌入。在每条边 \(t=PQ\) 上给两个端点分配 \(f_t+g_t,\ f_t-g_t\)，记为 \(V_{Pt},V_{Qt}\)，分配顺序任意。令
\[
 K_{PQ}=V_{Pt} f_t^\top,\qquad J_{PQ}=f_t V_{Qt}^\top .
\]
则
\[
 \boxed{\tau\ge \ell-O(k^8),\qquad
 r\ge n+M-O(k^8),\quad n=\sum_{j=0}^{10}\binom kj.}
\]
证明只要求第三边的空切片可逆并等于 \(B\)。它不要求第三边的单点满足给定形式。

## 2. 在原域建立共同核表示

原分解在三个轴的读出矩阵记为 \(x,y,z\)，空标签在各项的权重为 \(\alpha,\beta,\gamma\)，单点为 \(\xi_i,\eta_i,\zeta_i\)。令 \(\bar\alpha\) 将 \(\alpha\) 的零项换成一，其他两族同理。以下小写权重用作对角矩阵。设
\[
 X=x\bar\alpha^{-1},\quad Y=y\bar\beta^{-1},\quad Z=z\bar\gamma^{-1},
 \qquad R=\bar\alpha\gamma y^\top B^{-1},\quad
 S=\bar\alpha\beta z^\top B^{-1}.
\]
直接有 \(XR=XS=I_m\)，故 \(P=\ker X\) 维数为 \(\tau\)，且 \(\operatorname{im}(R-S)\subset P\)。

称任一空权重为零的项为例外项。每种零权重至多出现 \(\tau\) 次，因为对应空切片可逆。令 \(E_0\) 为三组例外列的张成空间，维数至多 \(9\tau\)。这里对每个例外项都取三轴的列。除去例外项后有 \(ZR=I\) 模去 \(E_0\) 中的像，因为在非例外项上系数完全等于 \(z\alpha y^\top B^{-1}\) 的系数。同理 \(YS=I\) 模去 \(E_0\) 中的像。因此
\[
 \operatorname{im}(Z-X)\subset E_0+ZP,\qquad
 \operatorname{im}(Y-X)\subset E_0+YP .
\]
例如将任意向量写作 \(RXv+(I-RX)v\) 即得第一式。记 \(E=E_0+ZP+YP\)，故 \(\dim E\le11\tau\)。

定义对角矩阵 \(\Lambda_i=\xi_i/\alpha,\ \Pi_i=\zeta_i/\gamma\)，在例外项上均直接置零。记 \(\widehat A_i^{PQ}\) 为下列右边对应的矩阵，
\[
 A_i^{XY}\equiv X\Pi_i R,\qquad
 A_i^{ZY}\equiv X\Lambda_i R,\qquad
 A_i^{YZ}\equiv X\Lambda_i S
 \pmod{\text{像在 }E}.
 \tag{3}
\]
这由非例外项逐列代入，再把左端 \(Z,Y\) 换成 \(X\) 得到。特别地，\(A_j^{XY}-X\Pi_jR\) 的右侧行空间只涉及例外项的 \(y_p^\top B^{-1}\)。取与 \(i,j\) 无关、余维至多 \(3\tau\) 的 \(D\) 为所有这些行的共同核。

固定 \(j\)，取
\[
 W_j=(E+A_j^{XY}E+X\Pi_jP)^\perp .
\]
其余维至多 \(23\tau\)。以下空间名也表示其列基。令 \(T\subset D,\ U\subset W_j\)，只要 \(T\) 和 \(U\) 在后文给定的条件下取值。写
\[
 H_Z=U^\top X\Pi_i|_P,\quad H_X=U^\top X\Lambda_i|_P,\qquad
 Q=(RX-I)\Pi_jRT .
\]
则
\[
 \begin{aligned}
 U^\top[A_i^{XY},A_j^{XY}]T&=H_ZQ,\\
 U^\top[A_i^{ZY},A_j^{XY}]T&=H_XQ,\\
 U^\top(A_i^{ZY}-A_i^{YZ})&=H_X(R-S).
 \end{aligned} \tag{4}
\]
前两式中，正向积内部的 \(A_j^{XY}\) 在 \(T\) 上精确等于 \(X\Pi_jR\)。反向积内部的误差落在 \(E\)，被 \(U^\top A_j^{XY}\) 消去，外侧误差也被 \(U^\top\) 消去。两个对角矩阵可交换，所以反向修正项的像落入 \(X\Pi_jP\)。第三式来自 (3)。这里 \(Q,R-S\) 的像都在同一个 \(P\)，且第三式无需限制输入。

## 3. 两批核内方向线性独立

取 \(T=\{x\in W_{10}:\partial x=0,\ (x,0)\in D\}\)，
\(U=\{y\in W_{10}:\partial y=L_j^\top y=0,\ (y,0)\in W_j\}\)，视为在九层补零。设
\[
 G=I+\tfrac29\partial\varepsilon,\qquad F(K,J)=KGJ-(I-K)(I-J).
\]
将规定块直接相乘，使用 \(D_i\varepsilon=L_i+\varepsilon P_i\)，其中 \(P_i\) 为九层含位投影。反向项除共同的 \(h^2D_jD_i\) 外均因 \(U^\top L_j=0\) 消失，得到
\[
 H_ZQ=8U^\top L_i F(K_{XY},J_{XY})L_j^\top T,\qquad
 H_XQ=8U^\top L_i F(K_{ZY},J_{XY})L_j^\top T.
\]
第三式限制输入到十层后等于
\[
 H_X(R-S)|_{W_{10}}=\pm 2a U^\top L_i g_d f_d^\top\partial .
 \tag{5}
\]
当 \(k>18\)，\(\partial\) 满行秩，因为 \(\partial\varepsilon\) 是 \((k-18)I+FF^\top\) 的主子矩阵，这里 \(F\) 临时指八层至九层的添位矩阵。因此 (5) 的像等于 \(U^\top L_i\operatorname{im} g_d\)。

令 \(\delta_T=\ell-\operatorname{rank}L_j^\top T\)，
\(\delta_U=\ell-\operatorname{rank}U^\top L_i\)。
选一个 \(b-\delta_T\) 维或更大的参数空间，使其中 \(w\) 都能线性选取输入 \(v(w)\) 满足 \(L_j^\top T v(w)=f_e w\)。由于 \(J_{XY} f_e=f_e\)，有
\[
 \begin{aligned}
 H_Z Qv(w)&=8U^\top L_i V_{Xe}(f_e^\top G f_e)w,\\
 H_X Qv(w)&=8U^\top L_i V_{Zd}(f_d^\top G f_e)w.
 \end{aligned} \tag{6}
\]
第一式括号内正定，故核内方向 \(Qv(w)\) 至少张成 \(b-\delta_T-\delta_U\) 维。第二式在 \(H_X\) 下的像落入 \(U^\top L_i\operatorname{im}V_{Zd}\)。该空间与 (5) 的像交维数至多 \(\delta_U\)，因为 \(V_{Zd}=f_d\pm g_d\) 和 \(g_d\) 的列空间原本互补。于是可以在 (5) 的像中选出至少 \(b-2\delta_U\) 个独立方向，其张成空间与第二式的像交为零。将它们线性提回 \(\operatorname{im}(R-S)\)，这些新方向独立于全部 \(Qv(w)\)。故
\[
 \boxed{\tau\ge 2b-\delta_T-3\delta_U.}
\]
事实上 (5) 的像模掉 \(U^\top L_i\operatorname{im}V_{Zd}\) 后维数至少为 \(\ell-\delta_U-b=b-\delta_U\)，所以上式的 \(3\) 还可改为 \(2\)。无需知道 \(H_Z(R-S)\) 的值或秩。

## 4. 选取标记

令 \(a_1=\binom{k-1}8\)。十层内 \(T,U\) 的余维至多分别为 \(\ell+3\tau,2\ell+23\tau\)。每个 \(L_p\) 至多有 \(a_1\) 个零列，非零列是互异的含 \(p\) 的十元基向量。固定子空间与含 \(p\) 坐标空间的交维数至多是落在这些坐标上的主元数。先均匀取 \(j\)，再从剩下 \(k-1\) 点取 \(i\)，故可使
\[
 \delta_T\le a_1+\tfrac{10}{k}(\ell+3\tau),\qquad
 \delta_U\le a_1+\tfrac{10}{k-1}(2\ell+23\tau).
\]
若 \(\tau\ge\ell\) 则结论已得，否则两项均为 \(O(k^8)\)。证明完毕。

这个论证不要求三条边共享下半坐标，不经过可能发散的未知补块，也不要求不同配对由底层点的置换诱导。它仍然依赖指定的有理单点形式。
