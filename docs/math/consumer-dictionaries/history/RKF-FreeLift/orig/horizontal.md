# 单一核的横拼检验与有限位下界

令 \(N=\binom{k}{10}\)，\(M=\binom k9\)，\(n=\sum_{j=0}^{10}\binom kj\)，\(s=r-n\)。考虑 32 位 XOR 张量的幺模子集基，允许逐系数同余的任意有理秩 \(r\) 提升。这里的同余在奇分母环中解释，分解的各项本身不要求整。

**范围。** 第 1 节给出无需指定提升的秩检验。第 2 至 4 节给出有限位推论。只要求旧配对公式的十乘十空切片多保留一位，单点多保留两位，其余高位可以任意改变，三边可独立配对。此时
\[
 s\ge \tfrac34 M-O(k^8).
\]
若三套下半坐标相同，下界提高到 \(M-O(k^8)\)。这不是全体同余提升的无条件常数。

## 1. 一般横拼引理

在三轴 \(X,Y,Z\) 上各选 \(n\) 个读出，\(M_{PQ,i}\) 表示 \(P\) 行、\(Q\) 列、余轴标签 \(i\) 的切片。置 \(B_{PQ}=M_{PQ,0}\)，假设三张空切片均可逆，不要求彼此相同或对称。固定 \(X\)，设
\[
 A_i=B_{XY}B_{ZY}^{-1}M_{ZY,i}B_{XY}^{-1},\qquad
 A'_i=B_{XZ}B_{YZ}^{-1}M_{YZ,i}B_{XZ}^{-1},\qquad
 J_{Y,j}=M_{XY,j}B_{XY}^{-1},\quad J_{Z,j}=M_{XZ,j}B_{XZ}^{-1}.
\]
存在与 \(i,j\) 无关、余维至多 \(s\) 的 \(D\)，以及依赖 \(j\) 但不依赖 \(i\)、余维至多 \(10s\) 的 \(W_j\)，使
\[
 \boxed{\operatorname{rank}W_j^\top
 \left[\,A_i-A'_i\ \middle|\
   ([A_i,J_{V,j}]D)_{V=Y,Z}\ \middle|\
   ([A'_i,J_{V,j}]D)_{V=Y,Z}\,\right]\le s.} \tag{1}
\]
方括号是水平拼接，空间名也表示其列基。可以把 \(j\) 扩成固定的 \(m\) 个标签并同时横拼，公共 \(W\) 余维至多 \(10ms\)。标签允许线性组合。

**证明。** 先在各项的三个空权重均非零时，把三轴每列除以自己的空权重，三个被除去的标量之积放进对角阵 \(\Omega\)。读出矩阵记为 \(X,Y,Z\)，所以 \(B_{XY}=X\Omega Y^\top\)。记
\[
 R=\Omega Y^\top B_{XY}^{-1},\quad S=\Omega Z^\top B_{XZ}^{-1},\quad
 U=B_{XY}B_{ZY}^{-1}Z,\quad U'=B_{XZ}B_{YZ}^{-1}Y.
\]
则 \(XR=XS=UR=U'S=I\)。在 \(P=\ker X\) 中有 \(\dim P=s\)，且 \(\operatorname{im}(R-S)\subseteq P\)。取 \(D=\ker(R-S)\)。两种行因子的差额 \(U-X,U'-X\) 的秩均至多 \(s\)，因为分别在 \(\operatorname{im}R,\operatorname{im}S\) 上消失。

对角阵 \(\Lambda_i\) 是 \(X\) 轴标签 \(i\) 对空权重的比值，故
\(A_i=U\Lambda_i R,\ A'_i=U'\Lambda_i S\) 共用同一个 \(\Lambda_i\)。写 \(R_Y=R,R_Z=S\)，则 \(J_{V,j}=X\Pi_{V,j}R_V\) 也用对角权重。令 \(E=\operatorname{im}(U-X)+\operatorname{im}(U'-X)\)。取
\[
 W_j=\left(E+\sum_{V=Y,Z}(X\Pi_{V,j}P+J_{V,j} E)\right)^\perp ,
\]
余维实际至多 \(8s\)。对 \(A=U_0\Lambda_i R_0\) 取上述任一种读法。因 \(R_V D=R_0 D\)，交换两个对角阵后
\[
 W_j^\top[A,J_{V,j}]D=
 W_j^\top X\Lambda_i(R_0X-I)\Pi_{V,j}R_VD .
\]
确实，正向最左的 \(U_0\) 可换成 \(X\)，反向内侧的 \(U_0-X\) 被 \(W_j^\top J_{V,j}\) 消去，反向的 \(R_V X-I\) 像在 \(P\) 中。另有
\(W_j^\top(A_i-A'_i)=W_j^\top X\Lambda_i(R-S)\)。
拼接后的每一块都经同一映射 \(W_j^\top X\Lambda_i|_P\)，所以只付 \(s\)。这里没有纵拼两投影时的 \(\operatorname{rank}(R-S)\) 附加项。

若有空权重为零，删掉全张量的零项，再把三个空标签各加上 \(t\) 倍一般标签。在 \(\mathbb Q(t)\) 上证明上述结论。对每个子空间的列基选 \(t\) 赋值最小的非零满阶行子式，将所选行化为单位阵，则其余元素由子式比给出，在 \(t=0\) 正则，特化后仍满秩。原 \(A_i,A'_i,J_{V,j}\) 在零处正则，故横拼的秩上界可按子式特化。无需特化含极点的单项因子。此步得到有理空间后，还可用同一主元法按 2 进赋值选奇分母基，使约化不降维。

## 2. 要检查哪些位

令 \(q=-8,\ h=-6,\ \lambda=2^{32}\)，\(D_0=\operatorname{diag}_S q^{|S|}\)。空、单点切片的原始目标分别是 \(D_0\) 和 \(D_0\mathcal A_i\)。这里 \(\mathcal A_i\) 在缺 \(i\) 时添位，在含 \(i\) 时以权重 \(q\) 删位、以 \(h\) 原地保留，越界截去。右归一后原始单点矩阵为 \(\mathcal A_i^\top\)。

令 \(L_i:W_9\to W_{10}\) 添位 \(i\)，已含则零，\(\varepsilon=\sum_i L_i,\ \partial=\varepsilon^\top\)，\(P_i\) 为十层含位投影。对每边 \(e=PQ\)，用独立的九元匹配，嵌入上下半坐标为 \(g_e,f_e\)。令 \(V_{Pe}=f_e+g_e,\ V_{Qe}=f_e-g_e\)，可交换两者，也允许逐对交换。置
\[
 K_{PQ}=V_{Pe}f_e^\top,\qquad J_{PQ}=f_e V_{Qe}^\top,\qquad a=-4/3.
\]
记模板 \(A_{PQ,i}^*\) 等于 \(\mathcal A_i^\top\)，只将十十块改成
\[
 hP_i+a(L_iK_{PQ}\partial+\varepsilon J_{PQ}L_i^\top+
                    \varepsilon C_{PQ,i}\partial).
\]
其中 \(C_{PQ,i}\) 为奇分母矩阵，反向取转置。假设原始提升在十十块上满足
\[
 B_{PQ}\equiv D_0\pmod{2\lambda},\qquad
 M_{PQ,i}\equiv A^*_{PQ,i}D_0\pmod{4\lambda}. \tag{2}
\]
其余块只要求原来模 \(\lambda\) 的同余。注意 \(a q^{10}\) 的赋值为 32，故这确实只限制单点的前两个自由位。所需前提是 (2) 直接成立，不从自然代表名称推断。

## 3. 归一化的误差账

下面的数值表是逐块 2 进赋值下界，行列依次为十层以及所有低层。用 \(O_2\) 表示满足该表的矩阵。写
\(B_{PQ}=(I+F_{PQ})D_0,\ M_{PQ,i}=(A^*_{PQ,i}+G_{PQ,i})D_0\)，则
\[
 F=O_2\begin{pmatrix}3&5\\2&5\end{pmatrix},\quad
 G=O_2\begin{pmatrix}4&5\\2&5\end{pmatrix},\quad
 A^*=O_2\begin{pmatrix}1&3\\0&0\end{pmatrix}.
\]
\((I+F)^{-1}-I\) 满足 \(F\) 的同表，因乘方不减各块下界。左、右归一给
\[
 A_i-A^*_{ZY,i},\ A'_i-A^*_{YZ,i},\
 J_{V,j}-A^*_{XV,j}
 =O_2\begin{pmatrix}4&5\\2&5\end{pmatrix}.
\]
例如 \(A_i=(I+F_{XY})(I+F_{ZY})^{-1}(A^*_{ZY,i}+G_{ZY,i})(I+F_{XY})^{-1}\)。上表说明所有交换子十十块的变化赋值至少 5，正反向之差十十块的变化赋值至少 4。因此十十块除以 8 再模 2 可直接使用模板。注意这里不要求其他高位的有理秩小。

## 4. 用同一行读出两批方向

取 \(T\) 为十层内 \(D\cap\ker\partial\)，\(U\) 为十层内 \(W_j\cap\ker\partial\cap\ker L_j^\top\)。取各自的 2 进饱和基。定义
\(\delta_T=M-\operatorname{rank}_2(L_j^\top T)\)，
\(\delta_U=M-\operatorname{rank}_2(U^\top L_i)\)。
下文只在十层取输入和输出。对 (1) 的第一块用任意十层输入，其余块用 \(T\)，左侧都用 \(U\)。

将第一块除 8 再模二，得到
\[
 U^\top L_i g_d f_d^\top\partial,\qquad d=YZ .\tag{3}
\]
这是因为 \(K_{ZY}-K_{YZ}=\pm2g_df_d^\top\)，逐对不同的符号约化后一样。模二的 \(\partial\) 不必满行秩，但限制到不含某固定点的九元行、含该点的十元列有单位子阵，因此至多损失 \(\binom{k-1}8\) 维。

对 \(A_i,J_{V,j}\) 的交换子，模板相乘，利用 \(P_i\varepsilon=L_i+\varepsilon P_i^{(9)}\) 及 \(U,T\) 的定义，反向非对角项为零。除 8 前的结果为
\[
 8U^\top L_i\left[K_{ZY}(I+\tfrac29\partial\varepsilon)J_{XV}
                 -(I-K_{ZY})(I-J_{XV})\right]L_j^\top T .
\]
其中 \(ha=8,\ q=-8,\ a^2/8=2/9\)。对 \(e=XV\) 限制 \(L_j^\top T\) 的值到下半坐标 \(f_e w\)，至多损失 \(\delta_T\) 维。因 \(J_{XV} f_e=f_e\)，除 8 模二后看到
\[
 U^\top L_i V_{Zd} f_d^\top f_e w. \tag{4}
\]
将 \(e=XY,XZ\) 两个块一起用。记 \(D_t\) 为边 \(t\) 的下半坐标集合。式 (4) 在 \(U^\top L_i\) 之前贡献至少
\(|D_d\cap(D_{XY}\cup D_{XZ})|-2\delta_T\) 维，落在 \(V_{Zd}\) 中。式 (3) 贡献至少 \(|D_d|-\binom{k-1}8\) 维，落在 \(g_d\) 中。这两个列空间互补。共同左乘只损失一次 \(\delta_U\)。由 (1) 及有理秩支配模二秩，得到
\[
 s\ge |D_d|+|D_d\cap(D_{XY}\cup D_{XZ})|
       -\binom{k-1}8-2\delta_T-\delta_U . \tag{5}
\]

\(D\) 在选 \(j\) 前固定，\(W_j\) 在选 \(i\) 前固定。十层内 \(T,U\) 的余维分别至多 \(M+s,2M+10s\)。先后按均匀标记选 \(j,i\ne j\)。对固定空间的正交补选主元，每个主元被十元含位投影命中的概率至多为 \(10/k\) 或 \(10/(k-1)\)。加上 \(L_i,L_j\) 的零列数，即可选得
\[
 \delta_T\le\binom{k-1}8+\tfrac{10}k(M+s),\qquad
 \delta_U\le\binom{k-1}8+\tfrac{10}{k-1}(2M+10s).
\]
若 \(s\ge M\) 已足够，否则均为 \(O(k^8)\)。

各边下半数为 \(M/2-O(k^8)\)。设只在一边出现的坐标数为 \(u\)，则三边总出现次数至多 \(u+3(M-u)\)，故 \(u\le 3M/4+O(k^8)\)。至少一边独有坐标数至多 \(M/4+O(k^8)\)，选为 \(d\) 即得 \(3M/4-O(k^8)\)。三套下半一致时 (5) 直接给出 \(M-O(k^8)\)。遗漏 \(O(k^8)\) 个配对端点可直接在各自子集作上述计数。

## 5. 首位的边界

如果单点只保留模板的第一自由位，(3) 右侧可能完全消失。例如对共同匹配，取三轴空切片为 \(D_0\)，把每个 \(G_i\) 的同一对称模二代表用于全部方向。正反向矩阵可精确相等。没有第二位信息时，把 \(K_{ZY}-K_{YZ}\) 除以 2 所得到的方向就没有保证。这个例子只谈切片读出，未给原问题构造半宽算法。

## 6. 可直接测试的逃逸条件

若单点十十块只固定到模 \(2\lambda\)，空切片完全自由，定义十十块上的二元矩阵
\[
 F_{PQ}=(B_{PQ}-D_0)/\lambda\bmod2,\qquad
 H_{PQ,i}=(M_{PQ,i}-A^*_{PQ,i}D_0)/(2\lambda)\bmod2 .
\]
这里 \(F,H\) 只在本节采用这个记法。取
\[
 e_{X,i}=\operatorname{rank}_2
 \big[(H_{ZY,i}+H_{YZ,i}+P_i(F_{XY}+F_{XZ}))(I-P_i)\big].
\]
则有
\[
 s\ge |D_d|+|D_d\cap(D_{XY}\cup D_{XZ})|
 -\frac1k\sum_i e_{X,i}-O(k^8).
\]
事实上，两个交换子除 8 模二不变。正反差除 8 模二时，先限制输入避开 \(i\)。左基变化产生的额外项均以 \(P_i\) 作右因子而消失。右基变化产生 \(P_i(F_{XY}+F_{XZ})\)，因为 \(4h/8\) 是奇数。单点改动给出两个 \(H\)，其余项均被 16 整除。原式 (3) 限制输入避开 \(i\) 后，只需再删去含 \(i\) 的九元坐标，然后在其余点内选一点作单位子阵，损失仍为 \(O(k^8)\)。将 (5) 的主元估计按均匀有序不同 \(i,j\) 取期望即得所述公式。

特别地，共同下半且 \(s\le(1/2+o(1))M\) 时，三个轴各自都要有平均至少 \((1/2-o(1))M\) 的上述修正秩。这个条件针对合并后的第二位误差，不能把各项的秩直接相减。
