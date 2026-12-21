# 同一份非局部提升通过全部空、单点、二元混合的首位交替秩检验

## 结论

对 32 位 XOR 张量，记 \(M=\binom k9,\ N=\binom k{10},\ n=\sum_{j=0}^{10}\binom kj\)。存在一份三轴对称的合法整数同余提升，二元十十误差全为偶数，三边同时独立取任意空、单点除二、二元除四的线性组合时，[三轴交替矩阵](../../RKF-FreeLift/pencil.md) 的任一泛型主元对应的**全层** Schur 补满足
\[
 \boxed{\operatorname{rank}_{\mathbb F_2(\mathbf x,\mathbf y,\mathbf z)}
       (C/2\bmod2)\le M+O\!\left(\binom k8\right).} \tag{1}
\]
误差常数与启用的标签数无关。包含完整星减单点、任意加权星、不同轴用不同消费者、以及它们的任意混合。结论也适用于同一赋值环上主元算子模二可逆的专门化。对不同的参数选择，提升完全不变。

因该检验的上限是 \(2(r-n)\)，单独使用这些首位秩不等式无法排除半宽。这里没有构造半宽乘法算法，也没有宣称通过更高精度、有理数精确秩、奇异主元、所有横拼或三元以上标签检验。

## 1. 归一化及系数

取 \(q=-8,\lambda=2^{32}\)。每个坐标的幺模基局部表按出现次数为 \(1,0,-8,48\)。用所有大小至多 10 的子集，置
\[
 R_{SS}=2^{10-|S|},\qquad H_{SS}=(-1/2)^{10-|S|}.
\]
一组系数 \(x\) 的归一算子是
\[
 X=H^{-1}R\left(x_0\widehat M_0+\sum_i x_i\widehat M_i/2+
                    \sum_{i<j} x_{ij}\widehat M_{ij}/4\right)R/q^{10}.
\]
三条边用 \(X,Y,Z\)。每个理想单点算子在缺位时添位，已有时以 \(-2\) 删位、\(-3\) 原地保留。二元算子在完整空间上先乘两个单点，再截断。三层分块为 \(T=W_{10}, U=W_9, V=\bigoplus_{j\le8}W_j\)。

以下系数定义先对非空标签，按权线性延拓。\(d_x,p_x\) 是十层、九层的包含对角，单点用系数 \(-3\)，二元用系数 9。\(T_x^+,T_x^-\) 是十层、九层的端点交换矩阵，单点取零。\(L_i\) 从九层添入 \(i\)，\(L_{ij}\) 在恰含一端时添入另一端。令 \(L_x\) 为其组合，\(\varepsilon=\sum_iL_i,\ \partial=\varepsilon^\top\)。于是
\[
 L_x\equiv d_x\varepsilon-\varepsilon p_x\pmod4 .
\]
理想十九块的单点系数为 1，二元为 \(-3\)，都等于 1 模 4。后文 \(\simeq\) 表示在指定剩余域上或特征零中差秩 \(O(\dim V)\)。这个记号只在完成任意线性组合后使用。所需整数恒等式为
\[
 \partial\varepsilon=(k-18)I+\varepsilon^-\partial^-,
 \qquad \partial L_x=N_x+T_x^-+L_x^-\partial^- . \tag{2}
\]
负号上标在添删矩阵上代表八至九层，\(N_x\) 对大小 \(r=1,2\) 的标签 \(I\) 给对角值
\(\mathbf1_{|I\setminus S|=1}-r\mathbf1_{I\subseteq S}\)。
由先添后删与先删后添相减得到。故 \(L_x^\top\varepsilon\simeq N_x+T_x^-\)，且 \(\partial\varepsilon\simeq kI\) 模二。特别地，单点部分的 \(N_x\equiv\sigma_x I\) 模二，其中 \(\sigma_x=\sum_i x_i\)。

## 2. 指定同一份提升

先设 \(M=2b\)，任意配对九层，记上下半坐标嵌入为 \(g,f\)，\(E=g+f,\ v=f^\top,\ A=Ev\)。以下公式在二元域中计算。记
\[
 p_x=\operatorname{diag}(a_x,c_x),\quad t_x=a_x+c_x,\quad
 F=\varepsilon E,\quad \kappa=k\bmod2,\quad
 U_x=d_x F+F a_x,\quad
 W_x=\sigma_x g^\top+\kappa t_x v .
\]
\(U_x\) 有 \(b\) 列，\(W_x\) 有 \(b\) 行。定义
\[
 G_x=L_x A\partial+\varepsilon A^\top L_x^\top+
                  \varepsilon f t_x v\partial,\qquad
 B_x^*=\kappa U_x v+\sigma_x Fg^\top . \tag{3}
\]
对单点原始十十切片增加 \(\lambda G_i\)。对二元标签 \(x=\{i,j\}\)，原始十十块、十九块分别增加
\[
 \boxed{2\lambda (T_x^++G_x\bmod2),\qquad
 \lambda Z_x,\quad
 Z_x=B_x^*+G_x\varepsilon+\varepsilon(T_x^-+L_x^\top\varepsilon)
 \quad(\bmod2).} \tag{4}
\]
各二元矩阵取 0、1 的整数代表。九十块按转置，其他块不动。单点置 \(Z_i=0\)。所有规定在三个方向同样执行。标签层为一、二，另两层为十、十或十、九，故三轴规定无冲突。十十修正对称，得到合法整数提升。

令 \(\bar X\) 表示模二。直接用 \(\lambda/q^{10}=4\) 核对真实算子
\[
 \begin{array}{rl}
 X_{TT}&=d_x+2G_x\pmod4,\\
 X_{TU}&=L_x+2Z_x\pmod4,\quad X_{UT}=-2X_{TU}^\top,\\
 X_{UU}&=p_x-2T_x^- .
 \end{array} \tag{5}
\]
其中 \(d_x,p_x\) 在整式中使用原来的 \(-3,9\) 系数。若含空标签，将 \(x_0 I\) 加入两张对角阵即可。\(HX\) 对称。每个 \(X\) 与理想算子同余模二，因向下一级有因子 2，截断后的 \(\bar X,\bar Y,\bar Z\) 仍两两交换。

## 3. 同时去掉模二的十九交叉块

在十、九层上取
\[
 S=\begin{pmatrix}I&-\varepsilon\\2\partial&I\end{pmatrix},
 \qquad H'=S^\top H S=
 \operatorname{diag}(I-2\varepsilon\partial,-I/2+\partial\varepsilon).
\]
在低层 \(S\) 为单位阵。它模二可逆。记 \(X'=S^{-1}XS\)，则
\(\bar X'_{T\oplus U,T\oplus U}=\operatorname{diag}(d_x,p_x)\)。
由 \(XS=SX'\) 及 (5) 得
\[
 \begin{aligned}
 X'_{TT}&=d_x+2F_x\pmod4,\qquad F_x=G_x+L_x\partial\bmod2,\\
 X'_{TU}&=2B_x\pmod4,\qquad X'_{UT}=0\pmod4,\\
 X'_{UU}&=p_x+2(L_x^\top\varepsilon-T_x^-)+4C_x\pmod8,\\
 B_x&=Z_x+G_x\varepsilon+\varepsilon(T_x^-+L_x^\top\varepsilon)\pmod2,\\
 C_x&=Z_x^\top\varepsilon+\partial B_x\pmod2 .
 \end{aligned}\tag{6}
\]
例如 \(X'_{UU}=X_{UU}-X_{UT}\varepsilon-2\partial X'_{TU}\)。九十块被 4 整除也可由 \(H'X'\) 对称看出。九九块保留模 8 很关键，因为 \(H'_{UU}/2\) 有分母 4。

二元标签按 (4) 已有 \(B_x=B_x^*\)。单点亦有 \(B_x\simeq B_x^*\)，因为由 (2)
\[
 G_x\varepsilon\simeq\kappa U_xv+\sigma_x\varepsilon A^\top ,
 \qquad I+A^\top=Eg^\top .
\]
这里用了 \(L_x E+\varepsilon f t_x=U_x\)，以及 \(T_x^-=0\)。所以对所有组合
\[
 B_x\simeq d_x D+D p_x+F W_x,\qquad D=\kappa Fv .\tag{7}
\]
代入并用 \(vp_x=c_xv\) 即可核对。

进一步令 \(R_x=L_x^\top\varepsilon\simeq N_x+T_x^-\)。由 (6) 中 \(Z_x\) 的表达式，
\[
 C_x=B_x^\top\varepsilon+\partial B_x+\partial G_x\varepsilon+
               (T_x^-+R_x)^\top\partial\varepsilon .
\]
最后一项模去低秩后是对角。计算另外三项有
\[
 \begin{aligned}
 B_x^\top\varepsilon+\partial B_x
 &\simeq \kappa(R_x A+A^\top R_x)
       +\kappa\sigma_x(fg^\top+gf^\top),\\
 \partial G_x\varepsilon
 &\simeq \kappa(R_x A+A^\top R_x)+\kappa f t_x v .
 \end{aligned}
\]
第一行用 \(\partial U_x\simeq R_x E+\kappa f t_x\)，第二行直接展开 (3)。因 \(f t_xv\) 对角，得
\[
 C_x\simeq\kappa\sigma_x(fg^\top+gf^\top)+\text{对角阵} .\tag{8}
\]

## 4. 全层首位交换子经过同一份半宽因子

令 \(D'_{xz}=H'[X',Z']/2\bmod2\)。这一定义整。理想交换子的遗漏中间集合 \(I\) 大小至少 11，从 \(I\) 回到行 \(S\) 时至少有 \(|I|-|S|\) 次删位，乘 \(H_{SS}\) 后赋值至少 \(|I|-10\ge1\)。提升修正 \(H(X-X^0)\) 偶，因算子及其转置整、关于 \(H\) 自伴，交叉误差也偶。再作合同变换即得断言。

下面在特征零中同时去掉经 \(V\) 的路径和九九块中的一个低秩修正，避免对各个带分母项单独约化。

具体地，在 (6) 的九九块中先把 \(L_x^\top\varepsilon-T_x^-\) 换为对角阵 \(N_x\)，在特征零中只相差经过八层的秩。再与删去低层路径合并比较。**只对原整矩阵和这张修改后的整矩阵作约化**，二者差的有理秩为 \(O(\dim V)\)，所以二元秩差也最多为此量。这样无须假定任一被删的带分母项独自可约化。

由 (6) 得十十块为 \([F_x,d_z]+[d_x,F_z]\)。写
\[
 F_x=d_x\varepsilon(I+A)\partial+
 \varepsilon A^\top\partial d_x+F a_xF^\top .
\]
此式用 \(p_x A+A^\top p_x+f t_xv+p_x=E a_x E^\top\)。由于 \(I+A+A^\top=EE^\top\)，十十块恰为 \(U_xU_z^\top+U_zU_x^\top\) 模去低秩误差。十九块为
\(d_xB_z+B_zp_x+d_zB_x+B_xp_z\)。由 (7) 及
\[
 W_xp_z+W_zp_x=a_zW_x+a_x W_z \tag{9}
\]
得到 \(U_xW_z+U_zW_x\)。九九块为
\([C_x,p_z]+[p_x,C_z]\)，由 (8) 得 \(W_x^\top W_z+W_z^\top W_x\)。九十块取转置。令
\[
 V_x=(U_x^\top,\ W_x,\ 0).
\]
所以对所有组合
\[
 \boxed{D'_{xz}\simeq V_x^\top V_z+V_z^\top V_x,\qquad
 V_x\bar Z'+V_z\bar X'\simeq a_z V_x+a_x V_z.}\tag{10}
\]
第二式的十层部分用 \(U_x=d_xF+Fa_x\)，九层部分就是 (9)，其余列数为 \(O(\dim V)\)。空标签的 \(a_x\) 包含对应单位阵，\(U_x,W_x\) 的空分量为零。若 \(M\) 为奇数，可在末尾保留一个未配对坐标并把配对算子补零。所有依赖配满的恒等式只多出经过该坐标的常数秩误差。

## 5. 三个主元和任意混合权重

以 \(Y\) 为主元，\(C=H(XY^{-1}Z-ZY^{-1}X)\)。先将 \(C\) 用 \(S\) 作合同，再用 \(Y'\) 作合同。利用自伴性和模二交换性，
\[
 Y'^\top S^\top(C/2)S Y'\bmod2
 =D'_{xz}\bar Y'+D'_{yx}\bar Z'+D'_{yz}\bar X'.
\]
例如 \(Y'X'Y'^{-1}Z'Y'=X'Z'Y'+[Y',X']Y'^{-1}Z'Y'\)，对调 \(X',Z'\) 再相减即可。代入 (10) 得到
\[
 \simeq
 [\,V_x^\top\ V_y^\top\ V_z^\top\,]
 \begin{pmatrix}0&a_z&a_y\\a_z&0&a_x\\a_y&a_x&0\end{pmatrix}
 [\,V_x^\top\ V_y^\top\ V_z^\top\,]^\top .
\]
中间矩阵按配对拆成 \(b\) 个三阶交替块，每块秩至多 2。泛型主元模二可逆，乘合同矩阵不改秩。其他主元循环同理，证明 (1)。

这个构造用到二元十九块的第一个自由位。只构造十十块会遗漏 (7) 和 (8) 的耦合。证明对每个任意组合先求和、再扣固定个数的低秩因子，不是把逐标签的 \(O(k^8)\) 损失对全部标签累加。

## 6. 固定消费者后，任意多次纵拼仍共用同一个右因子

十十块可以去掉低秩余项。以下先取配满的 \(M=2b\)。从十层向低两层或更低的每条路径至少带 4，剪切后的 \(X'_{VT}\) 也被 4 整除，因为九层到八层有因子 2，且 \(S_{UT}=2\partial\)。所以 \(D'_{xz}\) 的十十块**精确**等于 \(U_xU_z^\top+U_zU_x^\top\)。同时 \(\bar X'\) 送十层到十层，作用为 \(d_x\)。十层上第二个 (10) 也精确成立。因 \(S\) 作用于十层输入时模二是恒等，令 \(K=C/2\bmod2\)，有
\[
 K_{TT}=d_y^{-1}
 [\,U_x\ U_y\ U_z\,]
 \begin{pmatrix}0&a_z&a_y\\a_z&0&a_x\\a_y&a_x&0\end{pmatrix}
 [\,U_x\ U_y\ U_z\,]^\top d_y^{-1}. \tag{11}
\]
若 \(M\) 为奇数，多放一个虚拟九元坐标，将 \(\varepsilon,L_x\) 在其列上补零，\(p_x\) 在该坐标的非空标签取零、空标签取一。用增广的 \(E,f,g\) 执行 (3)，最终限制到真实坐标。因为 (11) 只用了 \(L_x=d_x\varepsilon+\varepsilon p_x\) 模二以及 (3) 的十十公式，虚拟坐标不给这两个公式带来任何误差。此时 \(b=\lceil M/2\rceil\)，第 3 至 5 节中含九层的公式至多另有常数秩误差。

取任意十元坐标集合 \(\mathcal Q\)。对每次检验，假设 \(d_x,d_y,d_z\) 各自在 \(\mathcal Q\) 上恒为标量，且主元可逆。这三个标量允许随检验改变。由 \(U_x=d_xF+Fa_x\) 等式，(11) 限制到 \(\mathcal Q\) 的所有行都在同一个 \(F[\mathcal Q,:]^\top\) 的行空间内。故
\[
 \boxed{\operatorname{rank}\operatorname{vstack}_{\text{任意多次检验}}
                  K_{TT}[:,\mathcal Q]\le\lceil M/2\rceil.} \tag{12}
\]
这里可以改变三条边的权重、主元、保留行和取线性组合的方式，所有权重可在同一扩域中取值。对于固定消费者 \(j\) 的完整星减单点，\(d_x=0,d_y=I,d_z=P_j\)，故可直接取所有含 \(j\) 的十元集为 \(\mathcal Q\)，并且参与混合的中心集合无需固定。对给定标记集 \(I\) 内任意空、单点、二元标签，也可取 \(\mathcal Q=\{S+j:S\cap I=\varnothing, |S|=9\}\)，因为这些标签的包含投影只取决于 \(j\)。这直接覆盖[混合检验的消费者纵拼](../../RKF-FreeLift/mixed.md)。不同消费者若使用不同的列识别，(12) 需要另行证明才可合并。

### 换消费者仍有共同空间

事实上，按自然背景识别后还可以同时改变消费者。取所有九元集为共同列标签，消费者 \(j\) 的列映射为 \(L_j\)，已含 \(j\) 时整列给零。式 (12) 中 \(\mathcal Q\) 若取全部含 \(j\) 的十元集，右因子变为 \(F^\top L_j\)。模二有
\[
 L_j^\top F=L_j^\top\varepsilon E=E+\varepsilon^- B_j^- E ,
\]
其中 \(B_j^-\) 从九层删去 \(j\)，\(\varepsilon^-\) 从八层添一位。只要看先添后删，不同位置交换，重复位置的两种次序合为单位阵。未配对时右边的 \(E\) 只取真实行。因此不同 \(j\) 的列空间都含在 \(\operatorname{im}E+\operatorname{im}\varepsilon^-\) 里。所有完整星减单点的混合测试同时满足
\[
 \boxed{\operatorname{rank}\operatorname{vstack}_{j,\,x}
   K_{TT}(x,\varnothing,j)L_j
   \le \lceil M/2\rceil+\binom k8 .}\tag{13}
\]
这里 \(x\) 可任取使 \(d_x=0\) 的组合，还允许各自选输出行。固定全局标记集 \(I\) 时，可统一只保留避开 \(I\) 的背景，再对所有 \(j\in I\) 和 \(I\) 内任意标签混合使用同一证明。对各消费者另取不同的任意列掩码则不在此断言内。式 (13) 是该具体提升的秩上界，不主张一般算法有相同的联合预算。

## 7. 精确小规模复核

同目录的 `check_mixed.py` 使用整数矩阵，运行方式为 `python -B check_mixed.py`。它在五组 \((k,\text{顶层})=(5,3),(6,4),(8,3),(8,4),(9,3)\) 中对每个空、单点、二元标签直接先作完整空间作用再截断。逐项检查自伴性、(5)、(6) 和 \(F_x\) 公式。每组用固定种子生成 12 个整数混合三元组，检查原全层交替式的整除性、十十块的精确相等和去除具体余项后的三边因子等式。脚本按整数模 \(2^{10}\) 求剪切逆，足以承受测试最高层为 4 的分母损失。低秩余项在小规模可以是满秩，渐近阶依靠 (2) 和正文的因子证明。

另从完整算子直接计算所有中心对所有消费者的混合十十块。缩小到顶层 \(n_0\) 时用星减 \((n_0-1)\) 倍单点使主对角模二为零。逐消费者检查右行空间包含于 \(F^\top L_j\) 的行空间，再对所有消费者一起纵拼。按上述五组的次序，实际联合秩与式 (13) 上界分别为 \(8/10,\ 19/25,\ 21/22,\ 47/56,\ 26/27\)。斜线前后为两个整数。单一星与单点切片线性生成全部这些固定消费者的组合，检查生成元即可。
