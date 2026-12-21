# 只需同侧剪切，三轴的全部三切片秩检验在有理数上也停在半宽

**优先看两个加强版。** [fill.md](fill.md) 填回三高层零块，使全部标签可以同时读任意位。[joint.md](joint.md) 给出共同的 $N+3M/2+o(M)$ 项有理对称三次分解，同时交付任意方向的空、单点完整切片和全部双高层条目。重新选择空权重后得到单点同时对角化扩张。两个加强版仍未分解完整张量。

三个本地脚本均用 Python 加 NumPy，以 `python -I -B -Werror 脚本名` 运行。[verify.py](verify.py) 核对主文剪切，[verify_joint.py](verify_joint.py) 核对共同分解的双高层和三高层同余，均以模 256 运算检查八倍缩放矩阵。$k=10,11$ 枚举，$k=12$ 抽样。[verify_single.py](verify_single.py) 在模 65537 和 32749 下核对 $k=10,11,12$ 所有单点的八层延伸恒等式。三者均通过。脚本用于检查公式，不承担渐近复杂度证明。

沿用 [RKF-Nonlocal 的检验定义](../../RKF-Nonlocal/sharp.md)。记
$$
 N=\binom k{10},\qquad M=\binom k9,\qquad \ell=\binom k8,\qquad
 p=\sum_{j=0}^8\binom kj,\qquad n=N+M+p .
$$

**定理。** 存在同一份三轴完全对称的整数同余提升，使得任意三张切片组合，允许三个轴独立选取全部标签、任意有理权重，三阶交替分块矩阵 $\mathcal F$ 均满足
$$
 \boxed{\quad\operatorname{rank}_{\mathbb Q}\mathcal F
 \ \le\ 2n+2\lceil M/2\rceil+4p+6\ell .\quad} \tag{1}
$$
同一输出轴的三切片 Koszul 矩阵也满足 (1)。任意可逆主元的完整 Schur 补 $C$ 因此满足
$$
 \operatorname{rank}_{\mathbb Q} C\le 2\lceil M/2\rceil+4p+6\ell=M+O(k^8).
$$
系数域可扩张，所用权重也可为独立变量。即使主元只在有理数上可逆、即使检查任意多位，单个矩阵的秩也不可能超过这个数。

对于空至八元标签的任意组合，使用前轮的 $2^{-|I|}$ 缩放，归一主元模二可逆时 $C/2$ 确实二进整。模四、模八乃至任意精度 Smith 读数均受同一上界约束。**九元及以上标签也有有理秩界**，但不声称其 $C/2$ 在该固定缩放下一律整。

结合[已有首位反向不等式](../../RKF-Nonlocal/sharp.md)，对同一输出轴与三轴这两类三切片检验，把最大读数换成精确有理 Schur 秩，再对全部合法整数提升取最小，除以 $2M$ 后仍趋于 $1/2$。只允许空和所有单点也一样。

## 1. 构造所需的三个尺度

本构造由 [RKF-Extension 的高两层算法](../../RKF-Extension/construct/README.md) 改出，关键改动在第 3 节。为单独控制三切片矩阵，可以省去旧算法的标签换权和低层张量分解。

取 $q=-8,h=-6,\gamma=q/h^2=-2/9,\lambda=2^{32}$。原张量 $\mathcal T$ 是局部表 $1,0,q,qh$ 的张量幂。记 $H=W_{10}\oplus W_9$，这里 $W_j$ 以 $j$ 元集为基，$H$ 只表示坐标子空间。对两个输入 $S,T\in H$ 和输出 $I$，$r=|I|\le8$，暂将原条目除以
$$
 \gamma^9 h^{|S|+|T|+r}.
$$
缩放值为零或 $\gamma^{|S\cup T\cup I|-9}$，取决于有无只出现一次的点。恢复后同余所要求的误差估值为
$$
\begin{array}{c|ccc}
 (|S|,|T|)&(10,10)&(10,9),(9,10)&(9,9)\\\hline
 v_2(\text{误差})\ge&3-r&4-r&5-r .
\end{array} \tag{2}
$$

$D_I,P_I,P_I^-$ 分别为十、九、八层包含 $I$ 的投影。$\varepsilon:W_9\to W_{10}$、$F:W_8\to W_9$ 为包含矩阵，$\partial=\varepsilon^\top$，$R=FF^\top$。记
$$
 L_I=D_I\varepsilon-\varepsilon P_I,\quad
 N_I[S,S]=\mathbf1_{|I\setminus S|=1}-r\mathbf1_{I\subseteq S}.
$$
令 $T_I$ 在相差一次交换的九元集间填 1，条件是 $I$ 包含两个交换点且其余标签点在交集中，其他处为零。可以在 (2) 精度内将目标替成
$$
 \mathcal H_I=
 \begin{pmatrix}\gamma D_I&\gamma L_I\\
 \gamma L_I^\top&P_I+\gamma T_I\end{pmatrix}. \tag{3}
$$
事实上十十非对角项至少要 $r\ge2$，十九非包含项至少要 $r\ge3$，九九两次或更多交换至少要 $r\ge4$。这些遗漏项估值均至少为 2。九层对角和十层对角完全保留。

## 2. 同一个对称双线性族

将九元集分成 $A,B$ 两组，$|A|=\lceil M/2\rceil$。选 $B$ 到 $A$ 的任意单射，矩阵为 $U$，使 $U^\top U=I_B$。令
$$
 J=\begin{pmatrix}0&0\\-U^\top&I_B\end{pmatrix},\qquad C_0=I-J,\qquad
 \Pi_B=\operatorname{diag}(0,I_B),\qquad
 S_0=\begin{pmatrix}I&\gamma\varepsilon J\\0&I\end{pmatrix}.
$$
有 $C_0[:,B]=0$ 及 $JJ^\top=2\Pi_B$。令 $d=k-18,\ c=1-\gamma d$，并定义
$$
 \delta_I=cP_I-\gamma N_I,\qquad
 \mathcal R_I=-\gamma(P_I R+R P_I)+\gamma F P_I^- F^\top.
$$
由包含计数，
$$
 \partial D_I\varepsilon=dP_I+N_I+T_I+P_I R+R P_I-FP_I^-F^\top . \tag{4}
$$
对角上最后三项给 $(9+r)P_I$，与其余项相加恰数出含 $I$ 的十元超集。相差一次交换时，最后三项是两端包含 $I$ 的容斥和，补上 $T_I$ 恰得到并集包含 $I$ 的指示数。其他处均为零。

在 $H$ 中记 $x_s=(0,e_s)^\top$，$u_s=(-\gamma\varepsilon C_0e_s,0)^\top$，$p_s=P_I[s,s]$，$\delta_s=\delta_I[s,s]$。取 $t=8$，定义
$$
\begin{aligned}
 \mathcal P_I={}&\gamma\binom I\partial D_I(I\ \varepsilon)\\
 &+\sum_{s\in A}\left[
 \frac{p_s}{t}(x_s+t u_s)(x_s+t u_s)^\top
 +(\delta_s-p_s/t)x_sx_s^\top\right]
 +\sum_{s\in B}\delta_s x_sx_s^\top .
\end{aligned}\tag{5}
$$
其中 $I$ 在分块单位阵的位置表示恒等。该族用固定的
$$
 m_*=N+2|A|+|B|=N+M+\lceil M/2\rceil
$$
个有理对称秩一矩阵，只有标量权重随标签变。实际使用的缩放切片为
$$
 \widehat{\mathcal H}_I=
 S_0^{-1}\!\left(\mathcal P_I+
 \begin{pmatrix}0&0\\0&\mathcal R_I\end{pmatrix}\right)S_0^{-\top}. \tag{6}
$$

## 3. 关键同余核对

展开 (5) 后，$1/t$ 项相消，每个上端只多出 $t p_s u_su_s^\top$，估值至少 5。由 (4)，在剪切后的坐标中，(6) 括号内与 $S_0\mathcal H_I S_0^\top$ 的差逐块为
$$
 \begin{pmatrix}
 t\sum_{s\in A} p_s u_s^{10}(u_s^{10})^\top-\gamma^2 Q_I&
 -\gamma^2\varepsilon J T_I\\
 -\gamma^2 T_I J^\top\partial&0
 \end{pmatrix},
$$
其中
$$
 Q_I=\varepsilon J L_I^\top+L_I J^\top\partial+
 \varepsilon J(P_I+\gamma T_I)J^\top\partial . \tag{7}
$$
十九块用到 $C_0[:,B]=0$ 和 $L_I=D_I\varepsilon-\varepsilon P_I$。九九块由 (4) 精确抵消。

* $r\ge1$ 时，十十差的估值至少 2，满足 $3-r$。$r=0$ 时，$Q_\emptyset=2\varepsilon\Pi_B\partial$，所以估值升到 3，恰好满足空切片要求。这是允许两侧使用同一剪切的原因。
* $r=0,1$ 时 $T_I=0$，十九和九十差为零。$r\ge2$ 时这两块估值至少 2，满足 $4-r$。
* 撤销剪切时，每次从九层移到十层另乘 $\gamma$，故保留 (2) 的精度。所有误差在撤销后仍至少有估值 2，包括 (3) 舍去的部分。

将 (6) 乘回第 1 节的尺度。若三元条目恰有两个坐标在 $H$、剩下坐标大小至多 8，就以剩下的坐标为标签使用这个公式。它在两大坐标间对称。三个均在 $H$ 的条目置零，其原值非零时二进估值是并集大小加三个集合大小之和，至少 $9+27=36$。有坐标大小大于十的条目也可置零，因为并集至少十一、每点至少出现两次。其余条目沿用原值。最后乘一个清除所有奇分母且模 $\lambda$ 为 1 的正奇数。展开 (5) 已消去 $1/t$，故这样的整数存在。

这给出一份完全对称的合法整数提升。对 $|I|\le8$，在前轮的对称缩放 $2^{-10-|S|-|T|-|I|}$ 下，误差从本页尺度换回时恰少一位，仍为偶数。统一的奇乘数选成 $1\bmod2^{32}$，也不改变上述偶性。原始归一算子及其逆在主元约化可逆时均整。理想交换子经遗漏层计算是偶的，偶扰动对消元结果仍只产生偶改动，详见 [all-labels.md 第 1 节](../../RKF-Nonlocal/all-labels.md)。故这些组合的 $C/2$ 可直接逐位检验。

## 4. 对所有主元和所有标签只用一次固定压缩

先撤销不影响秩的共同尺度。把 $H$ 的测试向量限制到固定子空间
$$
 \mathcal D=\{v\in H:F^\top(S_0^{-\top}v)_9=0\}.
$$
从全维空间看，余维至多 $p+\ell$。因 $R=FF^\top$，$\mathcal R_I$ 的双线性型在该子空间上恒为零。故所有标签的切片在这同一子空间上都由 (5) 的 $m_*$ 个固定对称秩一矩阵表示。大于八元标签在 $H\times H$ 上全为零。若在原始坐标读，则把这个子空间按第 1 节的共同输入对角缩放拉回。

三条边分别任取切片组合，三个顶点都限制到 $\mathcal D$。每个固定秩一矩阵在交替分块阵内贡献至多二，因为中间只是三阶斜对称标量阵。恢复三个顶点所有行列至多增加 $6(p+\ell)$ 秩。故
$$
 \operatorname{rank}\mathcal F\le 2m_*+6(p+\ell),
$$
这正是 (1)。同一输出轴时矩阵对称，计算完全相同。若有任一可逆主元，消去它扣除 $2n$，得到声明的 Schur 秩界。这里没有分别相加三个主元的下界。

## 5. 这份提升本身的真实乘法秩仍很大

它在 $H^{\otimes3}$ 恒为零。若有 $r$ 个共同秩一项，取每项前两轴向量限制到 $H$ 后的外积作为列，得到映射 $\Phi:\mathbb Q^r\to\operatorname{Mat}(H,H)$。空标签的 $H\times H$ 切片模去每行的 $q^{|S|}$ 后是模二单位阵，所以可逆，故 $\operatorname{rank}\Phi\ge N+M$。第三轴上 $H$ 的全部权重向量线性独立，因为固定第一轴为空后在另两轴的 $H\times H$ 切片同样可逆。它们都在 $\ker\Phi$ 中。于是
$$
 r\ge2(N+M)=2n-O(k^8).
$$
所以这里严格区分了三切片检验的极限与张量的乘法秩。该反例排除了用这些逐矩阵的秩读数直接将无条件系数从半推到一，未给出原问题的半宽算法。
