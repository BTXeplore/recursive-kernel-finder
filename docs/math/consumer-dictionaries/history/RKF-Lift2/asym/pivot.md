# 可约化的共同因式适用于任意归一模二可逆主元

沿用 [配对平方与立方](../B/README.md) 的同一份提升和 [空主元因式](../B/integral.md) 的补空间法。取 $R=\mathbb Z_{(2)}$，也可取非分歧的二进离散赋值环或独立变量的二进 Gauss 赋值环。下文的整、单位、模二均相对 $R$。$h=\binom k8$，$M=\binom k9$。

**结论。** 有同一个饱和整列基 $Q$，在 $J=T\oplus U=W_{10}\oplus W_9$ 内余维 $O(h)$，与主元无关。记 $\iota$ 为 $J$ 到保留的零至十层的嵌入，$H$ 为理想空片。对每个 $H^{-1}B_y$ 模二可逆的整系数主元 $y$，存在随 $x$ 线性变化的整阵 $U_{y,x}$ 和整对称阵 $S_y'$，使
$$
 Q^\top\iota^\top\frac{B_x B_y^{-1} B_z-B_z B_y^{-1} B_x}{2}\iota Q
 =U_{y,x} S_y' U_{y,z}^\top-U_{y,z} S_y' U_{y,x}^\top .
 \tag{1}
$$
中间宽度为 $M/2+O(h)$，可逐因子取模 $2^a$。因式允许依赖 $y$，未声称不同主元可以共用右边同一组列。对于仅在有理数域可逆的主元，仍用全体三切片矩阵的有理秩上界。

## 1. 偶、奇两种模型的共同记法

只把没有固定端的主项记为 $M_x$。故 $B_x[J,J]-M_x$ 的各项至少一侧经过某个与 $x$ 无关的 $O(h)$ 维空间。将这些固定端都收集起来，在其正交补上取饱和格基 $Q$，其约化仍列满秩。写
$$
 M_x=F^\top S_x F,\quad F=\binom{F_0}{W},\qquad
 S_x=
 \begin{pmatrix}
 t_x&0&0\\
 0&\chi u_x/2&-2g\Gamma_x\\
 0&-2\Gamma_xg^\top&2\chi\,g^\top u_xg
 \end{pmatrix},\qquad \chi=(-1)^{k-9}.
 \tag{2}
$$
$F_0$ 是方阵，十层行 $D$、九层行 $G'$。$g$ 是从配对中保留的标记端到九元集的坐标嵌入，$W$ 的行数等于 $g$ 的列数，记作 $m\le M/2+O(h)$。$t_x,u_x,\Gamma_x$ 是整对角阵。令 $L_{b,I}=(-1)^{|I|}2^{|I\setminus b|}$，$\lambda_b(x)=\sum_I L_{b,I}x_I$，$L_T,L_U$ 的列只取 $J$。所用同余为
$$
 D\equiv L_T\bmod2,\quad G'\equiv L_U\bmod4,\quad
 t_x\equiv\operatorname{diag}(\lambda_T(x))\bmod2,\quad
 u_x\equiv\operatorname{diag}(\lambda_U(x))\bmod4.             \tag{3}
$$
于是 $F_0\bmod2=Z_0$，故 $F_0$ 在 $R$ 上可逆。

偶数 $k$ 时 (2)、(3) 逐项见[空主元因式](../B/integral.md)第 1 节。奇数 $k$ 时，按[奇数合并](../odd.md)将 $k+1$ 构造压回，把新增十层行 $D'$ 与同一九元集的行 $G$ 合并。此时 $G'=2D'-G\equiv G\bmod4$，因为 $D'-G$ 全偶。只保留标记端为原九元集的配对，新增九层行和以新增九元集为标记端的辅助行总共 $O(h)$ 个，都可移至固定端。对 $J$ 外原始标签，新的九层权重是 $+u_x/2$，其中 $u_x=\operatorname{diag}\lambda_U(x)+2e_x$，$e_x$ 全偶。对 $J$ 内标签，记合并立方对每个原九元集的系数为 $\theta_s=\eta+\omega'_s$，则 $2\theta_s\equiv1\bmod4$，$u_x[s,s]=2\theta_s(G'x)_s$，$\Gamma_x[j,j]=-2\theta_{g(j)}(Wx)_j$。直接展开正负号立方之和即得 (2)。十层的 $\omega_t$ 仍为奇数。这也核对了奇数情形的 (3)。

## 2. 任意固定主元的补空间

设 $\lambda_b(y)$ 在 $|b|\le10$ 上均为单位。此条件与题设主元条件等价，证明见下一节。由 (3)，$t_y,u_y$ 逐项是单位。对标记端及其辅助行，将 (2) 的对应块写为
$$
 S_x^{(j)}=
 \begin{pmatrix}\chi u_x/2&-2\gamma_x\\-2\gamma_x&2\chi u_x\end{pmatrix},
 \qquad \delta_y=u_y^2-4\gamma_y^2\in R^\times ,
$$
这里 $u_x,\gamma_x$ 只代表该位置的标量。直接相乘得
$$
 S_x^{(j)}(S_y^{(j)})^{-1}
 =\delta_y^{-1}
 \begin{pmatrix}
 a&\chi b\\4\chi b&a
 \end{pmatrix},
 \quad a=u_xu_y-4\gamma_x\gamma_y,\quad b=u_x\gamma_y-\gamma_xu_y.
$$
因此 $T_x=S_x S_y^{-1}$ 整，所有 $T_x$ 两两交换，故 $S_x S_y^{-1} S_z$ 关于 $x,z$ 对称。其十层块是 $t_x t_y^{-1}t_z$，九层块与 $\chi u_xu_y^{-1}u_z/2$ 相差偶整阵，其他非零块全偶。九层比较使用了 $a/\delta_y\equiv u_x/u_y\bmod4$。

$M_y$ 是 $F_0^\top\operatorname{diag}(t_y,\chi u_y/2)F_0$ 加偶整阵。前者可逆且逆整，故 $M_y$ 可逆且逆整。取 $N_*=\binom{-F_0^{-\top}W^\top}{I_m}$，其列张成 $\ker F^\top$。有
$$
 \Omega_y=S_y-S_yF M_y^{-1}F^\top S_y
      =N_*(N_*^\top S_y^{-1} N_*)^{-1}N_*^\top .
$$
第二式可在两边分别右乘 $F$ 与 $S_y^{-1}N_*$ 验证，两组列互补。$S_y^{-1}$ 除辅助行的对角元 $\chi u_y/(2\delta_y)$ 外都整，因而 $2N_*^\top S_y^{-1}N_*$ 是奇单位对角阵加偶整阵。故 $\Omega_y/2$ 有宽度 $m$ 的整对称因式。由
$$
 M_x M_y^{-1} M_z
 =F^\top S_x S_y^{-1} S_z F-F^\top T_x\Omega_y T_z^\top F        \tag{4}
$$
可知模型项交替化再除二后正好使用这 $m$ 列。这里没有要求 $Q^\top M_y Q$ 可逆。

## 3. 如何补齐高层主元

把保留的零至十层记作 $A$，遗漏的十一层及以上记作 $O$。在全空间以 $\mathcal H=\operatorname{diag}(H,H_O)$ 表示理想空片，$H_{O,SS}=(-2)^{|S|-10}\in2R$。理想归一算子
$$
 X=\mathcal H^{-1}B_x^{0,\mathrm{full}},\qquad
 Y=\mathcal H^{-1}B_y^{0,\mathrm{full}},\qquad
 Z=\mathcal H^{-1}B_z^{0,\mathrm{full}}
$$
均整且关于 $\mathcal H$ 自伴。单点算子在相应一位的特征值为 $-2,-1$。等价地，理想全张量有精确分解
$$
 B^{0,\mathrm{full}}=\sum_{b\subseteq[k]} c_b\,L_b^{\otimes3},
 \qquad c_b=(-1)^{k-|b|}2^{|b|-10}.
$$
每位恒等式是 $-(1,-2)^{\otimes3}+2(1,-1)^{\otimes3}$ 在三个位数和为 $0,1,2,3$ 时分别取 $1,0,-2,6$。$L$ 是幺模矩阵，因为单点求值矩阵行列式为 1。$Y=L^{-1}\operatorname{diag}(\lambda_b(y))L$。截断后 $Y_{AA}$ 模二是并集算子的组合，按集合大小上三角或下三角排列，对角正是 $\lambda_b(y)\bmod2$，$|b|\le10$。且 $H^{-1}$ 整、$B_y-B_y^0[A,A]$ 全偶，故这些对角都是单位恰好等价于 $H^{-1}B_y$ 模二可逆。

不一定有 $Y$ 在全空间可逆。另选 $\tilde y$，保留 $|I|\le10$ 的所有 $y_I$，只为证明中的理想比较改变较高层系数。按集合大小递增，为每个 $|b|>10$ 选取 $\tilde y_b$ 使
$$
 \sum_{I\subseteq b}\tilde y_I=1\bmod2.
$$
该方程中新变量的系数为 1，后续选择不影响已填位置。于是所有 $\lambda_b(\tilde y)$ 均为单位，$\tilde Y$ 及其逆整且自伴。另有
$$
 \lambda_T(\tilde y)\equiv\lambda_T(y)\bmod2,\qquad
 \lambda_U(\tilde y)\equiv\lambda_U(y)\bmod4.
$$
这是因为十元集至少漏掉高标签中的一个点，九元集至少漏掉两个点。理想高标签在保留块上全偶，因为任何非零原始条目在缩放后的赋值恰为三集合并集大小减 10，至少为 1。因此 $B_y-H\tilde Y_{AA}$ 全偶。这个替换没有改变实际使用的主元 $B_y$。

先在保留空间中比较。记 $B_a'=H X_{a,AA}$，其中 $X_a$ 对 $x,y,z$ 依次使用 $X,\tilde Y,Z$。每个 $B_a-B_a'$ 都在 $2R$。$H^{-1}B_a$、$H^{-1}B_a'$ 及各自转置都整，主元对应的两个归一算子逆也整。因此
$$
 B_x B_y^{-1} B_z-B'_x(B'_y)^{-1}B'_z\in 2R
$$
逐项成立。具体地，外侧两片的差各乘一个整矩阵，主元变化的项为 $B'_x B_y^{-1}(B'_y-B_y)(B'_y)^{-1}B'_z$，两侧也是整矩阵。这里只对差声称整除性。

再比较 $H X_{AA}(\tilde Y_{AA})^{-1} Z_{AA}$ 和 $(\mathcal H X\tilde Y^{-1}Z)_{AA}$。记 $V=\tilde Y^{-1}$。遗漏的乘积项若 $X$ 后第一个中间指标属于 $O$，则左端为 $H X_{AO}=X_{OA}^\top H_O$，全偶。若仅 $V$ 后的指标属于 $O$，则左端为 $H X_{AA}V_{AO}=X_{AA}^\top V_{OA}^\top H_O$，也全偶。最后主元逆的差满足
$$
 (\tilde Y_{AA})^{-1}-V_{AA}=(\tilde Y_{AA})^{-1}\tilde Y_{AO}V_{OA}.
$$
左乘 $H X_{AA}$ 后，前端变成
$$
 X_{AA}^\top(\tilde Y_{AA})^{-\top}\tilde Y_{OA}^\top H_O ,
$$
仍是偶整矩阵。由此得到严格式
$$
 B_x B_y^{-1} B_z-
 \left[\sum_b c_b
 \frac{\lambda_b(x)\lambda_b(z)}{\lambda_b(\tilde y)}L_b^\top L_b\right]_{AA}
 \in 2R .                                                       \tag{5}
$$

## 4. 把误差也写成整因式

将 $(x,p)$ 作为一个大行指标，其中 $x$ 先遍历基标签，$p$ 遍历 $Q$ 的列。列指标同理。定义对称大矩阵
$$
 K(x,z)=Q^\top(\iota^\top B_xB_y^{-1}B_z\iota-M_x M_y^{-1} M_z)Q.
$$
由于 $B_x\iota Q-\iota M_x Q$ 的所有列共用一个 $O(h)$ 维空间，展开乘积时含该差的各项在大矩阵上秩均是 $O(h)$。又 $\iota^\top B_y^{-1}\iota-M_y^{-1}$ 的秩为 $O(h)$，因为 $B_y$ 与 $M_y$ 直和低层单位阵之差只有固定端和低层行列。故 $\operatorname{rank}K=O(h)$。

取
$$
 L_{\mathrm{low}}(x,z)=\sum_{|b|\le8} c_b
 \frac{\lambda_b(x)\lambda_b(z)}{\lambda_b(\tilde y)}
 Q^\top L_{b,J}^\top L_{b,J}Q.
$$
每个 $b$ 只贡献一个大矩阵的秩一项。由 (5)，十一层及更高层全偶。九、十两层与 (4) 右边第一项模 $2R$ 一致，十层只需 (3) 的模二同余，因为 $c_b=\pm1$，九层系数是 $\chi/2$，所需的三组权重和两侧行向量都有模四同余。故 $(K-L_{\mathrm{low}})/2$ 是整对称矩阵，秩 $O(h)$。取其列空间的饱和格基 $V_1$ 和整左逆 $V_1^-$，则它等于 $V_1 S_1 V_1^\top$，其中 $S_1=V_1^-((K-L_{\mathrm{low}})/2)(V_1^-)^\top$ 整。将 $V_1$ 按 $x$ 分块，线性扩张。由于 $L_{\mathrm{low}}(x,z)=L_{\mathrm{low}}(z,x)$，交替化后这组附加列与 (4) 的 $m$ 列合并，即得 (1)。

## 5. 验证高层补主元

[独立检查](check_pivot.py) 在 $(k,d)=(4,2),(5,2),(6,4),(7,4)$ 各造 12 个主元，强制至少一个原高层求值为非单位。保留空间上的三片各加独立偶扰动，左边用二幂环消元直接取逆，右边补齐高层再逐项求值。式 (5) 的 48 组测试均通过。命令为 `python -I -B -X utf8 check_pivot.py`。此处额外测试非对称扰动仅针对式 (5)，共同的对称因式仍使用原对称提升。
