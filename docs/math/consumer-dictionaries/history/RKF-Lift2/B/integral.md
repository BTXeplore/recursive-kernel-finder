# 空主元的共同因式还可逐因子约化

这是 [有理提升](README.md) 的加强，仍用偶数 $k$，保留一次余维 $O(h)$ 的固定压缩 $Q$。下面的 $Q$ 只需消去固定端，无须为主元再缩小。定义 $H=B_\emptyset$，$\iota:J\hookrightarrow\mathbb Q^n$，$R=\mathbb Z_{(2)}$。

**结论。** 对正文同一份整数提升存在 $R$ 上线性的因式 $U_x$ 和固定的 $R$ 上对称阵 $S$，阶数至多 $M/2+O(h)$，使
$$
 Q^\top\iota^\top\frac{B_x H^{-1} B_z-B_z H^{-1}B_x}{2}\iota Q
 = U_x S U_z^\top-U_z S U_x^\top .
$$
这是精确有理恒等式，因子本身可以同时模 $4$、模 $8$ 或模任意 $2^a$。$Q$ 可取饱和格基，所以约化不损失维数。未承诺这些因子约化后逐列等于指定的某个分解，只固定了张量模板。

## 1. 不把两个平方分开约化

记 $F_0=\binom DG$，$F=\binom{F_0}W$，均用正文 (4) 的行向量约定。$F_0$ 模二为 $Z_0$。令 $M_x$ 为正文 (5)、(6) 直接给出的 $J$ 上模型，尚未补回低层和固定端。它具有统一形式
$$
 M_x=F^\top H_x F,\qquad
 H_x=
 \begin{pmatrix}
 t_x&0&0\\
 0&-u_x/2&-2g_0\Gamma_x\\
 0&-2\Gamma_x g_0^\top&-2a_x
 \end{pmatrix},\quad a_x=g_0^\top u_xg_0 .
$$
$t_x,u_x,\Gamma_x$ 对角且整，$t_x\equiv\operatorname{diag}\lambda_T(x)\bmod2$，$u_x\equiv\operatorname{diag}\lambda_U(x)\bmod4$。$J$ 外取正文 (5) 的 $t,u',\Gamma$。$J$ 内由 (6) 取 $t_x=\operatorname{diag}(\omega_t(Dx)_t)$，$u_x=-2\eta\operatorname{diag}(Gx)$，$\Gamma_x=-2\eta\operatorname{diag}(Wx)$。空标签的 $H_0=\operatorname{diag}(I,-u_0 I/2,-2u_0 I)$，$u_0$ 是正文末节的奇标量。故 $T_x=H_xH_0^{-1}$ 在 $R$ 上有定义，并且 $H_x H_0^{-1} H_z$ 关于 $x,z$ 对称。最后一点在每个配对的二维块上即两个标量阵和同一固定非对角阵的线性组合可交换。

设 $N_*=\binom{-F_0^{-\top}W^\top}I$，其列基张成 $\ker F^\top$。$M_0$ 可逆，因为前两组行单独的 Gram 阵可逆且逆在 $R$ 中，加上 $-2u_0 W^\top W$ 仍然可逆。按互补投影或直接乘法有
$$
 \Omega=H_0-H_0 F M_0^{-1}F^\top H_0
       = N_* (N_*^\top H_0^{-1} N_*)^{-1}N_*^\top .
$$
中间待求逆矩阵是 $-I/(2u_0)$ 加整阵，所以 $\Omega/2$ 具有 $R$ 上宽度 $m=M/2$ 的因式。于是
$$
 M_x M_0^{-1} M_z
 =F^\top H_x H_0^{-1} H_z F -F^\top T_x \Omega T_z^\top F .       \tag{1}
$$
第二项除二后已满足所需因式，第一项在交替化中抵消。

## 2. 补回固定端后消除最后的分母

把所有标签和 $Q$ 的列号合并为大矩阵行号 $(x,p)$，右边类似为 $(z,q)$。只对原始基标签列出矩阵，随后线性扩张。记
$$
 K(x,z)=Q^\top\big(\iota^\top B_x H^{-1} B_z\iota-
                       M_x M_0^{-1} M_z\big)Q .
$$
这张大矩阵的有理秩是 $O(h)$。事实上 $B_x\iota Q-\iota M_x Q$ 对所有 $x$ 的列都落在同一个 $O(h)$ 维空间，来自低层和固定端。另有 $\iota^\top H^{-1}\iota-M_0^{-1}$ 秩 $O(h)$，因为把 $M_0$ 与任意低层单位阵直和后，相对 $H$ 仅差秩 $O(h)$。将二次乘积展开即证。

不能直接把 $K$ 的低秩因式除二。先减去在交替化中消失的低层求值项
$$
 L(x,z)=\sum_{|b|\le8}(-2)^{|b|-10}\lambda_b(x)\lambda_b(z)
 Q^\top L_{b,J}^\top L_{b,J}Q .
$$
大矩阵 $L$ 的秩仍为 $O(h)$。下面证明 $K-L$ 逐项在 $2R$ 中。

* 完整乘积 $B_x H^{-1} B_z$ 模 $2R$ 等于理想完整求值乘积。确切说，是两者之差在 $2R$。先用 $B_x-B_x^0\in 2R$，$H-B_\emptyset^0\in4R$ 及理想切片左右乘理想空逆后均整，可换回理想截断乘积。再补齐遗漏中间层，遗漏层 $d>10$ 的权重为 $(-2)^{d-10}$，两侧归一算子整。完整乘积由逐位求值得到正文 (1) 中把 $\lambda_b(x)$ 换成 $\lambda_b(x)\lambda_b(z)$ 的式子。
* 模型乘积由本页 (1) 可丢掉含 $\Omega$ 的项。$H_x H_0^{-1}H_z$ 的 $TT$ 块是 $t_x t_z$，$UU$ 块是 $-u_xu_z/(2u_0)$ 加偶整阵，其余非零块均为偶整阵。这里 $u_0\equiv1\bmod4$，$D\equiv L_T\bmod2$，$G\equiv L_U\bmod4$。因此模型乘积和完整求值的九、十两层之差在 $2R$ 中。
* 高于十层的求值项已在 $2R$ 中。剩下的正是 $L$。

故 $(K-L)/2$ 是 $R$ 上的对称大矩阵，有理秩 $O(h)$。取其列空间的饱和 $R$ 格基 $V$，存在 $R$ 上的左逆 $V^-$。于是该矩阵精确等于 $V S_1 V^\top$，其中 $S_1=V^-((K-L)/2)(V^-)^\top$ 仍在 $R$ 上。按标签拆开 $V$，就得到共同的附加 $O(h)$ 列。由于 $L(x,z)=L(z,x)$，交替化后与第一节的 $m$ 列合并即证。
