# 指定三边配对提升的共同分解需要额外十次项

设 $N=\binom{k}{10}$，$M=\binom{k}{9}$，$n=\sum_{s=0}^{10}\binom ks$，$\ell=2b=M-O(k^8)$，$m=N+\ell$，$\tau=r-m$。采用[三轴四块文](../../RKF-Extension/obstruction/triangle.md)中的三边精确单点形式。允许三条边独立选择配对、上半和下半以及方向。每一轴的空和单点标签可以在所截的 $m$ 维坐标以外，所有没规定的条目任意。

**结论。** 对 $k\ge19$，任何满足上述条件、秩为 $r$ 的有理三阶张量都满足
$$
 \boxed{\tau\ge\frac{k-9}{80}\ell-\frac52\ell,\qquad
 r\ge \frac98 n-O(M).}
 \tag{A}
$$
特别地，指定配对提升不能以 $n+O(M)$ 项同时实现三边，即使任意重填其余全部条目。这个结论超过了原先希望的 $n+M-O(k^8)$。它只针对三组精确单点方块，不能据此提高原同余问题的无条件下界。

* [十元上影改进](shadow.md)将 (A) 中的 $9/8$ 提高到 $1+(1-(3/4)^{10/9})/2\approx1.1367972$。
* [只取十层和允许误差](robust.md)给出新、旧两种精确有理代表的验证，并覆盖平均每张单点切片改动 $o(M)$ 秩的邻域。
* [基切片与六组四块补全](defect.md)说明三组 $\rho$ 可以同时等于 $\tau$，但八点例的两组四块共用同一左因子时，七维不能完成补全。见[有理数检查器](verify.py)。

## 1. 共同分解额外给出的行空间约束

设两组 $m$ 阶方阵 $A_i,B_i$ 来自同一份 $r$ 项三阶张量分解的两个方向。它们有公共行轴，两个列轴分别取各自的 $m$ 个固定读出。允许每组分别右乘一个固定的可逆矩阵，例如将各自的可逆基切片化为单位阵。设 $\Delta_i=A_i-B_i$，令
$$
 d=\max_{\alpha\in\mathbb Q^k}\operatorname{rank}\sum_i\alpha_i\Delta_i,\qquad
 s=\operatorname{rank}\begin{pmatrix}\Delta_1\\ \vdots\\ \Delta_k\end{pmatrix}.
$$
则
$$
 \boxed{s\le2(d+\tau).}
 \tag{B}
$$

**证明。** 由共同分解，存在同一 $m\times r$ 矩阵 $X$，以及固定的 $r\times m$ 矩阵 $Y,Z$，使
$$
 \Delta_i=X T_i,\qquad
 T_i=\operatorname{diag}(a_i)Y-\operatorname{diag}(b_i)Z.
$$
两组右乘矩阵都已吸收到 $Y,Z$ 内。有可逆基切片保证 $X$ 满行秩。这里完全没有除以任何单项基权重，允许其为零。

对任意项号 $t$，所有 $T_i$ 的第 $t$ 行只在 $\langle Y[t,:],Z[t,:]\rangle$ 内变化，维数至多 2。因此可同时选两组一般有理系数 $\alpha,\beta$，使 $T_\alpha,T_\beta$ 的第 $t$ 行张成所有 $T_i$ 的第 $t$ 行，对所有 $t$ 成立。确切地，每个非零行族取一个见证其最大秩的非零子式多项式，有限个多项式之积非零，在无限域 $\mathbb Q$ 上能取非零值。

于是所有 $\Delta_i$ 的行空间之和包含于 $T_\alpha,T_\beta$ 两个行空间之和。每个 $T_\alpha$ 的秩至多 $\operatorname{rank}(XT_\alpha)+\dim\ker X\le d+\tau$，另一项同理，得 (B)。

这里用的是共同秩一分解逐项分离两个列轴的性质。即使三组右逆差 $\rho_X$ 足够大，甚至六组投影缺陷因子同时有解，也仍须满足 (B)。证明不要求任一 $\rho_X$ 很小。

## 2. 一般线性组合的秩至多 $2\ell$

固定一个兼有入边和出边的点作公共行轴 $X$。任何三点的赛事定向都存在这样的点。两条边都按 $X$ 作行轴阅读，必要时先对原切片作转置。令 $V$ 为保留的九元坐标空间，$\varepsilon:V\to W_{10}$ 为全添位，$\partial=\varepsilon^\top$，$L_i:V\to W_{10}$ 只添入 $i$。用各自空切片在右侧归一。指定单点式为
$$
 A_i^e=\begin{pmatrix}
 hD_i+a(L_i K_e\partial+\varepsilon J_e L_i^\top+\varepsilon C_{e,i}\partial)&qL_i\\
 L_i^\top&hP_i
 \end{pmatrix},
 \quad h=-6,\ q=-8,\ a=-4/3 .
$$
$D_i,P_i$ 是十层、九层的含位投影。$C_{e,i}$ 可任意。取 $A_i,B_i$ 为这两条边。令 $\Delta K,\Delta J,\Delta C_i$ 分别为相应参数差，则唯一可能非零的块为
$$
 \Delta_i[10,10]=a\big((L_i\Delta K+\varepsilon\Delta C_i)\partial
                    +\varepsilon\Delta J L_i^\top\big).
 \tag{C}
$$
对任何线性组合，第一项右因子固定，第二项左因子固定，故 $d\le2\ell$。若让九层对角块任意改动，仍有 $d\le3\ell$，仅改变 (A) 中的低阶项。

## 3. 纵拼所有单点差会显露十次项

在输入端仅取十层的 $\ker\partial$，损失至多 $\ell$。此时 (C) 只剩 $a\varepsilon\Delta J L_i^\top$。令 $H=\varepsilon\Delta J$，则
$$
 s\ge\operatorname{rank}\begin{pmatrix}H L_1^\top\\ \vdots\\ H L_k^\top\end{pmatrix}-\ell
 \ \ge\ \frac{k-9}{10}\operatorname{rank}H-\ell .
 \tag{D}
$$

第二个不等式可直接计数。先对 $H$ 选一组独立列，其九元集标签为 $\mathcal P$。对每个 $i$，$H L_i^\top$ 的列包含所有 $S\in\mathcal P$ 且 $i\notin S$ 的对应列，故各个块的秩之和至少为 $(k-9)|\mathcal P|$。另一方面，令 $W$ 为全部块行空间之和，选 $\dim W$ 个十元坐标使限制到它们在 $W$ 上单射。第 $i$ 块的行只支撑在含 $i$ 的坐标上，所以该块的秩至多为选中坐标中含 $i$ 的个数。每个十元坐标恰好被数十次，证得 (D)。

$k\ge19$ 时 $\varepsilon$ 单射。若 $F:W_8\to V$ 为全添位后限制到 $V$，有 $\partial\varepsilon=(k-18)I+FF^\top$ 正定。因此 $\operatorname{rank}H=\operatorname{rank}\Delta J$。

## 4. 配对强迫 $\operatorname{rank}\Delta J\ge\ell/4$

沿出边阅读时 $J_1=f_1H_1$，其中 $H_1=(-I\ I)$；沿入边转置阅读时 $J_2=f_2E_2^\top$，其中 $E_2^\top=(I\ I)$。两处 $f_e$ 都是下半坐标嵌入，各自写回共同九元坐标系。两核维数均为 $b$。第一核要求每对端点取相同值，第二核要求每对端点互为相反数。

两套配对并成若干交替环，共同边计作二环。在长度 $2u$ 的环上，绕一圈的乘数为 $(-1)^u$，故仅长度为四的倍数的环能对两核的交贡献一个维数。于是
$$
 \dim(\ker J_1\cap\ker J_2)\le\ell/4,\qquad
 \operatorname{rank}(J_1-J_2)\ \ge\ \operatorname{rank}(J_2|_{\ker J_1})\ \ge\ \ell/4 .
$$

结合 (B)、(C)、(D) 得 $2(2\ell+\tau)\ge (k-9)\ell/40-\ell$，这就是 (A)。最后用 $(k-9)M=10N$，$k(M-\ell)=O(M)$。

## 5. 适用边界

这是跨两组切片的共同分解障碍。仅给出基切片的分解，或某条边上的交换扩张、投影后的四块方程，均没有直接提供 (B) 用到的逐项结构。独立重选提升会改变 (C) 的精确条件。若每个单点各自增加低秩而彼此无关的误差，也不能直接把它们的平均秩代入 $d$，可以用所有误差的秩之和控制任意线性组合。
