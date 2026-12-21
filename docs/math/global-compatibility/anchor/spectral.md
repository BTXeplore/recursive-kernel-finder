# 近饱和的直接缺口检验：交换子加不分裂谱

本页只用两个锚。固定精确有理切片族，允许非对称有理分解。给 $r=n+s$ 项的候选预算。取泛型主元 $p$，$A_i=B_p^{-1}B_i$，$K_{ij}=[A_i,A_j]$，在有理函数域 $F$ 上计算。主元可取全部待检标签的泛型组合，使所有非零项的主元读数都非零。下文另外说明主元限在核心时，如何支付不可见列的成本。

## 1. 有限参数判据

任取 $a,b,z$。记
$$
 r_2=\operatorname{rank}K_{ab},\quad
 \delta=2s-r_2,\quad
 l=\operatorname{rank}[K_{az}\ K_{bz}],\qquad
 j=\operatorname{rank}\begin{bmatrix}K_{az}\\K_{bz}\end{bmatrix}.
$$
对 $A_z$ 的每个次数大于一的不可约特征因子 $f$，计算 $\dim\ker f(A_z)/\deg f$，取最大值 $m_z$，无此因子时置零。特征零下这就是任一非基域特征值的最大几何重数。定义
$$
 \kappa=\min\{(2l+j)/3,(l+2j)/3\}.
$$
则任何分解都满足
$$
 \boxed{\displaystyle
 s\ge\left\lceil\frac{r_2+\max(0,m_z-\lfloor\kappa\rfloor)}2\right\rceil .} \tag{1}
$$
特别地 $K_{az}=K_{bz}=0$ 时，非分裂重数直接加在 $r_2$ 上。该式可同时对任意稠密 $z$ 取最大值，不能把各自的增量相加。

**证明。** 共同有理对角化扩张记为
$$
 D_i=\begin{pmatrix}A_i&U_i\\ V_i&H_i\end{pmatrix},\qquad
 K_{ij}=U_jV_i-U_iV_j .
$$
令 $u=\operatorname{rank}U_z,\ v=\operatorname{rank}V_z$。因 $[U_a,U_b]$ 横拼和 $V_a,V_b$ 纵拼的秩均至少 $r_2$，故
$$
 2v-\delta\le\operatorname{rank}[U_aV_z\ U_bV_z]\le u+l .
$$
左侧来自在 $\operatorname{im}V_z\oplus\operatorname{im}V_z$ 上应用横拼映射，右侧由交换子方程得到。转置同理 $2u-\delta\le v+j$。消去得
$$
 v\le\delta+(2l+j)/3,\qquad u\le\delta+(l+2j)/3.
$$
若 $A_z x=\theta x$ 且 $V_z x=0$，则 $(x,0)$ 也是 $D_z$ 的特征向量。对 $\theta\notin F$ 不可能有非零这样的向量，因为整个 $D_z$ 在 $F$ 上有分裂谱。在代数闭包取维数即 $m_z\le v$，用转置得 $m_z\le u$。代入即证。

**非平凡 Jordan 块，商空间加强。** 固定 $\theta\in F$，令
$$
 N=A_z-\theta I,\qquad E=\ker N,\quad Y=E\cap\operatorname{im}N,\qquad
 j_\theta=\dim Y=\dim\ker N^2-\dim\ker N .
$$
最后一个等式由 $N:\ker N^2\to Y$ 满射得到。以下写 $V=V_z$。对 $y\in Y\cap\ker V$，任选 $Nx=y$，定义
$$
 \psi(y)=Vx\bmod V(E)\ \in\operatorname{im}V/V(E).
$$
原像之差在 $E$ 内，因此这个映射良定义且线性。若 $\psi(y)=0$，有 $e\in E$ 使 $V(x-e)=0$。那么
$(D_z-\theta I)(x-e,0)=(y,0)$，且 $(D_z-\theta I)(y,0)=0$。因 $D_z$ 可对角化，像与核交为零，必有 $y=0$。故
$$
 j_\theta-\operatorname{rank}V(E)\ \le\
 \dim(Y\cap\ker V)\ \le\ v-\operatorname{rank}V(E).
$$
转置同理，得到 $j_\theta\le\min(u,v)$。这是对先前 $j_\theta\le2\min(u,v)$ 的加强。下文统一设
$$
 m=\max\big(\{m_z\}\cup\{j_\theta:\theta\in F\}\big).
$$
式 (1) 可用 $m$ 代替 $m_z$，且另有 $s\ge m$。不同特征值的读数取最大值，不作求和。

## 2. 主元不可见列不需要重复计费

假定主元 $p$ 可逆，核心方向 $a,b$ 在主元权重为零的每一项上权重也为零。这对核心内泛型主元自动成立，$z$ 不必在核心里。把主元权重为零的 $t$ 项先取出，剩余项按第 1 节得到宽度 $s-t$ 的扩张。用撇号指剩余分解，则
$$
 A_a=A'_a,\quad A_b=A'_b,\quad A_z=A'_z+XY,
 \quad X\in F^{n\times t},\quad Y\in F^{t\times n}.
$$
可直接把不可见项的左、右因子写成 $X,Y$，主元逆和 $z$ 权重吸收进因子。也可取更短的秩分解并补零。定义宽度恰为 $s$ 的矩阵
$$
 U_z=[U'_z,\ X],\quad V_z=\binom{V'_z}{Y},\qquad
 U_i=[U'_i,\ -A_iX],\quad V_i=\binom{V'_i}{-YA_i}\quad(i=a,b).
$$
则
$$
 K_{iz}=U_zV_i-U_iV_z,\qquad K_{ab}=U'_bV'_a-U'_aV'_b .
$$
第一式的附加项是 $A_iXY-XYA_i$。**第二式必须用撇号**，不假设补上的两块构成完整交换扩张。由于横拼 $[U_a,U_b]$ 与纵拼 $[V_a;V_b]$ 分别包含原来的拼接，秩仍至少 $r_2$，第 1 节的两条矩形秩不等式原样成立。

对谱项也可直接使用未扰动的 $A_z$。若 $V_zx=0$，则 $V'_zx=Yx=0$，所以真实的可见扩张满足
$$
 D'_z(x,0)=(A_zx,0).
$$
这正是前面非分裂证明和商空间证明在输入向量上用到的全部性质。转置侧用 $U_z^\top x=0$ 同理。因而仍有 $m\le\min(u,v)$，不需单独为每个检验加 $t$ 次。记核心真实最小成本 $n+s_C$，得到
$$
 \boxed{\displaystyle
 s-s_C\ge\max\!\left(0,\ m-s_C,\
 \left\lceil\frac{m-\lfloor\kappa\rfloor-(2s_C-r_2)}2\right\rceil\right). }\tag{2}
$$
它包含旧版仅用 $m_z$、分母为 4 的较弱结论。此前增长的原因是对谱、横拼、纵拼分别支付了不可见项的秩。这里一次把不可见项并入 $U_z,V_z$，分母回到 2。若固定特例主元上有项权重为零、在 $a$ 或 $b$ 上却非零，这一证明不适用；可改取含这两方向的泛型主元并重算读数。

## 2.1 再读交换子的左右核

记 $K=K_{ab}$。取右侧子空间 $W=\ker K$。对非基域特征值 $\theta$，在代数闭包计算
$$
 m_R(\theta)=\dim(W\cap\ker(A_z-\theta I)).
$$
对 $\theta\in F$，写 $N=A_z-\theta I$，定义
$$
 m_R(\theta)=\dim\big(W\cap\ker N\cap N(W)\big).
$$
令 $m_R$ 为其最大值。把 $K,A_z$ 同时转置得到 $m_L$。这里不要求 $W$ 不变。对 Jordan 项要让两个链向量同时属于 $W$，不能只要求链头在 $W$。

重复商空间证明，改用 $x\in W$、$E=W\cap\ker N$，映射的陪域为 $V_z(W)/V_z(E)$。非分裂项直接取核。故
$$
 m_R\le\operatorname{rank}(V_z|_{\ker K}),\qquad
 m_L\le\operatorname{rank}(U_z^\top|_{\ker K^\top}).
$$
右边第二个量恰等于 $\dim(\operatorname{im}U_z+\operatorname{im}K)-r_2$。

现在 $\operatorname{im}K\subseteq\operatorname{im}[U_a,U_b]$，即使第 2 节需要不可见列也成立。对 $[U_a,U_b]$ 模去 $\operatorname{im}U_z$ 再取秩，一方面至少为 $r_2-u+m_L$，另一方面在 $(\operatorname{im}V_z)^{\oplus2}$ 上通过 $[K_{az},K_{bz}]$ 因式分解，秩至多 $l$，其余输入至多 $2(s-v)$ 维。转置侧同理，得到
$$
 2v\le\delta+u+l-m_L,\qquad
 2u\le\delta+v+j-m_R.
$$
因此式 (1)、(2) 可再把 $\kappa$ 换成
$$
 \boxed{\displaystyle
 \kappa_*=\min\left\{
 \frac{2(l-m_L)+(j-m_R)}3,\
 \frac{l-m_L+2(j-m_R)}3\right\}. }\tag{3}
$$
$\kappa_*$ 可以为负，不应截成零。若 $K_{az}=K_{bz}=0$，且两侧核均保留了整个谱障碍，即 $m_L=m_R=m$，则
$$
 \boxed{\displaystyle s\ge\lceil r_2/2\rceil+m.}\tag{4}
$$
这时原来的交换子费用与谱费用可直接相加。[实例与核验](jordan.md) 给出同时有非零交换子、非零谱障碍、主元不可见项的取等例。

## 3. 非平凡读数与限制

取 [零余量例](zero-slack.md) 中的 $t$ 份基本块，仅把二阶单位加入核心，把 $J$ 留作新增方向。此核心恰需 $n+t$ 项。在全标签泛型主元下，$r_2=2t,\ l=j=0,\ m_J=1$，式 (1) 推出还需至少一项，恰好达到真值。若新增方向在 $L$ 个二阶块上重复同一个 $J$，则 $m_J=L$。直接用式 (1) 至少加 $\lceil L/2\rceil$ 项。进一步，三锚的交换子全部来自原基本块，两个核保留完整尾块。式 (4) 将下界提高到 $L$，逐块三项的上界恰好取等。重复 Jordan 块也有同一精确值，见 [jordan.md 第 2 节](jordan.md)。

谨慎使用这个例子。单独测不可约谱也不够；[旧剪切例](gap.md) 的所有特征值都已分裂，许多标签的联合代价仍然累积。对自由模提升，需另证不分裂和秩读数在所有允许的高位下都保留。固定提升的结果仅排除该份提升。
