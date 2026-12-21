# 0731 的四路混合可以原位给出共享核心

**结论。** 在舍入前、左右独立的实双线性模型中，取 $n$ 个二元向量、同一对可变系数。完整旋转核心加上两坐标按同一矩阵 $D$ 混合的额外读数，恰需 $3n+\operatorname{rank}D$ 项。单用 post 外积只能把这个问题作为输出投影。使用四路 comb，可以让原始槽 0 的前两行直接给核心，第三行直接给额外读数，第四行是固定线性组合。构造保留槽 0 全部坐标，兼容混合矩阵的两种转置约定。

## 1. 哪种 D 收费

令 $v=(v_1,\ldots,v_n)$，每个 $v_j\in\mathbb R^2$，$K_0=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$，$K=I_n\otimes K_0$。要求全部
$$
 z=(aI+bK)v,\qquad e=a(D\otimes I_2)v .
$$
这里 $a,b$ 与 $v$ 独立。由 [共享系数定理](shared.md)，商读数的行空间 $W=\operatorname{row}(D\otimes I_2)$ 对右乘 $K$ 不变，维数 $2\operatorname{rank}D$，得到上述价格。只需实际交付 $D$ 的一组行基所对应的 $2\operatorname{rank}D$ 张片，再由线性重组恢复全部 $e$。

若改要 $(D\otimes I_2)z$，额外成本为零。若只要 $a\sum_j D_{ij}v_{j,0}$，则 $W\cap WK=0$，也不加项。只说“用 $D$ 耦合”不能唯一决定价格。

## 2. 外积投影和完整槽 0 有不同的价格

仓库 `outputs/KernelFinder/ascend/p03/invariants.py::fp64` 使用的舍入前局部式为 $Y=CR+p x^\top$，之后有 BF16 转换。`measure.py::native` 的返回位置 0 为完整四路残差。探针使用对称混合矩阵，单靠该探针不能辨别 $C$ 与 $C^\top$。

取 $R=0,p=(a,b,0,0)^\top$，支路 $x$ 前 $2n$ 个坐标为 $v$，其余为零。完整槽 0 暴露 $av,bv$ 全部 $4n$ 个独立坐标积。由输出展平和直接实现，精确成本为 $4n$。即使加上前述 $z,e$，这个数也不变。只在要求缩减为 $z,e$ 时才得到 $3n+\operatorname{rank}D$。若 $D$ 不满列秩，把后者套给完整外积会低估。要让 post 的四个数均严格为正，也可取 $p=(a,b,a,b)^\top$ 且 $a,b>0$。

## 3. 直接放入 2×2 主子块的障碍

任意实非负二阶矩阵 $M$ 的特征值判别式为
$$
 (M_{11}-M_{22})^2+4M_{12}M_{21}\ge0.
$$
当 $b\ne0$ 时，$aI+bK_0$ 的判别式是 $-4b^2$。因此非负 comb 不能把这个实旋转原样装入任一二阶主子块。若限制在两路且行列和均为 1，则只剩一个实自由度。同样不能把 #38 原先的 $J$ 直接当实数域不可约例子，其特征多项式在实数域分裂。

## 4. 四通道上的显式构造

取 $H=4096,\ 1\le n\le H/2$，行索引从 1 开始。令
$$
 Q=\begin{pmatrix}1&0&0\\0&1&0\\0&0&1\\-1&-1&-1\end{pmatrix},
 \quad T=Q(Q^\top Q)^{-1},\quad
 P_0=\tfrac14{\bf1}{\bf1}^\top,\quad S=\operatorname{diag}(1,-1).
$$
有 $Q^\top T=I_3,\ {\bf1}^\top T=0$。令
$$
 M=\operatorname{diag}\big((aI+bK_0)S,a\big)
 =\begin{pmatrix}a&b&0\\ b&-a&0\\0&0&a\end{pmatrix},\qquad
 C=P_0+Q M Q^\top.
$$
矩阵 $C$ 对称，行列和均为 1。当 $|a|,|b|\le1/32$ 时，扰动每项绝对值至多 $5/32$，因此所有元素至少 $3/32$。系数仍能在一个开集内独立变化。

取 $V\in\mathbb R^{2\times H}$ 的前 $n$ 列为 $v_j$，其余列为零。令 $D_0$ 为 $D$ 的一组独立行组成的矩阵。取 $f\in\mathbb R^{1\times H}$ 前 $2\operatorname{rank}D$ 个位置为 $(D_0\otimes I_2)v$ 的坐标，其余为零。让支路 $x=0$，残差一次性线性编码为
$$
 R=T\begin{pmatrix}SV\\ f\end{pmatrix}.
$$
于是无须对槽 0 做投影，
$$
 \boxed{ C R=C^\top R=Q\begin{pmatrix}(aI+bK_0)V\\a f\end{pmatrix}. }
$$
前两行原位给出全部 $z$，第三行原位给出独立的 $e$，第四行是前三行之和的相反数。其余位置全部确定。这里 $Q$ 给出的是输入混合矩阵的构造，左上 $2\times2$ 子块本身不是旋转。

**下界和上界完全对应。** 完整 $Y$ 可以读回 $z,e$，又能从它们线性重建，故两个问题有同一双线性秩。尽管 $C$ 带有常量项，$P_0R=0$。把任意对 $C,R$ 的双线性分解代入，取关于 $a,b$ 的一次齐次部分，每项至多留下一个乘积。开集上的实多项式恒等已足够。这是对给定编码后问题的精确价格，也是对任何处理全部此类输入的通用双线性算法的下界。没有给未限制的 $4\times4$ 乘 $4\times4096$ 矩阵问题定价。

**更一般的余项。** 对任意新增 $aAv+bBv$，只需把 $f$ 换成 $A-BK^{-1}$ 一组行基乘 $v$。行数至多 $2n$，因此放得下。利用核心恢复被消去的 $b$ 项，完整槽 0 的价格正是 [shared.md](shared.md) 中的 $3n+\tfrac12\dim(W\cap WK)$。若取 $n=2048$，核心为 6144 项，两张全局和为 6145 项，逐对完整补齐为 8192 项。

## 5. 与实际数值链条的界线

* 对探针里的理想实数 softmax 和 $\epsilon$ 归一化也能说明相容性。取 $\epsilon=10^{-6}$，每行 logits 设为 $\log((1+4\epsilon)C_{ij}-\epsilon)$。括号内为正、每行和为 1。softmax 再加 $\epsilon$ 得 $\gamma_0 C$，其中 $\gamma_0=1+4\epsilon$。每次行或列归一化后仍为 $\gamma_{j+1}C$，$\gamma_{j+1}=\gamma_j/(\gamma_j+\epsilon)$。一次列归一化再做 19 对行列归一化后为 $\gamma_{39} C$，将残差预除固定的 $\gamma_{39}$ 即可保持上述理想等式。这只证明对自由 logits 的相容性。
* 0731 的 `measure.py::operands` 常规探针将 $C$ 固定成 $0.5I+0.125{\bf1}{\bf1}^\top$。该固定输入族没有两个自由混合参数。真实上游的 logits 与残差有关，不能由接口形状推断上述编码在模型轨迹中可达。即使可达，也还要检查 BF16、FP32、运算顺序及其他返回槽。全文没有声称在线提速或逐位等价。
* 实数非负性、$1/4$ 和 $T$ 的构造不适用于模 $2^w$ 的纯字证明。本页也没有使用未验证的设备执行。

## 6. 仅用标准库的独立检验

下面按列直接测试三种输入基向量和九个系数组合。用有理数核对 39 步尺度、对称性、正性、行列和及四行全部输出。测试直接检查 softmax 所需的概率向量，不尝试用有限精度计算对数。实际运行通过 27 组。

~~~python
from fractions import Fraction as F
from itertools import product

eps = F(1, 10**6)
gamma = 1 + 4*eps
for _ in range(39):
    gamma /= gamma + eps

Q = [[1,0,0],[0,1,0],[0,0,1],[-1,-1,-1]]
def dot(u,v):
    return sum(x*y for x,y in zip(u,v, strict=True))
def action(A,v):
    return [dot(r,v) for r in A]
def check(a,b):
    M = [[a,b,0],[b,-a,0],[0,0,a]]
    C = [[F(1,4)+dot(r,action(M,s)) for s in Q] for r in Q]
    assert C==list(map(list,zip(*C)))
    for row in C:
        assert sum(row)==1 and min(row)>=F(3,32)
        probs = [(1+4*eps)*t-eps for t in row]
        assert sum(probs)==1 and min(probs)>0
    for j in range(3):
        x,y,f = [int(k==j) for k in range(3)]
        t = [x,-y,f,0]
        R = [(z-F(sum(t),4))/gamma for z in t]
        z1,z2,z3 = a*x-b*y,b*x+a*y,a*f
        assert [gamma*z for z in action(C,R)]==[z1,z2,z3,-z1-z2-z3]

for a,b in product([F(-1,32),F(0),F(1,32)],repeat=2):
    check(a,b)
print("27 exact column checks passed")
~~~
