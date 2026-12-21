# 三轴共同读出的精确上界

[初版引理](triple.md) 的 $3d$ 可以改为 $2d$，而且无需正定性。记三轴在共同读出上的因子为 $X,Y,Z\in\mathbb Q^{t\times r}$，取 $d=r-t$。标签线性组合 $u$ 在三轴上的权重分别为有理线性向量 $a(u),b(u),c(u)\in\mathbb Q^r$。令 $D_a(u)=\operatorname{diag}(a(u))$ 等。

**条件。** 对每个 $u$，三张双侧压缩矩阵
$$
 X D_c(u)Y^\top=X D_b(u) Z^\top=Y D_a(u) Z^\top=H_u
$$
相等且对称，且至少有一个 $H_u$ 可逆。因而三因子满行秩。令
$$
 E(u)=
 \begin{pmatrix}D_c(u)Y^\top-D_b(u)Z^\top\\
 D_a(u)Z^\top-D_c(u)X^\top\\
 D_b(u)X^\top-D_a(u)Y^\top\end{pmatrix}.
$$
则对任意标签基 $e_i$ 均有
$$
 \boxed{\operatorname{rank}\operatorname{vstack}_i E(e_i)\le2(r-t).}\tag{1}
$$
如果前三个块分别左乘 $\widehat X,\widehat Y,\widehat Z$，读出更多输出行，此上界不变。它控制的是所有方向合起来的行空间。

## 1. 先选一个共同标签

删除在三轴全部标签上恒为零的项。各 $H_u$ 不变，$E(u)$ 仅删去零行，纵拼的秩不变。证明时先用剩下的项数作 $r$，最终放宽回原来的 $r$。取一个有理 $u$，使 $H_u$ 可逆，同时每个位置 $j$ 上的三元组
$$
 d_j=(a_j(u),b_j(u),c_j(u))
$$
都不全为零。行列式和每个位置任取一个不恒零的分量是有限个非零多项式，取其乘积即可。**允许某个分量乃至某轴整组标签全为零。**

令 $W=\ker E(u)$，$w=t-\dim W$。向量 $p$ 属于 $W$ 恰当且仅当每个位置 $j$ 都有
$$
 ((X^\top p)_j,(Y^\top p)_j,(Z^\top p)_j)=\lambda_j(p)\,d_j .
$$
因为这是两个三元组的叉积为零，且 $d_j\ne0$。标量 $\lambda_j(p)$ 唯一并线性依赖于 $p$。

## 2. 三个核之间的线性约束

定义
$$
 \mathcal K=\ker X\oplus\ker Y\oplus\ker Z,\qquad
 \Phi(\xi,\eta,\zeta)=D_a(u)\xi+D_b(u)\eta+D_c(u)\zeta
 \quad\text{在 }\mathcal K\text{ 上}.
$$
有 $\dim\mathcal K=3d$，并且
$$
 \operatorname{rank}\Phi=d+w .\tag{2}
$$
证明这个等式的关键是保留三套因子的公共来源。若 $\lambda$ 正交于 $\operatorname{im}\Phi$，则存在唯一的 $p,q,l$ 满足
$$
 D_a(u)\lambda=X^\top p,\quad D_b(u)\lambda=Y^\top q,\quad
 D_c(u)\lambda=Z^\top l .
$$
由 $ZD_b(u)X^\top p=ZD_a(u)Y^\top q$ 得 $H_u p=H_u q$，循环同理，故 $p=q=l$。这正说明 $p\in W$，且 $\lambda_j=\lambda_j(p)$。反过来每个 $p\in W$ 如此产生的 $\lambda$ 都正交于 $\operatorname{im}\Phi$。两者互逆，正交补维数为 $t-w$，故 (2) 成立。

## 3. 再选一个标签

对任意 $v$，$E(v)$ 的像包含在 $\mathcal K$ 中，由三对压缩矩阵相同且对称直接得到。对 $p\in W$，$E(v)p$ 在位置 $j$ 的三分量是 $\lambda_j(p)$ 乘以
$$
 d_j\times (a_j(v),b_j(v),c_j(v)).
$$
它与 $d_j$ 正交，故 $E(v)W\subseteq\ker\Phi$。由 (2) 得 $\operatorname{rank}(E(v)|_W)\le 2d-w$。

每个位置的叉积要么恒零，要么可以选 $v$ 使之非零。再用一次有限个非零多项式乘积，**一个** $v$ 即可同时保留所有不恒零的位置。此时 $E(v)|_W$ 在每个有效位置的行张成的正是 $\lambda_j|_W$，所以它和所有标签在 $W$ 上纵拼的核完全相同。最后把定义域从 $W$ 扩回去最多增加 $w$ 秩，得到 $w+(2d-w)=2d$。证毕。

还可直接读出 $w\le d$。事实上 $E(u)$ 的全部像本就在 $\ker\Phi$ 中，由 $w\le2d-w$ 即得。因此一般的单个读出有 $d$ 的界，两个一般读出足够控制整个族。

## 4. 为什么抽象常数 2 不能下降

取 $t=2,r=3$，$v=(1,1,1),p=(1,-1,0),n=(1,1,-2)$。令 $X=Y$ 的两行是 $v,p$，$Z$ 的两行是 $v,p+n$。三轴空权重都是 $v$，另一标签权重为 $a_1=b_1=p,c_1=p+n$。空切片是 $\operatorname{diag}(3,2)$，第二个压缩切片也三边相同且对称。第一族差在两个标签分别是 $-n^\top e_2^\top$ 和 $n^\top e_1^\top$，故纵拼秩为 $2=2d$。

再给一个含整组零标签的例子。写 $X=[e_1,e_2,0]$，$Y=[e_1,e_2,e_1]$，$Z=[e_1,e_2,e_2]$。前两项三轴标签均为 $(1,0)$，第三项标签分别为 $(0,0),(1,0),(1,1)$。空切片为单位阵，另一压缩切片为零。第一族第三行在两个标签依次为 $e_1^\top-e_2^\top,e_1^\top$，纵拼再次取等。只需在 $X$ 增加一个读出第三项的输出行，这两个方向便都可见。

[精确测试](verify_joint.py)核对两个例子、含三基权重同时为零的换基、以及更高维直和。这里证明的是抽象引理常数最优。配对类的真实最小成本还会受到添位结构等其他约束。
