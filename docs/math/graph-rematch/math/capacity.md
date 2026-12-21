# 空余隐藏列的精确容量

**三条公式都能达到，前提是第四路允许写平衡项。** 第三种契约还须允许空余列的前两路同时写出不同的系数乘积。以下保留完整四路槽，列内通道从 1 开始编号。地址方向沿用 [post.md](../../../../outputs/KernelFinder/ascend/p03/representation/POST.md)，实际混合为 $C^\top R$。

## 1. 定理与量词

固定一个 token，$1\le n\le H$，有 $n$ 个独立二元输入 $v_j$，其余 $H-n$ 列不带新自变量。所有列共用同一对独立系数 $a,b$。支路为零，物理 comb 的每行和精确为一。允许先用同一个固定的右侧线性编码将 $v\in F^{2n}$ 写到所有残差位置，包括跨列复制或求和。要求 $n$ 个活跃列的前两路原位输出 $z_j=(aI+bK_0)v_j$。第三路可自由编码，第四路由零和确定。计算对象为舍入前的齐次双线性输出，普通域上双线性乘积数为价格。

实数域取 $K_0=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$，有理数域也可取 $J=\left(\begin{smallmatrix}0&1\\1&1\end{smallmatrix}\right)$。两者在各自使用的域上均不可约可分。令 $D$ 为表中的容量，$d$ 留给实际商空间维数。

| 空余列四路的契约 | $D$ | 最大价格 | 达到 $4n$ 的条件 |
|---|---:|---:|---|
| $(0,0,0,0)$ | $n$ | $3n+\lfloor n/2\rfloor$ | 正整数 $n$ 下不可能 |
| $(0,0,u,-u)$ | $H$ | $3n+\min(n,\lfloor H/2\rfloor)$ | $2n\le H$ |
| $(u,w,t,-u-w-t)$ | $3H-2n$ | $3n+\min(n,\lfloor(3H-2n)/2\rfloor)$ | $4n\le 3H$ |

最大价格指先选合法编码，再对该编码的全部四路输出求最小乘积数，最后在编码间取最大。下文给出的同一正双随机矩阵族只需更换残差编码即可达到三种最大值。表中没有要求为每个给定的 comb 都达到最大值，也没有将所有编码同时交给同一套乘积字典。

## 2. 上限及固定编码的等号条件

因 $\mathbf{1}^\top C^\top R=\mathbf{1}^\top R$ 与 $a,b$ 无关，每列的齐次双线性部分之和为零。第四行不再增加独立读数。活跃列模掉核心后各余一个位置，空余列各余 0、1 或 3 个位置，得到表中 $D$。

记 $K=I_n\otimes K_0$。对额外读数 $aAv+bBv$，由核心消去 $BK^{-1}z$，商读数化为 $aPv$，其中 $P=A-BK^{-1}$。设 $W=\operatorname{row}P,\ d=\dim W,\ 2q=\dim(W+WK)$。由 [共享系数定理](../../../../outputs/KernelFinder/instruction_lab/consumer/SHARED.md)，确切价格是

$$
 r=3n+d-q,\quad d\le\min(D,2n),\quad q\ge\lceil d/2\rceil.
$$

所以最大附加价格至多 $k=\min(n,\lfloor D/2\rfloor)$。某个固定编码恰好达到此界，当且仅当 $W$ 含有维数 $2k$ 的 $K$ 不变子空间。因为 $W\cap WK$ 正是其中最大的这种子空间，维数 $2(d-q)$。当 $D=2k+1<2n$ 时最后一个单独读数可有可无。满价 $4n$ 则必须 $W=F^{2n}$。

## 3. 同一物理 comb 下的匹配构造

令 $Q=\binom{I_3}{-\mathbf{1}_3^\top}$，$P_0=\mathbf{1}_4\mathbf{1}_4^\top/4$。以下两个版本都使一列输入编码 $(x,y,t)$ 原位变成

$$
 Q\begin{pmatrix}(aI+bK_0)(x,y)^\top\\a t\end{pmatrix}.
$$

- 实旋转用 [anchor/post.md](branch.md) 的对称形式。令 $S=\operatorname{diag}(1,-1)$，取 $C=P_0+Q\operatorname{diag}((aI+bK_0)S,a)Q^\top$，残差为 $Q(Q^\top Q)^{-1}(x,-y,t)^\top$。
- 有理 $J$ 用 [本目录的零和形式](../../../../outputs/KernelFinder/ascend/p03/representation/POST.md)。令 $G=[I_3\ \ 0]-\mathbf{1}_3\mathbf{1}_4^\top/4$，取 $C^\top=P_0+Q\operatorname{diag}(aI+bJ,a)G$，残差为 $Q(x,y,t)^\top$。

两者在 $|a|,|b|\le1/32$ 时严格正、行列和皆为一，且 $P_0$ 消掉编码后的残差。所有活跃列都取 $(x,y)=v_j$。下述两步只给剩余位置赋值。

**空余列能一次补满一对方向。** 只有第三种契约使用这一步。对一张行向量 $w$，在一个空余列令 $(x,y)=(wv,0)$。因为两种 $K_0$ 的第一列都是 $(0,1)^\top$，该列前两路直接写成 $awv,bwv$。消去核心后对应的商行为 $w,-wK^{-1}$。若 $w\ne0$，这两行独立，张成同一条二次扩域直线。特别取 $w$ 选出第 $j$ 对的第一坐标，就补满第 $j$ 对。这里不必假定空余列的前两路可以独立指定任意两个余项。

**第三路每个位置还能补一行。** 令三种契约可用的第三路数 $s$ 分别为 $n,H,H$，可用空余前两路的列数 $p$ 分别为 $0,0,H-n$，于是 $D=s+2p$。先用 $\ell=\min(p,n)$ 个空余列补满前 $\ell$ 对。把余下 $n-\ell$ 对的两个坐标依次铺到第三路 $t$ 中，至多使用 $s$ 个位置。两步可在同一物理列并行赋值。未使用的位置置零，第四路始终照式平衡。由此补满

$$
 \ell+\min\{n-\ell,\lfloor s/2\rfloor\}
 =\min\{n,\lfloor D/2\rfloor\}=k
$$

对，达到上限。少填若干整对，所有整数附加价格 $0,\ldots,k$ 也都可达。若固定原任务只要求核心和某几张额外片，擅自填入别的片会改变任务。

## 4. 更强的结论，任意给定商空间的可实现性

在以上两个固定构造下，**给定 $W\subseteq F^{2n}$，能够使整槽模掉核心后的行空间恰等于 $W$，当且仅当 $\dim W\le D$**。这里允许对读数做可逆重组或从行基恢复冗余行，不保证逐地址写入指定的原始 $A,B$。

必要性已证。充分性方面，记 $U=W\cap WK$，它是 $E=F[K]$ 子空间，$\dim_E U=d-q$。若 $d\le s$，只使用第三路就够。否则取 $j=\lceil(d-s)/2\rceil$。容量条件给 $j\le p$。又因 $q\le n\le s$ 且 $d>s$，有 $d-q\ge d-s\ge j$。从 $U$ 取 $j$ 个在 $E$ 上独立的行向量，按第 3 节用空余列写出它们及相应的 $-K^{-1}$ 倍。余下只需 $d-2j\le s$ 个第三路位置补足 $W$ 的域上基。整个证明使用同一次残差线性编码，未增加任何右侧自由输入。

## 5. 容易混淆的契约与反例

1. **第四路也强制零。** 若所谓“只有第三路自由”实际要求空余列形如 $(0,0,u,0)$，则 $u=0$，退回第一种。最小差别在 $n=1,H=2$，价格从 4 变成 3。
2. **空余列必须都原样写 $a$ 倍的读数。** 若每个空余列不许出现任何 $b$ 项，第三种上限退回第二种，而且可达。对任一合法编码，所有物理残差都在三维零和空间中。取 $b$ 的系数矩阵在这个空间上的作用，前两路在任一活跃列必须能输出 $K_0v_j$，所以它的秩至少为 2。空余列的残差必须落入至多一维的核，故每列至多贡献一个 $a$ 读数。即使只禁止空余前两路出现 $b$，对这两路取同样的核就够。最小反例 $n=2,H=3$，一般第三种可取 8 项，禁用这些 $b$ 项后最多 7 项。对仿射矩阵族这是直接比较系数，对更一般的族可在 $a=0$ 取不同 $b$ 作差。
3. **只允许复制一个完整活跃对。** 空余列若强制 $(x,y)=\sum_j c_jv_j$，前两路只会给出 $\sum_j c_jz_j$，商中为零。构造里单取第一坐标并把第二坐标置零这一步不能删掉。
4. **固定行和不保证任意矩阵族都能用满。** 把第 3 节两种 comb 的第三个对角系数 $a$ 改为零，保留同一输入编码。第三路恒零，活跃列仍给出核心，但第三种契约的附加费最多是 $\min(n,H-n)$。空余列按第 3 节逐对补足即达此数。
5. **若 $K_0$ 在计价域上分裂，原公式可能失效。** 例如实数上的 $J$ 可对角化，仅核心时逐特征坐标做一次乘积即可，输出展平给出匹配的 $2n$ 下界。

## 6. 极端与核验

$H=n$ 时三种完全相同。无活跃对且不引入新变量时价格为零。$H=4096$ 的几组精确值如下，第二种的满价阈值是 2048，第三种是 3072。

| $n$ | 空余全零 | 只用第三路并平衡 | 前三路可用并平衡 |
|---:|---:|---:|---:|
|1|3|4|4|
|2048|7168|8192|8192|
|3072|10752|11264|12288|
|3073|10755|11267|12290|
|4096|14336|14336|14336|

以下标准库代码已对 $1\le n\le H\le12$ 的三种契约、两个 $K_0$ 完成 468 次有理秩核验。旋转例的系数全有理，故有理秩也等于实秩。测试覆盖上面的行空间构造。物理矩阵的逐列恒等式另见两份 post.md。未接触设备，未断言浮点舍入后仍为双线性，也未证明这些输入在实际前序桥同时可达。

~~~python
from fractions import Fraction as F

def rank(A):
    basis = {}
    for row in A:
        v = list(map(F, row))
        for j, x in enumerate(v):
            if not x:
                continue
            if j not in basis:
                basis[j] = [u / x for u in v]
                break
            v = [u - x*t for u,t in zip(v,basis[j])]
    return len(basis)

def trial(n,H,mode,rotate):
    # mode 0: zero spare, 1: third+balance, 2: free three+balance
    m = H-n
    s = (n,H,H)[mode]
    p = m if mode == 2 else 0
    used = min(n,p)
    t = min(s,2*(n-used))
    rows = []
    for j in range(used):
        w = [int(i==2*j) for i in range(2*n)]
        u = [int(i==2*j+1) for i in range(2*n)]
        # Quotient rows of (a*w, b*w) are w, -w K^{-1}.
        rows += [w, [-x for x in u] if rotate else [x-y for x,y in zip(w,u)]]
    rows.extend([int(i==k) for i in range(2*n)] for k in range(2*used,2*used+t))
    def act(w):
        return [e for x,y in zip(w[::2], w[1::2])
                for e in (y,-x if rotate else x+y)]
    d = rank(rows)
    twice_q = rank(rows + [act(w) for w in rows])
    assert d == min(2*n,s+2*p)
    assert twice_q == 2*((d+1)//2)
    assert 2*d - twice_q == 2*min(n,(s+2*p)//2)

count = 0
for H in range(1,13):
    for n in range(1,H+1):
        for mode in range(3):
            for rotate in (False,True):
                trial(n,H,mode,rotate)
                count += 1
print(count, "capacity checks passed")
~~~
