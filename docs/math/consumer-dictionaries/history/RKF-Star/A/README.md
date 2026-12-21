# 一整颗二元星和全部单点可以在三轴上共用半宽主项

取 $k$ 个点，固定其中一个点 $j$，记 $N=\binom k{10},M=\binom k9,n=\sum_{r=0}^{10}\binom kr$。原始模型为幺模基下逐系数模 $2^{32}$，局部三线性表按出现次数为 $1,0,-8,48$。

**定理。** 允许重新选择提升和主列。存在同一份完全对称整数同余提升 $\widehat{\mathcal T}$ 和同一份有理对称三次分解
$$
 Q=\sum_{\nu=1}^{r}\alpha_\nu v_\nu^{\otimes3},\qquad
 r\le n+M/2+O(k^8),
$$
满足任一槽为 $\emptyset,\{j\},\{i\},\{i,j\}$ 时，另外两槽任意，$Q$ 与 $\widehat{\mathcal T}$ 精确相等。这里 $i$ 遍历全部 $k-1$ 个非中心点。包括两个甚至三个槽都是消费者的情况。由已有的单点反向界，渐近额外主系数为 $1/2$。

[加强版](high.md) 将成本余项改为 $O(k^{6+\log_2 7}+k^8)=o(M)$，再同时交付**任意两个槽的大小都在九、十层，第三槽任意**的全部条目。

[纯字说明及精确检查](word.md) 给出两个版本的逐项分母核对。保留一般秩一因子时可以在字环上执行。数值核验见 [verify.py](verify.py)。

这是对 [RKF-Lift2/A/joint.md](../../RKF-Lift2/A/joint.md) 的重新构造。这里新增一组含中心的高层列，单点和星的权重都变了。[旧主项的障碍](../../RKF-Extension/construct/extend.md) 仍适用于原先指定的列。以下都不要求保留上轮固定代表的首个自由位。

## 1. 单独拆出星心

在 $k'=k-1$ 个非中心点上以 $W_d$ 表示 $d$ 元集坐标。给每个槽分组如下，第二列是非中心的大小，第三列是是否含 $j$。

| 组 | 非中心点数 | 含中心 | 实际大小 |
|---|---:|---:|---:|
| $T$ | 10 | 0 | 10 |
| $U$ | 9 | 0 | 9 |
| $V$ | 9 | 1 | 10 |
| $Z$ | 8 | 0 | 8 |
| $W$ | 8 | 1 | 9 |

其余保留的坐标记 $L$，非中心点数至多七，维数 $O(k^7)$。实际大小超过十的坐标始终置零。记 $K=T\oplus U\oplus V$。标签 $X_I$ 表示 $I$，$Y_I$ 表示 $I\cup\{j\}$，其中 $I$ 不含中心。本页只用 $I=\emptyset$ 或单点。令
$$
 \gamma=-2/9,\qquad h=-6,\qquad a=1-2\gamma,\qquad
 d=k'-18,\qquad c=1-\gamma d .
$$
每个原始条目除以 $\gamma^9 h^{|S|+|T'|+|I'|}$，这里取实际大小。缩放后的理想值是零或 $\gamma^{|\text{并集}|-9}$，若有点只出现一次则为零。恢复后同余所需的误差估值是
$$
 v_2(\mathrm{误差})\ge23-|S|-|T'|-|I'|. \tag{1}
$$
在非中心点上，$\varepsilon:W_9\to W_{10},F:W_8\to W_9,G:W_8\to W_{10}$ 是包含矩阵，$\partial=\varepsilon^\top,\ R=FF^\top$。$D_I,P_I,P_I^-$ 是十、九、八层包含投影，$L_I=D_I\varepsilon-\varepsilon P_I$，$L_I^-=P_I F-FP_I^-$。特别地 $L_\emptyset=L_\emptyset^-=0$。

## 2. 主列和对称剪切

把 $W_9$ 的基任意两分成 $A,B$，大类 $A$ 比小类 $B$ 多零或一个。取从 $B$ 到 $A$ 的坐标单射 $U_0$，置
$$
 J=\begin{pmatrix}0&0\\-U_0^\top&I_B\end{pmatrix},\qquad C=I-J,\qquad
 S=\begin{pmatrix}I&\gamma\varepsilon J&\gamma\varepsilon C\\0&I&0\\0&0&I\end{pmatrix}
$$
作用在 $K$，其他坐标不动。$C$ 的 $B$ 列全零，$JJ^\top=2\Pi_B$。构造先在两输入乘 $S,S^\top$ 的坐标中计算，最后对三个槽各作用 $S^{-1}$。消费者不在 $K$，标签槽不会改变。

取参数
$$
 t=-\gamma/c,\quad b=c/(1-t),\quad b'=\gamma/(1-t),\quad
 \lambda_0=\gamma/c,\quad D_0=I-\lambda_0 R,\quad \tau=8 .
$$
此处 $b'=-tb$，$b+b'=c$。依次排列 $T,U,V$ 三块，九元基向量记 $e_s$。定义
$$
\begin{aligned}
 z_q&=(e_q,\partial e_q,0),\qquad |q|=10,\\
 x_s&=(0,e_s,t e_s),\qquad
 \bar x_s=(0,D_0 e_s,t e_s),\qquad y_s=(0,D_0e_s,e_s),\\
 d_s&=(-\gamma\varepsilon C e_s,-b\lambda_0 R e_s,0),\qquad s\in A .
\end{aligned}
$$
取 $p=P_I,\ D=D_I,\sigma=0$ 对 $I=\emptyset$。对单点 $I=\{i\}$ 则取 $p=P_i/a,\ D=D_i/a,\sigma=\gamma/a$。以下以 $p_s$ 表示 $p$ 的第 $s$ 个对角值。两类消费者的参数为
$$
\begin{array}{c|cccc}
 &\text{十层权重}& m_s&w_s&w'_s\\\hline
 X_I &\gamma D[q,q]&p_s&b p_s-\sigma/(1-t)&b'p_s+t\sigma/(1-t)\\
 Y_I &0&t p_s&t b p_s&b'p_s
\end{array} \tag{2}
$$

下表指定 $K$ 列向量、在 $Z,W$ 上补的两个部分、切片权重和三次系数。$F_s=F^\top e_s,G_q=G^\top e_q$。

| $K$ 列 | $Z$ | $W$ | 切片权重 | 三次系数 |
|---|---|---|---|---|
| $z_q$ | $aG_q$ | 0 | 式 (2) 十层权重 | $\gamma$ |
| $x_s+\tau d_s$，$s\in A$ | $aF_s$ | $atF_s$ | $m_s/\tau$ | $1/\tau$ |
| $x_s$，$s\in A$ | $aF_s$ | $atF_s$ | $w_s-m_s/\tau$ | $b-1/\tau$ |
| $\bar x_s$，$s\in B$ | $aF_s$ | $atF_s$ | $w_s$ | $b$ |
| $y_s$，全部 $s$ | $aF_s$ | $aF_s$ | $w'_s$ | $b'$ |

每列在消费者坐标的值取切片权重除以三次系数。五类系数都非零。其余 $L$ 坐标暂取零。于是高槽和八层上的所有消费者切片正好由上表的加权平方同时给出。主项数为
$$
 \binom{k'}{10}+2\binom{k'}9+|A|
   =n+M/2+O(k^8). \tag{3}
$$

## 3. 验证 $K\times K$ 的全部消费者

以下 $O(k^8)$ 成本指**全体消费者联合**的张量秩，不能按单个 $i$ 乘回 $k$。常用的修正为固定矩阵乘一个标量权重，或 $B P_i^- B'$，秩成本都至多常数倍 $\dim W_8$，前者需矩阵本身秩为 $O(k^8)$。另一个事实是 $F^\top\Pi P_i F$ 全族成本 $O(k^8)$，对任意固定九层对角投影 $\Pi$ 都成立。对角逐八元集展开。非对角为 $U_0'+u,U_0'+v$，权重是 $\Pi[U_0'+u+v]$ 乘含 $i$ 指示。若 $i$ 在七元背景内，每个背景至多 $k$ 秩，若 $i=u$ 或 $i=v$ 则每个背景逐行或逐列至多 $2k$ 秩。因此 $R\Pi P_i R$ 和 $R\Pi P_i F$ 也有此成本。

先保留差商的二次余项
$$
 \mathcal E=\tau\sum_{s\in A}m_s d_sd_s^\top
$$
不作修正。估值至少五，作用只在 $T,U$，故 (1) 允许。余下的 $U,V$ 右下四块计算中，可把每个 $A$ 对的贡献换成 $w_s\bar x_s\bar x_s^\top$。只在这四块换，不在十层换。两者差额恰由
$$
 \lambda_0(w_s-bm_s)\big(r_sx_s^\top+x_sr_s^\top\big)
          -\lambda_0^2w_s r_s r_s^\top,\qquad r_s=(0,R e_s,0)
$$
的下两层组成。第一项因 $w_s-bm_s$ 为共同标量，只用固定的 $O(k^8)$ 秩，第二项用上段的事实。

在 $X$ 族下，两个九层列的局部二阶矩满足
$$
 w_s\binom1t(1\ \ t)+w'_s\binom11(1\ \ 1)
 =\operatorname{diag}(c p_s-\sigma,\ \gamma p_s+t\sigma).
$$
在 $Y$ 族下，相同的左侧等于
$\gamma p_s\left(\begin{smallmatrix}0&1\\1&1+t\end{smallmatrix}\right)$。
$U$ 分量统一有 $D_0$。再用
$$
 \partial D_i\varepsilon=dP_i+I-2P_i+P_i R+R P_i-FP_i^-F^\top,
 \qquad \partial\varepsilon=dI+R
$$
（按两九元集相等或相差一位计数），$X$ 族的九九块满足
$$
 \gamma\partial D\varepsilon+D_0(c p-\sigma I)D_0
 =P_I+\text{联合成本 }O(k^8)\text{ 的修正}.
$$
这里一次的 $pR,Rp$ 精确相消，二次的 $RpR$ 已有成本界。$Y$ 族的 $UV$ 块为 $\gamma D_0 p$，单点时与 $\gamma P_i$ 相差估值至少二，足够 (1)。$Y_\emptyset$ 时单独补上 $\gamma\lambda_0 R$，秩 $O(k^8)$。

因此作完上述修正，忽略已获准保留的 $\mathcal E$，得到下列两张对称表，只写上三角。
$$
 X_I:\ \begin{pmatrix}
 \gamma D&\gamma D\varepsilon-\gamma\varepsilon C p&-\gamma t\varepsilon C p\\
 &P_I&0\\ &&\gamma p+t\sigma I
 \end{pmatrix},\qquad
 Y_I:\ \begin{pmatrix}
 0&-\gamma t\varepsilon C p&-\gamma t^2\varepsilon C p\\
 &0&\gamma D_0p\\ &&\gamma(1+t)p
 \end{pmatrix}. \tag{4}
$$
$Y_\emptyset$ 的 $UV$ 按上句补。理想的未剪切表为
$$
 X_I^0=\begin{pmatrix}\gamma D_I&\gamma L_I&0\\
 \gamma L_I^\top&P_I&0\\0&0&\gamma P_I\end{pmatrix},
 \qquad
 Y_I^0=\begin{pmatrix}
 0&0&\gamma^2 L_I\\
 0&0&\gamma P_I\\
 \gamma^2 L_I^\top&\gamma P_I&\gamma P_I
 \end{pmatrix}.
$$
逐块比较 (4) 和 $S X_I^0 S^\top,S Y_I^0 S^\top$。

* $X$ 的 $TU$ 目标为 $\gamma D_I\varepsilon-\gamma\varepsilon C P_I$，$TV$ 目标为 $\gamma^2\varepsilon C P_I$。因 $a\equiv1\bmod4,\ c\equiv1\bmod2,\ -\gamma t=\gamma^2/c$，二者误差至少三位。$TT$ 在空时有 $JJ^\top=2\Pi_B$，其余含 $C$ 的空项带 $\gamma^3$，故达到三位。单点时只需两位。$VV$ 的 $t\sigma$ 只在单点时出现，恰可允许两位。
* $Y$ 的 $TU$ 目标也是 $\gamma^2\varepsilon C P_I$。$TT,TV$ 目标和读数均被四整除。$UU$ 为零，$UV$ 已核对，$VV$ 误差至少两位。

撤销剪切时，从 $U$ 到 $T$ 多乘一个 $\gamma$，从 $V$ 到 $T$ 不增加所需精度，故不损失 (1)。

## 4. 八层延伸同时满足单点和一整颗星

空和 $j$ 两张切片在 $Z,W$ 上的全部剩余行列可直接校正，代价 $O(k^8)$。对 $X_i,Y_i$ 计算 $K$ 对 $Z,W$。理想值在剪切后分别为
$$
 \begin{array}{c|cc}
 &Z&W\\\hline
 T&\gamma\varepsilon J L_i^-&\gamma^2\varepsilon C L_i^-\\
 U& L_i^-&0\\ V&0&\gamma L_i^-
 \end{array}
 \qquad
 \begin{array}{c|cc}
 &Z&W\\\hline
 T&\gamma^2\varepsilon C L_i^-&\gamma^2\varepsilon L_i^-\\
 U&0&\gamma L_i^-\\V&\gamma L_i^-&\gamma L_i^-
 \end{array}. \tag{5}
$$
在此乘积中差商的两个列有相同的低层延伸，所以一次项精确给出 $d_s$，没有二次余项。$U,V$ 行仍可用 $D_0$ 的简化，差别只含 $w_s-bm_s$ 这个标量。省略已有 $O(k^8)$ 联合成本的固定矩阵，表中主列给出
$$
 \begin{array}{c|cc}
 &Z&W\\\hline
 T&\gamma D_iG-\gamma\varepsilon C P_iF&-\gamma t\varepsilon C P_iF\\
 U&\gamma\partial D_iG+cD_0 P_iF&0\\ V&0&\gamma P_iF
 \end{array}
 \qquad
 \begin{array}{c|cc}
 &Z&W\\\hline
 T&-\gamma t\varepsilon C P_iF&-\gamma t^2\varepsilon C P_iF\\
 U&0&\gamma D_0P_iF\\V&\gamma P_iF&\gamma(1+t)P_iF
 \end{array}. \tag{6}
$$

用 $P_i F=L_i^-+FP_i^-$ 及 $D_iG=G P_i^-+\varepsilon L_i^-$。左表第一列的十层和九层与 (5) 只差固定矩阵乘 $P_i^-$，因为 $cD_0=cI-\gamma R$ 及 $\partial\varepsilon=dI+R$。右表 $U,W$ 还有 $-\gamma\lambda_0 R P_i F$，用第 3 节的联合分解校正。其余非零差额中，左表 $T,W$ 和右表 $T,Z$ 都用 $-\gamma t-\gamma^2$ 被八整除，恰满足要求的三位。右表 $T,W$ 和 $V,W$ 只需两位。这是第二个剪切块 $\gamma\varepsilon C$ 和 $t$ 同时起作用的地方。

两输入均在 $Z,W$ 时，主项是 $G^\top D_iG,F^\top P_iF$ 和固定矩阵的常数倍组合，合计成本 $O(k^8)$。前者按两八元集并集再加 $i$ 后的大小计数，可写成 $K_0+P_i^-K_1+K_1P_i^--P_i^-K_1P_i^-$，其中 $K_0,K_1$ 只依赖并集大小。最后一项逐 $i$ 秩至多 $\binom{k'-1}7$，前三项按行列展开。真实目标为对角族，同样可直接校正。

## 5. 三轴公共完成

其余情况至少一输入在 $L$。逐消费者的每次修补只需 $O(k^7)$ 秩，消费者一共 $2k$ 个，故总成本 $O(k^8)$。如果两个或三个槽都是消费者，按恰好几个槽是消费者分组，对另外各槽用坐标投影限制到消费者内或外。将已选一个消费者位置的修正按全部排列对称化，并除去重复次数，就不会重复填值。各修正均可在有理数上极化为常数倍数量的对称三次幂。撤销剪切和缩放，所得已要求条目逐项与目标模 $2^{32}$ 同余。未要求条目在整数提升中取原值。取模 $2^{32}$ 为一且能统一清掉已要求条目的奇分母的奇整数，整体相乘，并同步乘分解权重，即得到定理的 $\widehat{\mathcal T},Q$。未要求条目上的 $Q$ 可以有偶分母，这不影响指定位置的有理完成。

若需要空切片为基的同时对角化扩张，可以再选择一份提升。将 $v_\nu[\emptyset]=0$ 的坐标改为足够高的二幂，使已匹配条目的改变均有估值至少 32，再清奇分母。只有带空槽的位置改变。空切片除各行的 $(-8)^{|S|}$ 后仍为模二单位阵，故可逆。此时每个秩一项的空权重非零，标准补核换基便给出这族消费者在有理数上同时对角化的扩张。
