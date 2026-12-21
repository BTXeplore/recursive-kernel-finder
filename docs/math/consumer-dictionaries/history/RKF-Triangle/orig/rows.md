# 两组一般权重控制全部纵拼

这是对联合讨论中提出的逐行论证的独立复核。直接使用给定的有理切片，不要求空权重逐项非零。结果比只加一个九层项的交换子下界强一个数量级。适用条件是两族单点具有指定的共同主块和可见的方向差。任意同余提升不自动满足这些条件。

## 一、一般引理

在无限域上设共同分解给出
\[
 M_i=X\,\mathrm{diag}(a_i)Y^\top,\qquad
 N_i=X\,\mathrm{diag}(b_i)Z^\top .
\]
三因子均为 \(m\times r\)，\(X\) 满行秩，令 \(\tau=r-m\)。例如有一张以 \(X\) 为行因子的可逆基切片就够了。用 \(\Delta_i=M_i-N_i\)，下标 \(u\) 表示按权重 \(u\) 线性组合。置
\[
 R=\operatorname{rank}\operatorname{vstack}_i\Delta_i,\qquad
 d=\max_u\operatorname{rank}\Delta_u.
\]
则
\[
 \boxed{R\le 2(\tau+d).} \tag{1}
\]
事实上 \(E_u=\mathrm{diag}(a_u)Y^\top-\mathrm{diag}(b_u)Z^\top\) 满足
\(\operatorname{rank}E_u\le \dim\ker X+\operatorname{rank}XE_u\le \tau+d\)。
每行 \(p\) 作为 \(u\) 的线性函数，其像包含于 \(Y_p,Z_p\) 两列的转置张成的空间，维数最多二。两组一般权重 \(u,v\) 同时在全部行张满各行的像，因为每行某个最大阶子式非零，有限个这样的非零多项式的乘积仍非零。零行无需条件。因此每个 \(E_i\) 的行空间都包含于 \([E_u;E_v]\) 的行空间。左乘 \(X\) 保持此包含，得 (1)。这里不要求任意两组固定权重都有效。

## 二、十层上的信号

令 \(W_s\) 是以 \([k]\) 中 \(s\) 元集为正交基的有理向量空间，
\(N=\binom k{10}\)，\(M=\binom k9\)，\(V\subset W_9\) 为坐标子空间，\(\ell=\dim V=M-O(k^8)\)，\(m=N+\ell\)。
设 \(L_i:V\to W_{10}\) 添入 \(i\)，若已含 \(i\) 则给零。置 \(\varepsilon=\sum_i L_i,\ \partial=\varepsilon^\top\)，\(D_i\) 为含 \(i\) 的十元坐标投影。以下均可在共同可逆的空切片右归一后使用，因右乘同一可逆矩阵保持 (1)。

设两族单点在十层的左上块均有形式
\[
 hD_i+a(L_iK\partial+\varepsilon J L_i^\top+\varepsilon C_i\partial)
\]
且 \(h,a\) 相同，\(a\ne0\)，两组 \(K,J,C_i\) 可不同。其余块任意。则 \(d\le4\ell\)，因为主对角消去，十层差额经过右侧 \(\partial\) 或左侧 \(\varepsilon\)，其余行列至多各 \(\ell\)。若非对角块本就相同，则 \(d\le3\ell\)。

取 \(H=\operatorname{im}(J_1-J_2)^\top\)，\(h_0=\dim H\)。当 \(k>18\) 时 \(\varepsilon\) 单射。事实上在整个九层上 \(\varepsilon^\top\varepsilon=(k-18)I+F F^\top\)，其中 \(F\) 从八层添一位，对角和相邻条目可分别计数，限制到 \(V\) 仍正定。将输入限于 \(\ker\partial\) 后，差额只余 \(a\varepsilon(J_1-J_2)L_i^\top\)，故
\[
 R\ge\dim\sum_i L_i H-\ell\ge \frac{k-9}{10}h_0-\ell . \tag{2}
\]
最后一步可取 \(H\) 的行最简基。将每个九元主元所有十元上邻居作为候选主元，并用与添同一位相容的字典序。若主元不含 \(i\)，添 \(i\) 后仍是首项。每个十元集至多重复十次，保留首项互异的向量就线性无关。

同样可用实正交投影 \(P_H\) 验算。矩阵 \(\sum_i L_iP_H L_i^\top\) 的迹为 \((k-9)h_0\)，且介于零与 \(10I\) 之间，故秩至少为迹除以十。

## 三、混合点

每条边独立选择匹配，将上下半坐标嵌入记为 \(g_e,f_e\)，\(\ell=2b\)。在同一点一入一出时，两组 \(J\) 分别形如 \(f_e(f_e+g_e)^\top\)、\(f_{e'}(f_{e'}-g_{e'})^\top\)，顺序不影响秩。其行空间各 \(b\) 维，交对应于沿一个匹配两端相同、沿另一个匹配两端互为相反数的向量。并图的每个交替环至多贡献一维，长度必须是四的倍数，故交维数至多 \(\ell/4\)。由
\(\operatorname{row}J_1\subseteq\operatorname{row}(J_1-J_2)+\operatorname{row}J_2\)
即得 \(h_0\ge\ell/4\)。每个三点定向总有混合点。结合 (1)、(2)，
\[
 \boxed{\tau\ \ge\ (k-9)\ell/80-\ell/2-d
       \ =\ N/8-O(k^9)\quad\text{作为下界}.}
\]
这里用到 \((k-9)M=10N\)。若三边删除的九元坐标不同但各为 \(O(k^8)\)，可取交后将不完整匹配补满，或直接将 \(J_1-J_2\) 限制行列。损失 \(O(k^8)\) 秩，经 (2) 放大后仍仅为 \(O(k^9)\)。下界在指定有理切片类内，不能据此排除自由同余提升。

## 四、稳定性

设实际差额是上述模型差额加 \(E_i'\)。记
\(e=\operatorname{rank}\operatorname{vstack}_i E_i'\)，
\(d'=\max_u\operatorname{rank}\sum_i u_i E_i'\)。
由 (1)、(2) 和秩次可加性，
\[
 \tau\ge (k-9)h_0/20-\ell/2-d-e/2-d'.
\]
故任意共同右侧误差空间维数 \(o(N)\) 都保留主常数，因为此时 \(d'\le e=o(N)\)。每片平均误差秩 \(o(M)\) 也足够，此时 \(e\le\sum_i\operatorname{rank}E_i'=o(N)\)。仅有每片 \(O(M)\) 的控制不足以作此推论。更一般地，若用另一种代表，只需重新检查共同主项抵消和在共同输入子空间上的实际纵拼秩，不可只据配对名称套用结论。
