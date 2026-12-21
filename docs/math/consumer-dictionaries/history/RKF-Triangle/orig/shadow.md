# 用未覆盖十元组提高逐行下界

在 [逐行证明](rows.md) 的条件下，令
\(H=\operatorname{im}(J_1-J_2)^\top\subseteq W_9\)，
\(p=\dim H\)，\(N=\binom{k}{10}\)，\(M=\binom k9\)，
\(d\) 为两族单点差的任意组合的最大秩，\(\tau=r-m\)。
有以下有限界
\[
 \boxed{
  2(\tau+d)+\ell\ \ge\
  N-\frac{[9!(M-p)]^{10/9}}{10!}.
 }\tag{1}
\]
特别地，独立配对在混合点满足 \(p\ge M/4-O(k^8)\)，\(d=O(k^9)\)，故
\[
 \boxed{
  r\ \ge\ \left(1+\frac{1-(3/4)^{10/9}}2\right)N-O(k^9).
 }
\]
额外的十层系数是 \(0.1367972017\ldots\)。若只取十层为行列读出，\(m=N\) 也成立，只需它在公共行轴上满秩，且十层差额在 \(\ker\partial\) 上等于 \(a\varepsilon(J_1-J_2)L_i^\top\)，其中 \(a\ne0\)。

## 证明

以九元坐标指示向量的字典序取 \(H\) 的阶梯基，主元族记为 \(\mathcal P\)，\(|\mathcal P|=p\)。若 \(S\in\mathcal P,\ i\notin S\)，则对应基向量经 \(L_i\) 添位后首项是 \(S\cup\{i\}\)。因为含 \(i\) 的项消失，剩余项添同一位保持先后次序。故
\[
 \dim\sum_i L_i H \ \ge\
 |\{T\in\tbinom{[k]}{10}:\exists S\in\mathcal P,\ S\subset T\}|.
\]
记右边未覆盖的十元集族为 \(\mathcal C\)，把它们的全部排列组成有序十元组集合 \(\mathcal A\)。从 \(\mathcal A\) 删去任一固定位置 \(j\)，所得投影 \(\pi_j\mathcal A\) 中每个九元组的无序集合都不属于 \(\mathcal P\)。所以 \(|\pi_j\mathcal A|\le9!(M-p)\)。

给出所需投影不等式的简证。若 \(\mathcal A\) 为空则结论成立。否则取均匀随机元 \(X\in\mathcal A\)，用 \(\mathsf H\) 表示熵。按自然次序依次展开每个删位投影的条件熵，少给条件只会增大熵。每个位置在九个投影中出现，故
\[
 \sum_j\log|\pi_j\mathcal A|
 \ge\sum_j\mathsf H(X_{-j})
 \ge 9\sum_i \mathsf H(X_i\mid X_1,\ldots,X_{i-1})
 =9\log|\mathcal A|.
\]
于是 \(10!|\mathcal C|\le [9!(M-p)]^{10/9}\)。在 \(\ker\partial\) 上限制输入至多损失 \(\ell\) 维。由逐行引理，纵拼秩至多 \(2(\tau+d)\)，得到 (1)。最后用
\([9! M]^{10/9}/10!=N+O(k^9)\) 即得渐近式。

若模型差额受到扰动，纵拼误差秩为 \(e\)，误差任意线性组合的最大秩为 \(d'\)，则将 (1) 左侧增加 \(e+2d'\) 仍成立。

## 只知维数时的极限

此步只利用 \(p\)，无法一致提高其主常数。取 \(|B|=\lfloor(3/4)^{1/9}k\rfloor\)，令 \(H\) 是所有未完全包含于 \(B\) 的九元坐标空间。则 \(p=M/4+O(k^8)\)，未覆盖族恰为 \(B\) 内所有十元集，密度趋于 \((3/4)^{10/9}\)。此例是子空间计数的边界，它没有证明相应的有理配对或共同分解存在。
