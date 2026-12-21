# 偶数维时的两层包含矩阵

在特征二的任意域上固定偶数 \(k\ge 12\)。令 \(W_j\) 以 \(j\) 元子集为基，\(h=\dim W_8\)，\(h_7=\dim W_7\)。在全部层的直和上，\(L_i\) 添入缺失的 \(i\)，\(B_i=L_i^\top\) 删去已有的 \(i\)，不能执行的动作给零。置
\[
 E=\sum_i L_i,\qquad D=E^\top,\qquad
 R=\sum_{i<j}L_iL_j,\qquad S=R^\top,\qquad J_i=L_iB_i.
\]
于是 \(J_i\) 是含 \(i\) 的对角投影。在 \(W_{10}\oplus W_9\to W_{11}\) 上用 \(W=[E,R]\)，块下标 \(H,L\) 分别代表十层和九层。记
\[
 J=\sum_i x_iJ_i+\sum_{i<j}x_{ij}J_iJ_j,\quad
 p=J|_{W_9},\quad r=J|_{W_{11}},\quad
 \sigma=\sum_i x_i,\quad c=\binom{k-9}{2}\bmod 2 .
\]
令 \(V=W^\top W,\ C_x=W^\top r W\)。以下 \(\simeq\) 表示差秩为 \(O(h)\)，对任意同时赋值的权重一致。

## 无权重

用 \([A,B]=AB+BA\)。由 \([B_i,L_j]=\delta_{ij}I\) 及 \(k\) 偶，有
\[
 [D,E]=0,\quad [B_i,R]=E+L_i,\quad [S,L_i]=D+B_i,\quad
 [D,R]=E,\quad [S,E]=D.
\]
在九层，\(SR=RS+cI\)。事实上，两九元集相差一个元素的替换时，\(SR,RS\) 的对应条目分别为 \(k-10,8\)，均为偶数。相差两次替换时两者均为 1，更多时均为零。对角条目分别为 \(\binom{k-9}{2},\binom97\)，后者为偶数。故
\[
 V_{HH}=DE=ED,\qquad V_{HL}=DR=E+RD\simeq E,\qquad
 V_{LL}=SR=cI+RS\simeq cI .
\]
这里 \(RD\) 经过八层，\(RS\) 经过七层。

## 带权重

定义三个赋权后组成的算子
\[
 F=\sum_i x_iL_i+\sum_{i<j}x_{ij}(L_iJ_j+L_jJ_i),\qquad
 Q=\sum_{i<j}x_{ij}L_iL_j,\qquad
 A=\sum_{i<j}x_{ij}(L_i+L_j).
\]
由 \([J_i,R]=EL_i\) 和 \([J_i,E]=L_i\)，得
\[
 [J,R]=EF+Q.
\]
其中 \(Q\) 来自展开 \(J_iEL_j\) 时的 \(L_iL_j\)。再置
\[
 T=\sum_{i<j}x_{ij}(L_iB_j+L_jB_i),\qquad
 P=\sigma I+\sum_{i<j}x_{ij}(J_i+J_j),\qquad
 \tau=\sum_{i<j}x_{ij}.
\]
逐项计算给出
\[
 [D,F]=P+T,\qquad [D,Q]=A,\qquad [S,Q]=AD+\tau I+T .
\]
最后一式用到
\([S,L_iL_j]=(D+B_i)L_j+L_i(D+B_j)=(L_i+L_j)D+I+L_jB_i+L_iB_j\)。

十九块有精确分解
\[
 \begin{aligned}
 (C_x)_{HL}=DJR
   &=DRJ+DEF+DQ\\
   &=Ep+E(P+T)+A+RDJ+(EF+Q)D.
 \end{aligned}
\]
最后两项各经过八层。特别地，只含单点时
\[
 \operatorname{rank}\big((C_x)_{HL}-Ep-\sigma E\big)\le 2h.
\]
九九块有精确分解
\[
 \begin{aligned}
 (C_x)_{LL}=SJR
   &=SRJ+SEF+SQ\\
   &=cp+P+\tau I+RSJ+ESF+(F+A)D+QS .
 \end{aligned}
\]
来自 \(DF\) 与 \(SQ\) 的两份 \(T\) 抵消，故
\[
 \boxed{\operatorname{rank}\left((C_x)_{LL}-cp-\sigma I
         -\sum_{i<j}x_{ij}(I+J_i+J_j)|_{W_9}\right)
         \le 2h+2h_7.}
\]
具体地，\(RSJ,QS\) 经过七层，\(ESF,(F+A)D\) 经过八层。因 \(h_7/h=8/(k-7)\)，此界为 \(O(h)\)。所有误差项都已先对权重求和，无需累加逐标签的秩损失。这些带权重的公式只断言单点与二元组合。
