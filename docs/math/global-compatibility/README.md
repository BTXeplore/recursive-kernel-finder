# 多个消费者能否共用同一份计算

一个消费者单独只需三次乘法。换一个消费者也只需三次。把它们的答案按任意比例混成一个请求，每次都只需三次。**现在要求同一套乘法同时交付两个答案，最少几次？**

在下面的例子里，答案是四。把例子重复 $L$ 份，只保留两张全局混合请求，差额可以达到 $L$。这个价格允许优化器推翻所有旧乘积，重新选择任意跨块因子。

[读完整证明](price.md) · [纯字和高位](B/innovation.md) · [生成因子](../../../outputs/KernelFinder/instruction_lab/consumer/BLOCKS.md) · [0731 实测](RESULTS.md) · [协作交接](HANDOFF.md)

## 在纸上算一遍

设一次付费买到 $(u^\top x)(v^\top y)$，它对应一张秩一矩阵 $uv^\top$。买到后可以反复用它做线性组合。每张矩阵 $M$ 代表要交付的标量 $x^\top M y$。先要两张独立核心，再选额外输出。

$$
 I=\begin{pmatrix}1&0\\0&1\end{pmatrix},\quad
 J=\begin{pmatrix}0&1\\1&1\end{pmatrix},\quad
 X=\begin{pmatrix}1&0\\0&0\end{pmatrix},\quad
 Y=\begin{pmatrix}0&1\\0&0\end{pmatrix}.
$$

只取 $I,J,X$ 时，令 $a=x_1y_1,\ b=x_2y_2,\ c=(x_1+x_2)(y_1+y_2)$。三个输出分别是 $a+b,c-a,a$。只取 $I,J,Y$ 时，令 $d=x_1y_2,\ e=x_2(y_1+y_2),\ f=(x_1-x_2)y_1$，输出为 $f+e,d+e,d$。这两套方案用了不同的乘积。四张同时要求时，它们线性独立，需要至少四个乘积，直接用四个矩阵单位即可。

将 $I,J$ 当成已经要求的坐标。任一读数扣掉它们的贡献后只剩一对坐标。**同一块里能沿一个方向交付全部读数就收三项，否则收四项。** 这条说法在有理数和无移位字环有严格版本。跨块共享不能偷走这笔差额，证明见下表。若原始需求有跨块条目，须另立条件。

## 哪些结论已经成立

| 条件 | 结论与复核 |
|---|---|
| 独立二阶核心、块对角输出、精确有理数 | 若 $p$ 块在扣掉核心后仍需两个独立方向，尾部精确成本为 $3L+p$。见[两次消元](price.md)和[有限域复验](check_price.py)。 |
| 同一结构，纯字模 $2^w$ | 把 $p$ 改成局部商子模不能单个生成的块数。$2X,2Y\bmod4$ 是直接约化到模二会漏掉的例子。[证明](B/innovation.md) · [独立的子模下界](anchor/innovation.md) |
| 可改写高位且有公共右移 | [精度余量定理](mask/precision.md)给出充分范围，外面可能只能给区间。未声称移位任意大时价格仍不变。 |
| 允许部分跨块串联 | [上三角读数和环路的下界](A/innovation.md)及[独立交叉组](B/innovation.md)各有方向和交付限制。 |
| 精确核心、三锚秩饱和 | [从共同扩张判定能否拼接](anchor/glue.md) · [单侧足够及重复谱块](A/README.md) · [不分裂谱与 Jordan 链](anchor/spectral.md) · [示例](anchor/jordan.md) |
| 固定字宽、移位、精确饱和锚、相同掩码、新输出独立赋权 | 仅给重复余量 $e$ 时，保证全体可行的最坏窗口恰为 $\max(1,2e)$ 张新片。固定重复重数与整除条件时有更细的[上界](A/shift.md)、[匹配反例](B/shift.md)、[精确式](B/close.md)和[交叉复核](A/close.md)。 |
| 改变掩码或强制标签线性依赖 | [有理三张窗口与长依赖反例](A/varying.md) · [未观测位置可有分母时的指数级冲突](mask/README.md)。 |

这些结果为特定张量族和部署约束提供了可验证的成本或反例。原始 RKF 三轴 XOR 张量是否有足够多这样的独立块，仍需给出保持交付和移位条件的嵌入或限制。本轮没有将其无条件下界从 $1/2$ 提高到 $1$。

## 如何在编译器里使用

在仓库根目录运行以下命令。标准输入输出的 MCP 服务也注册了同名工具。

~~~sh
python -B -S -m rkf call rkf_block_price --json outputs/KernelFinder/instruction_lab/consumer/blocks.json
python -B -S -m rkf call rkf_global_compatibility --json outputs/KernelFinder/service_model/compatibility.json
~~~

* 第一条从所有请求计算理论成本，给出冲突对。纯字可加参数字段 `construct`，值为 true 时直接输出左右因子和读出权重。相同输入上，是否允许重组缓存值也会改变成本，见[三种计费方式](anchor/selection.md)。
* 第二条读[有限候选表](../../../outputs/KernelFinder/service_model/COMPATIBILITY.md)，共享实现名、资源和成本都必须整体成立。示例中独立最低价 7，共享后为 9。额外给时间区间可查最坏后悔值。超出搜索预算时输出未知。
* 对 [0731 桥](search/LESSON.md)，分别测单桥、85 桥和八卡服务。表格计价没有覆盖的排队、调度步数、通信重叠和数值反馈都可能让排序改变。只有服务记录能回答端到端的结果。

## 一键复核

在本目录运行。第一条只需 Python 3.12 标准库。第二条还需要 SymPy 和 Lean 4.36。

~~~sh
python -I -B -X utf8 replay_all.py
python -I -B -X utf8 replay_all.py --symbolic --lean
~~~

[Lean 文件](GlobalPrice.lean)验证了成本区间最坏角点的比较、消元后的计数推论、子模维数记账与时间分解恒等式。线性代数消元、整除格和具体服务协议另由手写证明、独立枚举和回放检查，未宣称整套理论已经形式化。

[锁定协议](PROTOCOL.md) · [锁定清单](LOCK.json) · [离线复核协议](protocol/README.md) · [筛选包](search/README.md) · [时间分解代码](experiment.py)
