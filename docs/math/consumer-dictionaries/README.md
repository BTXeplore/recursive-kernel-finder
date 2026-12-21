# RKF 数学研究 · 有限缓存、消费者字典与在线策略

**先选一条读法**　[给人读，画两条线再算 39](teacher/HUMAN.zh.md) · [给 AI 读，模型、量词和反例](teacher/AI.md) · [直接运行符号程序](symbolic.zh.md)

**研究去向**　[从九次差距、共同提升到在线字典](archive.zh.md) · [已知交付顺序的证明和程序](../consumer-memory/README.md) · [早期研究归档](history/)

**逆向辨识**　[价格能恢复什么](inversion.zh.md) · [只问少数组合](low-order.zh.md) · [从未来价格反推有向边](future.zh.md) · [环路换标与 340 节点归约](signed.zh.md) · [价格类与执行分组](behavior.zh.md)

**张量图实验**　[两张 RKF 图的盲恢复](tensor-trace.zh.md) · [为什么是 14 和 81 个状态](retention.zh.md) · [结果数据](tensor-inversion.json)

在四维空间，缓存只能留两个独立方向。每一步先看到需求、再决定留下什么、最后才知道后继。线性重组免费，只给新增独立方向计价。这是研究计算表示的数学模型。下文的费用、出口数和程序位数分别记录，均不能直接换算成设备延迟。

## 同一张图上的四个问题

| 问题 | 有理复位环 $G_r$ 上的答案 | 怎么查 |
|---|---|---|
| 不限制留法，走 $h$ 步最少付多少？ | 最坏总价 $h+2$ | [规范动作](ring.zh.md) |
| 容许总价多付 $\varepsilon$，同一字典服务所有时长，最少列多少种留法？ | $3(2r-a)2^{L-5}+3r$ | [必要性与逐前缀充分性](ring.zh.md) |
| 要按需生成这些留法，程序得多大？ | 固定代码加三个整数。固定 $r$ 时在线工作位数恰为 $\Theta(L)$ 量级 | [证明与调用样例](symbolic.zh.md) · [Python](symbolic_ring.py) |
| 在最小字典中，哪一份逐个时长也最便宜？ | 把长层排在前面。用整除与余数直接算最坏价 | [精确价格与跳层反例](deadlines.zh.md) |

这里 $r\ge2,\ q=1/\varepsilon\ge5,\ L=\lceil q\rceil,\ a=\lfloor r(L-q)\rfloor$。取 $r=3$，从 $q=17/3$ 变到 $5.67$，最小字典从 39 项跳到 45 项。原 39 项构造到第 3417 步才第一次超支。

## 从消费者依赖自动合成

[可运行示例与最优性证明](synthesis.zh.md) · [合成器](shared_synthesis.py) · [执行器](shared_controller.py)

给出有向后继、入口参与的共享组和精确容差，程序求出每个入口的深度与信用，再逐个顶点生成实际子空间。最出乎意料的一点是，有的图恰有两份最小字典，各 29 项。第 3 步与第 28 步的赢家相反。调用者可以列出并列解，再按目标时长选择。

| 研究问题 | 结果 |
|---|---|
| 允许中途换方向，为什么 56 项突然不够？ | [33 节点反例和共享组的位置](switching.zh.md) |
| 任意重叠的组如何实现？ | [有理几何、最小字典、任意时长的价格](shared-geometry.zh.md) |
| 整数 $q$ 时，增加共享会怎样？ | [私有树的最小割与两入口共享的最大割归约](cuts.zh.md) |
| 完全不共享是否一定易解？ | [非整数 $q>4$ 和最大独立集](fractional.zh.md) |

这些结论使用各文给定的几何构造。一般张量图到这类有向图与共享组的自动识别仍待解决。

## 复现与质疑

在本目录用 Python 标准库运行

~~~sh
python -B verify_ring.py
python -B test_symbolic.py -v
python -B -S test_shared_synthesis.py -v
python -B -S test_shared_controller.py -v
~~~

[独立验算器](verify_ring.py)在指定字典里允许任意出口，并比较整张归一化动态规划表，覆盖每个测试实例的所有时长。删项失败只能否定某个删法。任意更小实字典都不可能成功的理由见[缺词攻击和离散凸性](ring.zh.md)。[势函数证明](credit.zh.md)另行处理十节点图的提前偏离和换入口。

## 研究顺序

以下保留不同阶段的论证和问题。先读索引里的最新结论。早期笔记的开放问题、估计及局部记号按写作阶段理解。固定图与覆盖所有图的通用字典是两个不同量词。

1. **从共同表示到时间顺序**　[离线交付](notes/RKF-Offline-Cuts.zh.md) · [最小充分状态](notes/RKF-Minimal-State.zh.md) · [有限缓存](notes/RKF-Finite-Cache.zh.md) · [几何动力学](notes/RKF-Geometric-Dynamics.zh.md)
2. **数域和位数**　[单槽与双槽](notes/RKF-One-vs-Two-Slots.zh.md) · [算术与次数](notes/RKF-Arithmetic-and-Degree.zh.md) · [消费者数域](notes/RKF-Consumer-Fields.zh.md) · [结构分类](notes/RKF-Consumer-Arithmetic-Classes.zh.md) · [三步 32 次](notes/RKF-Three-Step-S32.zh.md) · [多付 1%](notes/RKF-One-Percent-Law.zh.md)
3. **所有依赖图共用字典**　[最小字典](notes/RKF-Minimum-Dictionary.zh.md) · [四请求](notes/RKF-Four-Request-Orbits.zh.md) · [五请求](notes/RKF-Five-Requests.zh.md) · [增长分类](notes/RKF-Growth-Classification.zh.md) · [精确公式](notes/RKF-Dictionary-Exact-Formula.zh.md) · [29,506](notes/RKF-Exact-29506.zh.md)
4. **固定图究竟激活哪些环路**　[一般界](notes/RKF-Graph-Growth.zh.md) · [三路增长](notes/RKF-Fixed-Ternary-Law.zh.md) · [可同时生效的环](notes/RKF-Active-Cycles.zh.md) · [十节点精确式](notes/RKF-Ten-Node-Exact.zh.md) · [半整数分界复核](credit.zh.md) · [任意分母](ring.zh.md)
5. **从计数到执行**　[指数种出口与短程序](symbolic.zh.md) · [最小字典中的逐时长最优策略](deadlines.zh.md) · [通用字典的多项式描述与执行](universal.zh.md)
6. **从合并到合成**　[方向切换](switching.zh.md) · [共享树](shared-geometry.zh.md) · [自动合成](synthesis.zh.md) · [整数精度](cuts.zh.md) · [非整数精度](fractional.zh.md)

配套数据可从[有限字典](notes/RKF-Dictionaries-16-20-28.json)、[增长证书](notes/RKF-Growth-Certificates.json)、[叶标签](notes/RKF-Binary-Leaf-Labels.json)、[环路验算](notes/RKF-Active-Cycles-Checks.json)进入。本目录是研究稿和精确算术实验，未接入生产编译器，也没有将人工证明标记为 Lean 验证。
