# RKF 重构建议 · 先让规划器看见下一位消费者

**建议启动规划核心的分阶段重构。保留公式前端、代码生成、硬件见证、服务时间线和独立实测选优。** 第一阶段让新规划器旁路运行，记录哪条历史被旧状态合并、哪一个后继能区分它们、差异能否通过实际生成和测量兑现。现在不宜直接替换整个项目。

## 1　主干上实际有什么

本页按主干提交 [c0a31e3](https://github.com/BTXeplore/recursive-kernel-finder/commit/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3) 的公开接口记录研究建议。下表固定到该提交。集成建议未变更运行时默认行为。

| 已有模块 | 保留的职责 | 新研究提出的接口问题 |
|---|---|---|
| [shared_price.price](https://github.com/BTXeplore/recursive-kernel-finder/blob/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3/outputs/KernelFinder/instruction_lab/consumer/shared_price.py#L80) | 特定二次作用下的有理标量乘积数及可选构造 | 内部已有独立读出基。若两个输出只报同样的秩，后续仍可能需要不同方向。新增独立接口交付基、坐标身份和域。这里的乘积数和缓存新增维数须分别计量。 |
| [planner.pareto_from_catalog](https://github.com/BTXeplore/recursive-kernel-finder/blob/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3/outputs/KernelFinder/instruction_lab/planner.py#L105) | 分段逻辑 I/O 可加时按位置、核数维护前缀 | 在原假设下继续使用。跨切口复用时，若不知道上段实际交付了什么，就不能把两个同价前缀视为同一个未来问题。 |
| [joint_pareto_dp](https://github.com/BTXeplore/recursive-kernel-finder/blob/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3/outputs/KernelFinder/instruction_lab/joint_planner.py#L212) | 联合考虑硬件代价、精度与切分 | 新增方向只是资源之一。数值误差、峰值容量、布局和通信状态仍需保留。 |
| [cut_contract.verify_interfaces](https://github.com/BTXeplore/recursive-kernel-finder/blob/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3/outputs/KernelFinder/cut_contract.py#L22) | 验证切口和外部输出 | 扩展时补验证跨段保留量能否精确恢复需求，以及语义允许何种重排。 |
| [service_model.compatibility.solve](https://github.com/BTXeplore/recursive-kernel-finder/blob/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3/outputs/KernelFinder/service_model/compatibility.py#L148) | 对已列出的选项、共享绑定与容量求解，超预算返回未知 | 可用于小型字典绑定。它要求先有有限选项，不能对十节点例先生成整部字典。 |
| [service_model.graph.compile_batch](https://github.com/BTXeplore/recursive-kernel-finder/blob/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3/outputs/KernelFinder/service_model/graph.py#L54) | 验证一次批次内的拓扑序，区分数据依赖、资源与通信 | 周期控制流另建图，每次展开后的具体执行仍交给已有批次模型。不要放松它对循环或前向边的拒绝。 |
| [plan_selection.select](https://github.com/BTXeplore/recursive-kernel-finder/blob/c0a31e32eabdddde78d8b3f378d183bdb63d3ea3/outputs/KernelFinder/plan_selection.py#L6) | 用独立种子筛选和确认，严格配对计时 | 保留为运行性能验收关口。字典小、标量乘积少都不能替代实测。 |

## 2　第一件应当落地的功能

新规划器输入需要明确四件事。

1. **消费者需要什么。** 用同一组输入坐标下的子空间或经验证的恢复关系描述，并记录代数域、布局、形状、算术约束。
2. **何时知道下一个需求。** 将事先已知的静态后继、运行时才揭晓的路由、必须全部交付的并行扇出分开。并行扇出不能当成三选一对抗菜单。若路由已经揭晓，不应套用提前承诺的下界。
3. **当前实际留了什么。** 价格状态可供快速报价。具体出口需要提供可验证的基或生成式、锁定和可重选方向、从入口到出口的代价及恢复见证。
4. **何时能够剪枝。** 在相同外部契约下，若一个候选覆盖另一个所有未来交付，且各受约束代价不增，才允许按对应证书合并。只比较秩、几何字典项数、下界或静态硬件评分时，默认保留两个候选或明确标为启发式。

输出的首个有用诊断是一对同价前缀、一条能区分它们的后继序列，以及各自的增购量和恢复操作。这样 AI 能从反例发现该补哪个状态字段，开发者也能直接复放。

## 3　迁移顺序与退出条件

**第一步，补最小判别例。** 新增独立研究模块，输入菜单和原始子空间基，输出哪些转移保持方向、哪些可以丢弃并重选、哪些环路确实可正向拼接。条件不满足就报告超出模型范围，不剪枝。小图用穷举和精确价表交叉验证。

* [两条返回边](../notes/RKF-Active-Cycles.zh.md)的基础图必须找到两个代表，增强图应能给出指数下界的实际路径。只改菜单边，禁止把矩阵本身当作增长标签。
* [十节点图](../notes/RKF-Ten-Node-Exact.zh.md)在 $t=3.5,4,4.5,5$ 时应分别算出 8、10、19、22。必须允许提前偏离，不能把守卫复位忽略。1% 只计算公式与压缩规则。
* [四需求图](../notes/RKF-Exact-29506.zh.md)的 1% 通用值为 1,184 和 29,506，固定菜单图分别少 3。验证时标明量词，不能混用。

**第二步，引入跨段规划旁路。** 可用 1214 的生产者与消费者子图，固定同一输出、精度、路由可见时刻、批次和比较边界。先找出一个真实的同价前缀被后继区分的案例。若真实图没有对抗分叉，就从确定性跨段复用开始，勿人为制造路由不确定性。新规划器仅生成候选和解释，与旧规划器同跑。禁用跨段复用时，应能在同一可加代价域中复现旧规划器的最优报价，允许等价最优解的顺序不同。

**第三步，在生成代码后决定是否换默认。** 保留精度回归、实际指令和访存核对、通信重叠以及多 token 的端到端配对计时。分开报告搜索耗时、编译耗时、额外存储、执行延迟、吞吐与尾延迟。若只是数学字典变小而实际收益消失，保留反例，继续使用原路径。若发现在给定时间预算中减少了无效编译或提高了确认集收益，再逐个工作负载开放。
