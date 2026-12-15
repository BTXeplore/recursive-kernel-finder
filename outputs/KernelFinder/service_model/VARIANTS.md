# 从硬件实现到请求交付

在仓库根目录运行 `python -B -m rkf demo variants`，或向 MCP 调用 `rkf_search_hardware`。用 `rkf_replay_evidence` 传入 `{"study":"flash_1214"}` 可复核上一轮观测的算术。四个新接口均为只读，保留原有 `rkf_model_service` 和所有历史请求。输出不自动批准部署。

## 选择下一次测量

```python
# 在 outputs/KernelFinder 执行
from cerebellum.agent import invoke
q = dict(rows=64, device="Ascend910_9382", build="my-emitter-v1",
         workload="fixed-bridge-v1", boundary="consumers", mode="graph")
plan = invoke("rkf_search_hardware", q)
trial = plan["next_probes"][0]
print(trial["id"], trial["parameters"])
# 以下数值仅示范接口。实际使用时提供同输入、同设备的参考与候选纳秒对。
q["observations"] = [dict(id=trial["id"], pairs_ns=[[130,120],[135,128]],
                          checks=dict(y=True,h=True,inputs=True,replay=True))]
print(invoke("rkf_search_hardware", q)["measured"])
```

范围为四路 mHC、宽 5120。首核分成 128、256、512、1024 宽的块，每程序处理 1 或 5 块。归一化可用原生算子、标量或 4、8、16 行向量。共 40 个实现参数组合。搜索返回实验参数，调用者负责生成、编译和运行相应实现。调度规则决定实验优先级，所有组合仍可查询。未知参数的性能不作外推。

- 用 build 区分候选源码、编译选项和软件栈，用 workload 区分输入集及参考实现。设备、核心数、形状、执行模式、计时范围、数值接口和参数都进入 ID。先检查范围，再按同一候选的配对比值中位数排序。
- 输入不变、两路 BF16 结果和改写输入后图重放都须检查。任一失败覆盖同 ID 的全部快样本。单个失败不能排除另一向量宽度或编译版本。原始哈希和样本仍由实验方保管。
- 浮点顺序要与目标匹配。四路按来源顺序累加，先写回 BF16 的 y，再用舍入后的 y 计算 z。舍入后的 z 进入均方归约。原生 mean、标量和向量 rsqrt 是不同实现。输出 y 还有下一次混合系数这一读者。

## 数学与放置

`rkf_solve_waves` 的每个项是整数 [w,a,b,q]，计算 w × ceil((a n + b)/q)，q 必须为正。取 L 为各项 q/gcd(a,q) 的公倍数，则 D(n+L)−D(n) 为常数。逐余数类求有限零点、无限等差数列和最早的永久非正阈值。若周期超过预算则返回 unknown。此子类可精确处理，未声称能求解任意递推的正性。

前一轮候选使用 `{"terms":[[50,1,0,48],[-11,5,0,48]]}`。D(n+48)=D(n)−5，故 D(n+96)−2D(n+48)+D(n)=0。湮灭多项式有重根。正整数无零点，48 和 49 之间却发生符号变化，346 起永久非正。见 [Lean 证明](../instruction_lab/lean/WaveLaw.lean)。问题划分借鉴 [Alpöge、匿名合作者和 Claude 的 Skolem 项目](https://math.mit.edu/~drew/alpoge-anon-claude/project-03/index.html)，这里用初等整数证明。22 个边界实测有 7 个误判，不能把谓词证明当成硬件最优性证明。

`rkf_audit_route` 输入两组加偏置后的有限 FP32 位模式、实际 Top-K 下标、每个专家的分区和源分区。所有分数精确转为 2⁻¹⁴⁹ 的整数倍。门限间隔严格大于两倍最大分数扰动时，原集合内任意一项都严格胜过外部任意一项。见 [RouteLaw.lean](../instruction_lab/lean/RouteLaw.lean)。等号允许平手。该条件仅证明集合，无法保证顺序、权重或模型输出。反例回放中的误差来自两次执行，不能提前当作解析上界。

## 收益预测

```python
import json
from pathlib import Path
from cerebellum.agent import invoke
service = json.loads(Path("service_model/example.json").read_bytes())
scenarios = [dict(id="light", fixed_ns=[60,3]), dict(id="heavy", fixed_ns=[10,40])]
print(invoke("rkf_forecast_variants", dict(service=service, operator="attention",
                                          scenarios=scenarios)))
```

每个配对情景替换同名计算事件的固定开销。保留原图中每个活跃请求的增量、资源顺序、批次策略、请求到达和词元交付条件。对两个分支分别从头调度。若给出 network={operator, per_peer_ns}，每个情景还要给出 route，格式同路由检查。在指定通信事件上为每个不同的远端目标添加固定时间，并重算重叠，假设此放置和每批扇出在该情景内固定。传输计价须来自外部测量或明确假设。不能把已包含通信的时间再次加给网络。

输出报告所有提供情景中的精确有理数范围。任一情景出现输出冲突、数值证书缺失或指定的路由读者无法保持时，撤回同输出收益范围。未提供路由时，按原有服务合同的完整决策界计算。情景集合之外的设备波动、批内变化和带宽争用不在结论内。占用、数值界和敏感性假设见 [原服务模型](README.md)。

## 1214 正反例

[紧凑记录](flash1214.json) 中 windows_ns 每行依次为参考、对照、辅助的单桥中位数和含混合系数与路由的三个中位数。BOS 主干 40 层的实际输入固定重放，单图一次调用，计时单位为纳秒。waves_ns 为行数、拆开、复用。原始文件哈希用于关联外部实验包，紧凑记录不能替代原始重测。

- 上轮对照与辅助均通过双输出检查。保留辅助前段、换八行向量尾段后，32 个配对点全部更快。标量倒平方根探针有 230/4096 个差异，向量为 0/262144。有限样本不能证明普适等价。
- 把单桥节省全部转移给消费者组合，会把两候选的优劣预报反。用 A 的消费者时间减去局部节省得到 B 的预测时间，实测比预测慢 277,980 ns。该检查不读取 B 的消费者时间构造预测。
- 故意跳过一次 BF16 舍入，词表前八名相同，全部 129,280 个分数却都变了。六层专家集合变化。另一独立样本中，模拟 16 分区后增加一个远端。第 36 层同一组 FP32 分数在不同后端的并列选择会改变集合。

复核命令为 `python -B -m unittest service_model.test_variants`。仓库不分发模型权重或计算资源凭据。
