# 每步更快，为什么整轮反而更慢

在 [0731 四启实验](../../../../../docs/math/global-compatibility/RESULTS.md)中，按平均步时挑选更快的实现，四轮都会挑错。第一轮 row2 每步省 763 微秒，却比组长 v21 多走 43 步，整轮慢 2.244 秒。后三轮每步都更慢，但少走的步数足以抵消这一差额。

硬件为 8 张 910B1，模型为 DeepSeek-V4-Flash-0731 W4A8，TP8、EP8、DSpark7、FULL_DECODE_ONLY。hot32 并发 12，每轮交付 48 × 1024 个输出词元。每步耗时取客户端轮次时长除以服务调度步数。预热和探针不计时。两对独立启动，每次启动两轮。

| 启动对与轮次 | row2 每步省 μs | 少走的步数 | v21 tok/s | row2 tok/s | 旧复赛配对推演的最小至最大 tok/s |
|---|---:|---:|---:|---:|---:|
| 1/r1 | +763.15 | −43 | 631.08 | 613.40 | 603.05 至 653.47 |
| 1/r2 | −410.22 | +107 | 581.49 | 632.76 | 555.67 至 602.13 |
| 2/r1 | −1463.25 | +51 | 606.62 | 621.96 | 579.68 至 628.14 |
| 2/r2 | −1919.73 | +98 | 586.16 | 617.61 | 560.13 至 606.96 |

右列是**事后回放**。每轮只用该轮 v21 的计数和更早[复赛](rematch/REPORT.md)中 A、B 对 G 的八组配对记录生成条件推演。G2 在 T2 之后运行，这四条投影不能作为赛前盲测成绩。四个观测均未精确落入八个历史联合点，只有两个落入最小和最大吞吐之间。另两个超过了最大值。历史支持集不保证覆盖未来。row2 合计吞吐领先约 3.44%，四轮仅一轮同时快于配对 G 和历史 631.11 tok/s，接受长度门槛也有一轮未通过。

## 冻结与复核

在仓库根目录依次运行。第一条只读[基线与历史配对](reversal_example.json)，第二条的[复核输入](reversal_observed.json)另含实际候选和第一条返回的摘要。

```sh
python -B -S -m rkf call rkf_forecast_reversal --json outputs/KernelFinder/ascend/p03/forecast/reversal_example.json
python -B -S -m rkf call rkf_forecast_reversal --json outputs/KernelFinder/ascend/p03/forecast/reversal_observed.json
```

通过 MCP 传相同的 JSON 对象给 `rkf_forecast_reversal`。要一次回放四组记录，以 `{"study":"hot32_global_reversal"}` 调用 `rkf_replay_evidence`。也可在 `outputs/KernelFinder` 目录运行以下命令。

```sh
python -B -S -m ascend.p03.forecast.reversal
python -B -S -m unittest ascend.p03.forecast.test_reversal ascend.p03.forecast.test_forecast
```

自有实验调用 [forecast_reversal](reversal.py) 时，先保存原请求和输出的 `frozen_sha256`，再测候选并补上顶层 `candidate` 与 `frozen_sha256`。复核会重算原投影并比对摘要，新增的实测诊断只放在 `observed` 下。摘要覆盖模型版本、历史门槛、原始配对计数、基线、规范化场景和投影结果。它校验内容一致性，无法证明记录时间、历史与候选的独立性或来源。用于前瞻研究时应在候选揭盲前独立保留摘要与请求。

| 字段 | 意义 |
|---|---|
| `baseline`、`candidate` | 每个工作量对象含整数字段 `tokens`、`steps`、`elapsed_us`、`drafts`、`accepted`。各轮固定相同输出量。DSpark7 每个草稿轮最多接受 7 个。 |
| `history` | 每项是一对过去的 `baseline` 和 `candidate`。取该对的步时、接受长度及剩余因子相对倍率，整组迁移到当前基线，构成一个联合点。 |
| `scenarios` | 每项含 `saving_us`、`length_ratio`、`residual_ratio` 三个闭区间。一个场景内部取直积，多个场景及历史点之间取并集。数值可用精确分数字符串。 |
| `decision` | 按同机严格胜出、严格超过 631.11、接受长度至少 4.06 且至少为对照的 97% 联合判定。无联合输入时返回 `insufficient_evidence`，不产生摘要。只给步时的残缺区间会报错。 |
| `same_host_direction` | 只比较同机吞吐。全部严格领先为 `gain`，全部严格落后为 `loss`，处处相等为 `tie`，其余为 `inconclusive`。 |
| `observed` | `in_joint_set` 检查三个实测量是否落在同一个场景内。依次放宽为 `in_rate_union` 检查实际吞吐是否可由某个场景产生，`in_rate_hull` 只检查全局上下界。 |

可直接传入[已有区间示例](example.json)。区间场景和历史点合计最多 4096 个。显式假设交付不变时，结果只在该假设下成立。仅有局部算子或代理节省时，没有足够依据把它当成服务调度步的净节省。即使全部场景过线，仍需检查独立实测、KV、抢占、数值与回答质量、设备回退、设备 ITL 和 Amdahl 兑现。工具不授权派发、剪枝或实际速度声明。

对后续实验，可用 `from ascend.p03.forecast.reversal import global_history` 读取上表四对 v21 与 row2 记录，作为 `history` 的输入。取值由历史归档提供，未包含后续候选的实测。只采用这四个点时，四个场景都会反转，方向却不同。这个结果描述所选历史样本，不能推断新候选一定反转。评估 row2 自身时不可再用这四对作校准。

## 反转的精确条件

记每步耗时为 $L=T/S$，每步交付为 $D=N/S$，平均接受长度为 $A=1+a/b$，剩余因子为 $O=D/A$。其中 $T$ 是客户端微秒数，$S$ 是调度步数，$N$ 是输出量，$a,b$ 是接受数和草稿轮数。设候选相对基线的步时比为 $q=1-d/L$，交付比为 $u=(A'/A)(O'/O)$。吞吐比恰为 $u/q$。要同时超过基线吞吐 $Y$ 和历史线，交付比必须严格大于 $q\max(1,631.11/Y)$。

在一个联合场景内，$q$ 与 $u$ 的范围分别为 $[q_0,q_1]$、$[u_0,u_1]$。步时和交付比均为正。吞吐比极值是 $u_0/q_1$ 与 $u_1/q_0$。反转是否存在还要考虑内部。

| 反转 | 存在 | 在整个场景内必然发生 |
|---|---|---|
| 每步变快却吞吐下降，$u<q<1$ | $q_0<1$ 且 $u_0<\min(1,q_1)$ | $u_1<q_0$ 且 $q_1<1$ |
| 每步变慢却吞吐上升，$1<q<u$ | $q_1>1$ 且 $u_1>\max(1,q_0)$ | $q_0>1$ 且 $q_1<u_0$ |

例如 $q$ 在 0.8 至 1.2 之间且 $u=0.9$，两个端点均无反转，内部 $q=0.95$ 却有。多场景的 `possible_reversals` 取可能方向的并集，`forced_reversals` 取必然方向的交集。两个场景可以各自必然反转而方向相反，此时 `reversal_in_every_scenario` 为真，`forced_reversals` 为空。持平不算反转。

总时间节省还可以按两种替换顺序的均值拆成 $(L_G-L_T)(S_G+S_T)/2$ 和 $(S_G-S_T)(L_G+L_T)/2$。两项分别为 −3.966 秒和 +14.839 秒，精确相加为 +10.873 秒。这是对同一笔客户端时间的记账，无法单独识别内核、请求调度或尾部空位的因果贡献。
