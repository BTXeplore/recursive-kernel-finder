# RKF 的侦察任务与跨会话交接

侦察器为多消费者有序前缀生成器分配验证预算。动作是提名一张新图上的一个具体程序，反馈来自它与当前对照在同一输出契约下的配对运行。生成器会搜索归并树、消息表示、根和读者分组。CPU 用独立全排序逐一核对读者的行 ID、分数与解码值。只有同一契约下两份完整程序完全相同，才从正式提名池里剪掉。单独保留的同程序 A/A 实验估计计时噪声。[生成器](../outputs/KernelFinder/instruction_lab/summary_search.py) · [归并证明与反例](../outputs/KernelFinder/instruction_lab/lean/SelectionSummary.lean)

## 同样 12 次提名能发现几个正例

| 提名策略 | 历史校准 CPU 初筛 | 历史留出 CPU 初筛 | 新图 CPU 初筛 | 新图两批新输入都复验通过 |
|---|---:|---:|---:|---:|
| 依次取候选 | 0 | 4 | 2 | 2 |
| 按代理收益排序 | 0 | 5 | 3 | 3 |
| 轮流覆盖结构类别 | 1 | 4 | 3 | 3 |
| UCB 自适应分配 | 1 | 4 | 4 | 3 |

所有策略共享候选池，跨策略重复提名只读取一次实物回执。每种策略只能根据自己的过往观察选下一项。覆盖与 UCB 在类别内部使用相同的代理排序。类别按消息数是否减少、其次总字节是否减少划分。UCB 依据截至当前的成功比例和探索项选择类别。初筛以六轮交错配对的中位降幅至少 5% 为条件。四种策略的提名顺序全部锁定后，复验阶段才打开另外两批输入。[冻结的规程](../outputs/KernelFinder/instruction_lab/evidence/scout-20261207/protocol.json) · [提名顺序](../outputs/KernelFinder/instruction_lab/evidence/scout-20261207/nominations.json)

新实验在另外一个预先选定的连续索引区间生成 128 张留出图，剪去 89 个相同程序。四种策略的 48 次逻辑提名合计访问 23 个不同候选。实验随后对全部 39 个不同程序及 12 个预选同程序对照，各用两批新分数和数值表复验。7/39 个不同程序两批都过线，同程序对照也有 1/12 两批都过线。按模型预测至少改善 5% 来筛，20 个提名中有 4 个复验正例，另有 3 个正例落在门槛外。不同程序的正例定义是完整 CPU 参考区域耗时改善，目标加速器与推理服务还需要各自的测量。[原始新计时](../outputs/KernelFinder/instruction_lab/evidence/scout-20261207/live-cpu.jsonl.gz) · [混淆矩阵与汇总](../outputs/KernelFinder/instruction_lab/evidence/scout-20261207/results.json)

本轮选择代理排序作简单对照，继续保留 UCB 作挑战者。若后续在新模型、不同图族和独立设备计时上，同样预算内能稳定发现更多正例，再考虑训练可跨步改变搜索方向的策略。输出校验或数学证明能淘汰错误改写；本轮代理与 CPU 噪声的大小决定了它们作为性能奖励的适用范围。

## 在没有聊天记录时接手

在 `outputs/KernelFinder` 使用 Python 3.12 或更高版本。以下回放只需标准库。状态目录可放在仓库外。

```sh
python finder.py --state ../../scout-state scout init --source replay --fold holdout --budget 12
python finder.py --state ../../scout-state scout step --count 4
python finder.py --state ../../scout-state next
python finder.py --state ../../scout-state scout step --count 8
python finder.py --state ../../scout-state scout status
python -m instruction_lab.scout_evidence
```

SQLite 记录候选、策略各自看过的证据、剩余预算和原始回执。一个轮次在所有策略的提名确定后获取数据，再原子提交各自的进度。进程中断后，已校验的回执能复用，重新打开同一目录即可继续。源码指纹与实测环境固定在研究状态里。更换实现时，可以从 Git 找回原版本，也可以建立新的对照。固定的 CPU 规程可在不同模型或人工控制器接手时运行。这是一个有限预算的执行器。

希望交给本地程序完成时，执行 `python finder.py --state ../../scout-state scout run`。它会从当前进度完成余下提名，并在新测模式继续完成预先约定的复验。源码不匹配时，交接记录会给出恢复提示；从干净的 Git 检出初始化时还会保存提交号。本轮新测在 [冻结提交](https://github.com/BTXeplore/recursive-kernel-finder/commit/2ea00b94675e14310a8a61379327fb03f79b0fc9) 上执行。历史回放随后统一了 Python 元组和 JSON 数组的比较方式，两种运行的源码指纹均在提名清单中。

用 `--source live --start 32768 --size 256 --fold holdout` 初始化新目录即可进行新测量。提名用完后通过 `scout audit --count 51` 复验，`scout show ID` 可读单例。复跑真实计时会产生新的样本。原始六小时日志含 4,931 个解码器消融情景和 4,931 个生成情景；程序可以从头重建消融表。[六小时最终表](../outputs/KernelFinder/instruction_lab/evidence/offline-20261207/FINAL.md) · [原始日志](../outputs/KernelFinder/instruction_lab/evidence/offline-20261207/run/cases.jsonl.gz)

公开的长期 agent 实践中，OpenAI 描述了把仓库作为可导航的知识源、让自动检查直接反馈给执行者。Anthropic 描述了用进度记录、提交和重新可运行的验收环境完成跨上下文交班。RKF 采用这两个具体做法，研究状态和性能判断都能在无语言模型的进程中重建。[OpenAI 工程报告](https://openai.com/index/harness-engineering/) · [Anthropic 工程报告](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)

## 本次分支审阅与下一份贡献

多读者检索现在有一条可以直接交班的设备实验。从导出的 PyTorch 图恢复共同分数和各读者前缀，再把搜索器选出的树与手写的全量 AllGather、局部前缀 AllGather 和单根按需分发比较。八卡计时一直到四个读者交付完整结果，每个阶段的 JSON 都保留原始配对样本。[八卡命令、输入范围和验收规则](distributed-prefix.md)

候选 #224351 的四个读者也可以驱动 MFlashKV 的稀疏读取实验。冻结的排序、行 ID 和解码校验值沿用原始记录，读页数和暂存空间单独计量。[页读取契约、CPU 回放与设备验证](mflashkv.md)

| 已审阅的提交 | 采用的部分 | 证据范围 |
|---|---|---|
| [主线昇腾实验](https://github.com/BTXeplore/recursive-kernel-finder/commit/434c99c) | 厂商对照、设备计时、不同种子确认和离线预算回放 | 910B2 RMSNorm 六组均保留厂商路径 |
| [G42 投影](https://github.com/BTXeplore/recursive-kernel-finder/commit/1c34ad1) | 合成输入、可检查的投影候选与编译过滤 | 本分支提供搜索实现；910B1 收益需对应实测 |
| [RTX 调度与复核](https://github.com/BTXeplore/recursive-kernel-finder/commit/2f30d6f) | 联合切分调度、配对时延与 p95 检查、可回放图谱 | 记录对应具体 RTX 形状、精度与区域 |
| [数学与真实依赖图](https://github.com/BTXeplore/recursive-kernel-finder/commit/d11d39e) | 依赖图剪枝证书、普通递归对照与有序前缀生成器 | 同节点预算与同墙时预算各自报告 |

#224351 已完成 HiDevLab 910B3 单卡验证。两个进程各跑 96 对，生成方案相对冻结平衡归并的配对中位降幅分别为 55.84% 和 56.35%，四个端口的逐轮原始字节全部对齐。固定五次设备内复制、只改变载荷的对照仅相差 0.11 µs。后续多卡实验仍需测量真实拓扑的通信和整模型延迟。[单卡方法与原始结果](../outputs/KernelFinder/instruction_lab/evidence/selection-910b3-20261208/REPORT.md) · [候选数据](../outputs/KernelFinder/instruction_lab/evidence/offline-20261207/selection-224351.json) · [输入与四输出校验值](../outputs/KernelFinder/instruction_lab/evidence/offline-20261207/fixture-224351.json) · [输入生成器](../outputs/KernelFinder/instruction_lab/selection_fixture.py)
