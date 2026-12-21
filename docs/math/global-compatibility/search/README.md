# 同一份桥实现能否交付全部读者

[一页复盘 · 为什么单桥首选没有赢下 85 桥](LESSON.md)

目标是找到一个同时满足全部读者和资源约束的候选。在此实验的六个单项变体中，部署决策是一个模块标识，不能按层、读者、输入种子或计时轮次重选。这里采用有限枚举，算术域与 RKF 原有的整数切片理论分开处理。判据仅覆盖这张候选表。

## 复核

仅用 Python 3.11 以上标准库。保留本目录及上一级的 [screen](../screen/)、[LOCK.json](../LOCK.json) 和[协议](../PROTOCOL.md)。以下命令从本目录运行，默认输入按脚本位置解析。

~~~sh
python -I -B -S -Werror test_global_check.py -v
python -I -B -S global_check.py
python -I -B -S transfer.py
~~~

默认读取 `../screen` 与 `../LOCK.json`，复算首组提名、两组留出、字节对拍、固定集、独立探针及冷热代价表。预期 `lock_matches=true`、提名为 row2，冷态首选 dec256，热态首选 dl2。[独立清单](fingerprints.json) 固定十组源码与二进制摘要、控制项和拓扑摘要。源码摘要在封存时从原始文件计算，二进制摘要来自构建记录。默认核验记录之间的一致性，`source_reconstruction.status` 明确为 `skipped`。没有在本机编译或执行设备代码。

* 更换输入可用 `--evidence <筛选目录> --lock <锁定文件>`。只复核常量与反例可用 `--static-only`。
* 如已具备四次服务记录，运行 `python -I -B -S global_check.py --service ../evidence`，核对 g1、t1、t2、g2 的命名空间、拓扑、八秩覆盖和二进制摘要。该项不判断图内实际执行路径或服务胜负。
* 本地持有原始树时，运行 `python -I -B -S global_check.py --sources <原始树>`。树中需有 `gold/` 与原版 `direct/` 生成器。先按清单校验文件，再在内存中重建七组共 21 个文件，执行分配与向量地址检查。如果存在 `judge/`，还校验原始评测脚本与图摘要。已有任一生成目录时，七组均需存在并逐字节吻合。未提供这些受限文件也能完成默认离线复验。

[独立脚本](compat_0731.py) 可以单独带到其他仓库。首条只读 `edge3/edge.jsonl`，第二条同时要求 `bytes3/bytes.jsonl`。证据路径可替换。

~~~sh
python -I -B -S compat_0731.py ../screen --mode cold --request-only
python -I -B -S compat_0731.py ../screen --mode hot
~~~

默认仅比较六个新候选。仓库内若有 `outputs/KernelFinder/service_model/compatibility.py`，单测会同时调用该求解器。加 `--controls` 可把 gold 和 mirror 也放进代价表。已有 RKF 的 `service_model` 和本目录在 Python 路径中时，还可直接核对动态规划解。

~~~python
from pathlib import Path
from service_model.compatibility import solve
from compat_0731 import replay, crosscheck

table = replay(Path("../screen"), mode="cold")
answer = crosscheck(table, solve)  # 内部调用 solve(**table["request"])
~~~

## 交付和计价

按八个 rank 的存档拓扑，85 次调用中 A 有 43 次、B 有 40 次、C 有 2 次。六槽依次为残差、post、comb、BF16 归一化、选配 FP32、选配辅助均值。前三槽传给后继桥或末端 post。A 的 MoE 同时读取两次 BF16 和一次 FP32。B、C 的注意力读 BF16，第 81、83 号桥从第六槽向图外返回辅助值，编号从零开始。图中六槽的读取边合计分别为 85、85、85、128、43、2。额外的 D 用例同时要求两项选配输出。

三组代理均保持整条 85 桥状态链。逐槽要求有限的最大绝对差为零，并验证可选槽位。该比较把正负零视为相等。另查 19 种行数乘四种开关、十个实现的六槽字节对拍与八路输入保持。这 76 例只覆盖未计时的 eager 调用。代理将 MoE 和注意力简化成局部投影，不能代表专家路由、通信、图内回退、端到端服务或并发正确性。

单桥代价取 `edge3` 中 M=96 各接口五个样本的中位数。用 0.1 ns 为整数单位，保留微秒记录小数点后四位。令 $c_{s,t}$ 为接口 $s$ 和候选 $t$ 的代价，权重 $w=(43,40,2)$。独立选取的成本为 $L=\sum_s w_s\min_t c_{s,t}$，统一部署为 $G=\min_t\sum_s w_s c_{s,t}$。$G-L\ge0$，且等号成立当且仅当各接口最优集合交集非空。求解器请求以 `bind.module` 表示同一部署。冷、热各自求解。五个样本的波动及各次输入差异会影响该表，结果仅作诊断。

正式提名按[冻结的评分规则](rules.py)取第一组 91731 代理相对 gold 的配对比中位数。两组留出 92819、93907 各自复核旧规则，还单独检验与 mirror 的直接配对比中位数。附加条件失败时不重新提名。两种规则可以分歧。固定 gold 为 100，候选依次 40、50、90，mirror 依次 30、70、80。两组对 gold 的中位数为 0.5 和 0.7，但候选直接除 mirror 的中位数为 9/8。单测把三行重复 17 次组成 51 对。

## 共享资源和静态边界

* v21 显式预留每个 AIV 的 UB 196096 字节，按原注释的 192 KiB 预算剩余 512 字节。每个 AIC 的 L1 为 524288 字节，L0A、L0B、L0C 各自为 65536 字节。后四项沿用 v21 自身预留作为比较预算。提供原始树时，程序还检查实际 InitBuffer 表。三类调用串行，A 负责记一次预留，B、C 共用。该检查没有模拟编译器额外分配、片外流量或多流争用。每设备静态 workspace 也以串行使用为前提。
* dl2 只在同一 AIC、同一只读权重、固定单 K 片且两个槽已填满时跳过复制。M≤64 不命中。M=96 有 22 个活跃 K 分片，各第三次调用合计跳过 $24\times16384\times4=1572864$ 字节有效载荷，不能换算成 HBM 节省量或时延。
* dl3 在 64 个 FP32 临时元素内写两组独立加法，保持原有序配对。row2、row4 用零块步长广播第二源。重建时从实际生成语句解出块和重复步长，逐个验证地址、重数与加法次序。dl1 调整就绪和等待点，dec256 仅特化每次调用的 1 至 256 行区间。源码复验不能替代 CANN 编译、同步正确性检查和设备复测。
* 两个反例完全合成。若 A、B、C 分别接受 {dl2,dl3}、{dl3,row4}、{row4,dl2}，每对都有解，三者共同部署失败。若三个同时存活的独立临时区各需 192 字节，任两个可放入 UB 余量，三个一起超出 64 字节。同一分配被重复读取时只计一次。
