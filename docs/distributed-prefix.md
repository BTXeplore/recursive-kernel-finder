# 从多读者检索图到八卡执行计划

这个实验回答一个具体问题。同一份行分数供多个读者取不同长度的有序前缀时，RKF 选的归并树能否让最后一个读者更早拿到完整结果？每个读者要交付行 ID、原分数和两个解码值，等分时行 ID 小者在前。

## 图是怎样认出来的

在 `outputs/KernelFinder` 中执行以下命令，可以检查自己的 `torch.export` 导出图。输出给出分数生产者、有序行分片、共同查询、每个前缀节点和 K。读者放在哪张卡、值表是否在当地可读，属于部署信息。

```sh
python finder.py prefix-graph retrieval.pt2
```

当前识别两类静态 FP32 图。一类用 `cat` 拼接各分片已算完的行分数，另一类先用各分片的行向量和同一查询做完整点积，再拼接结果。识别器从稳定降序排序及其从零开始的前缀切片恢复顺序，可以处理多个排序，也可以处理一个排序供多个读者使用。原分数允许由选中行的 ID 读取。若仍需返回整张分数表、排序会发生不可预期的并列、或者分片只是同一行待求和的部分结果，识别器会放弃提名。一个反例是两卡的部分分数分别为 `[6, 0, 5]` 和 `[0, 6, 5]`。求和后的第一名在两张卡的本地前一名之外。[图识别与导出](../outputs/KernelFinder/instruction_lab/prefix_graph.py) · [排序的并列语义](https://docs.pytorch.org/docs/2.11/generated/torch.topk.html)

## 比的四个程序

| 程序 | 通信与计算 |
| --- | --- |
| `dense_shared` | 原生 AllGather 收齐全部分数，每个有读者的 rank 只选一次所需的最长前缀，并共享解码。 |
| `local_shared` | 各 rank 保留最多全局最大 K 个候选，一次 AllGather 传候选。每个读者 rank 再选一次，解码也共享。 |
| `root_shared` | 手写单根程序。在需要最大 K 的读者中选 rank 最小者作为根，其他分片只向它发送局部候选。根只排一次，只向有读者的 rank 分发所需长度的前缀。 |
| `rkf_tree` | 原有搜索器根据图恢复的读者搜索分组、根、树与消息表示。后端按树执行实际的点对点发送与接收。稠密消息带 FP32 分数，截断消息带 FP32 分数和可精确表示的全局 ID。 |

四条路径都运行设备原生 Top‑K。设备实验限定整数值 FP32 分数在 −63 到 63 之间，并检查全局行数上限。这样可以把分数和并列顺序编码成一个精确 FP32 整数。手写的局部前缀和单根对照还可以用这个四字节键传输候选。执行器在启动时逐 rank 核对生成树的消息数和净载荷与搜索器的预测是否一致。物理链路流量需要硬件计数器单独测量。[搜索器](../outputs/KernelFinder/instruction_lab/summary_search.py) · [分布式执行器](../outputs/KernelFinder/instruction_lab/distributed_prefix.py)

## 八卡运行

在一台已分配八张昇腾卡、已加载 CANN 且 `torch` 和 `torch_npu` 版本匹配的 Linux 主机上，从此 PR 的仓库根目录执行。脚本使用作业可见的本地设备序号、HCCL 和一个进程一张卡。两个用例都使用合成数据，无需检查点或推理服务。

```sh
cd outputs/KernelFinder
torchrun --standalone --nproc-per-node=8 -m instruction_lab.prefix_bench \
  --backend hccl --rounds 15 --output /tmp/rkf-prefix-910b1.json
```

- `archive` 沿用 #224351 的 384 行、12 份冻结输入和四个读者的逐字节摘要。八卡时分为每卡 48 行，读者在 rank 2、0、1、2，要取 256、256、32、32 行。计时从各卡分数就绪开始。八卡部署重新生成执行树，原三 rank CPU 记录有自己的拓扑和消息数。
- `wide` 默认每卡 4,096 行，每行八个特征。图本身已经只排序一次，位于最后一张卡、第 0 张卡、中间卡、最后一张卡的读者分别要 16、128、32、64 行。计时从行向量、共同查询和值表就绪开始，包含每次重新计算点积。CPU 用独立的整数点积和全排序产生参考答案。

计时前，每个方案都会逐输入跑到最后一个解码值，核对所有读者的 SHA‑256。每轮用相同输入、打乱四个程序的次序。各 rank 在共同的屏障后开始主机计时，执行完本地端口并同步设备后停表，比较所有 rank 中的最大耗时。输出摘要、时间汇集、生成计划与建图在计时区间外。JSON 保存每轮次序、各 rank 原始微秒数、环境、源码指纹和每个读者的参考摘要，并在每个阶段结束时写盘。

初筛按 p50 选方案，随后在两个不同输入种子上复核。只有初筛选中了生成树，并且它在两批复核中分别对三个手写对照都达到配对中位降幅至少 5%、胜率至少 80%、p95 持平或下降，才记录 `tree_confirmed`。每批至少 10 对才可通过。其他结果记作 `retain_shared_control`，`screen_control` 给出初筛较快的手写对照。这个结论只覆盖该检索子图和测量后端。[计时与判定代码](../outputs/KernelFinder/instruction_lab/prefix_bench.py)

使用 Linux CPU 检查启动和输出时，可执行同一入口。

```sh
torchrun --standalone --nproc-per-node=2 -m instruction_lab.prefix_bench \
  --backend gloo --rounds 2 --output /tmp/rkf-prefix-smoke.json
```

## 八进程 CPU 结果

同一台 i9‑13900HX 的 WSL2 环境，10 个可见逻辑 CPU，每次启动 8 个 Gloo 进程，每进程 1 个 PyTorch 计算线程。下表来自包含三个手写对照的冻结版本。两次独立启动各有两批复核输入，每批 15 个交错轮次。降幅按每轮与同轮对照配对后取中位数，负值表示生成树耗时更长。

| 用例 | 对照 | 四批复核的配对耗时降幅 | 生成树胜出的配对 |
| --- | --- | ---: | ---: |
| 384 行归档 | 手写单根 | −99.1%、−96.8%、−106.6%、−101.7% | 0/60 |
| 32,768 行点积检索 | 全量 AllGather | 56.3%、54.6%、52.7%、53.7% | 60/60 |
| 32,768 行点积检索 | 局部前缀 AllGather | 29.6%、30.6%、31.7%、32.6% | 60/60 |
| 32,768 行点积检索 | 手写单根 | −12.0%、−12.5%、−7.4%、−11.1% | 10/60 |

初筛在两个用例、两次启动中均选中手写单根。宽图的搜索结果也把归并放到 rank 0，只把所需前缀发给读者。生成树的截断消息每行用八字节，手写单根用四字节，两者的调度实现也有差别。当前实验测得的是这些差别合在一起的耗时。[三对照冻结提交](https://github.com/BTXeplore/recursive-kernel-finder/commit/123da9fce763b7de60a5bfe29da4d13e3334fdfb)

早一版只对比两个 AllGather，宽图两次启动都把生成树判为通过。检查生成的拓扑后加入了手写单根，并在计时前更换初筛和复核输入。归档保留前后两版共四次运行。执行 `python -m unittest instruction_lab.test_prefix_graph.ReceiptTest` 可仅用标准库从原始 rank 样本重算判定，同时核对 #224351 的输出摘要。[两对照冻结提交](https://github.com/BTXeplore/recursive-kernel-finder/commit/077da06bc49f0ba27dab11ca72569f20cf36aae8) · [全部原始回执](../outputs/KernelFinder/instruction_lab/evidence/distributed-prefix-gloo8.json.gz)

## 冻结后在新请求、新形状上计时

外部工作负载提供完整行分数和打包值表。JSON 根对象含非空 `source` 和 `inputs` 数组，每个请求有唯一字符串 `request_id`、−63 至 63 的整数数组 `scores`、同长的字节数组 `values`。行 ID 是数组下标。每份文件至少两个请求，各请求行数相同并能等分给所有进程。两份文件的 `source` 应标识同一数据来源、计分和编码方法。预先划定不同的请求 ID 和行数。输入构造属于应用适配的一部分，报告应写清记录来自生产、公开检索集还是合成数据。

在 `outputs/KernelFinder` 运行。下面示例的留出文件每个进程 4,337 行。冻结命令读取校准回执与目标行数，在看到留出计时之前固定实现、比较基线、目标图和归并树。保存打印的摘要以便正式执行时核对。

```sh
torchrun --standalone --nproc-per-node=2 -m instruction_lab.prefix_bench \
  --backend gloo --case scores --dataset train.json --rounds 10 --output calibration.json
digest=$(python -m instruction_lab.frozen_prefix freeze calibration.json \
  --rows-per-rank 4337 --output policy.json)
torchrun --standalone --nproc-per-node=2 -m instruction_lab.prefix_bench \
  --backend gloo --case scores --dataset holdout.json --rounds 10 \
  --policy policy.json --policy-sha256 "$digest" --output holdout-result.json
```

每个校准请求都对照全量 AllGather、局部前缀 AllGather、按读者分发的单根和生成树。固定对照取各请求 p50 之和最小的手写实现。只有生成树在每个校准请求上对三种对照均越过 5% 配对降幅、80% 胜率和 p95 门槛，才在留出形状上启用树，否则整批回退到选定对照。

正式执行核对源文件指纹、部署元数据、进程数、目标图和计划、请求 ID 隔离。每轮把冻结选择作为第五次独立调用，与四个原程序随机交错。每次校验四个读者的行 ID、原分数、两个解码值。结果中 `cases.scores.heldout` 报告逐请求对各手写实现的配对耗时，以及冻结选择与固定对照的各请求 p50 总和。选择器回退时，两个计时分别执行同一程序，差值用于观察 A/A 噪声。计时从分数就绪开始，因此应用级报告还需要独立计入打分和服务开销。本入口只比较此实验包含的三种手写控制，厂商融合实现需另外接入后才能参与胜负判定。
## ArguAna 公开查询的前瞻留出结果

用 BEIR ArguAna 的公开文档与查询构造有界词项重叠分数。先用 6 个查询、4,096 行校准，再把选择器、目标图、两进程部署和计时口径冻结到提交 `925a97a`。留出的 16 个查询此前没有用于校准，目标形状扩到完整的 8,674 行。数据准备脚本固定文档和查询的哈希顺序，校验公开压缩包的 SHA-256，逐查询产生完整分数与打包文档特征。[公开语料来源](https://github.com/beir-cellar/beir#beir-a-heterogeneous-benchmark-for-zero-shot-evaluation-of-information-retrieval-models) · [冻结提交](https://github.com/BTXeplore/recursive-kernel-finder/commit/925a97aed51594f78abdc60fd3ff5ce02c095d52) · [数据生成器](../outputs/KernelFinder/instruction_lab/benchmarks/prepare_arguana.py)

一台 Windows i9-13900HX 上运行两个 CPU/Gloo 进程，每进程一个 PyTorch 计算线程。每次从分数已经就绪测到最后一个读者完成解码，取两进程最大耗时。每个查询测十轮，五个执行臂随机交错，下表汇总各查询的中位数。这个量表示同一组选位调用的比较，服务端打分、排队和模型推理不在计时范围。

| 执行臂 | 16 个查询的耗时中位数之和 |
| --- | ---: |
| 冻结选择，独立计时 | 11.109 ms |
| 全量 AllGather，共享选取和解码 | 11.190 ms |
| 局部 Top-K 后 AllGather | 12.259 ms |
| 按读者分发的手写单根 | 12.279 ms |
| RKF 生成的归并树 | 15.885 ms |

冻结选择对全部请求使用全量 AllGather。它也是在整批留出数据上耗时最短的固定手写方案。前两行各自执行了同一程序，约 0.72% 的差异反映本轮 A/A 波动。生成树比全量对照多耗时约 42%。从公开压缩包独立重建的两份输入均与实验的输入哈希相同，留出集中全部 64 个读者输出摘要与独立全排序一致。[校准原始计时](../outputs/KernelFinder/instruction_lab/evidence/frozen-prefix-arguana/calibration.json.gz) · [冻结策略](../outputs/KernelFinder/instruction_lab/evidence/frozen-prefix-arguana/policy.json) · [留出原始计时](../outputs/KernelFinder/instruction_lab/evidence/frozen-prefix-arguana/holdout.json.gz) · [独立核验](../outputs/KernelFinder/instruction_lab/evidence/frozen-prefix-arguana/audit.json)

在 `outputs/KernelFinder` 中运行 `python -m unittest instruction_lab.test_prefix_graph.FrozenPolicyTest` 可以在 CPU 上从原始计时重算决策。若要用两进程重新测量，先用数据生成器的 `calibration` 模式生成校准输入，再按上一节的冻结流程指定目标每进程 4,337 行。保存冻结指纹后，才用 `holdout` 模式生成留出输入。两个模式均接受三个位置参数，依次是公开的 `arguana.zip`、模式名和新的输出路径。

归档锁绑定上述冻结提交中的测量程序。后续入口增加了无效策略文件拒绝和主机元数据校验，重新跑当前版本时要生成自己的校准记录和新锁。
