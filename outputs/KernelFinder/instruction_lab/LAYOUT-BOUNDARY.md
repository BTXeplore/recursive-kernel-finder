# 把下游布局计入归约搜索

上游只算本卡拥有的行时，下游可能仍然读取整个张量。RKF 现在可以从一个有向无环图枚举在哪些算子上切片，并沿每个输出端口追踪读者。参考与候选必须履行相同的外部输出契约。每个端口只在第一次需要完整副本时付一次 AllGather 代价，其他完整副本读者共享它。[搜索器](layout_search.py) · [同一 AllReduce 的可执行分片与重组](collective_handoff.py)

## 模型条件

所有节点使用同一个 TP 组、相同的行序和行集合。侧输入须已具备声明的布局，缓存写入、别名、跨层消费者及返回给调用者的值都须保留。当前模型枚举行所有权与完整副本，可在完整输入上取本卡视图。多输出节点按端口分别计费。每张卡 AllGather 接收的未压缩逻辑字节数为 `ceil(rows / ranks) × (ranks − 1) × bytes_per_row`，包括等长分片的尾部填充。物理链路流量、启动延迟、共享带宽和重叠需用具体后端建模。

数学门检查逐行性、侧输入与各收件 rank 的完整参考是否一致。硬件门检查目标 SKU、组大小、算子支持以及给定调度的整区峰值内存和可执行性。未知门保留为待核实，明确失败的门排除对应实现。搜索器取两条时间下界的最大值。一条沿依赖路径计算，另一条把同一接收卡在区域内必收的字节数除以其总接收速率硬上限，并向上取整到纳秒。多个收集可与计算或彼此重叠，两条下界相加会重复计时。仅当所得下界严格超过某个可行方案的串行时间上界，才能淘汰该方案。相等保留；串行上界要求存在相应调度。经验带宽与样本中位数只进入估计排序。Python 检查器接受调用方给出的硬界来源，Lean 定理证明这些前提成立时的推论。[条件定理与反例](lean/LayoutBoundary.lean)

`trace_crossings` 对各 rank 的实际逐层行数应用特化条件。没有匹配层时，通信量为零。各 rank 对参与集合通信的几何不一致时，拒绝这条回放。`probe_value` 在调用方提供有限情形的权重、可行计划成本、可观测信号和实验成本后，计算该实验能改变决策的期望价值。没有先验时，搜索结果只列出未决条件及它们涉及的计划数。

## 两套固定的上游输入

Inference-Foundry 的目录包含 F01–F35 和 H01–H07。导入器校验目录与 42 个接口图的联合指纹，保留端口、边、读写者和状态代次。每个图描述允许变换的边界，具体实现的数值证明和目标机证据仍需绑定到对应变体。独立的解码器导入器从固定模型源码提取 FFN 区域的生产者、别名、读者和两个返回值；使用这个检查点的维度与 dtype。输入前提是上游侧张量已经复制到各卡。已有权重与缓存开销作为共同前缀。[42 族来源](https://github.com/wio1997/Inference-Foundry/tree/c0cce2c6eb39eb1935d244d30deb9d5b6754dc54/operator-optimization/deepseek-v4.1-ascend/records/latest/candidates) · [解码器来源](https://github.com/wio1997/Inference-Foundry/blob/c7400abba5e52920f48aaca090ba84a49b9768a0/code/fixed_vllm032_reference/vllm_ascend/models/deepseek_v41/model.py#L877-L918)

从 `outputs/KernelFinder` 运行。第一项输入是固定提交的 `operator-optimization/deepseek-v4.1-ascend` 目录。第二项输入是另一固定提交的 `code/fixed_vllm032_reference/vllm_ascend/models/deepseek_v41/model.py`。

```sh
python -m instruction_lab.foundry_layout --out topologies.json catalog "$CATALOG_ROOT"
python -m instruction_lab.foundry_layout --out region.json decoder "$DECODER" --rows 256 --liveout replicated
python -m instruction_lab.layout_search region.json
python -m instruction_lab.foundry_holdout split "$CATALOG_ROOT" split-v1
python -m instruction_lab.foundry_holdout predict split-v1/training.json split-v1/features.json predictions.json
python -m instruction_lab.foundry_holdout score predictions.json split-v1/answer-key.json
python -m unittest instruction_lab.test_layout_search instruction_lab.test_collective_handoff
python -m instruction_lab.run_seven_axis --lean "$LEAN" --independent
```

盲测将主机、Engram 和草稿模型整组留出，将已讨论的机制隔离，并排除训练侧与留出侧共享原始算子原子的条目。预测器只收五个结构计数和训练标签。源档没有测量或结果不确定时，评分保留缺失；超出校准范围的记录允许弃权。固定目录中 36 项未测、1 项不确定、1 项报告收益，其余 4 项报告无收益或未建立收益。13 个留出候选中有 1 个可评分标签，结构模型在此项弃权。这一覆盖率无法用于评估工业性能胜率。[导入与隔离程序](foundry_holdout.py) · [上游状态与范围](https://github.com/wio1997/Inference-Foundry/blob/c0cce2c6eb39eb1935d244d30deb9d5b6754dc54/operator-optimization/deepseek-v4.1-ascend/progress/candidates.json)

## 面向 910B1 的选择

可直接读取 14 个有固定版本来源的机制与变体案例，逐项提取其数学契约、运行条件、组件观测、服务观测及可复用规则。空值表示该条证据未覆盖这个指标。案例表只用于审计与回归；盲测预测器只接收训练集与匿名结构特征。[机制与反例记录](foundry-case-evidence.json)

单卡探针使用 1017 三个层的真实 FFN 权重和种子激活，对比完整调用、预建分片视图、调用内切片、填充和输出裁切。运行环境需能调用原生 `npu_hc_pre_v3`，且只暴露一张空闲 910B1。设置 `RKF_MODEL_DIR` 指向只读检查点目录，每次将 `RKF_RESULT_DIR` 指向独立结果目录。先运行 `benchmarks/ascend-hcpre/ffn_probe.py`，配对视图复核与留出填充实验可分别运行。三个脚本均不启动分布式服务。[单卡数值与计时](benchmarks/ascend-hcpre/ffn_probe.py) · [视图对照](benchmarks/ascend-hcpre/ffn_views.py) · [冻结选择的填充实验](benchmarks/ascend-hcpre/ffn_sweep.py)

256 行、TP8、每行四路 BF16 × 5120 时，单个宽端口需要每卡接收 9,175,040 字节。只将 FFN 的 `hc_pre` 放到本卡行上，原调用方仍读取全部四个输出时，恢复单路 BF16 与三组 FP32 系数需要 2,315,264 字节和四次集合通信。继续把切片延伸到两个 `hc_post`，若层出口仍要求复制，则需要 11,472,384 字节。延续到已能消费分片的外部调用方是另一个输出契约。比较时须给参考方案同样的契约。[端口导入器](foundry_layout.py) · [扇出、重叠、临界相等和数值反例](test_layout_search.py)

G42 的组件记录在 910C 上复用了 RMS 统计并降低分配峰值。RKF 的 Stage-2 Triton 原型计算经过缩放的投影子表达式。完整 mHC 的其他端口、后端生成物、HBM 读写和 910B1 整机收益需要分别核实。F23 和 F32 特别适合保留为回归案例，它们检验局部耗时、前后两次服务对照以及不同接口契约的差别。[G42 原始范围](https://github.com/wio1997/Inference-Foundry/blob/4fd45e3718fa4dc0428a6e209cdd4162371efb70/docs/003-g42-g43/README.md) · [F23 原始记录](https://github.com/wio1997/Inference-Foundry/blob/c0cce2c6eb39eb1935d244d30deb9d5b6754dc54/operator-optimization/deepseek-v4.1-ascend/progress/F23.md) · [F32 原始记录](https://github.com/wio1997/Inference-Foundry/blob/c0cce2c6eb39eb1935d244d30deb9d5b6754dc54/operator-optimization/deepseek-v4.1-ascend/progress/F32.md)
