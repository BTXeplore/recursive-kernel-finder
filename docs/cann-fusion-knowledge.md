# CANN 公开图融合知识进入 RKF 的第一阶段

本次固定六个上游提交，扫描了 99,815 个 Git 树条目。五个优先项目都有带出处的规则描述。第一条 MultiAddRmsNormDynamicQuant 已能从图生成器追到源代码、CPU 候选和 Lean 端口证书。五项厂商替换的整核数值等价证明数是 **0/5**。现阶段可以用这些知识提名候选、构造反例和验证图边界。[固定版本](../outputs/KernelFinder/instruction_lab/cann/evidence/pins.json) · [覆盖台账](../outputs/KernelFinder/instruction_lab/cann/evidence/coverage.json)

## 数据覆盖与计数单位

| 上游 | 树条目 | 强信号候选文件 | 公开 Issue | 公开评论 |
|---|---:|---:|---:|---:|
| ops-nn | 30,768 | 947 | 11,915 | 18,830 |
| ge | 15,861 | 1,622 | 999 | 2,175 |
| ops-transformer | 19,623 | 148 | 9,327 | 17,665 |
| ops-math | 16,956 | 308 | 5,703 | 7,958 |
| ops-cv | 4,743 | 108 | 2,613 | 4,814 |
| cann-ops-competitions | 11,864 | 2 | 141 | 690 |

每个 Git blob 记录完整路径、文件模式、Git 对象 ID、字节数和 SHA-256。目录内的许可证、通知文件以及可识别的 SPDX 头均保留线索，固定的根 LICENSE 另有哈希。五个仓库根文件写明 CANN Open Software License Agreement Version 2.0，竞赛仓库根文件使用 MIT 文本。上游源文件及原始 API 响应保存在外部档案。PR 内保留 RKF 自有实现、出处、标识符和派生证据。[提取器](../outputs/KernelFinder/instruction_lab/cann/corpus.py) · [档案生成器](../outputs/KernelFinder/instruction_lab/cann/archive.py)

扫描结果包括 3,135 个强信号文件、11,677 个仅含宽泛关键词的文件、1,648 个二进制或不透明条目，以及 83,355 个当前规则未识别出信号的文件。1,748 个候选文件得到 C++ 或 Python 结构索引。分析保留解析恢复标志、函数位置、指纹、调用、符号引用以及测试和物理实现线索。提取器目前识别的生产侧 pass 注册位置为 **219**，其中 5 个有部分人工核验，214 个登记为 unresolved。测试和示例另有 116 个注册位置。注册位置、生成的变体、跨文件的符号和真正独立的规则具有不同的计数单位。**公开语义规则总数仍未知。** [逐条验收义务](../outputs/KernelFinder/instruction_lab/cann/evidence/rule-obligations.jsonl.gz)

结构提取还留下 4,810 个拓扑调用片段。在能够恢复的生产侧单条 DSL 调用链中，14 条具有封闭符号拓扑，另有 14 条存在开放引用或动态结构。跨控制流分支的声明分别存储。即使一个符号图已封闭，节点谓词、实际源端口、替换代码和运行时检查仍可能需要解析。[符号拓扑](../outputs/KernelFinder/instruction_lab/cann/evidence/symbolic-topologies.jsonl.gz)

Issue 和评论按各自 API 的时间采样，独立于 Git commit。六个列表和六个全仓评论流均走到首屏公布的总数。标题、正文或评论命中宽泛主题词的 Issue 有 3,798 个，包含需求、问题单和缺陷报告。13 个单号在 Issue 列表与随后采集的评论流中计数不一致，编号保存在各仓 discussions 清单中。文本命中只表示关联线索。优先项目可以查到具体测试、断言方向、Issue 和对应的固定文件哈希。[测试和 Issue 线索](../outputs/KernelFinder/instruction_lab/cann/evidence/priority-tests-and-issues.json)

## 第一条规则揭示的问题

上游生成器枚举 0–4 个先行 Add、0–2 个 smooth 输入以及是否带 Reshape，共 30 种组合。0 个 smooth 仍有一个 DynamicQuant。单路量化的有效输出对应融合算子槽位 0、2、3、4。双路量化使用 0–5 全部槽位。如果原图另有消费者读取 AddRmsNorm 的 rstd，融合算子没有相应端口。RKF 自己的保序分组可以多导出一个中间值，而这个厂商替换应被拒绝。上游对应的图 pass 单测文件只有三条，分别验证错误 dtype、gamma 形状和目标平台。我们另建了 CPU 正例。[模式与替换源码](https://gitcode.com/cann/ops-nn/blob/918939e07ff15e7957360795cf0b51532930ab03/norm/multi_add_rms_norm_dynamic_quant/op_graph/fusion_pass/multi_add_rms_norm_dynamic_quant_fusion_pass.cpp) · [上游单测](https://gitcode.com/cann/ops-nn/blob/918939e07ff15e7957360795cf0b51532930ab03/norm/multi_add_rms_norm_dynamic_quant/tests/ut/op_graph/test_multi_add_rms_norm_dynamic_quant_fusion_pass.cpp)

原图把 x1 列表按顺序相加，随后 AddRmsNorm 加入 x2。A2 normal 路径先在 FP32 中计算第一个 x1 与 x2 的和，随后才加入其余 x1。取两个 FP16 的 x1 为 2048 和 1，x2 为 −2048。原图显式 Add 若按 FP16 存储，2049 舍入为 2048，最终可观察的 x 为 0。按公开内核的加法路径为 1。即使把两边的每次加法都提升至 FP32，换用 32768、2⁻¹⁰、−32768 仍会得到 0 与 2⁻¹⁰。这是 CPU 对两种算术表达式的复现。真实芯片端到端输出尚待设备实验。[A2 内核](https://gitcode.com/cann/ops-nn/blob/918939e07ff15e7957360795cf0b51532930ab03/norm/multi_add_rms_norm_dynamic_quant/op_kernel/multi_add_rms_norm_dynamic_quant_normal_kernel.h#L90) · [两种舍入口径的反例](../outputs/KernelFinder/instruction_lab/cann/evidence/benchmark.json)

带 Reshape 的路径还要检查可观察形状。公开替换丢开 shape 操作数，宿主按 x2 的形状设置 y、x 和 y1。输入形状为 (2,4)，源图要求输出 (1,2,4) 时，两者虽有同样多的元素，调用方看到的类型不同。非默认 epsilon 的传递也缺少依据。在能够证明形状、精度、消费者、平台及内核契约之前，搜索只保留候选。[宿主形状推导](https://gitcode.com/cann/ops-nn/blob/918939e07ff15e7957360795cf0b51532930ab03/norm/multi_add_rms_norm_dynamic_quant/op_host/multi_add_rms_norm_dynamic_quant_infershape.cpp) · [保留的失败样本](../outputs/KernelFinder/instruction_lab/cann/evidence/adversaries.json)

这个差异能穿过后续算子。令 x1 两个向量分别为 [2048, 0.5, 0, 0] 和 [1, 0, 0, 0]，x2 为 [−2048, 0, 0, 0]，gamma 全为 1。两边使用相同的 RMSNorm、epsilon、FP16 输出舍入和逐行对称量化。CPU 计算的 INT8 行分别为 **[0, 127, 0, 0]** 和 **[127, 64, 0, 0]**。两边 scale 都大于零，因此这个反例不依赖全零行的量化约定。[端到端算术反例](../outputs/KernelFinder/instruction_lab/cann/evidence/adversaries.json)

## 统一 IR、搜索与 Lean

| 项目 | 已转成什么 | 仍影响结论的条件 |
|---|---|---|
| MultiAddRmsNormDynamicQuant | 30 张参数化端口图、六槽 ABI、实图绑定器 | 重排与舍入、形状、epsilon、零 smooth 的真实 GE 匹配行为 |
| MatMulBiasAdd | 3 张代表图，覆盖 BiasAdd 和交换输入的 Add | 内部累加精度、批量矩阵及平台能力；源码在 NpuArch 3510 上另有 [1,N] 特例 |
| AddLayerNorm | 1 张同精度无 Cast 的四输出图，四类文档场景均有登记 | 训练模式、可选缩放、Cast、各分支输出类型 |
| MatMulReshapeBiasAdd | 3 张代表图，保留尾轴映射 | 多维 bias、静态形状、控制边以及 bias 加入的位置 |
| MulAddN | 标量分支及 3–16 路乘积 Fused/variadic 拓扑，共 15 张 | 流标签、共享消费者、DAV_2201、末轴上界 2040、舍入点 |

每份描述分别记录数学语义、拓扑、物理策略、硬件和启发式条件。局部的符号、尚未解析的条件和完整来源都随 IR 留存。14 条符号 DSL 链与上述 52 张描述采用各自的证据口径。[规则 IR](../outputs/KernelFinder/instruction_lab/cann/evidence/profiles.json)

RKF 现有依赖公式和 `stage_catalog` 提供阶段读写集合，`cut_contract` 回放接口，Bellman DP 按可加代价比较有序切分。新增适配把多输出节点降到带端口的 SSA，同时只允许在完整节点之间切分，按混合 dtype 的真实字节数计算逻辑 I/O。连通区域的递归扩张有 visited 集合、节点上界和候选预算。收缩后如果出现依赖环则拒绝。穷举和独立的商图拓扑排序判定器会重放小图。超预算会报告搜索未完成。模型当前只覆盖公开定义的稠密正静态形状、纯数据图。遇到效果、控制边或额外存储元数据时，输入验证会拒绝。[搜索入口](../outputs/KernelFinder/finder.py) · [DP 接口适配](../outputs/KernelFinder/instruction_lab/cann/partition.py) · [独立判定器](../outputs/KernelFinder/instruction_lab/cann/oracle.py)

现有 GroundEGraph 和代数回放适用于已知等式。这里用 Lean 证明任意长度残差折叠重排需要的结合律、交换律，及保持末轴索引和标量加法精度时逐元素 bias 能与视图交换。前一条定理的前提对浮点加法无法普遍成立。端口重放定理则证明，只要两个阶段在后续程序读取的全部值上相同，替换后最终观察也相同。30 对源图到 ABI 的映射由提取物和独立构造的图生成、交给 Lean 检查。它们证明的是槽位顺序。库中已有的 CutSummary、ExecModel 和资源剪枝证明继续承担设备调度部分。[通用定理](../formal/current/RecursiveFuser/FusionRule.lean) · [实例端口证书](../formal/current/RecursiveFuser/FusionEvidence.lean)

## 让搜索到的程序进入 Lean 基座

现在运行 `finder.py cann search`，搜索器会用上游端口图提名融合区域，把**整张原图、候选阶段的有序运算、输入和输出槽**一起交给 Lean。检查器从原图重新求外部读者和图输出，检查区域能否原子收缩、形状与精度、epsilon 位型、每个输出槽和指定的物化容量。通过的 RKF 程序带着完整指令和来源进入候选列表。无法证明的算术、超预算和不可用的检查器都保留原因，原始切分仍可搜索。[Lean 入口](../formal/current/RecursiveFuser/FusionAdmission.lean) · [接入搜索与阶段生成](../outputs/KernelFinder/instruction_lab/cann/lowerings.py)

从 MatMulReshapeBiasAdd 和 MultiAddRmsNormDynamicQuant 提炼出了两条可组合的知识。第一条允许尾轴 bias 加法跨越稠密 Reshape，矩阵乘积仍在原精度舍入，bias 的操作数顺序也保留。第二条允许按原来的完整行做量化，再分别恢复 INT8 数据及每行 scale 的形状。两条规则都要求尾轴宽度一致，可在任意已发现的合法区域里应用。行量化在本 IR 中是确定性的，拥有同一套逐行运算、smooth 输入和舍入语义。新的后端实现需要满足这套语义。[两条规则的生成器](../outputs/KernelFinder/instruction_lab/cann/view_rules.py) · [符号回放、末轴索引和行切片定理](../formal/current/RecursiveFuser/FusionCheck.lean)

| CPU 离线实验 | 实际结果 |
|---|---|
| 五族图上的 RKF 保序实现 | 52/52 通过。其中 MultiAddRmsNormDynamicQuant 30 个、MatMulBiasAdd 3 个、MatMulReshapeBiasAdd 3 个、AddLayerNorm 1 个、MulAddN 15 个 |
| 跨 Reshape 的不同指令序列 | 15 个量化改写和 3 个 bias 改写全部通过 |
| 没有对应厂商整图模板的组合 | 在 Mul → Reshape → Add → Reshape → Quant 中同时应用两条规则。首个视图还有阶段外 Cast 消费者，四个出口均保留。独立 NumPy 执行在三组输入上核对了形状、dtype 和全部字节 |
| 公开参考解码器 | 固定 PyTorch 导出的 FP16 和 FP32 图中，共 6 处 Add → LayerNorm 切片进入准入检查，全部通过。6 处对应 2 种有类型的请求，实际激活和独立 CPU 数值回放保留在原始证据中 |
| 19 个定向对照 | 一个刚好满足容量的合法程序通过，10 个违反显式契约的候选被拒，8 个候选保留为未证明。覆盖浮点重排、延迟舍入、统计量互换、丢弃 rstd、量化末轴改变、少一个字节及符号比较预算 |
| 相同区域检查预算 | 16 路 MulAddN 有 17 个节点。普通搜索检查 32 个区域后尚未找到整组，知识优先搜索在同样 32 次检查内找到了整组，另做了 15 次模式锚点尝试。两次搜索都在穷尽空间前到达上限 |

末轴反例可以只观察 INT8。输入两行为 [1,3,101,201] 和 [101,201,1,3]。先变为 (4,2) 再量化，前两个字节是 [42,127]。按原先 4 列量化后恢复成同样的 (4,2)，前两个字节是 [1,2]。全部 8 个字节中有 4 个不同，隐藏 scale 后 Lean 仍然不接纳这次改写。[逐值反例](../outputs/KernelFinder/instruction_lab/cann/evidence/lean-admission.json)

78 份完整输入保留了原图、候选和逐项裁决。原生 Lean 可执行文件批量处理候选，离线验收还把其中全部 96 项裁决还原成封闭命题，用 Lean 4.36.0 的 `decide +kernel` 逐项复核。准入定理给出有类型的输出一致性证书，纯后续阶段可在读取通过认证的出口和未改动数据时复用。稠密行优先布局和上述原语属于语义边界。物化字节计入输入和每个局部结果，包括视图，是指定的不复用缓冲方案上界。设备 workspace、分核及延迟需要后端证据。五个厂商整核的等价证明仍为 0/5。[原图及正负候选](../outputs/KernelFinder/instruction_lab/cann/evidence/lean-admission-cases.jsonl.gz)

## CPU 验收

MultiAddRmsNormDynamicQuant 还支持按不同片上容量搜索布局与驻留方式。两轮 CPU 实验覆盖 32 张图，附带抹去布局后丢失最优解的具体例子。[多预算搜索、计时与 Lean 证书](cann-multi-budget.md)

搜索输入只含类型化原始操作。归一化族作为知识提取侧，矩阵尾处理族和乘积求和族整体留出，两个矩阵规则在同一侧。参数化小图的来源和固定实现可见，独立性来自对搜索器隐藏规则名、期望分组和模板，以及用第二种算法确定正确答案。这是受控的合成测试，尚无来自外部模型的盲测样本。[完整样本](../outputs/KernelFinder/instruction_lab/cann/evidence/benchmark-cases.jsonl.gz) · [414 个负样本](../outputs/KernelFinder/instruction_lab/cann/evidence/negative-cases.jsonl.gz)

| 指标 | 本次实测 |
|---|---|
| 结构重发现 | 57/57 个已知族生成图，含 24 个整族留出样本 |
| 非法误接受 | 0/414；分别破坏 dtype、shape、layout、容量、输出或多消费者契约 |
| 未知组合 | 12 张参数化图，4 种不同拓扑；172/172 个合法子区域与独立判定器完全一致，含输入、输出和容量 |
| 搜索量 | 2,427 → 1,050 个候选，减少 56.7% |
| 搜索时间 | 69 张小图逐图三次取中位数后求和，穷举 44.94 ms，索引 48.02 ms |
| 证明覆盖 | 30/30 首条规则端口映射；五项厂商完整替换的数学等价证明为 0/5 |
| CPU 端到端 | i9-13900HX，单线程，同一 C 编译器和精度，256×512、1 个前置 Add、1 个 smooth，无 Reshape。全部四个输出逐字节相同；分阶段 0.913 ms，逐行融合 0.933 ms |
| 公司 NPU | 本阶段未使用，芯片端到端性能待测 |

容量正好等于上界与少 1 字节均检查。这个上界对应指定的不复用缓冲的物化方案。搜索保留其他可行的调度与切分。CPU 数字包含从已分配输入到全部输出写回的算术，分配在计时外。两组各预热 3 次，交替测 15 次；单一形状的约 2% 差距没有建立加速结论。[原始时间与编译参数](../outputs/KernelFinder/instruction_lab/cann/evidence/cpu-performance.json) · [搜索原始指标](../outputs/KernelFinder/instruction_lab/cann/evidence/benchmark.json)

另做了一项独立前端检验。冻结搜索器后，用 PyTorch 官方 TransformerDecoderLayer 的固定源码和随机初始化权重，分别在 CPU 导出 FP32 和 FP16 静态图。每图 70 个 ATen 调用，每图有 3 个直接 Add → LayerNorm 位置，全数进入测试。六组真实执行捕获的中间激活都通过独立边界检查和 NumPy 数值比对。FP32 最大绝对误差 3.58×10⁻⁷，FP16 的三个样本逐值相同。这项检验使用参考解码层，仅覆盖所述边；训练模型在真实请求上的激活分布与整个 decoder 的候选召回率仍待测。[外部图和实际张量](../outputs/KernelFinder/instruction_lab/cann/evidence/decoder-probe.json) · [固定的 PyTorch 来源](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/nn/modules/transformer.py)

## 复跑

在 `outputs/KernelFinder` 下运行以下命令。`archive` 是 RKF 检出目录以外的路径，原始 Git 与可变的 API 响应写在该目录。已发布证据的 CPU 回放只需 Python 和 NumPy，重新做 C++ AST 提取还需固定的 tree-sitter 依赖。

```sh
python finder.py cann coverage
python -m unittest instruction_lab.cann.test_cann
python -m instruction_lab.cann.decoder --replay
python -m instruction_lab.cann.certificates ../../formal/current/RecursiveFuser/FusionEvidence.lean --check
python finder.py cann search graph.json --partition --soc Ascend910B
```

要复放当前搜索作出的具体裁决，在 `formal/current` 运行 `lake build`，然后在 `outputs/KernelFinder` 运行下面的命令。第一条输出中，`rkf_lowerings.admitted` 包含已验证的 RKF 指令，`vendor_proposals` 给出厂商替换自身的状态。DP 以逻辑 I/O 字节数排序，将可用实现列在每个阶段下。

```sh
python finder.py cann search graph.json --partition --emit-check request.json
python finder.py cann check request.json --lean-out Replay.lean
python -m unittest instruction_lab.cann.test_admission
python -m instruction_lab.cann.admission_study --check --kernel-check
```

单独检查导出的命题时，在 `formal/current` 运行 `lake env lean /absolute/path/to/Replay.lean`。逐项核验的耗时与图和观察端口的大小有关。日常搜索只批量运行原生检查器。

`graph.json` 可以直接取一个已发布样本的 `graph` 字段。下面从第一份样本生成它。

```sh
python -c "from pathlib import Path; from instruction_lab.cann.records import DATA,rows,write_json; write_json(Path('graph.json'),next(rows(DATA/'benchmark-cases.jsonl.gz'))['graph'])"
```

重新采集和生成证据时按以下顺序执行。已有的原始响应按页哈希校验复用。新的空目录会产生一次新的 Issue 快照。POSIX 上可用支持二进制半精度的 C 编译器重测 CPU。`formal/current` 中的 `lake build` 使用仓库固定的 Lean 4.36.0。

```sh
python -m pip install -r instruction_lab/cann/requirements-extract.txt numpy
python -m instruction_lab.cann.fetch /external/archive
python -m instruction_lab.cann.corpus /external/archive
python -m instruction_lab.cann.issues /external/archive
python -m instruction_lab.cann.discussions /external/archive
python -m instruction_lab.cann.catalog /external/archive
python -m instruction_lab.cann.benchmark
python -m instruction_lab.cann.adversaries
python -m instruction_lab.cann.audit /external/archive
python -m instruction_lab.cann.certificates ../../formal/current/RecursiveFuser/FusionEvidence.lean
python -m instruction_lab.cann.cpu_perf
```

## 我的判断

RKF 最有说服力的定位是编译器里的**融合搜索与验证层**。厂商积累了形状特例、硬件能力判断、tiling 和产品测试。RKF 的机会是让一个新的组合图也能生成候选，然后用端口、索引、舍入和资源证据决定哪些候选能交给后端。MultiAdd 的加法顺序值得作为长期回归例。它能同时检验一个系统是否会发现机会，以及它会不会把看似自然的浮点等式写进基座。

下一项我会优先做整族盲测。先冻结规则和搜索预算，再从从未进入提取集的真实模型图抽取子图，固定中间精度、额外消费者和输入分布，一起公布误收、漏收和无法裁决数。对确实需要容差的厂商实现，应给输出分别定义误差预算；量化整数、浮点 scale 和可复用残差可以有不同要求。持久化巨核要等数据移动、工作集、跨核同步与调度代价有独立实测后再进入代价排序。现有 CPU 结果已经表明，减少候选和减少实际延迟可以是两件不同的事。
