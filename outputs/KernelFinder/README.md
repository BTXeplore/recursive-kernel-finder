# 巨核寻找器

[按任务找实现](../../README.md) · [调用 AI 工具](cerebellum/README.md) · [维护指南](../../CONTRIBUTING.md)

这个本地工具枚举一段计算的切分位置，检查数值，再测哪种组合更快。规则调度器可以独立工作。主导搜索的模型可以换，被测的模型也可以换。[行公式选择规则与证据](../../docs/row-validation.md)说明了两核对照、候选预算、归档回放和同卡实验。

| 后端 | 已经跑通的范围 | 执行条件 |
|---|---|---|
| NVIDIA CUDA | RTX 4070 Ti，Gemma 和 Qwen 的区域探针、CUDA 配方、独立 llama.cpp 整机 A/B | 对应的 CuPy、驱动和可编译的 CUDA 内核。Windows 整机探针还校验本地 DLL |
| CPU C99 | Intel Core i5-13600KF 单线程，Gemma 的双 RMSNorm 和中间的残差加法 | Python、NumPy、C99 编译器。本机用工作区自带的 Zig/Clang |
| 昇腾 | [910C 双 RMSNorm](ascend/gemma_row/README.md)、[910B2 的厂商算子对照](ascend/README.md)、[910B3 的 Top-k 复核](instruction_lab/evidence/ascend-910b3-topk-133285/README.md) | 910C 实验直接使用 CANN，910B2 对照另需 TorchNPU。CPU 仅回放记录 |
| AMD GPU、Apple GPU、Intel GPU | 当前版本尚无实机验证的执行后端 | 需要各自的内核实现、调度与计时适配，再在目标设备上重测 |

双击 [Run-Finder.cmd](Run-Finder.cmd) 会续跑当前队列、扩展已登记的行数档位，并更新[实测结果](state/findings.md)。如果已有任务全部完成，但一个已复核的转折区间仍超过 10% 且有未测档位，再次双击会给该区域增加四个细分名额。本次范围跑完后，进程会退出。

## 从公式自动找依赖

在本目录运行下面的命令。第一条只需 Python 标准库。第二条在 CUDA 上重做这份双 RMSNorm 配方的微基准。

```powershell
python finder.py derive norm_formula.json --size row=724
python probe_scalar_cut.py --rows 724 --block 512 --rounds 31 --seeds 1009 3011 5011
```

[公式](norm_formula.json)写输入轴、按定义顺序排列的等式和外部会读取的输出。寻找器从表达式提取依赖，按输出反向删除无用计算。支持稠密非空命名轴、逐元素四则运算、广播、`rsqrt`、`exp`、`tanh` 和单轴 `mean` / `sum`，归约可以嵌套。模型或人需要给出算子语义和可观察输出。当前切点在保留的命名等式之间，依照原顺序切成两段，前后端都能独立访问原输入。间接寻址、别名写入、跨等式重算和代数改写超出这份推导的范围。

**一个输出元素读取哪些输入元素？** `output_reads` 对每个输出和输入给出一组坐标约束。每个内层列表列出输入端和输出端必须相等的轴。未列出的输入轴可遍历其全域。多个列表取并集。例如 `y → x: [["row"]]` 表示给定的输出元素读取 x 的同一行；`y → w1: [[]]` 表示遍历第一组权重；`y → w2: [["feature"]]` 表示只取相同通道的第二组权重。逐元素运算合并读取集合，归约释放被归约的坐标。沿一条路径组合时，只有两段都固定的坐标还能约束首尾。分支汇合时保留各种可能，去掉已被包含的读集合。这给出原公式的结构读取关系，包括像 `x - x` 这样数值上可能抵消的读取。[推导程序](formula.py) · [MLIR Linalg 的索引映射与归约轴](https://mlir.llvm.org/docs/Dialects/Linalg/)

**切开一次要多搬多少？** `suffix_needs` 是前段产生、后段直接使用的值。`outputs_already_produced` 列出前段须交付的外部输出。若每个核对每份所需张量只读一次、每份须交付的张量只写一次，记两段都读的原始输入为 S、跨界中间量为 C、声明的输出为 O，体积按元素数计。相对全融合增加的逻辑访问量为 **|S| + 2|C ∖ O| + |C ∩ O|**。普通中间量多一次写和一次读，已须交付的输出只多一次读。这个计数模型忽略了缓存、布局、片上容量和核启动耗时。`minimum_cuts_after` 分别给出中间接口最小和额外逻辑访问最少的切点，保留并列结果。

**实机检验。** 在 724 × 3840 的 Gemma 区域，接口最小的切点在第一个归一化系数 `s` 之后，跨界值只有 724 个，但两段都读 2,780,160 个 x 元素。逻辑访问最少的切点在残差 `r` 之后，残差本来就是外部输出。前者相对后者多 1,448 次逻辑元素访问。在 RTX 4070 Ti 上用相同的 512 线程块、相同输入与两个可观察输出，3 个种子各做 31 轮随机顺序的配对单次计时。按每个种子的配对耗时差百分比中位数，切在 `s` 后比切在 `r` 后耗时多 43.5%–45.8%（预热复用）或 22.0%–23.0%（计时前扫描独立 192 MiB 缓冲区）。两个输出在三次验证中均与已通过参考检查的 CUDA 基线逐位一致。估算只能解释逻辑数据流，具体耗时差的归因还需硬件计数器。该实验的 CUDA 实现手写，固定使用随附的等式。[逐轮实测](state/scalar-cut-724.json) · [CUDA 对照程序](probe_scalar_cut.py) · [逐元素验证](test_formula.py)

## 三个决定融合边界的问题

**一、切开以后，后面的计算要拿到什么？** 对 Gemma 的这段计算，A 做第一次带权重的 RMSNorm，B 加残差，C 做第二次带权重的 RMSNorm。后续层既读 B，也读 C。即使把 ABC 放在同一个核里，B 仍须交付。漏掉这次写回会制造一个看似很快、实际少干了活的候选。我们此前的 Lean 研究在给定有限候选族与明确的屏障条件下，证明了携带适当物理接口可以保持最优工期。工程探针对活输出作数值验证；真实 GPU 的延迟由采样得到。[桥 1 独立验收](../../formal/verification/Bridge1Verification.txt)

**二、省下的搬运和启动，能否抵消新增的资源占用？** 少一次启动、少读一次中间张量都可能获益。融合也可能增加每线程寄存器、同步和数据的存活时间。FlashAttention 通过分块和重新安排读写，在特定算法上减少了片外传输。要做整模型常驻巨核，还要处理不同计算单元间的依赖和任务调度，MPK 用 SM 级任务图表达这些关系。当前寻找器枚举局部连续区域；跨层流水和常驻任务调度是更大的搜索空间。[FlashAttention](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html) · [MPK](https://www.usenix.org/conference/osdi26/presentation/cheng)

**三、该在哪个硬件和负载上相信这条边界？** 一行代表一次区域调用处理的一行隐藏向量。热缓存连续复用、单次调用和真实模型中的前后算子会形成不同的工作集。GPU 的执行组宽度和每个内核可用的资源也随架构而变。AMD 的 HIP 明确要求按设备的 warp 宽度编写代码；Metal 可按具体 pipeline 查询执行宽度和线程组上限。可以复用算子语义、候选和搜索策略，设备上的切分结论需要独立取得。[AMD HIP 移植指南](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html) · [Apple Metal 线程组](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes)

## 本轮优化与证据

- **改变缓存条件，检查原结论能否复现。** `cache-audit` 从指定实验取出固定的切分和线程块，重新核对两个可观察输出。每轮打乱方案顺序，分别测连续复用 24 次、预热后单次、以及额外读写独立缓冲区后单次。内存扫描位于 CUDA 计时事件之外。在本卡，L2 为 48 MiB，扫描区为 192 MiB。保留原始时间、编译器报告的寄存器数和局部内存大小。扫过缓冲区只能施加缓存压力；实际 L2 命中率和 DRAM 字节数需要硬件计数器。[缓存对照](state/cache-audit.json) · [Nsight Compute 性能测量指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- **按缓存条件和独立输入判断。** 9 个行数档位中，724 行出现了可重复的反转。保持内核、线程块、输入规模和单次计时方式相同，四组输入都显示，预热复用时全融合更快，额外扫过独立缓冲区后拆开最后一次归一化更快。原来 798 行的全融合优势在本次连续复用测试中也有波动。1024 行的两组输入在三种条件下都支持拆分。每个档位的结论、同方向的种子数和原始记录编号都可以查到。[分条件结果](state/cache-map.json) · [GPU 实测报告](state/findings.md)
- **给日常负载一个可检验的选择条件。** 对 724 行，分别取两种单次条件下的平均耗时差，再按真实复用占比加权。四组输入给出的静态切分打平点在约 59%–85% 之间。这个简化模型只含两种实测情况；真实前后算子的缓存状态、每次调用的分派成本与输入占比都需要测量。`next` 会交出反转证据，供后续模型优先验证这一问题。[724 行的独立复测](state/cache-audit.json)
- **把相同的计算放上第二种硬件。** CPU 探针按相同顺序做两次归一化，始终写出残差和最后输出。它枚举四种切分和 1、4、8 个归约累加器，生成单线程本机代码。在 1、128、798、870 行四档，合并最后一条边的收益均未通过原定的 5% 与波动判据。这里比较的是同一设备内不同分段的收益。[CPU 结果](state-cpu/findings.md)
- **更快选出下一处要测的行数。** 在相邻的两个已测档位之间，到最近已测档位的对数距离在几何平均数附近最大。每个间隙只需检查这个位置两侧的整数，就能选出与枚举全部未测行数相同的下一点。在 1–4096 行、已有 33 个档位的调度基准上，单次选点中位时间从约 10.16 ms 降到 0.018 ms。1,144 个小区间和随机区间与穷举一致。这项改进节省寻找器自身的 CPU 时间。[选点基准](state/selection-check.json) · [对应回归测试](test_selection.py)

复现命令在本目录运行。下列两个实验库各自保存设备指纹、测量版本和原始结果。

```powershell
python finder.py cache-audit 32 58 177 171 --rounds 61 --seed 602117
python finder.py cache-map
python finder.py show-audit 11
python finder.py --state state-cpu register Gemma-12B-CPU ../SGLang/gemma-4-12b/config.json --backend cpu --rows 1 128 798 870
python finder.py --state state-cpu run --target Gemma-12B-CPU
```

**下一步怎样花测量预算。** 先在真实 Gemma 预填充中记录行数分布和该区域占用的时间，再按“出现次数 × 每次可节省的微秒”选整机实验。以换输入和缓存条件后仍获益的档位优先。随后用 Nsight 采集 L2 命中率、DRAM 读写量和 SM 活跃情况，区分缓存容量、访存和并行度的影响。工作集在 798 行与 870 行时四个主要 FP32 矩阵分别约为 46.8 和 51.0 MiB，与 48 MiB L2 接近；这个数量关系提出了可验证的假设。要扩展到更多组合，可以借鉴 Ansor 将搜索预算倾向最有希望的子任务，并保留独立实测作裁决。[Ansor](https://www.usenix.org/conference/osdi20/presentation/zheng)

## 换一个模型接手

在本目录打开终端。给接手的模型这句话就够了。

> 先运行 `python finder.py next`。读取返回的证据编号，用 `show 编号` 检查原始计时。执行下一项实验，依据实测结果更新判断。只有候选引擎完成逐 token 对照后，才能报告整机提速。

| 想做的事 | 命令 |
|---|---|
| 获取简短交接和下一个动作 | `python finder.py next` |
| 查看一个实验的全部原始数据 | `python finder.py show 30` |
| 纯规则推进，直到覆盖已登记档位 | `python finder.py run --until-covered` |
| 由本机 Qwen 决定下一项 | `python finder.py run --count 1 --leader-url http://127.0.0.1:30000/v1` |
| 改由本机 Gemma 继续 | `python finder.py run --count 1 --leader-url http://127.0.0.1:18126/v1` |
| 在已发现的切分转折附近追加预算 | `python finder.py run --boundary-budget 12` |
| 指定一个产品负载关心的形状 | `python finder.py add Gemma-12B norm_add_norm 960`，再运行 `python finder.py run` |

主导模型通过兼容的聊天 API 选择实验编号。可以用 `--leader-model` 指定模型 ID，端点需要密钥时读取 `FINDER_API_KEY`。端点失联或返回无效编号时，规则调度器接管，原因记入事件表。在队列跑空后，`--explore N` 允许规则或主导模型再提议 N 个档位。新档位会自动产生筛选和复测任务。仅提供实验摘要、候选编号和近期结果给指定端点。

## 它怎样寻找边界

1. **固定计算语义。** 从被测模型配置读取隐藏宽度、中间层宽度、激活函数和 RMSNorm 的 epsilon。将后续层还要读取的中间张量列为可观察输出。融合版本也必须写出这些张量。
2. **枚举切分。** 例如 A、B、C 三个连续操作有四种分段。对每种分段测试多种 CUDA 线程块大小。每个候选的可观察输出均与 NumPy 参考值核对。
3. **冻结候选并复测。** 第一次用 11 轮交错计时选每种切分的线程块和比较对象。第二次换输入、换顺序，用 31 轮 CUDA Event 计时，每轮在 CUDA Graph 中执行 24 次。采样使用预热后的同一组缓冲区。中位耗时收益至少 5%，且成对收益的第 20 百分位为正，才记录区域收益。分位数描述波动。
4. **扩大区域，缩小区间。** Gemma 的残差加法和下游 RMSNorm 出现收益后，搜索器会纳入上游 RMSNorm，重新比较这个加法应该归哪一侧。当不同输入规模支持相反切分时，程序自动在区间内加测，并用第三组输入复核两端。两次结果相互冲突的档位会保留为未定。
5. **做整机对照。** `attach-engine` 测 llama.cpp 的原生融合和 CUDA Graph 优化开关。`attach-build` 测指定候选构建，支持把结果关联到某个区域证据编号。使用相同 GGUF、相同提示词、相同贪心采样，按 ABBA 顺序重启进程。当前验收要求 384 个对照位置全部一致、六个配对都提速，且中位收益至少 3%。同一套二进制与自身比较时只记录复现性和噪声。

## 加入模型和新候选

Gemma 4 文本骨干和 Qwen2 的残差归一化、门控激活已有验证器。下面的配置都在这台机器上。被测模型的注册只读取配置；整机测试另行绑定权重和引擎。

```powershell
python finder.py register Gemma-12B ../SGLang/gemma-4-12b/config.json
python finder.py register Qwen-1.5B ../SGLang/model/config.json
python finder.py import-recipe Gemma-12B logit-softcap softcap.json
```

要让小模型提出新算子链，可以让它填写 [softcap.json](softcap.json) 这样的 JSON。支持 2 至 5 个逐元素操作，包括缩放、加常数、tanh、SiLU、加侧输入和乘侧输入。`width` 指定配置里的张量宽度，`live` 列出必须保留的中间结果，`reference` 指定现有实现的分段。编译器会生成全部相邻切分和 CUDA 实现。需要跨行归约、新注意力规则或其他架构语义时，应增加相应探针和数值参考。示例中的输出软截断在 llama.cpp 已有三步合并的 CUDA 路径，因此配方以 `ABC` 为参考。[llama.cpp 的 Gemma 图](https://github.com/ggml-org/llama.cpp/blob/b12774/src/models/gemma4.cpp) · [CUDA 融合匹配](https://github.com/ggml-org/llama.cpp/blob/b12774/ggml/src/ggml-cuda/ggml-cuda.cu)

把已经编译好的改动放在独立的运行时目录，让候选程序加载自己的 DLL。以下命令中的候选路径需要替换为实际路径。

```powershell
python finder.py attach-engine Gemma-12B ../Gemma-4-12B/runtime/llama-server.exe ../Gemma-4-12B/models/gemma-4-12b-it-qat-q4_0.gguf
python finder.py attach-build Gemma-12B fused-norm C:/path/to/candidate/llama-server.exe --evidence 30
python finder.py run
```

整机 A/B 需要能装下一个额外参考或候选实例的显存，两者依次启动。独立测试进程会在每组结束时关闭。日常服务参数由各自的启动器管理。

## 保存与恢复

SQLite 是实验记录的来源，见 [search.sqlite3](state/search.sqlite3)。任务、原始样本、模型配置、设备标识、验证器版本和主导模型的选择都随实验保存。每项任务提交后会重新生成 [handoff.json](state/handoff.json) 和 [findings.md](state/findings.md)。可用 `--state 路径` 指定另一个独立实验库，该选项放在子命令前。

同一实验库使用单 worker 锁。进程中断后，下一次运行会重新测量尚未完成的任务，已完成的实验证据继续保留。数值核对失败的候选在该任务停止，其他任务继续。失败详情可用 `show` 查看，修复运行条件后用 `retry 编号` 重新排队。程序版本或模型语义变化时用新目标名隔离结果。
