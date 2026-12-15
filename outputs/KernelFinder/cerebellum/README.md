# 给 AI 使用的 RKF 编译器小脑

AI 提出候选算式、指定所有读者、选择运算域。RKF 负责检查可行性、合成程序、核对反汇编并反馈测量结果。一次调用只返回相应层次的证据。比如一份整数分解在环上可以变短，编译后的设备程序仍可能更慢。

## 先找一项能力

仓库根目录执行 `python -m rkf`，或让 AI 调用 `rkf_guide({})`。按任务编号、中文关键词、模块名或工具名查找。唯一命中时，`detail` 给出源码、符号、证据边界、示例及测试。多项命中时再按编号选择。主题只表示导航关系，Core/Lab 归属单独列出。

~~~sh
python -m rkf guide 反汇编 --json
python -m rkf demo communication
python -m rkf finder derive --size row=724
~~~

Python 用户在 `outputs/KernelFinder` 可以直接调用相同的处理函数。下面的演示把归约等价条件从未知改成已确认，两次使用同一组假设计时，观察可行集合如何变化。实际使用要提供自己的计时和数值依据。

~~~python
from cerebellum import guide, invoke

case = guide("communication")["detail"]["example"]
print(invoke(**case)["rejected"])
case["arguments"]["equivalent_reduction"] = True
print(invoke(**case)["choice"])
~~~

## 接入 Codex 和其他 MCP 客户端

在 `outputs/KernelFinder` 中运行。Python 3.10+，公式搜索需要 NumPy。MCP 服务只读本地归档和请求内容，使用标准输入输出，不启动网络监听，也不需要模型密钥。编译、运行二进制、读取任意文件和调用远端机器都不开放给 MCP 工具。

~~~sh
python -m cerebellum codex --check
python -m cerebellum codex
~~~

第二条命令从仓库根目录启动一次 Codex CLI 会话，通过启动参数接入 `rkf_cerebellum`，不改全局配置。也可以运行 `python -m cerebellum codex-config`，将打印的 TOML 段放进受信任项目的本地 `.codex/config.toml`。里面的解释器和工作目录属于本机。参见 [Codex MCP 配置](https://developers.openai.com/codex/mcp/)。如果使用其他客户端，指定当前目录作为工作目录，启动 `python -B -m cerebellum serve`。服务支持 [MCP stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) 的初始化、ping、列出工具和同步调用，每次请求不超过 2 MiB。

无需启动模型也能验证同样的接口。Python 调用为 `from cerebellum import invoke`，执行 `invoke(name, arguments)`。CLI 接受 JSON 文件或 `--json -` 输入。

~~~sh
python -m cerebellum manifest
python -m cerebellum call rkf_plan_readout --json cerebellum/examples/word.json
python -m cerebellum call rkf_replay_evidence --json cerebellum/examples/hot32.json
~~~

试着让 AI 这样工作

> 用 rkf_plan_readout 检查示例。报告两个域的最小乘积数，给我 PTX，再查这份源码是否有匹配的设备记录。把 row 改成 131，再看看能不能沿用计时结论。最后用 rkf_replay_evidence 解释上次 hot32 为什么保留 v21。

| 工具 | 首要问题 | 输出边界 |
|---|---|---|
| `rkf_guide` | RKF 哪一部分能解决当前任务 | 按任务返回最小阅读范围和相关工具 |
| `rkf_demo` | 先看一个实际例子 | 固定离线示例，通信计时为合成数据，整机例子回放归档 |
| `rkf_derive` | 每个切点要保留哪些值 | 逻辑读写量，限制 8 个轴、32 个输入、48 个等式和 8192 个序列化字符 |
| `rkf_compare_factors` | 哪种 2×2 矩阵分解在当前域下有效 | Z 或 F2 下的档案系数和加乘权重 |
| `rkf_plan_precision` | 哪种输入精度和分块满足预算 | 至多 4 个独立收缩、16 个预算，Hessian 代理值需要另行做数值验证 |
| `rkf_choose_handoff` | 通信后能否把消费者移到本地 | 调用方同口径纳秒计时和等价声明，返回每个方案缺少的条件 |
| `rkf_check_contract` | 跨过切口后还保留了所有读者吗 | 列出违规和未提供的证据。通过局部检查不会自动启用候选 |
| `rkf_calibrate_hw` | 探测和已有几何规格是否吻合 | 报告比较过的字段，无可比字段时阻止确认 |
| `rkf_witnesses` | 此芯片有哪些已知限制 | 只读设备记录 |
| `rkf_plan_readout` | 消费者真正需要哪些乘积 | [限定双线性语法](../instruction_lab/consumer/README.md)。可返回 PTX、CUDA、Ascend C 或 Lean 源码，未在服务内执行 Lean。CUDA 可另附加宽分子候选 |
| `rkf_spectral_plan` | 线性读者能否提前合并输入 | 返回 [XOR 投影与解码](../instruction_lab/spectral/README.md)、精确有理秩、保护位和 SM89 调度。选定键后可取回 CUDA 源码。`power` 单独分析[张量幂乘积上下界](../instruction_lab/spectral/POWERS.md) |
| `rkf_check_invariant` | 误差预算能修复线性约束吗 | 给出不相容证据或尚未排除 |
| `rkf_reduce_disassembly` | 实际指令有哪些 | 分析指定符号的文本，区分直接计数、启发式估计和未知字段 |
| `rkf_search_regime` | 哪些批量有独立计时支持 | 只匹配实测 M。小批量 eager 证据不能替 graph 作选择 |
| `rkf_replay_evidence` | 归档能重放出什么结果 | 提供 `word_sm89`、`word_910b1`、`deepseek_910b1`、`spectral_sm89`、`hot32_reversal`、`hot32_rematch`、`hot32_slots`、`hot32_delivery`、`queue_0731`、`service_0731`、`flash_1214`、`rematch_1214`、`decode_1214`、`joint_1214`、`auto_1214` |
| `rkf_discover_boundaries` | 哪些消费者能一起执行 | 枚举全部连通凸区域，再按实测价格求无环的全图划分 |
| `rkf_check_joint_schedule` | FFN 两条消费者依赖能否交错 | 核对 39 个归一化步骤与三个路由步骤，保留两者内部顺序 |
| `rkf_project_delivery` | 单桥收益多少才能覆盖额外开销 | 输入两份实现的独立计时、基准外层计时和可选的残差区间 |
| `rkf_explain_consumers` | 加上混合和路由后收益如何变化 | 输入同一组数据的四对时间，核验两个消费者和交互项 |
| `rkf_grade_decode` | 多词元交付能否稳定领先 | 核验同输出的 12 对 AB/BA 记录，分别报告完整请求、首词与后续部分 |
| `rkf_search_hardware` / `rkf_solve_waves` | 下一轮该测什么，切换门限是多少 | [有限参数枚举与整数谓词证明](../service_model/VARIANTS.md)，分开记录实测与猜测 |
| `rkf_audit_route` / `rkf_forecast_variants` | 专家集合是否稳定，局部节省能否传到交付 | 精确检查 FP32 间隔，按情景重排请求与通信，缺少数值保证时撤回等输出预测 |
| `rkf_model_service` | 谁决定端到端时间，误差会不会改变交付 | [同步批次模型](../service_model/README.md)接受事件图、到达、交付和误差上界，返回关键路径、重叠、重调度反例和有条件的数值检查 |
| `rkf_plan_queue` | 如何安排已知工量的独立任务 | 用 `demand` 和 `width` 计算[可校验的静态分组及动态补位顺序](../ascend/p03/delivery/shadow.py)，下界与上界相等才证明最优。不会派发 |
| `rkf_predict_tail` | 收尾还需多少输出迭代 | [封闭批次的交付前缀](../ascend/p03/delivery/README.md)推算剩余步数与时长。无调度保证时不提供无条件截止时间 |
| `rkf_forecast_e2e` | 在什么条件下整机才会更快 | [联合情景、反例和预报](../ascend/p03/forecast/README.md)依赖接受长度、剩余交付量和每步墙钟时间。可选 `candidate_step_us` 反算同工作量下严格胜出的最大步数。不能据此剪枝 |
| `rkf_audit_e2e` | 是否具有独立的整模型依据 | 根据调用方的基线、轮次、JIT、显存和数值数据检查。输入来源需另行验证 |

## 反汇编与设备反馈

本地命令可以绕过源码生成，直接检查已有设备文件。`--out` 是尚不存在的目录，会得到 assembly.txt 和 feedback.json。使用 `--tools` 指向工具目录，默认从 PATH 查找。只处理可信的本地编译产物。

~~~sh
python -m cerebellum inspect run.cubin --target nvidia_sm89 --entry run --cta-threads 128 --fast-bytes 0 --out sm89
python -m cerebellum inspect word.o --target ascend_910b1 --entry word_readout --out aicore
~~~

1. **先绑定对象。** [本地检查器](feedback.py)检查 ELF 的设备类型，保留对象 SHA-256 和规范化反汇编摘要。文本统一 LF、制表位与行尾空白。纯文本接口的 `object_sha256` 为空。它无法核实来源。昇腾的 hiipu 标记只能区分设备对象，具体芯片还需要运行时探测。
2. **区分观察与估计。** SASS 的寄存器、指令和本地访存是静态信息。写后读（RAW）依赖路径估计只按指令顺序建模，不能还原跨迭代动态时序。AI Core 单列 BAR、SET_FLAG 与 WAIT_FLAG。未知的寄存器数保留为空。两种 ISA 的指令总数不可直接比较。所有静态结果的 `can_prune` 和 `can_dispatch` 都为假。
3. **按实际加载程序测量。** SM89 对两种 PTX 入口都用同一个 CUDA 驱动组装。归档的 SASS 来自实际加载的 cubin。910B1 用 `--cce-aicore-only` 单独生成设备对象，并要求在实际加载的共享库中逐字节找到唯一副本。每个入口在计时前后都与直接收缩的 NumPy 结果和输入逐字比较。
4. **区分适用范围。** `scope_sha256` 绑定设备、程序、对象、问题大小和测量边界。`record_sha256` 还覆盖种子和原始计时。AI 反推公式时，只有目标、读出编号、打包形状和生成源码摘要匹配才附上对应档案。它仍只是历史记录。切换机器、编译器、图模式或环境都需要重新验证。整模型的解码接受长度、快照及图内回退单独审计。

## 一次实际对照

2026-12-12。目标 15 的两路 uint32 读出，输入 [64,4,4096]。直接式、最短整数式、模环专属式分别有 4、3、2 个乘积。CUDA 另测一条由系数直接生成 PTX 的两项实现。两设备使用同一输入生成规则。各实现热身十次，31 轮随机交错，设备事件计时单次启动。种子 1009 锁定直接式和整数式中较快的一方，并在两项候选中锁定最快者，平局按表中先后。3011 和 5011 每个都要有至少 5% 的配对中位收益和 80% 胜率。表中是各自时延中位数，单位 µs。

| 设备 | 路径 | 静态指令数，去 NOP | 寄存器 | 1009 | 3011 | 5011 |
|---|---|---:|---:|---:|---:|---:|
| RTX 4060 Laptop | 直接式 | 164 | 40 | 17.600 | 17.408 | 16.384 |
| | 整数式 | 169 | 40 | 17.408 | 16.384 | 17.408 |
| | 两项 CUDA | 195 | 36 | 17.408 | 24.576 | 14.336 |
| | 两项直出 PTX | 154 | 40 | 17.408 | 17.408 | 17.408 |
| 910B1 | 直接式 | 302 | 未知 | 694.84 | 678.56 | 686.72 |
| | 整数式 | 299 | 未知 | 688.98 | 681.34 | 701.42 |
| | 两项 Ascend C | 307 | 未知 | 693.28 | 681.42 | 691.70 |

两边均保留整数式对照。4060 初筛时两项 CUDA 和直出 PTX 打平，按事先确定的顺序选中 CUDA。PTX 的结果只作额外分析。PTX 的两组配对中位收益为 +5.71%、+0.18%，胜率为 61.3%、51.6%。这组收益是逐轮比值的中位数。仅凭静态指令减少无法判定吞吐。910B1 的三个实现都是标量索引参考路径，各有 25 条静态 WAIT_FLAG。下一个有价值的实验是固定公式，比较分块搬运和向量化。上轮 [DeepSeek 整机结果](../ascend/p03/abba/README.md)使用独立的浮点调度，不计入本次内核实验。

[SM89 记录](evidence/nvidia_sm89/) · [910B1 记录](evidence/ascend_910b1/) · [生成与实测](experiment.py) · [重算决策](replay.py)

~~~sh
python -B -m unittest test_cerebellum test_cerebellum_agent
python -m cerebellum.experiment cuda --out build/cuda
python -m cerebellum.experiment aicore --out build/aicore
~~~

只在相应设备上执行各自的实测命令。SM89 环境需 CuPy、NVRTC 和 nvdisasm，910B1 环境需 CANN 9.2.1、bisheng、llvm-objdump、torch_npu。归档保留反汇编、对象指纹和测量数据，未提交可执行二进制。CPU 回放可以验证计数、输入输出摘要和统计结果，不能重新证明当时的物理加载过程。启用 `KERNELFINDER_TEST_CUDA=1` 可重放 512 个字运算专属 PTX 程序和四个边界程序。
