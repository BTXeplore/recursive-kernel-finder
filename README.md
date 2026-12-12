# RKF · 自动算子递归融合器

**Recursive Kernel Finder** takes tensor equations and required outputs, checks legal kernel boundaries, and measures complete execution plans. [Run the CPU replay](#try-rkf) or [contribute a hardware result](#hardware-results).

给 RKF 一组张量公式和必须返回的结果，它会枚举或筛选切法，生成内核，校验输出，再比较整段耗时。默认按等式顺序切分，也可指定依赖优先的拓扑顺序。行公式后端目前支持稠密 FP32，适用范围和复现命令见[实验说明](docs/row-validation.md)。

**让 AI 调用 RKF。** 在 `outputs/KernelFinder` 运行 `python -m cerebellum codex`，可在本次 Codex CLI 会话接入九个只读工具。AI 可以从消费者反推公式、取回生成的程序、核对反汇编，再复查候选有没有独立计时支持。一个例子是 4060 上的两项直出 PTX。它比三项整数式少 15 条静态指令，两组复核胜率仅有 61.3% 和 51.6%，RKF 保留整数式。[接入指南与两种设备的原始测量](outputs/KernelFinder/cerebellum/README.md)

**五个等式该合成几个核？** 对双 RMSNorm 加残差，固定 724 × 3840、FP32、两个输出，RTX 4070 Ti 的全融合方案相对首轮最快的两核方案，在两个独立输入上分别节省 **8.82% 和 6.06%**。若改用五核全拆分作对照，数字变成 71.56% 和 70.19%。用相同 CUDA 源码、编译选项和输入生成规则在 RTX 4060 Laptop 复跑，首轮选中的两核方案在两个复核输入上均为 176.13 µs，全融合均为 182.27 µs。驱动和 CuPy 版本仍有差别。[原始 CUDA 记录](outputs/KernelFinder/state/generated-cuts-gemma.json) · [4060 同源码复测](outputs/KernelFinder/instruction_lab/evidence/sm89-pressure-20261212/gemma4060cuda.json) · [4060 同卡配对实测](outputs/KernelFinder/instruction_lab/evidence/sm89-pressure-20261212/report.json)

**接入真实模型后，保留原生路径。** 在 RTX 4060 Laptop 上对 Gemma 4 12B QAT Q4_0 与 llama.cpp b12774 做了交错测试。通用 PTX 曾导致生成序列分叉。适配原生浮点规则后，6 组输入的 16 词元序列全部一致，预填充和首词延迟的配对中位收益均低于 1%。[两轮原始记录、计时边界与复现方法](outputs/KernelFinder/instruction_lab/gemma_engine/README.md)

**搜索成本取决于查询次数。** 在六张固定候选表上，每张各查 128 档误差预算，一次建表并复用后缀把 CPU 求解时间从 839.34 ms 降到 74.01 ms（11.34 倍）。每张只查一次时，建表方案合计 67.00 ms，原 A* 只需 6.10 ms。两组计时均不含 GPU 推理。[预算消融与证明范围](docs/number-theory-suffix-search.md)

**从消费者反推公式。** 让两个输出决定上游要保留哪些乘积。对四个输入、两个读出、每个交叉项系数取 0 或 ±1 的整数问题，RKF 并行搜索并自动扩大系数范围。6,561 组里有 1,040 组减少了一个乘积项，全部见证都达到对应整数下界。换到 uint32 环又找到 512 组更短公式。Lean 核验了两个运算域的等价性与最短性。新生成的 512 个 CUDA 程序在 RTX 4060 上对拍通过，三组代表公式的两档微基准都保留了原方案。[命令与算术边界](outputs/KernelFinder/instruction_lab/consumer/README.md) · [推导与实验](outputs/KernelFinder/instruction_lab/consumer/MATH.md)

**910B1 整模型复测。** RKF 按 mHC 消费者的访问地址生成 Ascend C 广播调度。weave 的 16 次连续回放中位耗时降低 10.25%，八卡 DeepSeek-V4-Flash-0731 四轮吞吐为 619.73 tok/s，原版 622.18 tok/s。保留 v21。[全部轮次与验证边界](outputs/KernelFinder/ascend/p03/abba/README.md)

<a id="try-rkf"></a>
## 拿来跑 · Try RKF on CPU

从仓库根目录运行以下 Python 命令。第一条列出公式切开后必须保留的张量，第二条用归档的 SASS 估算 16 个计划的排序，再与同卡记录的最快计划核对。Python 3.12、标准库即可。

```sh
cd outputs/KernelFinder
python finder.py derive --size row=724
python -m instruction_lab.hardware_feedback_v2 gemma
python -m instruction_lab.plan_audit
```

第三条重新计算不同候选预算下的收益和漏选代价。第二条应给出 `predicted_fastest = measured_fastest = stage_0_4/stage_4_5`。把 `gemma` 换成 `small` 可看到全融合胜出。这是对既有实测的回放。对新硬件的预测能力，要用另一张卡来检验。

<a id="hardware-results"></a>

## 带你的卡来打擂 · Hardware results welcome

**同一张卡、同一批输入，你最强的基线对上 RKF，谁快，差多少？** 请附可运行命令、所有返回值的校验、同步边界和逐轮计时。RKF 跑输、打平、结果对不上，都值得提交。[硬件实测 PR 模板](.github/PULL_REQUEST_TEMPLATE/hardware.md) · [在 GitHub 比较分支并开 PR](https://github.com/BTXeplore/recursive-kernel-finder/compare)

| 手上的设备 | 可以贡献的第一个结果 |
|---|---|
| NVIDIA CUDA | 用下方 `finder.py generate` 枚举双 RMSNorm 切分，在相同精度和输出下加入你常用的手写或编译器基线。 |
| AMD ROCm | 用 `portable_trial.py --backend rocm` 做 Torch 分段对照。分别运行全段和 `--cut-after r`，保留两份 JSON 并注明 eager 或 compile。 |
| 华为昇腾 | 用 `--backend ascend` 跑同一公式，或复核有序 Top-k。910B3 上 #133285 的两段方案在 800 对留出计时中未通过晋级门槛。[原始计时与 CPU 验证器](outputs/KernelFinder/instruction_lab/evidence/ascend-910b3-topk-133285/README.md) |

<details>
<summary>Run a first ROCm comparison and save both reports</summary>

With ROCm PyTorch and NumPy installed, run these from `outputs/KernelFinder`. Each report records errors for both outputs and per-seed, synchronized end-to-end samples. These eager runs compare logical partitions. For compiled stages, add `--compile` to both commands, use fresh output names and record the compiler version.

```sh
python portable_trial.py --backend rocm --rows 724 --width 3840 --input-domain signed-small-row --output rocm-whole.json
python portable_trial.py --backend rocm --rows 724 --width 3840 --input-domain signed-small-row --cut-after r --output rocm-cut-r.json
```

For a speed claim, repeat with alternating run order and an independently tuned baseline.

</details>

## 继续探索

**接手续跑或贡献搜索策略。** 通过 SQLite 状态恢复提名及剩余预算，可在本机重放四种侦察策略、六小时消融和同程序计时噪声。[研究入口、复现命令与待验证候选](docs/research-loop.md)

**在新查询上检验自动选择。** 冻结检索程序后，在 16 个 ArguAna 留出查询上比较生成树与三种手写实现。双进程 CPU/Gloo 实验保留了回退决定和每个读者的输出校验。[留出实验与原始计时](docs/distributed-prefix.md#arguana-公开查询的前瞻留出结果)

**从 Top-k 到 SSD 读页。** RKF 可以为多个读者生成 MFlashKV 读取计划，按秩和阶段合并重复页，再逐字节回放稀疏输出。[读页实验与原生接口](docs/mflashkv.md)

**从图谱开始。** 下载仓库后双击 [kernel-atlas.html](outputs/KernelFinder/kernel-atlas.html)。选择一个切点可以看到两个核各自读写哪些张量。切换缓存条件可以查看每一轮测量。GitHub 网页展示 HTML 源码，下载到本地可以离线操作。

![RTX 4070 Ti 分核实测图谱](docs/atlas-preview.png)

## 核心结果

| 对照 | 结果 | 适用范围 |
|---|---|---|
| 首页的双 RMSNorm 对决 | 枚举全部 16 种连续切分，核对每个返回值，用独立输入复核胜者 | RTX 4070 Ti，724 × 3840，FP32，每块 256 线程，预热后单次 CUDA Graph 回放 |
| 手写双缓存对照 | 只传 724 个行系数的方案比传残差耗时多约 43%–46%（预热）和 22%–23%（缓存压力） | 每块 512 线程，三组输入，每组 31 轮，两个输出逐位一致 |
| 第二个公式 | 13 × 67 居中门控，4 种切分均通过数值校验，复核胜率不足，自动保留基线 | 同卡短核微基准 |
| 硬件校准 | 48 MiB L2 来自驱动。2 / 192 MiB 复制工作集的有效读写带宽约 1118 / 354 GB/s | 包含缓存服务的读写。逐核 DRAM 字节数和 L2 命中率未取得 |

[自动生成记录与独立确认](outputs/KernelFinder/state/generated-cuts-gemma.json) · [生成的 CUDA](outputs/KernelFinder/state/generated-cuts-gemma.cu) · [缓存对照原始样本](outputs/KernelFinder/state/scalar-cut-724.json) · [硬件校准](outputs/KernelFinder/state/hardware-profile.json)

## 自动生成 Ascend C

在 `outputs/KernelFinder` 运行 `python finder.py ascend-c ascend/examples/broadcast.json --solver ideals --max-stage-nodes 2 --output build/ascend`。生成器从稠密 FP32 张量公式推导依赖和读写接口。它支持前向引用、多轴广播、嵌套归约及多输出。可以枚举全部合法拓扑与切分，也可以按已完成节点集合精确优化逻辑读写量。六个程序已在 910B1 上编译、执行并核对 FP64 参考。[公式范围、构建与实测](outputs/KernelFinder/ascend/FORMULAS.md)

## 昇腾实验

[DeepSeek-V4-Flash-0731 八卡与单核对照](outputs/KernelFinder/ascend/p03/README.md)从发布版 mHC 桥源码生成调度候选，使用 8×910B1、TP8、EP8 和 DSpark7 复核。96 行 msprof 核耗时中位数降低 20.36%。八卡 hot32 的两轮平均吞吐从 611.40 到 614.05 tok/s（+0.43%），未稳定超过任务书的 631.11 tok/s。单卡冷缓存与整机验收仍有失败项，默认保留原版。

在 Ascend 910C 上，单个 Ascend C 内核与两条 ACLNN 厂商路径按轮配对测试。单次回放使用两个新种子。与当轮协议下更快的厂商路径相比，128 行耗时降低 33.16% / 33.51%，724 行降低 29.21% / 29.20%。1 行保留厂商路径。这是双 RMSNorm 加残差区域的设备计时。[原始记录、回退条件与 CANN 构建命令](outputs/KernelFinder/ascend/gemma_row/README.md)

GLM-5.3-Flash 的 RMSNorm 公式已在 910B2 上完成与 TorchNPU 厂商算子的 A/B。当前候选保留厂商路径。实验包含三个输入行数、完整测量样本、离线预算回放和 vLLM-Ascend 调度入口。[昇腾实验与复现](outputs/KernelFinder/ascend/README.md)

## 复现

混合精度搜索可以分别选择每个收缩算子的 A、B 输入格式和分块。在 `outputs/KernelFinder` 运行 `python finder.py precision --target nvidia_sm89 --error-budget 478`，可查看预算内搬运量最低的八个算子方案。误差预算使用 RKF 的 Hessian 加权代理单位。[自定义输入与验证范围](outputs/KernelFinder/instruction_lab/README.md#按误差预算搜索混合精度)

在 Python 3.12 下进入 `outputs/KernelFinder`。公式推导只用标准库。GPU 生成和测试需要 NumPy、与驱动匹配的 CuPy/CUDA 和 NVIDIA 设备。

```sh
python finder.py derive --size row=724
python finder.py generate norm_formula.json --rows 724 --block 256 --input-domain signed-small-row --seeds 1009 3011 5011 --rounds 21 --output gemma-replay.json --emit-cu gemma-replay.cu
python finder.py hardware --output hardware-replay.json
python portable_trial.py --backend numpy-control --rows 4 --cut-after r --input-domain signed-small-row
python -m unittest discover
```

在配置了 ROCm PyTorch 或 Ascend TorchNPU 的机器上，将控制组命令的后端改为 `rocm` 或 `ascend`。设备入口会验证输出、同步设备并记录整段耗时。一次逻辑分段可能调度多个物理内核。

`outputs/KernelFinder/` 下的项目自有实现和实验采用 [MIT 许可](LICENSE)。第三方材料按各自的上游许可使用。

## 研究档案

- 12 月 9 日研究提交中的 SASS 排序器可用上面的命令回放。相应 Lean 文件给出资源支配、流量下界和分隔变量消去的适用条件。T4 对照还需发布逐轮样本并补验量化 scale，昇腾自动运行器还需在设备上逐项核对两方输出。[原始研究提交](https://github.com/BTXeplore/recursive-kernel-finder/commit/deb9c8120cac0f23800272b7fdb48bf67b09e4a7) · [形式化资源模型](outputs/KernelFinder/instruction_lab/lean/HardwareGraphWitness.lean)
- 一次建表的成本在单预算查询里可能收不回来。归档包含逐次 A*、后缀前沿和独立最优值对照。[单预算反例与完整消融](docs/number-theory-suffix-search.md)
- [指令级融合实验](outputs/KernelFinder/instruction_lab/README.md)从公式直接生成 PTX，附带 RTX 4060 Laptop 的 SASS、数值校验、周期和频率记录。
- [工作原理与实验调度](outputs/KernelFinder/README.md)，[GPU 实验库](outputs/KernelFinder/state/search.sqlite3)，[CPU 实验库](outputs/KernelFinder/state-cpu/search.sqlite3)。SQLite 保存完整实验历史，小型 JSON 是特定实验或导出视图。
- [Lean 形式化实现](formal/current)，[各阶段冻结源码](formal/snapshots)，[桥 1 原始独立验收](formal/verification/Bridge1Verification.txt)。在 `formal/snapshots/bridge1-acceptance-c25483ad` 执行 `lake build` 和 `lake env lean -DwarningAsError=true Bridge1Acceptance.lean`。本次从空构建目录完成 12 项构建并通过桥 1 验收。证明适用于其中定义的抽象机器和候选集合。
- [Gemma 实机输出头](outputs/Gemma-4-12B/megakernel)，[llama.cpp / SGLang 对照](outputs/Gemma-AB)，[本机部署与基准](outputs/Gemma-4-12B)，[实验脚本及压缩日志](work)。权重、厂商运行时、下载缓存由各自上游提供；原始实验记录中的本机路径在另一台电脑上需要重新登记。
- [Opus / Carbon 验收](docs/acceptance.md)，[图谱生成源](outputs/KernelFinder/atlas-source)，[文件完整性清单](SHA256SUMS)。
