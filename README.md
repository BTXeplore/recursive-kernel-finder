# 巨核寻找器 · Recursive Kernel Finder

给出一组张量等式和必须返回的输出，寻找器推导元素依赖，递归枚举合法的连续切分，生成 FP32 CUDA 内核。在同一设备上核对每个输出，再用不同输入筛选和复核整段程序。运行这条流程无需调用语言模型。

**接手续跑或贡献搜索策略。** 通过 SQLite 状态恢复提名及剩余预算，可在本机重放四种侦察策略、六小时消融和同程序计时噪声。[研究入口、复现命令与待验证候选](docs/research-loop.md)

**在新查询上检验自动选择。** 冻结检索程序后，在 16 个 ArguAna 留出查询上比较生成树与三种手写实现。双进程 CPU/Gloo 实验保留了回退决定和每个读者的输出校验。[留出实验与原始计时](docs/distributed-prefix.md#arguana-公开查询的前瞻留出结果)

**从 Top-k 到 SSD 读页。** RKF 可以为多个读者生成 MFlashKV 读取计划，按秩和阶段合并重复页，再逐字节回放稀疏输出。[读页实验与原生接口](docs/mflashkv.md)

**从图谱开始。** 下载仓库后双击 [kernel-atlas.html](outputs/KernelFinder/kernel-atlas.html)。选择一个切点可以看到两个核各自读写哪些张量。切换缓存条件可以查看每一轮测量。GitHub 网页展示 HTML 源码，下载到本地可以离线操作。

![RTX 4070 Ti 分核实测图谱](docs/atlas-preview.png)

## 核心结果

| 对照 | 结果 | 适用范围 |
|---|---|---|
| 自动生成的双 RMSNorm | 5 个等式，16 种切分。在两组独立复核输入上，全融合相对五个单独内核少耗时 71.56% 和 70.19% | RTX 4070 Ti，724 × 3840，FP32，每块 256 线程，预热后单次 CUDA Graph 回放 |
| 手写双缓存对照 | 只传 724 个行系数的方案比传残差耗时多约 43%–46%（预热）和 22%–23%（缓存压力） | 每块 512 线程，三组输入，每组 31 轮，两个输出逐位一致 |
| 第二个公式 | 13 × 67 居中门控，4 种切分均通过数值校验，复核胜率不足，自动保留基线 | 同卡短核微基准 |
| 硬件校准 | 48 MiB L2 来自驱动。2 / 192 MiB 复制工作集的有效读写带宽约 1118 / 354 GB/s | 包含缓存服务的读写。逐核 DRAM 字节数和 L2 命中率未取得 |

[自动生成记录与独立确认](outputs/KernelFinder/state/generated-cuts-gemma.json) · [生成的 CUDA](outputs/KernelFinder/state/generated-cuts-gemma.cu) · [缓存对照原始样本](outputs/KernelFinder/state/scalar-cut-724.json) · [硬件校准](outputs/KernelFinder/state/hardware-profile.json)

## 昇腾实验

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

- 在同一张候选表上查询多个误差预算，可以复用经 Lean 验证的后缀前沿。六个 CPU 实例各查 128 个预算，计入建表后比逐次 A* 快 11.34 倍。[数学适用范围、单预算反例与消融](docs/number-theory-suffix-search.md)
- [指令级融合实验](outputs/KernelFinder/instruction_lab/README.md)从公式直接生成 PTX，附带 RTX 4060 Laptop 的 SASS、数值校验、周期和频率记录。
- [工作原理与实验调度](outputs/KernelFinder/README.md)，[GPU 实验库](outputs/KernelFinder/state/search.sqlite3)，[CPU 实验库](outputs/KernelFinder/state-cpu/search.sqlite3)。SQLite 保存完整实验历史，小型 JSON 是特定实验或导出视图。
- [Lean 形式化实现](formal/current)，[各阶段冻结源码](formal/snapshots)，[桥 1 原始独立验收](formal/verification/Bridge1Verification.txt)。在 `formal/snapshots/bridge1-acceptance-c25483ad` 执行 `lake build` 和 `lake env lean -DwarningAsError=true Bridge1Acceptance.lean`。本次从空构建目录完成 12 项构建并通过桥 1 验收。证明适用于其中定义的抽象机器和候选集合。
- [Gemma 实机输出头](outputs/Gemma-4-12B/megakernel)，[llama.cpp / SGLang 对照](outputs/Gemma-AB)，[本机部署与基准](outputs/Gemma-4-12B)，[实验脚本及压缩日志](work)。权重、厂商运行时、下载缓存由各自上游提供；原始实验记录中的本机路径在另一台电脑上需要重新登记。
- [Opus / Carbon 验收](docs/acceptance.md)，[图谱生成源](outputs/KernelFinder/atlas-source)，[文件完整性清单](SHA256SUMS)。
