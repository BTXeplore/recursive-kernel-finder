# 指令级巨核融合框架

这套小实验从你仓库里的双 RMSNorm 出发。输入一份张量公式，输出可复用的依赖和切分计划、能执行的 GPU 二进制、可读的 SASS，以及数值和硬件测量记录。搜索、校验和选优由确定的规则执行。

[后续实验](WINDOW-AND-HANDOFF.md)记录了 128 位读写的实测、16 条计划的 Lean 回放和双槽交接模型。

## 整条链

```text
张量等式 + 必须交付的输出
  → 元素依赖 + 有序计算图
  → 递归枚举分段 + 每段读入和写出
  ├─ NVIDIA 后端 → PTX → 驱动编译为 cubin → 反汇编为 SASS
  │                        ↓
  │    FP64 对照 → 整段计时 → 独立输入复核 → 选择方案
  │                        └─ 行内周期 + 设备频率、功耗和温度
  ├─ 其他指令集后端 → 复用分段接口，按目标设备生成并重测
  └─ FPGA 设计分支 → 选择流水级和缓冲 → RTL → 综合及布局布线
                                          └─ 时序、资源、功耗与上板验证
```

| 想理解什么 | 从哪里开始 |
| --- | --- |
| 一个输出元素读哪些输入元素 | [双 RMSNorm 公式](../norm_formula.json)和[依赖推导](../formula.py)。逐元素运算合并坐标约束，归约释放被归约的轴。 |
| 递归在做什么 | [`formula.py` 的 `partitions`](../formula.py)。先给出剩余等式全融合的方案，再枚举第一刀并递归处理右边。 |
| 切开后要搬什么 | [分段计划](evidence-4060/plan.json)里的 `reads` 和 `writes`。后面要读的中间值与对外输出都要写出。 |
| 方程怎样变成指令 | [生成器](ptx.py)和[生成的 PTX](evidence-4060/kernels.ptx)。每行交给一个 32 线程 warp，归约用 `shfl.sync.bfly` 交换部分和。 |
| 硬件到底执行了什么 | [SASS 反汇编](evidence-4060/kernels.sass.txt)。搜索 `stage_0_5:`，再查 `stage_0_3:` 和 `stage_3_5:`。它们分别对应全融合和在残差 `r` 后切开。 |
| 程序凭什么选一条计划 | [FP64 参考](reference.py)校验输出，[实验入口](study.py)测整段，[选优规则](../plan_selection.py)在第一组输入提名候选、用余下输入复核。 |

一种容易手算的情况是在 `r` 后切开。第一段计算 `s,u,r`，把 `r` 写出。第二段为了算 `t,y` 又得把 `r` 读回来。全融合仍要交付 `r` 和 `y`，同时可以在核内继续使用 `r`。查看 SASS 就能追踪这次读入是否消失。

## 本机实测

RTX 4060 Laptop，目标 `sm_89`，双 RMSNorm 形状为 724×128。五条命名等式的 16 种连续切分全部通过三组输入的 FP64 对照，两个输出的最大绝对误差约为 6.6×10⁻⁷。第二份居中归一化公式的 8 种切分也通过 GPU 校验。[双 RMSNorm 数据](evidence-4060/report.json) · [居中归一化数据](evidence-centered/report.json)

| 双 RMSNorm 方案 | 静态 SASS `LDG` 条数 | 静态 SASS `STG` 条数 | 三组输入的单次整段中位时间，µs |
| --- | ---: | ---: | --- |
| 全部融合成一个核 | 16 | 8 | 10.240 / 11.264 / 10.240 |
| 在 `r` 后切成两个核 | 20 | 8 | 11.264 / 12.128 / 10.240 |
| 每条等式各用一个核 | 见原始反汇编 | 见原始反汇编 | 14.336 / 14.336 / 14.336 |

`LDG` 统计的是静态全局加载指令，实际 DRAM 流量要由内存计数器测定。当前由首组输入提名的全融合方案在一组复核输入上只有 76% 的配对轮次快于全拆分基线，低于代码设定的 80%，因此自动保留了基线。两种重点方案的延迟差较小，单凭这一轮数据难以给出稳定的排名。

`report.json` 保留每轮计时、静态指令摘要、两个对照方案逐行的 `clock64` 差值和单独重复执行时的设备遥测。插桩测的是各行 warp 内部的一段周期，其中包括等待和调度。它独立于普通核的计时，不能把各行的周期直接加作端到端延迟。设备遥测按 GPU 标识查询，记录了 SM 和显存频率、瓦数和温度。电压随设备是否开放相应传感器而定。

## 复制到另一台机器

从仓库的 `outputs/KernelFinder` 目录运行命令。用 Python 标准库就能得到依赖图和 PTX，可以先读 `replay-plan/plan.json`。

```powershell
py -m instruction_lab.study plan --out replay-plan
```

有 NVIDIA 驱动和 GPU 时可运行完整实验。驱动把 PTX 编译为 cubin。将官方 `nvdisasm` 所在目录传给 `--tools`，或将它放入 PATH，就会同时保存 SASS。频率等遥测使用 PATH 中的 `nvidia-smi`。测试环境为 Windows 和 Python 3.14。

```powershell
py -m instruction_lab.study run --out replay-run
py -m instruction_lab.study run --formula instruction_lab/centered_formula.json --rows 23 --width 64 --rounds 5 --out replay-centered
```

当前 PTX 后端面向稠密 FP32 行计算，支持逐元素四则运算、`rsqrt` 和 feature 轴的 `sum`、`mean`。每行可用 32 到 256 个元素，须为 32 的倍数。默认编译目标是本机 GPU，离线生成默认使用 `sm_89`。默认搜索预算为 256 个分段。

## 接入更底层的硬件

- **更多 GPU 或 CPU。** 实现同一组阶段读写接口，提供本机指令生成、运行和测量。参考结果和切分枚举能复用。每台机器独立评估延迟、周期、带宽与功耗。
- **动态访存证据。** 可为固定输入分别采集每个阶段的 DRAM 字节数、L2 命中和寄存器溢出，把这些数据与 SASS 和整段计时对齐。原型当前采集的是静态 SASS、插桩周期和设备遥测，动态内存计数器是后续接口。
- **FPGA 和供电。** 同一依赖图可以用于设计一个 32 元素行归约器，枚举乘法器数量、归约树、流水级与缓冲深度。RTL 测试先对照相同的公式，再用布局布线报告读取最高可达频率、资源和功耗估算。板级电压或能耗需要支持的传感器或者外部测量。此支线是框架设计，随包实测针对现有 NVIDIA GPU。

原有 CUDA C++ 后端和指令级实验共用依赖推导、连续分段枚举和切口校验。指令级实验沿用双 RMSNorm 输入和选优规则。[原始提交](https://github.com/BTXeplore/recursive-kernel-finder/commit/a2a40fd4e4f89b38c56eecb30a28668ee0f77457)

工具参考可见 [PTX 指令集](https://docs.nvidia.com/cuda/parallel-thread-execution/)、[驱动编译接口](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html)、[反汇编工具](https://docs.nvidia.com/cuda/cuda-binary-utilities/)、[板级遥测](https://docs.nvidia.com/deploy/nvidia-smi/index.html) 和 [FPGA RTL 设计流程](https://docs.amd.com/r/2023.2-English/ug949-vivado-design-methodology/Design-Creation-with-RTL)。
