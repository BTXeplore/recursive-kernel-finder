# 从热点到合法交接的巨核实验

这次把三个已有部分接在一起。双 RMSNorm 提供可回放的真实公式和 PTX，Blackwell 分析提供按槽位与代际交接的思路，AsmEvo 提供先找热点、验证、再计时的流程。候选由固定规则生成，运行时只使用 Python 标准库、GPU 驱动和可选的反汇编工具。

## 本机 GPU 实验

RTX 4060 Laptop，目标为 SM89。两种输入宽度都保留相同的公式、输出 `r` 和 `y`、FP32 输入及固定的全融合边界。改动发生在线程访问同一行的方式。

1. **定位窗口。** 先给两个 `mean` 各加两次 `%clock64` 读取。724×128 的插桩中，第一段和第二段的逐 warp 周期中位数为 **782 和 202**。同一个插桩二进制的 SASS 显示，第一次归约的两条时钟读取之间有四条全局加载，第二次归约用核内的残差。周期包含等待与插桩本身的影响，用于提名窗口。
2. **试局部重排。** 分别试预先求项、树形加法和 `down` shuffle 后广播。724×128 和 4096×256 都保留了基线。大形状里的候选在独立确认的 p50 改善低于 1%，达不到预设的 3%。
3. **改每线程读写。** 每线程负责相邻的四个 FP32。每组读写使用一条 128 位指令。候选和基线使用相同参数顺序及输出缓冲区。Lean 验证了新的索引映射有逆映射、不会越过行边界，向量起点相对行基址对齐。

| 形状 | 基线 → 向量版静态 LDG / STG | 两组独立确认的 p50，µs/核 |
| --- | --- | --- |
| 724×128 | 16 / 8 → 4 / 2 | 3.840→2.560，3.840→2.560 |
| 724×256 | 32 / 16 → 8 / 4 | 19.328→12.000，50.848→32.064 |

向量版本的两组确认都降低了 p50，p95 也均通过验收。724×256 两组的绝对时间有明显波动，应按同一组里的配对值阅读。每个计时样本是一个预热 CUDA Graph 内 **32 次同方案启动**的设备事件时间除以 32。静态指令计数描述二进制，动态 DRAM 字节数尚未采集。

每个纳入计时的候选都检查了 `r`、`y` 的独立 FP64 参考、只读输入和缓冲区护栏。向量版还在计时之外检查了零行和混合数量级行。128 位访问需要 16 字节有效地址对齐。本实验给每个设备缓冲区保留了 64 字节护栏，行宽为 128 的倍数。不同的归约分组可产生容差内的 FP32 舍入差。

## Lean 回放和双槽协议

[`lean/MeasuredPlans.lean`](lean/MeasuredPlans.lean) 从归档的 `plan.json` 重新生成。它逐项匹配真实运行的 16 个计划，并调用原仓库的 `checkLegalPlan`。四个错误轨迹分别尝试在 `r` 发布前读取、消费前释放、读取尚在途时释放，以及在交付前丢掉 `r`。

[`lean/VectorLayout.lean`](lean/VectorLayout.lean) 检查 `column = 128 * (slot / 4) + 4 * lane + slot % 4` 的来回映射、行范围和四元素对齐。

[`lean/SlotHandoff.lean`](lean/SlotHandoff.lean) 把 Blackwell 的槽位思路缩成一个可以检查的模型。一组 Cube 写出一个 tile，两个 Vector 读者分别用 1 和 2 个抽象拍。两个读者都结束以后才能回收缓存。六个 tile 的合法构造为 **单槽 24 拍、双槽 14 拍**。错误构造包括仅等一个读者就释放，以及向仍活跃的物理地址写入。Python 回放另外遍历了 1–12 个 tile 的单槽和双槽合法构造，并测试了提前归还和错误代际。

Lean 使用 `by decide` 做内核规约。临时导入原执行模型时加了 `noncomputable section`，以仅进行逻辑检查，无需生成这个模型的本机执行代码。证明涵盖所列抽象轨迹和地址算术，真机数值与速度来自独立 GPU 实验。

### 昇腾对接

[`window-handoff-evidence/slot-handoff.json`](window-handoff-evidence/slot-handoff.json) 给出每个槽的两个 mode 2 事件号及展开后的代际。候选绑定是 Cube 在 Fixpipe 完成后发布，两条 AIV 路径均在 MTE3 完成后发送同一个归还事件。AIC 对该槽的一次等待在两个 AIV 都发出事件后才放行。此表是后端绑定方案，24/14 拍是抽象模型结果。HiDevLab 维护期间保持关机，本轮的实机数据来自本机 NVIDIA GPU。

## 从哪里看

- [`window-handoff-evidence/vector-724x128/report.json`](window-handoff-evidence/vector-724x128/report.json) 和[向量版反汇编](window-handoff-evidence/vector-724x128/vector4-io/kernel.sass.txt) 包含最小的可读对照。SASS 中搜索 `LDG.E.128` 与 `STG.E.128`。
- [`window-handoff-evidence/window-724x128/probe/kernel.sass.txt`](window-handoff-evidence/window-724x128/probe/kernel.sass.txt) 中搜索 `SR_CLOCKLO`，可以看到第一次全局读取与第二次核内归约的边界。
- [`window-handoff-evidence/lean-plans.json`](window-handoff-evidence/lean-plans.json)、[`window-handoff-evidence/slot-handoff.json`](window-handoff-evidence/slot-handoff.json) 和 [`window-handoff-evidence/vector-layout-check.txt`](window-handoff-evidence/vector-layout-check.txt) 记录实际检查结果。
- `window_search.py` 负责正确性和配对计时，`instruction_lab/ptx.py` 负责发射指令。`lean_export.py` 和 `tile_handoff.py` 分别生成实测计划与槽位计划的 Lean 文件。

在仓库的 `outputs/KernelFinder` 目录运行以下命令。可用 `--tools` 传入包含官方 `nvdisasm` 的目录，也可以把它放在 PATH。

```powershell
py -B -S -m instruction_lab.window_search --vector-only --rows 724 --width 128 --rounds 51 --replays 32 --out replay/vector
py -B -S -m instruction_lab.tile_handoff --out replay/SlotHandoff.lean --report replay/slot-handoff.json
py -B -S -m instruction_lab.lean_export --archived-plan instruction_lab/evidence-4060/plan.json --out replay/MeasuredPlans.lean
```

要在新环境复核 Lean，给后两条加上 `--lean <Lean 4.36.0 的 lean.exe 路径>`，并运行 `lean instruction_lab/lean/VectorLayout.lean`。归档输入使用[前一轮生成的计划](evidence-4060/plan.json)。

[原来 GitHub PR 中的指令级实验](https://github.com/BTXeplore/recursive-kernel-finder/pull/1) · [AsmEvo 论文](https://arxiv.org/html/2608.20711) · [昇腾 mode 2 核间同步说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00065.html)
