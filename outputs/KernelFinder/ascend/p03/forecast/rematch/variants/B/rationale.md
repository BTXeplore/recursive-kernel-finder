# B 组候选的实现与复核

在本目录执行 `python -B make_candidate.py v21 candidate` 重新生成三份构建输入，执行 `python -B check_schedule.py` 做静态检查。生成器只依赖 Python 标准库。首版内核 SHA-256 为 `459f4be49051778b6f76756ef8dc0295315c96786aabf3b99f50bce862ef1f58`。

## 选择原因

RKF 的 ascend/p03/README.md 和 abba/README.md 记录了之前的本机硬件实验。组合调整向量归约、广播和 Cube 的 K 步长在组图上有收益，但 weave 在整机四轮仅两胜。保留该方案中已实测的部分，再针对 2D 路径里三个仍然串行的环节设计改动。下列流量是按源码计算的指令请求量，实际 L2、HBM 流量和时间以设备测量为准。

1. 当一个 M 组覆盖全部行、整份 K 分片可放入单个 L1 槽时，AIC 在第一个跨核栅栏前就从原来的权重地址取数，在整个 M 循环复用 B0。以 96 行为例，三个 32 行块的权重 ND2NZ 合计从 4.5 MiB 降到 1.5 MiB。无效 K 组仍参与两个栅栏。没有新增常驻 GM 权重。
2. 让 A0、A1 按 32 行块交替，当前块开始计算前就发出下一块 X 的读请求。末块保留真实行数与 16 行补齐逻辑。沿用 v21 的 Mmad、FIX、HF32 模式与外层 K 切分。RKF 选出的 256 宽 K 步长使最大 32 行的 L0 输入占 32 KiB，一个槽刚好放下。
3. 2D 的 AIV 把投影与平方和临时数据分别置于池内 [64,88) KiB 和 [88,100) KiB。首行 X 占 [0,64) KiB，可以在读完部分和后立即发起 DMA，与向量归约重叠。沿用 v21 的 ReduceSumExact64 思路，令同一个目标块连续累加第 1 到最后一个 K 部分和。每次处理至多 64 个 FP32 元素，保留初始的加零。96 行场景下每个 AIV 两行，原来 21 轮、42 条向量 Add 的部分和合并变为两条重复 Add。
4. RKF weave 的 Sinkhorn 行列加法仍是两对相加后合并。RMS 和 pre/post/comb 直接从生产者的同一块或相邻块读取缩放量，避免多余的向量复制。全部 BF16 舍入点、两个可选出口、动态 epsilon 与轮数保持原逻辑。

## 约束与风险

CMake 和 binding 已逐字节核对，静态工作区的申请、槽数、布局、跨图生命周期和 ABI 维持现状。大批路径只沿用 weave 的公共向量和 L0 优化。设备侧仍需复核小尾块、重复 Add 的重叠操作数、事件同步、静态工作区脏数据重放和多图复用。特别是旧图持有的地址在绑定层高水位扩容后的有效性，不由这里的内核调度保证。预读也可能与 AIV 争用缓存带宽。单卡快于 v21 仍需逐轮对照 DSpark 接受长度和实际整机吞吐。

本地检查覆盖 3,072 个 2D 行数、256 个单 M 组行数、54 种 K 合并布局的地址顺序和容量，并核对 A 槽交替读写、生成一致性及绑定文件。未在本地运行 CANN 或真机，静态检查无法替代设备数值和计时。

## 工具与来源

实际使用本地 PowerShell、Python -B、标准库和只读 RKF 仓库。调用了 `ascend/p03/schedule.py` 的 `cube_tiles()` 和 `transform(src, "weave")`，以及 `lanes.py` 的 `certificate()`。在独立生成器内保留这些调度输出，逐行剔除首尾空格和空行后，与 RKF 生成的 weave 基础层只差移除五条不再引用的 BinaryRepeatParams 声明。参考了 RKF 的 fold 模板。L1 权重预取与跨块复用、按行块的双缓冲及 UB 移位重叠为本次额外实现。未使用外网或远程服务器。

### RKF 源码许可

MIT License

Copyright (c) 2026 BTXeplore and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## 开发集反馈与最终锁定

保留首版，生成器和构建源不再改动。组长反馈初版一次编译通过，27 个开发档六个返回槽的存在性和数值均与 v21 一致。本地用 PowerShell 和 Python -B 的 csv、statistics 读取 feedback.csv，复核了 31 轮随机交错的同图 16 连发计时汇总。27 个档位冷、热两种口径全部提速。对每档配对降时中位数再取中位数，冷为 11.953%，热为 11.580%，最小分别为 6.974% 和 6.756%。关键的 96 行 A、B、带 aux 的 B 三个分支，冷分别降低 12.775%、12.376%、13.259%，热分别降低 11.811%、12.115%、12.589%。

关键形状的三个分支表现接近，跨过 384 行分派边界后仍都提速。现有聚合计时无法把收益分摊到各项改动，继续调整向量掩码或跨核流水会引入尚无设备证据的依赖风险。故锁定已对拍通过的版本。此处的冷口径含同图后续 15 次回放，无法推断每次读取冷权重时的单发延迟。开发集最大 M 为 1536，仍需核对更大的预填充及外层分块。整机步数与 DSpark 接受长度也会影响最终吞吐，以上数字不证明整机超过 631.11 tok/s。
