# 行公式的性能与正确性怎么复核

在 `outputs/KernelFinder` 下运行。CPU 回放读取仓库中的逐轮记录，重新执行选择和预算裁剪。它不改写原始测量。

```sh
python finder.py derive --size row=724
python -m instruction_lab.plan_audit
python -m unittest test_planner_contracts test_plan_selection
```

## 先锁定对照，再看剩余种子

[双 RMSNorm 公式](../outputs/KernelFinder/norm_formula.json)算出残差 `r` 和最终输出 `y`。只返回后者会少写一个矩阵。比较时必须同时检查两者。下面以 1 表示五式全融合，以 2@i 表示在第 i 个等式后切成两核。5 是五个核各算一式。

1. 对每个计划校验输出，使用同一批输入、同一计时边界，轮内打乱执行顺序。每轮每方案一条耗时。先拒绝重复、缺失种子、不等长、非正和非有限样本。
2. 只用首个种子按中位数提名。对照取可用的最快两核方案和五核方案中较快者。两者都不可用时选首轮最快的多核方案。只有一个计划就报告 `uncontested`。
3. 在每个独立种子上逐轮计算 `(对照耗时 − 候选耗时) / 对照耗时`，其中位数至少 5% 且更快的轮次占比至少 80% 才切换。对照本身胜出就保留，不记成加速。另列相对全拆分的参考值。

这些规则只比较实际入选的同一输出契约。历史文件的 `decision` 或 `selection` 保留当时的算法，当前规则见[选择器](../outputs/KernelFinder/plan_selection.py)。没有计时的厂商算子和其他编译器不在这个排名中。

## 同形状不代表相同实验

以下均为 FP32、724 × 3840、256 线程。时间是 3011 和 5011 两个复核种子各自的中位数，单位为微秒。

| 测量记录 | 每个事件区间 | 全融合 | 首轮选中的两核 | 结论 |
|---|---|---|---|---|
| [4070 Ti CUDA C++](../outputs/KernelFinder/state/generated-cuts-gemma.json) | 预热后回放 1 次 | 31.74 / 31.74 | 2@1，33.79 / 33.79 | 1 通过，配对收益 8.82% / 6.06%，均 20/21 轮更快 |
| [4060 Laptop CUDA C++](../outputs/KernelFinder/instruction_lab/evidence/sm89-pressure-20261212/gemma4060cuda.json) | 预热后回放 1 次 | 182.27 / 182.27 | 2@4，176.13 / 176.13 | 保留 2@4，未把微小差距计为确认加速 |
| [4060 Laptop PTX 归档](../outputs/KernelFinder/instruction_lab/evidence-3840-gemma/report.json) | 回放 16 次取平均 | 178.05 / 178.24 | 2@4，153.22 / 153.28 | 保留 2@4 |
| [4060 Laptop PTX 新测](../outputs/KernelFinder/instruction_lab/evidence/sm89-pressure-20261212/report.json) | 预热后回放 1 次 | 166.91 / 165.89 | 2@4，154.62 / 155.65 | 保留 2@4 |
| 同一份新测的 `cache_pressure` | 预热后扫描 96 MiB，再回放 1 次 | 204.80 / 205.82 | 2@3，192.51 / 192.51 | 保留 2@3 |

两张卡的 CUDA C++ 实验共用[同一份源码](../outputs/KernelFinder/state/generated-cuts-gemma.cu)、`--fmad=false`、正态分布并缩小首行。回放器核对源码 SHA-256、公式、启动参数、候选集、编译选项、输入生成方式和计时协议。CuPy 分别为 13.6.0 / 14.2.0，驱动 API 版本为 13020 / 12090。旧记录没有逐张量输入哈希。新测的 16 个 CUDA C++ 方案中，两个输出相对 FP64 参考的最大绝对误差为 9.07 × 10⁻⁷。PTX 记录使用向量读写、FMA、均匀分布。两次 4060 新测共享同一次进程、PTX、输入哈希、校验和时钟环境，轮内交错打乱两种条件和全部 16 种切法。每种条件 4 轮预热、31 轮计时、3 个种子。扫描用独立缓冲区逐字读改写，在起始 CUDA 事件之前完成。没有采集 L2 命中率或 DRAM 字节数。2@3 与 2@4 的差距很小，不能由此断言缓存容量导致跨卡差异。

```sh
python -m instruction_lab.pipeline run --rows 724 --width 3840 --block 256 --vector-io --fma --replays 1 --cache-pressure-mib 96 --rounds 31 --seeds 1009 3011 5011 --out replay-pressure
python finder.py generate --rows 724 --width 3840 --block 256 --input-domain signed-small-row --rounds 21 --seeds 1009 3011 5011 --output replay-cuda.json
```

第一条的[归档计划](../outputs/KernelFinder/instruction_lab/evidence/sm89-pressure-20261212/plan.json)已用 Lean 4.36.0 复核 16 个合法计划与 4 个反例。执行需要 NVIDIA 驱动，可用 `--tools` 提供 nvdisasm 所在目录。第二条需要 CuPy 和 NumPy。单次计时不含编译、搜索、传输和输入校验。真实模型的[预填充与首词复核](../outputs/KernelFinder/instruction_lab/gemma_engine/README.md)采用单独的计时边界。

## 候选预算的代价

同一公式有 16 个连续切分。预算足够时穷举，超预算时用 Bellman 动态规划维护每个核数下的低逻辑访存候选。优先留一个单核和最多三个两核切点，再补全拆分、其他深度和低分候选。预算为 1 时只选最低分。硬限制 `--max-kernels` 对两种路径都有效。

下表给出实际入选方案相对全部 16 个方案中留出耗时最短者的耗时增幅。每个方案先取各留出种子的中位数，再取这些中位数的中位数。最后一列是假设均匀无放回抽 4 个，事后可选其中最快方案时的精确期望增幅。这个假想对照有权看留出数据。

| 协议 | 预算 1 | 预算 2 | 预算 4 | 预算 8 | 随机抽 4 个的期望 |
|---|---:|---:|---:|---:|---:|
| 4070 Ti CUDA C++ | 0% | 0% | 0% | 0% | 19.60% |
| 4060 CUDA C++ | 3.49% | 3.20% | 0% | 0% | 5.10% |
| 4060 PTX ×16 | 16.25% | 2.13% | 0% | 0% | 9.69% |
| 4060 PTX ×1 | 7.26% | 2.31% | 0% | 0% | 7.70% |
| 4060 PTX ×1 加扫描 | 6.65% | 0% | 0% | 0% | 6.17% |

这是在已知同一公式的记录上调整策略后的回放。五组记录共享公式和形状，不能当作五个独立模型。预算 4 覆盖了这几份记录的最快计划，其他工作负载仍可能漏选。

## 支持范围

- `finder.py derive`、`finder.py generate` 与 `instruction_lab.pipeline` 支持 `--order dependency`。按输出顺序访问依赖，公共生产者只执行一次。默认 `source` 保持源码顺序。两个顺序分别验证读写接口，仅在各自拓扑顺序上搜索连续切分。新增的 [Ascend C 后端](../outputs/KernelFinder/ascend/FORMULAS.md) 另有全拓扑枚举和精确动态规划入口，保留每个表达式内部的运算顺序。
- 缓存绑定有序公式、输出、实际维度和设备，查表还区分位宽、调度与线程块。无绑定的历史缓存只供查看。仅在明确列出的所有调度都违反资源约束时，才可排除整个阶段。换编译器或调度实现应重建证据。
- Lean 和动态规划验证各自的有限候选域、接口或代价模型。时延、正确舍入、整机收益均需独立检查。多预算查询的 CPU 求解成本另见[后缀实验](number-theory-suffix-search.md)。
- [昇腾实验](../outputs/KernelFinder/ascend/README.md)与行公式 PTX 属于不同执行路径。单卡和 HCCL 探针必须校验设备实际返回的行号、分数和两个解码值。CPU 演练不进入 NPU 排名。分支携带的 [910C](../outputs/KernelFinder/instruction_lab/evidence/ascend910c-wio1017-20261209/REPORT.md) 与 [T4](../outputs/KernelFinder/instruction_lab/evidence/t4-samechip-20261209/REPORT.md) 为贡献者历史记录，本轮未复跑这两组历史工作负载。新测的 [910C Gemma 双 RMSNorm](../outputs/KernelFinder/ascend/gemma_row/README.md) 使用独立的公式和 CANN 8.5.0。
