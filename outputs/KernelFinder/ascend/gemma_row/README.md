# Gemma 双 RMSNorm 的 Ascend 910C 实测

**结论**　在本次 3840 维 FP32 实验中，128、724 行保留全融合候选，1 行回退到两个 ACLNN 调用。测量对象是单个计算区域，不含整机推理。测试时间为 2026-12-12。设备上报 `Ascend910_9382`，单个逻辑设备，64 GiB HBM，CANN 8.5.0、毕昇 15.0.5、G++ 10.3.1。

## 对照与结果

[生成程序](probe.py)核对[固定公式](../../norm_formula.json)的 SHA-256，在 16 种连续切分里保留每个阶段都有后端实现的 3 种路径。它生成调用表和[设备测试程序](bench.cpp)。[全融合实现](fused.asc)是为这一个公式编写的 Ascend C 模板。RKF 在已有实现中匹配接口和选择切分，当前不支持对任意公式合成 Ascend C。

| 路径 | 计算过程 | 对外可见的输出 |
|---|---|---|
| 单核 | 每个 AIV 逐行做两次归一化和一次残差加法，片上复用权重 | 残差 r、最终值 y |
| 两次调用 | aclnnRmsNorm → aclnnAddRmsNorm | 同上 |
| 三次调用 | aclnnRmsNorm → aclnnAdd → aclnnRmsNorm | 同上 |

厂商调用次数按 ACLNN 接口统计。内部物理核数没有通过 profiler 核实。首轮用 1009 提名，3011 和 5011 独立复核。三组每次回放连续执行 8 次同一计算区域，按设备事件时间除以 8。另用 7013 和 9011 单次回放复测。每组 4 轮预热、31 轮正式计时，轮内随机排序，每条路径计时前先回放自身一次。两种协议都使用预热后的相同地址。切换要求所有复核与单次回放输入分别击败**两条**厂商路径，配对中位收益至少 5%、胜率至少 80% 且 p95 不高于对照。输入行数只按表中精确值匹配。

以下是单次回放的中位数，单位为微秒。收益逐轮计算 `1 − 单核耗时 / 对照耗时`，展示两条厂商路径里对单核更不利的结果。两个独立中位数的差不能还原这个统计量。

| 行数 | 种子 | 单核 | 两次调用 | 三次调用 | 较小配对收益 | 对应该对照的胜轮数 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7013 | 8.90 | 8.84 | 12.04 | −0.23% | 11/31 |
| 1 | 9011 | 8.76 | 8.80 | 11.90 | −0.46% | 10/31 |
| 128 | 7013 | 27.86 | 49.22 | 41.64 | 33.16% | 31/31 |
| 128 | 9011 | 27.84 | 49.30 | 41.70 | 33.51% | 31/31 |
| 724 | 7013 | 43.90 | 72.48 | 61.96 | 29.21% | 31/31 |
| 724 | 9011 | 43.86 | 72.52 | 61.86 | 29.20% | 31/31 |

1 行在每次执行 8 份的条件下曾显示约 42%–43% 的收益，单次回放没有达到切换门槛。128 与 724 行的两条厂商路径在两种协议下排序也不同。协议和种子同时改变，不能单独归因于缓存或调用次数。

激活与残差使用合成均匀分布，首行缩放到 0.001 倍，权重取 [0.25, 1.25)。每个方案在事件外逐元素对照 FP64，绝对容差 2×10⁻⁵、相对容差 10⁻⁴，并检查四个输入保持不变。直接使用硬件 Rsqrt 估值的初版未通过，最终版做两轮牛顿迭代。45 组输出的最大绝对误差为 1.294×10⁻⁶。仓库保留每组最大误差和逐轮耗时，CPU 回放不重新执行设备内核。

[8 次执行记录](evidence/screening.jsonl) · [单次回放记录](evidence/audit.jsonl) · [逐种子收益、p95 与决策](evidence/summary.json)

## 复现

从 `outputs/KernelFinder` 运行，前两条命令只需 Python 标准库。

```sh
python3 -m ascend.gemma_row.probe --replay
python3 -m unittest ascend.gemma_row.test_probe
```

以下需要匹配的昇腾设备和 CANN 开发工具链。将 `ASCEND_RT_VISIBLE_DEVICES` 设为已分配的单个空闲设备编号。测试程序只操作进程内的逻辑设备 0，可见设备数不为 1 时会退出。

```sh
set -e
: "${ASCEND_RT_VISIBLE_DEVICES:?select one allocated device}"
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES OMP_NUM_THREADS=4
work=$(mktemp -d)
python3 -m ascend.gemma_row.probe --emit "$work/probe.cpp"
bisheng -O2 -std=c++17 -xasc --npu-arch=dav-2201 -I/usr/local/Ascend/cann/include \
  -c ascend/gemma_row/fused.asc -o "$work/fused.o"
g++ -O2 -std=c++17 -I/usr/local/Ascend/cann/include "$work/probe.cpp" "$work/fused.o" \
  -L/usr/local/Ascend/cann/lib64 -lascendcl -lopapi -lnnopbase -lascendc_runtime \
  -lruntime -lascend_dump -lprofapi -lascendalog -lc_sec -lmmpa -ldl -o "$work/probe"
"$work/probe" > "$work/screening.jsonl"
"$work/probe" --audit > "$work/audit.jsonl"
python3 -m ascend.gemma_row.probe --replay "$work"
```

生成程序需要 Python 3.10 及以上。若宿主机只有旧版 Python，可先在开发机上生成 `probe.cpp`，将它和 `fused.asc` 复制到设备上编译，再把两个结果文件带回开发机回放。设备端无需安装 TorchNPU。
