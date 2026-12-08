# 昇腾 G42 MHC 投影搜索

这个实验使用 Recursive Kernel Finder 为 DeepSeek-V4.1-Flash G42 的投影段生成调度。输入是 BF16 `[T,4,5120]` 展平后的 `[T,20480]`，投影权重是 FP32 `[24,20480]`。生成器输出供后续 Sinkhorn 使用的 FP32 `[T,24]` 投影结果。 [公开 G42 源码](https://github.com/wio1997/Inference-Foundry/blob/73a504699c908c2a4b51d2bc4f86af0baf30736b/compat/runtime/g42/native/sglang/srt/models/deepseek_v4_mhc.py#L470-L506)

基线沿用 G42 的 CANN RMSNorm 逆 RMS 统计、FP32 `F.linear` 和逐行缩放。生成器检查读写依赖，并比较两种 Vector 调度。

- 按行计算逆 RMS，同时把 BF16 激活转成 FP32，随后执行投影和缩放。
- 分片计算局部平方和，让同一行的多个分片并行。在投影尾部归并平方和并缩放。

两条路线共搜索八个候选。每个形状先做数值对拍，再采集 ACL Graph 样本。候选需要通过两组独立输入的复核，才会生成该形状的接入参数。

## 运行

从仓库的 `outputs/KernelFinder` 目录运行。CPU 对照需要 PyTorch。昇腾实测需要与设备匹配的 CANN、TorchNPU、Triton-Ascend 和 Python 开发头文件。

```sh
python -B -m ascend.g42_mhc.search --finder . --backend plan --output g42-plan.json
python -B -m ascend.g42_mhc.search --finder . --backend cpu \
  --rows 1 6 24 32 --budget 8 --output g42-cpu.json
python -B -m ascend.g42_mhc.search --finder . --backend ascend --mode graph \
  --rows 1 5 16 24 32 64 128 256 --budget 8 --rounds 31 --device 0 --output g42-graph.json
python -B -m ascend.replay g42-graph.json
```

默认使用合成激活和合成权重。`--weight` 可以传入 FP32 `[24,20480]` 的本地 NumPy 权重导出。报告覆盖 Sinkhorn 之前的投影段。

FlagTree 的 A2/A3 后端还支持为指定 SoC 离线编译。可以用产物报告筛掉未成功编译的候选。

```sh
python -B -m ascend.g42_mhc.offline_compile --arch Ascend910B1 --output g42-offline.json
python -B -m ascend.g42_mhc.search --finder . --backend plan \
  --compile-report g42-offline.json --output g42-filtered-plan.json
```
