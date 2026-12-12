# 昇腾实验

[从张量公式生成 Ascend C](FORMULAS.md) 提供多轴 FP32 参考后端、全拓扑搜索和真机校验入口。

[Gemma 双 RMSNorm 的 910C 实测与复现](gemma_row/README.md)使用 CANN 8.5.0，在同一卡上对照单个 Ascend C 内核和两条厂商算子路径。单次回放仅在 128 与 724 行选择全融合，1 行保留厂商路径。

## DeepSeek-V4-Flash-0731

[按消费者下标生成广播方案](p03/abba/README.md)从已钉住的 v21 源码生成两种新调度。独立复核中，weave 相对 v21 的 16 次组图耗时中位收益 10.25%，单次冷图耗时中位增加 0.35%。整模型两次独立启动共四轮，候选 619.73 tok/s，原版 622.18 tok/s，保留原版。

[八卡 hot32、mHC 桥调度搜索和反例](p03/README.md)对照 v0.3.1-p0_3。计时分别记录独立核、单次回放、组图和整机结果。

## GLM-5.3-Flash

DeepSeek-V4.1-Flash 的 G42 投影段使用同一套切分检查和复核流程。 [G42 MHC 生成器与复现](g42_mhc/README.md)

从模型公式导出读写依赖，递归枚举连续切分，按逻辑读写量和分段数量选一批做数值对拍，再用厂商算子作同机性能对照。筛选与复核分开使用输入种子。当前后端调度 TorchNPU 操作或 TorchAir GE 图，物理 AI Core 内核数量待剖析。

## 910B2 实测

实验使用 Ascend 910B2、CANN 9.0.0、PyTorch 2.9.0、TorchNPU 2.9.0.post2。输入为合成 FP32 激活和由公开检查点 BF16 精确转换的第 0 层 input RMSNorm 权重。宽度 4096，epsilon 为 1e-5。双 RMSNorm 是共享同一权重的人工依赖链。

下表是筛选种子 1009 的 p50，单位 µs。每组 31 个样本，ACL Graph 每次捕获 16 个计算区域，以 4 次回放的设备事件计时除以 64。每行的生成值取该组最快的已测候选。

| 区域 | 行数 | 厂商 | 生成 | 最终选择 |
|---|---:|---:|---:|---|
| 单 RMSNorm | 1 | 4.93 | 13.09 | 厂商 |
| 单 RMSNorm | 16 | 5.12 | 27.50 | 厂商 |
| 单 RMSNorm | 128 | 10.25 | 45.16 | 厂商 |
| 双 RMSNorm | 1 | 6.60 | 21.16 | 厂商 |
| 双 RMSNorm | 16 | 8.75 | 55.09 | 厂商 |
| 双 RMSNorm | 128 | 19.36 | 86.40 | 厂商 |

原始样本与依赖切分见 [单 RMSNorm](evidence/stream-graph-rmsnorm.json) 和 [双 RMSNorm](evidence/stream-graph-loop.json)。[TorchAir GE 主机时钟实验](evidence/compiled-loop-wall.json)使用 dispatch 加最终同步计时，三个行数也都保留厂商。测试版本上的 GE 图在外层 ACL Graph 捕获中被运行时拒绝，记录为 `stream is captured`。

晋级条件是两组确认输入 3011、5011 均达到配对中位耗时降幅至少 5%、更快轮次占至少 80%，且候选 p95 不高于厂商。计算区域需要返回的输出与 FP64 参考值核对，最终保留基线时也记录筛选结果和原始样本。

## 减少上卡试验

双 RMSNorm 有 128 个合法切分，每个形状先测 8 个。回放这批既有样本时，六组 ACL Graph 对照截取前 4 个候选就得到同样的厂商选择，计划试验数从 48 降到 24，三组的最快生成候选被略过。这是这批样本的离线回放。若预算截断后更换了候选且缺少独立确认样本，回放会标记待确认并保留厂商。

## 复现

从仓库的 `outputs/KernelFinder` 运行。离线回放使用 Python 标准库，CPU 对照和权重转换需要 NumPy。权重脚本只读取 safetensors 索引头和目标张量的 8 KiB，校验原始 BF16 与转换后 NPY 的 SHA-256。模型来源见 [Z.ai 固定检查点](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) 和 [配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json)。

```sh
python -B -m unittest discover
python -m ascend.replay ascend/evidence/stream-graph-rmsnorm.json ascend/evidence/stream-graph-loop.json
python -m ascend.replay --budget 4 ascend/evidence/stream-graph-rmsnorm.json ascend/evidence/stream-graph-loop.json
python -m ascend.fetch_gamma /tmp/glm53/gamma.npy
python -m ascend.verified_search --finder . --backend numpy-control --gamma /tmp/glm53/gamma.npy --output /tmp/glm53/control.json
```

在已配置 PyTorch、TorchNPU 和 CANN 的昇腾环境中，`--device` 使用进程可见的逻辑设备编号。

```sh
python -m ascend.verified_search --finder . --backend ascend --graph --device 0 --gamma /tmp/glm53/gamma.npy --output /tmp/glm53/graph-rmsnorm.json
python -m ascend.verified_search --finder . --backend ascend --graph --device 0 --repeat 2 --gamma /tmp/glm53/gamma.npy --output /tmp/glm53/graph-loop.json
python -m ascend.verified_search --finder . --backend ascend --compile --device 0 --repeat 2 --budget 4 --gamma /tmp/glm53/gamma.npy --output /tmp/glm53/compiled-loop-wall.json
```

报告中的 `source_hashes` 对应这次测量使用的 LF 源文件。复核历史报告时可用仓库正常的 Linux checkout 或 Git 对象读取原始字节。

## 推理框架接入

[调度入口](rmsnorm_dispatch.py)在加载权重后、图捕获前准备。只接受通过独立复核的单 RMSNorm 方案，检查实际权重、TorchNPU 设备信息、源码指纹与阶段读写接口。前向按输入形状、数据类型和连续布局选择，带 residual 或 bias 的情况走 vLLM-Ascend 原函数。这批记录全部保留原函数。接入测试覆盖 CPU 上的生成路径、与 PyTorch RMSNorm 的数值对拍以及回退分支。vLLM-Ascend 整模型运行待测。

下面是本地实验分支接入方式。在 Ascend 插件原来的 RMSNorm 注册处选用子类，加载权重后对指定层调用 `prepare_search`。传入同一设备、CANN 和执行模式实测的报告。重载权重后重新准备。将 `outputs/KernelFinder` 加入该实验进程的 `PYTHONPATH`。[vLLM CustomOp](https://docs.vllm.ai/en/latest/design/custom_op/) · [vLLM-Ascend RMSNorm 源码](https://github.com/vllm-project/vllm-ascend/blob/5bbcf9b1f26192d3b6ead488e8d23e456b0bde3e/vllm_ascend/ops/layernorm.py)

```python
from ascend.rmsnorm_dispatch import prepare_forward_oot
from vllm_ascend.ops.layernorm import AscendRMSNorm


class SearchRMSNorm(AscendRMSNorm):
    _search_forward = None

    def prepare_search(self, report, *, graph_mode, batch_invariant):
        self._search_forward = prepare_forward_oot(
            self, super().forward_oot, report,
            graph_mode=graph_mode, batch_invariant=batch_invariant,
        )

    def forward_oot(self, x, residual=None):
        if self._search_forward is not None:
            return self._search_forward(x, residual)
        return super().forward_oot(x, residual)
```

## H100 对照口径

SGLang 公布的 GLM-5.3-Flash 参考用 8× H100、TP8/EP8、并发 16、8,192 输入和 1,024 输出 token，聚合输出吞吐 1,176.39 tok/s。其 BF16 KV 实验用了模拟 MTP 接受长度，80% 对应约 941.11 输出 tok/s。使用这条门槛时需按同一协议测整模型，并记录 TTFT、TPOT 和质量。上述单卡微基准提供算子级 A/B。[SGLang 固定版本基准](https://github.com/sgl-project/sglang/blob/c1c287a42928495166e14dbcef31b9e1f1dac199/docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx#L240-L267)
