# 在 Gemma 4 12B 的预填充路径上对照 RKF 与原生 llama.cpp

本目录是单设备、单进程的离线实验。仅修改指定的临时 llama.cpp 源码副本。仓库的默认推理路径保持不变。

## 4060 Laptop 实测结论

**保留原生路径。** 适配原生浮点运算的单核和两核在 6 组输入上的 16 词元序列全部一致，所有重复调用的首词 logits 最大绝对差为 0。相对原生的配对中位收益均小于 1%，未达到 5% 门槛。[运行环境](../evidence/gemma-engine-20261212/manifest.json) · [原始计时](../evidence/gemma-engine-20261212/matched.jsonl) · [逐输入和 p95](../evidence/gemma-engine-20261212/matched.summary.json)

| 预填充词元 | 路径 | 预填充中位数，ms | 首词中位数，ms | 预填充配对收益 | 首词配对收益 |
|---:|---|---:|---:|---:|---:|
| 128 | 原生 | 88.840 | 89.845 | — | — |
| 128 | 单核 | 88.206 | 89.294 | 0.506% | 0.596% |
| 128 | 两核 | 88.211 | 89.259 | 0.330% | 0.555% |
| 724 | 原生 | 477.667 | 478.742 | — | — |
| 724 | 单核 | 477.897 | 479.267 | 0.739% | 0.730% |
| 724 | 两核 | 476.148 | 477.194 | 0.332% | 0.329% |

每个长度每条路径共 36 条计时，来自 3 个输入各 12 轮。配对收益先算同一输入、同一轮的相对差，再取中位数。两列独立中位数相减的符号可能与它不同。llama.cpp 报告 49/49 层已分配给 GPU，每次有 47 处符合条件。最后一层只保留一个输出位置，继续使用原生实现。

## 两套浮点规则

通用的 256 线程向量化 PTX 在算子级校验中通过，却在 12B 的六组输入中有两组贪心续写分叉。两种切法都出现了该问题。原生对照重复测量的首词 logits 最大绝对差为 0，通用 PTX 对照的最大绝对差为 4.08325。保留[逐条失败记录](../evidence/gemma-engine-20261212/generic.jsonl)与[汇总](../evidence/gemma-engine-20261212/generic.summary.json)。

对照固定版本的 CUDA 后端，3840 维 FP32 路径每个线程读取一个 float4，用 1024 线程完成分层归约。检查本机构建的原生指令后，增加了[针对该构建的生成规则](native_math.py)。它按第二、第一、第三、第四分量的顺序累加平方，保留原生的融合乘加顺序、近似倒数、近似平方根倒数和非正规数置零规则。该实现只在已核对指纹的特定公式和三段固定接口上使用。换编译器、设备或上游版本后必须重新验证。

在两个独立进程中分别测试通用规则和适配规则。只在各自进程内部比较与原生对照的配对收益。两次复用同一批输入，第二次属于针对首轮失败的回归验证。要证明泛化仍需新语料。

## 比什么

对同一个进程、模型、上下文和输入，交错运行三个分支。

| mode | 执行路径 |
|---|---|
| 0 | 原生 llama.cpp，保留自带 CUDA 融合 |
| 1 | RKF 生成的 `stage_0_5`，一次写出残差与归一化结果 |
| 2 | RKF 生成的 `stage_0_4/stage_4_5`，跨核传递每行一个系数和外部要求的残差 |

[准备程序](prepare.py)核对上游文件和公式的 SHA-256，重新推导接口并生成 SM89 PTX。同一轮实验的两种 RKF 路径共用相同的线程块、向量读写和浮点规则。[匹配器](hook.cuh.in)只处理 Gemma 的连续 RMSNorm → 乘 → 加 → RMSNorm → 乘，检查两个外部输出、数据依赖、形状、16 字节对齐、存储别名、归一化 epsilon 和中间节点的外部读取。宽度限定为 3840，行数为 2 到 1024。形状不匹配或单词解码时回退原生实现。全程关闭 CUDA Graph，防止运行时切换分支却重放此前的图。此实验不支持多线程并发、跨卡复用或线上热切换。

[测量程序](bench.cpp)固定上下文 1024，物理和逻辑批次上限 768，启用 Flash Attention。对三个合成英文输入各取 128 和 724 个词元，预先分词，每次清空 KV 缓存并等待完成。先跑独立的原生自重复对照，再为两个 RKF 路径预热。每个周期遍历三种路径全部六种排列。每次调用记录实际匹配数，零命中或不等即终止。

- `prefill_ms` 从调用推理开始，到最后一行 logits 在主机上可读。 `ttft_ms` 再计入 CPU 贪心选词。两项均不含模型加载、分词、排队、清空缓存和网络。
- 每轮检查首词及其完整 logits，记录相对独立原生对照的最大绝对差。每个输入第一轮还比较连续 16 个贪心词元，后续解码统一走原生路径。有限输入上的一致性不能替代模型质量评估。
- [回放器](audit.py)逐一检查三种执行顺序、命中数、数值和配对完整性。原生自重复和候选都要满足贪心序列一致、首词 logits 最大绝对差不超过 0.05。每个长度和每个输入的预填充与首词耗时都要达到 5% 配对中位收益、80% 更快轮次才通过实验门槛。

## 复现

仅使用 CPU 即可复算两个实验，在下列命令中使用已保存的逐轮样本。

~~~sh
cd outputs/KernelFinder
python -m instruction_lab.gemma_engine.audit instruction_lab/evidence/gemma-engine-20261212/generic.jsonl
python -m instruction_lab.gemma_engine.audit instruction_lab/evidence/gemma-engine-20261212/matched.jsonl
python -m unittest instruction_lab.gemma_engine.test_audit
~~~

在 Linux 的 `outputs/KernelFinder` 目录执行。需 CUDA 开发工具链、SM89 设备、C++17 编译器、CMake、Ninja 和 Python。权重使用[仓库指定版本](../../../Gemma-4-12B/benchmarks.json)的 [Google GGUF](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/tree/29d097773436b69ff9feafd636ab4cf873786537)，自行设置 `MODEL` 为本地文件路径。权重不随仓库分发。

```sh
set -eu
echo "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b  $MODEL" | sha256sum -c -
work=$(mktemp -d)
src="$work/llama"
build="$work/build"
git clone --depth 1 --branch b12774 https://github.com/ggml-org/llama.cpp.git "$src"
test "$(git -C "$src" rev-parse HEAD)" = 171527522610996f5f0acf12334e185156ca8f44
python3 -m instruction_lab.gemma_engine.prepare "$src"
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$build" --target llama -j 3
c++ -std=c++17 -O2 -I"$src/include" -I"$src/ggml/include" instruction_lab/gemma_engine/bench.cpp \
  -L"$build/bin" -Wl,-rpath,"$build/bin" -Wl,-rpath-link,"$build/bin" \
  -lllama -lggml -lggml-cuda -lggml-base -o "$work/probe"
"$work/probe" "$MODEL" 99 2 > "$work/trials.jsonl"
python3 -m instruction_lab.gemma_engine.audit "$work/trials.jsonl"
```

复跑首轮通用规则时，用新的源码副本，在准备命令末尾加上 --schedule generic。

本机在 WSL2、CUDA 12.8.93、G++ 14.3 上构建。为兼容本机的 C++ 数学声明，在隔离的 CUDA 头文件副本中，给 `crt/math_functions.h` 里的 `rcbrt`、`erfinv`、`erfcinv`、`normcdfinv`、`normcdf`、`erfcx` 及其 float 版本的二次声明补齐了与首次声明一致的 `noexcept(true)`。三条路径使用同一个构建产物。这一环境修复不修改上游模型计算或系统安装。
