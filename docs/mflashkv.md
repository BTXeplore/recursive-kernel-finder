# 用 MFlashKV 读取多读者 Top-k 的稀疏 KV 行

RKF 将已经选好的行转换成相对 IoLink 起点的 4 KiB 读请求，并记录每一段字节在读者输出中的位置。对照方案先在每个读者内部去重。共享方案进一步合并同一秩、同一阶段的重复页。按读页数、再按提交批次数选方案，完全打平时保留对照。两个方案交付相同的有序字节，包括重复行和跨页行。[MiniMax 原生接口与生命周期](https://github.com/MiniMax-AI/MFlashKV/blob/d9abc9d4d152347b2ddcc4bfca6352596f69c326/API_IOLINK.md)

## 回放 #224351

在 `outputs/KernelFinder` 运行以下命令。默认示例使用 Python 标准库和普通临时文件。

~~~sh
python finder.py mflashkv --epoch 0 --staging-pages 8 --output result.json --emit-header plan.hpp
python finder.py mflashkv --epoch 0 --plan per_reader --emit-header control.hpp
python -m unittest instruction_lab.test_mflashkv
~~~

示例调用原来的多读者选择程序，使用归档中的分数、行 ID 和压缩值。为测量稀疏 KV 读取，每行扩展为 256 个合成字节，第一个字节保留原量化值。两种计划各自与按原顺序直接读取的全部字节比较，再用行 ID、分数和解码值复核四份已发布的输出哈希。[原始输入与校验值](../outputs/KernelFinder/instruction_lab/evidence/offline-20261207/fixture-224351.json)

| 范围 | 每个读者内部去重 | 同秩同阶段共享 |
| --- | ---: | ---: |
| 第 0 组输入的 4 KiB 读取数 | 86 | 67 |
| 全部 12 组输入的 4 KiB 读取数 | 1,000 | 788 |
| 全部 12 组的 submit / finish 对数 | 140 | 106 |
| 单批最大载荷暂存 | 32 KiB | 32 KiB |

以上是计划和文件回放的请求数。第 0 组输入还在 RTX 4060 Laptop 上用已驻留的页执行 CUDA 重排，四个输出共 147,456 字节，与直接读取一致。目标 SSD 的延迟、SSD 内部读放大以及端到端解码耗时均待对应硬件测量。[第 0 组的文件回放记录](../outputs/KernelFinder/instruction_lab/evidence/mflashkv-224351.json)

## 使用自己的稀疏访问

每个调用绑定一个不可变的命名空间快照，`block_count` 以 4 KiB 为单位。`ranges` 是相对起点的 `[字节偏移, 长度]`。每个读者按数组顺序拼接输出。一个阶段内所有需求均已知，进入下一阶段后重新取页。多个版本或层若位于同一命名空间，须给它们各自真实的物理偏移。不同的存储映射应分别编译。

~~~json
{"block_count": 3, "readers": [
  {"rank": 0, "phase": 0, "ranges": [[4090, 16], [0, 128]]},
  {"rank": 0, "phase": 0, "ranges": [[4096, 32], [0, 128]]}
]}
~~~

~~~sh
python finder.py mflashkv --trace trace.json --emit-header plan.hpp
python finder.py mflashkv --trace trace.json --image kv-pages.bin --output replay.json
~~~

仅给 trace 时输出标为 `plan_only`。加上普通只读映像可验证字节并输出 `cpu_file_replay`。每秩每阶段使用一条链路，`--staging-pages` 限制单批载荷页数。`--queue-depth` 填入目标的有效队列深度，首波最多 `depth - 1` 个请求，余下的波次由上游 finish 驱动。报告对各批的波次数求和。

## 交给原生后端

编译时将上游的 `include`、RKF 的 `outputs/KernelFinder/instruction_lab` 和生成头文件的目录加入 include 路径。采用 CUDA 后端时定义 `RKF_MFLASHKV_CUDA` 并链接 `libmflashkv_cuda.a`，编译深度须与上游库一致。采用 Ascend 后端时定义 `RKF_MFLASHKV_ASCEND` 并链接 `libmflashkv_ascend`。上游 CUDA 路径需要 Hopper 或更新的 GPU 及兼容 RoCEv2 / DOCA 环境。昇腾路径面向 950 AIV 和 UDMA。[上游构建要求](https://github.com/MiniMax-AI/MFlashKV/tree/d9abc9d4d152347b2ddcc4bfca6352596f69c326)

两个 SDK 的头文件都声明了 `dim3`，两个适配器需放在各自的编译单元。调用方为每个秩选择设备，提供已连接的 IoLink 及独占暂存区。把实际可读块数填入 `Scratch::namespace_blocks`。载荷区须注册，CUDA 使用该注册的 lkey，昇腾使用已注册的对称 HBM 和零 lkey。设备端另备一组请求、一个计数、一个描述符和每请求一个 64 字节对齐的状态。调用期间固定注册与内存。每批使用上游 Read、submit 和 finish，等待完成并检查每项状态。失败时丢弃本次输出，由连接所有者按上游流程回收链路。[RKF 原生执行器](../outputs/KernelFinder/instruction_lab/mflashkv_read.hpp)

下面的 `select_worker(rank)` 由应用提供，负责选择当前设备并返回该秩的暂存区和运行时。返回到主机的参考路径可直接用于目标机对拍。

默认导出使用命名空间 `rkf_mflashkv_plan`。显式选 `--plan per_reader` 或 `--plan shared_pages` 会在命名空间末尾加上对应的策略名，允许同一进程载入两个头文件，交错测量两套计划。

可在运行时对象的 `enqueue_independent` 回调里，在同一条流上插入与本批页面无依赖的计算。上游先 submit，执行回调，再 finish。第一波的超时从 submit 发布请求起计。回调不能消费或修改本批的载荷、请求、计数和状态。做设备 A/B 时，两边保持相同的计算量与同步边界。

~~~cpp
#include "plan.hpp"

auto outputs = rkf_mflashkv::gather(
    rkf_mflashkv_plan::output_bytes, rkf_mflashkv_plan::batches,
    [&](const rkf_mflashkv::Batch& batch) {
        auto& worker = select_worker(batch.rank);
        return rkf_mflashkv::read_pages(batch, worker.scratch, worker.runtime);
    });
~~~

在 CUDA 上保留输出于设备时，以 NVCC 编译，用 `stage_pages` 校验本批，然后在同一流调用 `enqueue_scatter`。传入本批设备端复制表、片段数及按读者索引排列的设备输出指针。各输出缓冲区须相互独立，大小见 `output_bytes`。暂存页、复制表和设备输出须一直有效到该批消费者完成。这个同步参考路径适合先验证固定访问序列。

设置 `MFLASHKV_INCLUDE` 为固定上游版本的 include 目录后，单测会用 C++17 编译生成头文件，以内存提供页，检查描述符、失败结果和输出。另设 `MFLASHKV_NVCC` 为 NVCC 路径即可在本机 CUDA 设备上对拍页重排内核。这个设备测试从已驻留的页开始。
