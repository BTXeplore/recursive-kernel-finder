# Antigravity 协作验收

**Claude Opus 5.5** 在 Antigravity 中制作了离线图谱。集成后，Edge 158 在 1440 × 900、390 × 844 和 320 × 680 三种尺寸上通过操作验收。五种切法、缓存切换、混合比例滑块和结果表可操作。558 个散点标签与 JSON 样本逐项一致。验收纠正了“多花时间”公式的符号、0.05% 的分母，并标明手写实验和生成实验各自覆盖的切点。图谱记录的是局部算子耗时。

**Gemini 4 Carbon** 审查了递归切口。采纳的条件是后段每次读取都有可用来源，已生成的外部输出有存储，跨核缓冲区满足所声明的类型、布局和地址约束。生成器在编译与启动前检查这些条件，并与独立的 NumPy FP64 结果比较。条件针对当前串行、无别名、稠密 FP32 后端。异步流水还需要跟踪在途工作和存储预留。

Carbon 提出的缓存反例说明了整段计时的必要性。设片外读耗时 10、命中耗时 1，若上一段留下下一段正要读取的值，孤立冷测会多算 9 个单位。该例是抽象模型。实际 CUDA 同一流按序执行，当前计时按整条 CUDA Graph 回放；扫描额外缓存缓冲区也只代表施加压力。参见 [CUDA 流顺序规则](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)。

本机启用 CUDA 后 25 项 Python 测试通过。两份导出的 CUDA 源码经磁盘重读、重新编译，并按报告中的启动顺序在第四组输入上通过校验。异机入口在没有 AMD / 昇腾运行时的本机返回 unavailable 和空样本。适配其他设备需要重新检查缓存层次、执行粒度、同步语义和可测指标。参见 [AMD ROCprofiler](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/quick-reference/quick_guide.html) 和 [华为昇腾性能分析](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/ascend_pytorch_profiler/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md)。
