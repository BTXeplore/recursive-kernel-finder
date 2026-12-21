# RKF · 自动算子递归融合器

**Recursive Kernel Finder** searches for legal ways to rewrite, split and fuse tensor programs. Start with a [CPU example](#try-rkf) or [contribute a hardware result](#hardware-results).

给定张量公式和必须返回的结果，RKF 推导依赖、搜索等价实现、生成内核并比较完整执行方案。数学证明、静态估计、设备计时和端到端收益分别记录。

**数学研究**　[同样的信息，为什么要多做乘法？](docs/math/consumer-stars/guide.md) · [星形消费者的共同分解与证明](docs/math/consumer-stars/README.md) · [实验笔记本](docs/math/consumer-stars/lab.ipynb)

**有限缓存**　[手算字典为什么从 39 项跳到 45 项](docs/math/consumer-dictionaries/teacher/HUMAN.zh.md) · [AI 速查](docs/math/consumer-dictionaries/teacher/AI.md) · [研究索引](docs/math/consumer-dictionaries/README.md) · [指数种出口如何按需生成](docs/math/consumer-dictionaries/symbolic.zh.md)

**策略合成**　[从消费者依赖生成策略](docs/math/consumer-dictionaries/synthesis.zh.md) · [最小割与复杂度分界](docs/math/consumer-dictionaries/fractional.zh.md) · [历史成果与复核入口](docs/math/consumer-dictionaries/archive.zh.md)

**逆向辨识**　[从联合价格反推共享关系](docs/math/consumer-dictionaries/inversion.zh.md) · [两张张量图的盲恢复](docs/math/consumer-dictionaries/tensor-trace.zh.md) · [最少需要记住多少状态](docs/math/consumer-dictionaries/retention.zh.md)

**共同表示**　[两张消费者如何逼出额外乘积](docs/math/global-compatibility/README.md) · [按公式生成因子](outputs/KernelFinder/instruction_lab/consumer/BLOCKS.md) · [共享二进制的选择](outputs/KernelFinder/service_model/COMPATIBILITY.md) · [0731 八卡复赛](docs/math/global-compatibility/RESULTS.md)

<a id="try-rkf"></a>
## 第一次使用

在仓库根目录运行，以下三条命令只需 Python 3.12 标准库。

~~~sh
python -m rkf
python -m rkf guide 通信
python -m rkf demo communication
~~~

例子里最快的方案耗时 40 ns，却缺少改变归约方式的等价依据。RKF 返回满足条件的 80 ns 方案，并列出排除原因。这里使用的是演示数据。换成 `python -m rkf demo models` 可以重算八卡 DeepSeek 实验为什么保留原版。

**给 AI 使用**　运行 `python -m rkf codex` 为当前启动的 Codex CLI 接入本地工具。先调用 `rkf_guide` 找任务，再用 `rkf_demo` 运行示例。[接入指南](outputs/KernelFinder/cerebellum/README.md) · [Agent 指南](AGENTS.md) · [贡献与维护](CONTRIBUTING.md)

## 按任务找实现

每行都可以用 `python -m rkf guide <编号> --json` 取回入口、适用范围和测试。运行 `python -m rkf demo <编号>` 体验相应能力。`rewrite` 示例需要 NumPy。

<!-- rkf:topics -->
| 任务 | 阅读入口 | 示例编号 |
|---|---|---|
| [从公式推导依赖和切分边界](docs/row-validation.md) | [`formula.derive`](outputs/KernelFinder/formula.py) | `dependencies` |
| [核验张量分解和乘法计数](outputs/KernelFinder/instruction_lab/ALPHATENSOR-4060.md) | [`tensor_factors.choose`](outputs/KernelFinder/instruction_lab/tensor_factors.py) | `tensor` |
| [由线性消费者合成 XOR 卷积和线程调度](outputs/KernelFinder/instruction_lab/spectral/README.md) | [`algebra.plan`](outputs/KernelFinder/instruction_lab/spectral/algebra.py) | `spectrum` |
| [从消费者反推公式和发现变换规则](outputs/KernelFinder/instruction_lab/consumer/README.md) | [`readout.plan`](outputs/KernelFinder/instruction_lab/consumer/readout.py) | `rewrite` |
| [分配混合精度预算和检查误差](outputs/KernelFinder/instruction_lab/README.md#按误差预算搜索混合精度) | [`precision_search.plan_precision`](outputs/KernelFinder/instruction_lab/precision_search.py) | `precision` |
| [选择集合通信和跨卡布局](outputs/KernelFinder/instruction_lab/LAYOUT-BOUNDARY.md) | [`collective_handoff.assess_handoff`](outputs/KernelFinder/instruction_lab/collective_handoff.py) | `communication` |
| [搜索融合、分块和流水线调度](docs/number-theory-suffix-search.md) | [`planner.plan`](outputs/KernelFinder/instruction_lab/planner.py) | `search` |
| [核对 CANN 图融合和物理接口](docs/cann-fusion-knowledge.md) | [`ir.Graph`](outputs/KernelFinder/instruction_lab/cann/ir.py) | `cann` |
| [生成 CUDA、PTX 和 Ascend C](outputs/KernelFinder/ascend/FORMULAS.md) | [`formula_cuda.lower`](outputs/KernelFinder/formula_cuda.py) | `codegen` |
| [读反汇编和硬件反馈](outputs/KernelFinder/cerebellum/README.md) | [`feedback.reduce_disassembly`](outputs/KernelFinder/cerebellum/feedback.py) | `feedback` |
| [共享前缀、Top-k 与 KV 读页](docs/mflashkv.md) | [`mflashkv.compile_plans`](outputs/KernelFinder/instruction_lab/mflashkv.py) | `memory` |
| [配对计时、独立复核和回退](docs/row-validation.md) | [`plan_selection.select`](outputs/KernelFinder/plan_selection.py) | `selection` |
| [硬件实现搜索、分块切换与路由证书](outputs/KernelFinder/service_model/VARIANTS.md) | [`variants.search`](outputs/KernelFinder/service_model/variants.py) | `variants` |
| [从消费者自动发现联合融合边界](outputs/KernelFinder/ascend/auto1214/README.md) | [`discover.discover`](outputs/KernelFinder/service_model/discover.py) | `boundaries` |
| [融合 1214 FFN 混合、归一化与专家路由](outputs/KernelFinder/ascend/joint1214/README.md) | [`joint1214.attribute_joint`](outputs/KernelFinder/service_model/joint1214.py) | `joint` |
| [从单桥到多词元请求的收益与反例](outputs/KernelFinder/service_model/EXPOSURE.md) | [`exposure.project`](outputs/KernelFinder/service_model/exposure.py) | `exposure` |
| [联立算子代价、请求交付、动态调度、通信重叠与数值变化](outputs/KernelFinder/service_model/README.md) | [`model.evaluate`](outputs/KernelFinder/service_model/model.py) | `service` |
| [定位输出迭代差异和请求收尾成本](outputs/KernelFinder/ascend/p03/delivery/README.md) | [`envelope.envelope`](outputs/KernelFinder/ascend/p03/delivery/envelope.py) | `delivery` |
| [从真实 mHC 端口核验共享系数的精确表示](outputs/KernelFinder/instruction_lab/consumer/SHARED.md) | [`rematch.replay`](outputs/KernelFinder/ascend/p03/representation/rematch.py) | `shared_post` |
| [预测整机收益与复查局部提速反例](outputs/KernelFinder/ascend/p03/forecast/README.md) | [`model.forecast_e2e`](outputs/KernelFinder/ascend/p03/forecast/model.py) | `forecast` |
| [接入模型和审计端到端收益](outputs/KernelFinder/ascend/p03/abba/README.md) | [`model.report`](outputs/KernelFinder/ascend/p03/abba/model.py) | `models` |
| [恢复实验和复查搜索记录](docs/research-loop.md) | [`finder.snapshot`](outputs/KernelFinder/finder.py) | `experiments` |
| [追溯数学证明、证书与反例](docs/acceptance.md) | [`lean_export.check_lean`](outputs/KernelFinder/instruction_lab/lean_export.py) | `proof` |
| [从 AI、Python 和 CLI 调用 RKF](outputs/KernelFinder/cerebellum/README.md) | [`agent.invoke`](outputs/KernelFinder/cerebellum/agent.py) | `ai` |
<!-- /rkf:topics -->

<a id="hardware-results"></a>
## 验证与复现

**从读者推回计算。** 运行 `python -m rkf demo spectrum`，看 RKF 如何从八个读者反推出 32 个输入位置的分组、符号和可用的 GPU 调度。三个例子的有理双线性秩都为八，实测首选却随布局改变。[张量幂的乘积上下界](outputs/KernelFinder/instruction_lab/spectral/POWERS.md) · [推导、反例与 21 组设备对照](outputs/KernelFinder/instruction_lab/spectral/README.md)

**同一个融合方案在不同卡上可能有相反的结论。** 双 RMSNorm 加残差在 RTX 4070 Ti 的两组复核中，全融合比首轮选中的两核方案快 8.82% 和 6.06%。同一 CUDA 源码在 RTX 4060 Laptop 复测时，两核方案胜出。[输入、控制组与归档](docs/row-validation.md)

[实测结果与复现命令](docs/results.md) · [贡献设备对照](docs/results.md#hardware-results) · [硬件 PR 模板](.github/PULL_REQUEST_TEMPLATE/hardware.md) · [交互图谱](outputs/KernelFinder/kernel-atlas.html) · [Lean 形式化实现](formal/current) · [许可](LICENSE)
