# 怎样维护 RKF

从仓库根目录运行 `python -m rkf`，选择最接近问题的任务。例如 `python -m rkf guide communication` 会给出具体函数、数值约束、证据和测试命令。加 `--json` 还可以拿到模块名、原始请求和 Core/Lab 标记。每个任务都有一条可离线运行的 `demo`。这些命令不启动训练或推理服务。

## 修改一处能力

1. **先固定可观察结果。** 写清返回值、所有读者、别名、布局、运算域和允许的误差。用一个会失败的例子说明什么条件不能丢。
2. **把决定留在实现模块。** 在原模块内提供可直接测试的函数。文件读取、参数解析和设备启动放在调用端。通信的 `assess_handoff` 和精度的 `plan_precision` 展示了 CLI、Python 与 AI 如何共享一个判断。
3. **保持原入口。** 搜索器、证书和历史实验可能引用旧导入路径、命令、输入哈希或状态格式。改名时保留兼容入口，测试同一请求的新旧结果。大规模移动与改变算法分开提交。
4. **跑最小回归。** 运行任务页给出的测试。改动影响公共契约时，再跑下方全量测试。给性能变化单列对照与失败案例。

## 为新能力提供入口

| 改动 | 维护位置 |
|---|---|
| 现有主题下增加实现 | 在 [topics.py](outputs/KernelFinder/cerebellum/topics.py) 的对应主题补充 `entries` 或 `members`。已登记的包覆盖内部文件。对外入口使用 `模块:顶层函数或类` |
| 新增面向使用者的任务 | 补充主题、搜索词、适用范围、参考文件、回归测试和离线例子。优先复用现有工具。没有直接工具的例子放在 [examples.py](outputs/KernelFinder/cerebellum/examples.py) |
| 暴露新的 AI 调用 | 在 [catalog.py](outputs/KernelFinder/cerebellum/catalog.py) 描述 JSON 输入，在 [agent.py](outputs/KernelFinder/cerebellum/agent.py) 注册处理函数，将名称关联到主题。拒绝未知字段，避免通过工具参数打开任意路径、运行命令或提交作业 |
| 改变 Core/Lab 归属 | 单独说明验证范围、独立证据和消融。主题和架构归属彼此独立。参见[架构说明](outputs/KernelFinder/cerebellum/CEREBELLUM.md) |
| 引入设备测量 | 在对应研究目录保存协议、逐轮数据、程序指纹和复现方法。参考[硬件模板](.github/PULL_REQUEST_TEMPLATE/hardware.md)。避免提交机器配置、凭据和外部模型权重 |

`python -m rkf check` 用标准库解析入口、检查参考路径、测试名称、工具对应关系和首页表格。检查范围为 `outputs/KernelFinder` 的 Python 实现，排除测试、归档证据、基准夹具及构建目录。它不执行设备代码。修改任务后运行 `python -m rkf check --sync`，仅更新首页两个标记之间的内容，再查看差异。

~~~sh
python -m rkf check
cd outputs/KernelFinder
python -B -m unittest test_guide test_cerebellum test_cerebellum_agent
python -B -m unittest discover
~~~

公式合成示例需要 NumPy。实际设备、分布式和 Lean 测试的依赖见各任务说明及 [CI](.github/workflows/)。报告跳过的测试与原因。公开侦察实验还有 [AGENTS.md](AGENTS.md) 中的回放步骤。

## 评审时问三个问题

- 哪个反例会使这项变换失效，测试能否捕捉它？
- 优化的是乘积数、模型流量、静态指令、设备事件，还是整机吞吐？在什么输入和设备上成立？
- 用户能否从首页或 `rkf_guide` 找到实现，用最小例子复现判断，再回到对照路径？
