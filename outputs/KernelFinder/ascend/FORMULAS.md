# 从张量公式生成 Ascend C

在 `outputs/KernelFinder` 下运行。生成步骤只需要 Python 3.10+。目标文件夹包含可编译的 `program.asc` 和记录 ABI、拓扑、切分、维度及源码校验值的 `plan.json`。

```sh
python3 finder.py ascend-c ascend/examples/broadcast.json --solver ideals --max-stage-nodes 2 --output /tmp/axes
python3 finder.py ascend-c --size row=3 --output /tmp/norm
```

## 先选运算域

本页入口用于 FP32 公式。四个输入、两个读出的双线性整数求和另有 [uint32 搜索与 Ascend C 生成器](../instruction_lab/consumer/README.md)。整数等价式不会用于此处的浮点配方。

## 公式和布局

沿用 [formula.py](../formula.py) 的纯表达式语法。支持任意命名轴、任意输入轴顺序、正整数维度、标量、常数、一元正负、四则运算、`exp`、`rsqrt`、`tanh`、指定单轴的 `sum` 和 `mean`。嵌套归约可以消去多个轴。支持前向引用、分叉、汇合、公共生产者、多输出、直接返回输入以及没有活跃等式的恒等程序。解析时拒绝环、重定义、未知操作和非法轴。生成的代码使用编号，不执行用户提供的 Python 对象。

输入和输出使用独立连续的 FP32 缓冲区。输入按照声明的轴排列，等式结果遵循全局轴顺序。输入透传时保留原布局。广播按轴名匹配。[示例](examples/broadcast.json) 中 `x[k,i]` 和 `y[j,k]` 沿 `k` 加权求和，随后计算逐行均值、双轴归约和激活函数。

当前后端实现上述 DSL 的正确性参考路径。任意用户 Python 代码、数据相关分支、稀疏索引、跨卡通信和任意自定义算子超出语法范围。数学定义域、可表示的 FP32 常数、64 位可寻址存储、编译器和设备资源仍会限制具体程序。除零、非正数开方倒数和溢出不做静默修补。设备使用 FP32，参考使用 FP64。此实现以通用标量索引和片上暂存为主，部分一元函数调用向量指令。每个定义缓存最近一次坐标的值，切分内部允许纯表达式重算。专用的 [Gemma 行内核](gemma_row/README.md) 仍是独立的优化路径。

## 两种精确搜索

- 默认 `--solver enumerate --order all` 从依赖已满足的节点出发，逐一展开所有线性扩展和每个顺序的所有连续切分。同一融合分组的不同内部拓扑分别计数。可用 `--index` 从 0 开始选择特定计划，或指定 `--order source` 和 `--order dependency`。前向引用先用稳定拓扑排序消解。默认上限为 4096 个计划，超出时显式报错。
- `--solver ideals` 按已完成节点集合做动态规划。合法前缀必须包含成员的全部依赖。给定相同的前缀集合与已使用核数，未来每段的读写代价与前缀内部次序无关，只保留最低代价和一个见证。任意合法分段都可表示为一串严格嵌套的前缀集合，沿途新增的节点按拓扑执行就得到对应的合法计划。另用单节点扩展计数与受限整数分拆的乘积给出精确候选数。默认 `--work-limit 1000000` 限制集合扩展次数。超限时拒绝宣称最优。
- `--max-kernels` 限制总核数，`--max-stage-nodes` 限制每段等式数。目标是各段输入和外部可见输出的逻辑字节数之和，对每个端口计一次。强制返回的中间量也要写出。无约束时全融合达到此目标的下界。它没有刻画重算、缓存、访存合并、寄存器和发射代价，时延须另测。仅需生成一个大公式时可用 `--order source --max-kernels 1` 避开组合枚举。

[测试](test_formula_codegen.py) 用独立全排列核对了 1,024 张五节点前向图，并用四节点图的不同阶段预算交叉检查两种搜索。12 个独立节点共有 479,001,600 个顺序、980,995,276,800 个顺序与切分组合，前缀集合仅 4,096 个。

## 910B1 构建与复测

使用单个逻辑 910B1、CANN 9.2.1、Python 3.12、torch 2.10 和 torch_npu 2.10。在已加载 CANN 的环境执行。目录中的设备库由本机从生成源码构建。校验器通过 ctypes 加载本地动态库，使用时应选择自己构建的文件。

```sh
set -e
work=$(mktemp -d)
python3 finder.py ascend-c ascend/examples/broadcast.json --index 4 --output "$work/demo"
python3 finder.py ascend-c --size row=3 --output "$work/gem"
python3 finder.py ascend-c ascend/examples/edges.json --index 3 --output "$work/edges"
python3 finder.py ascend-c ascend/examples/identity.json --output "$work/identity"
python3 finder.py ascend-c ascend/examples/broadcast.json --output "$work/full"
python3 finder.py ascend-c ascend/examples/fork.json --output "$work/fork"
for d in "$work"/*; do
  bisheng -O2 -std=c++17 -xasc --npu-arch=dav-2201 -fPIC -shared \
    -I/usr/local/Ascend/cann/include -L/usr/local/Ascend/cann/lib64 \
    -lascendc_runtime -lruntime -lascendcl "$d/program.asc" -o "$d/program.so"
done
python3 -B -m ascend.validate_formula "$work/demo" "$work/gem" "$work/edges" "$work/identity" "$work/full" "$work/fork"
python3 -B -m unittest ascend.test_formula_codegen
```

每个程序使用 1009、3011、5011 三个种子。校验输入未变、全部输出均为有限值，逐元素与独立 NumPy 参考比较。绝对容差为 0.00002，相对容差为 0.0001。18 次执行的最大绝对误差为 0.000002038。[原始误差与源码摘要](examples/evidence/910b1.jsonl) 可在无卡 CI 回放。回放验证生成源码和记录，不会重新执行设备内核。
