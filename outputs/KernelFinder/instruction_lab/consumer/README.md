# 从两个消费者反推公式

给定四个同形输入和两个最终读出，RKF 沿活跃依赖回溯，自动寻找共享的双线性表达式。它保留原始公式，按指定运算域返回一个有系数见证的乘积数最优解。这个入口没有改变推理框架的默认分派。

## 运行

在 `outputs/KernelFinder` 下执行。枚举用 NumPy，CUDA 搜索还需要匹配驱动的 CuPy。张量幂计数与线性约束检查只依赖 Python 标准库。

~~~sh
python finder.py consumers instruction_lab/consumer/examples/dual.json --domain Z
python finder.py consumers instruction_lab/consumer/examples/dual.json --domain uint32 --engine cuda --output build/dual
python finder.py consumers instruction_lab/consumer/examples/word.json --domain uint32 --verify-lean
python finder.py discover-rules --engine cuda --cross-check --verify-lean --lean-jobs 3
python finder.py consumers instruction_lab/consumer/examples/dual.json --domain Z --verify-lean
python finder.py tensor-powers --max-n 10
python finder.py check-invariant instruction_lab/consumer/examples/marginal.json
python -B -m unittest instruction_lab.consumer.test_lab instruction_lab.consumer.test_readout
~~~

`--output` 指向尚不存在的目录。返回的 `plan.json` 列出原始配方、可行分组、最终系数、下界、改写配方与缓冲区顺序。只有显式选择 `uint32` 才生成 `program.cu`、`program.ptx` 和 `program.asc`，独立于搜索在 CPU 还是 GPU 上运行。在 CUDA 上用至少 n 个线程的一维网格启动 `run(in, out, n, depth)`。输入必须按计划中 `abi.input_order` 打包成连续的 [depth, 4, n] 张量，输出为定义顺序的 [2, n] 张量。两个指针不重叠。支持 32 位无符号模运算，数组下标限定为无符号 32 位。

[示例](examples/dual.json)声明输入顺序 a、c、b、d。两个消费者分别取 ac−bc−bd、ac+ad+bc+bd 的逐 k 和。回溯发现分组 (a,b) 与 (c,d)，从系数库合成两个共享的量

~~~text
p = sum(a * (2*c + d), k)
q = sum((a + b) * (c + d), k)
contrast = p - q
total = q
~~~

## 每份计划的 Lean 见证

生成目录也包含 [Readout.lean](evidence/Readout.lean)。使用 `--verify-lean` 时，在临时目录中构建 RKF 的 TensorFactorCheck、ConsumerBound 和 ConsumerWord。Lean 检查八个系数，再证明任意输入、任意归约长度下的等价性，以及任意等价双线性分解的乘积数下界。每份源码分别证明精确整数程序与 32 位无符号程序。整数分解还可以整体取模。字运算专属分解只保证模 2³² 等价。

[全量核验](evidence/lean.json)使用 Lean 4.36.0，共 103 批，分别检查两个运算域的等价性与最短性，合计 26,244 个声明的公理依赖。CI 重算 6,561 份证明的源码摘要，另独立编译示例。完整重放请运行上面的 discover-rules 命令。证明对象是分组后的系数张量和程序的代数语义。配方解析、分组选择、CUDA 地址和编译器行为另行检查。

## 证明边界

- [前端](readout.py)接受与 RKF 相同的命名轴配方和前向引用。四个输入都按 [归约轴, 行轴] 排列。两个输出必须都是该首轴的和，可前后组合整数线性式。恢复后的每个交叉项系数属于 −1、0、1。额外读者、平方、浮点常量、非线性与多次归约都会阻止不适用的替换。只处理无副作用的表达式，所有外部读者都须显式列入 outputs。
- 四个输入划为两对，去掉交换两侧与侧内换位的对称性，正好检查三种分组。对每个合法分组，枚举与精确整数下界独立核对最小乘积项数。取各可行分组中项数最少的一份见证。没有将多个归约坐标混在一起求解。没有保证穷举所有等长实现或选出硬件最快的实现。
- [两项扩展](expand.py)从缺口的本原分解里归纳三处系数上限。[三项补查](synthesis.py)检查原来需要四项的全部 144 个目标。相比只允许 0、±1 的语法，1,040 个目标减少了一项。对全部 6,561 个目标，逐项核验重构系数与整数下界相等。两种设备生成同一份代表表。[算法推导与反例](MATH.md) · [设备回放指纹](evidence/complete.json)
- `Z` 表示精确整数，`uint32` 使用模 2³² 的环。[按位提升](word.py)又发现 512 组可在字运算下从三项降到两项。plan.json 中 `factors` 对应所选域，`integer_factors` 对应归一化目标的精确整数解。`chosen.minimum` 是所选域的最小项数。FP32、BF16 不能沿用这些变换。真实模型另有[按向量读者合并指令的实验](../../ascend/p03/abba/PROTOCOL.md)。
- [线性约束检查](pencil.py)要求输入精确整数、分数或十进制字符串。参考残差下界为 r，允许误差 ε，逐项修改上限 δᵢ。若 r 大于 ε + Σ |wᵢ|δᵢ，则该约束不可能满足。其余情况只返回 not_refuted。测量误差要先从参考残差中保守扣除。

## 允许临时多用一位

如果允许分子保留 33 位、最后精确右移一位，另有 592 个固定分组目标可从三乘积降到两乘积。`uint32` 计划在适用时把这份独立解写入 `guarded_alternative` 并输出 `guarded.cu`。`chosen.minimum`、`program.cu`、PTX 和 Ascend C 仍使用原运算域。仓库根目录运行 `python -m rkf demo spectrum` 可查看更长的 XOR 卷积如何选择保护位。[解码证明、反例与枚举](../spectral/README.md)

## 复测生成的 Ascend C

`uint32` 方案的三种后端按同一顺序存放输入和输出。[PTX 后端](ptx.py)直接从系数生成 PTX 7.8，目标为 sm_89。它与 CUDA C 路径使用相同的 `run` 接口。比较最终指令和独立种子计时见[反汇编与设备反馈](../../cerebellum/README.md)。

[Ascend C 后端](ascend.py)把 n 和 depth 固化在源码中，用 uint32_t 做乘加，逐线程块处理连续八个输出位置，最后不足八个位置仅写入有效字节。它提供正确性参考。运行时向 `rkf_run(void **slots, aclrtStream stream)` 传入两个不重叠的设备缓冲区地址和当前流。这里没有给该内核设定任何速度结论。

[910B1 设备回执](evidence/ascend.json)记录 CANN 9.2.1 下七份独立编译的内核。两个示例各用 4,096 列、K=64。其余五份用 131 列、K=7，包括零项、一项、两项、三项和判别式为 −7 的字运算解。每份分别核验三个种子的全位宽输入。21 次均与 NumPy 直接收缩逐字相同，输入未被改动，输出两端各八个保护字也通过检查。这里的保护字只覆盖输出缓冲区紧邻区域。

以下示例在一次性工作目录中生成七份程序。准备阶段可以省略 `--cuda` 改用 NumPy。编译与运行阶段需要具备 CANN、torch_npu 和一张空闲的 910B1。验证脚本只应加载自己从已核验源码编译的库。

~~~sh
cd outputs/KernelFinder
work="$(mktemp -d)/words"
python -B -m instruction_lab.consumer.validate_ascend prepare "$work" --cuda
source /usr/local/Ascend/cann/set_env.sh
for d in "$work"/*; do
  bisheng -O2 -std=c++17 -xasc --npu-arch=dav-2201 -fPIC -shared \
    -I/usr/local/Ascend/cann/include -L/usr/local/Ascend/cann/lib64 \
    -lascendc_runtime -lruntime -lascendcl "$d/program.asc" -o "$d/program.so"
done
python -B -m instruction_lab.consumer.validate_ascend test "$work"/* --out "$work/checked.json"
~~~

## 复现实验

~~~sh
python -B -m instruction_lab.consumer.discover --gpu --out first-search-new.json
python -B -m instruction_lab.consumer.bench --out measurements-new.json
python -B -m instruction_lab.consumer.bench_word --out word-new.json
python -B -m instruction_lab.consumer.xor_power
~~~

初始建表、三项补查、所有见证证明与实际生成内核计时属于不同阶段。设置 `KERNELFINDER_TEST_CUDA=1` 启用 CUDA 测试，包括零项、整数除法反例、扩展两项和从四项降到三项的见证，分别用三个输入种子验证。CI 在 CPU 上对照设备记录重建全表。设置 `RKF_TEST_ALL_READOUTS=1` 还会从交错输入顺序出发，将 6,561 份公式在两个域中全部改写再解析，逐个比较两个输出。

[整数解实测](bench.py)与[字运算解实测](bench_word.py)共对三组读出进行计时。每组两档规模均未达到留出种子切换标准，继续保留原方案。512 组新增字运算程序都经过 CUDA 编译和三个种子逐输出核对。
