# 从十个数学研究仓库到可核验的公式候选

2026 年 12 月 6 日核对。此次接入两件能改变项目实际行为的成果。公式搜索器可以把双线性程序按基向量逐项核对，矩阵乘法可以按算术域和操作代价选择经过证明的候选。原有七轴实例和新矩阵证书都可以导出到第二个证明检查器。下文链接固定到本次阅读的上游提交；外部大项目的状态依据其公开材料，本地复编和独立重放覆盖 Kernel Finder 的证明。

## 两个容易混淆的数学结果

**黎曼猜想。** Alpöge 与 Claude 公布了 RH 以及狄利克雷 L 函数的 GRH 形式化。Sernau 团队将其重写为易读版和精简版。Andrew Sutherland 公布的独立验证包括在两台机器上导出、将五个定理与外部命题逐一比对、多内核重放及公理检查。社区仓库的主分支源于该易读版。Clay 在 12 月 4 日肯定了这项形式验证的历史意义，并说明将持续关注人类对证明的严格理解及后续评估。[MIT 独立验证及日志](https://math.mit.edu/~drew/shortgrh/) · [社区项目沿革](https://github.com/leanprover-community/riemann-hypothesis/blob/e57e2faf87b77719931f16089332f907d5d1d171/README.md) · [Clay 声明](https://www.claymath.org/news/millennium-prize-problems-update/)

**庞加莱猜想。** 经典三维命题已由 Perelman 证明。OpenAI 第 381 组瞄准的是**四维光滑**版本。作者公布了一条构造与标准四维球面同胚、却不微分同胚的光滑流形的证明路线。其 Lean 目标精确写为 `¬ SmoothConjectureFor 4`，形式证明另走一条路线。六篇手稿还讨论无穷多个异球面、Yamabe 不变量等更强结论，各有自己的验证责任。发布 PR 记载准备合并时做了文件核对和模拟合并，当时没有运行 Lean 与 Comparator。[精确命题](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/ComparatorChallenges/SmoothPoincare.lean) · [形式化范围](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/381.md) · [发布记录](https://github.com/openai/math/pull/7) · [Clay 的三维定理说明](https://www.claymath.org/millennium/poincare-conjecture/)

## 哪些材料能迁移到编译器

| 仓库 | 实际阅读的材料 | 对 Kernel Finder 的作用 |
| --- | --- | --- |
| `openai/math` | 张量渐近谱的有限维覆盖说明、光滑四维命题及其范围 | 记录每个归约究竟保持什么量。矩阵乘法的标量乘法次数、单向通信 bit、设备时间各用独立的规格。[谱的范围](https://github.com/openai/math/blob/231fff3d84657fd4e36282e32c099d048bbe6b68/lean/docs/379.md) |
| `lsernau/grh-lean` | 易读与精简的证明、同一组外部命题及独立验证日志 | 一项候选要能被单独导出重放，关键假设还应能从依赖闭包中查到。[公开版本](https://github.com/lsernau/grh-lean/tree/72fead102f663d5c7a407964a13dc0cf9d977207) |
| `leanprover-community/riemann-hypothesis` | 独立声明、实现、社区清理与对照用的历史分支 | 给数学模块保留一个独立于候选生成器的公开目标，使重构后仍能检查同一问题。[Challenge](https://github.com/leanprover-community/riemann-hypothesis/blob/e57e2faf87b77719931f16089332f907d5d1d171/Challenge.lean) |
| `anthropics/formal-math` | 各项目固定工具链，按 Comparator 配置核对声明、依赖及解答 | 本项目将矩阵乘法目标放在独立模块，构建入口另行核对公开定理的类型，并可用 con-ron 重放导出结果。[上游核验脚本](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/.github/scripts/comparator-check.sh) |
| `google-deepmind/superhuman` | Aletheia 的研究输出、提示及评测资料 | 适合提供探索题、难例和可复查的推理记录。候选进入求解器时仍需数学见证。[Aletheia 资料](https://github.com/google-deepmind/superhuman/blob/cec5818b73529a492d37c2cdc09e45d21dd368a0/aletheia/README.md) |
| `google-deepmind/alphatensor` | 普通算术与模 2 系数档案，`(AB)ᵀ` 输出约定 | 实际导入两份 2×2 见证，转换输出坐标，并证明它们各自能在哪种算术下重放。[系数与读取示例](https://github.com/google-deepmind/alphatensor/tree/1949163da3bef7e3eb268a3ac015fd1c2dbfc767/algorithms) |
| `google-deepmind/alphaevolve` | 本地搜索实现、浮点目标评估与有理数核验路径 | 搜索器可以更换。接受候选要靠精确重算，避免把近似数值、支撑秩或渐近指数直接解释为某芯片的延迟。[验证路径](https://github.com/google-deepmind/alphaevolve/blob/c42694909d50f92cb01c2d50916f022b1c7e74d1/README.md) |
| `google-deepmind/alphaevolve_results` | 可重放的构造及验证 notebook，发布者选取了超过已有记录的实例 | 值得借鉴构造随验证器一起发布的做法。这个选集缺少所有尝试的分母，无法从中估计新候选的胜率。[结果集范围](https://github.com/google-deepmind/alphaevolve_results/blob/4226acbf237ff9ad10ba7673a2af127a2d8a5971/README.md) |
| `google-deepmind/formal-conjectures` | 分别陈述不同维数、拓扑与光滑版本的庞加莱命题 | 用同样的精度区分整数恒等、模 2 恒等与浮点近似。形式化命题可作为未来检查的目标。[Poincare.lean](https://github.com/google-deepmind/formal-conjectures/blob/35e92bf1e2652d59a6f1a104cff7b81d001a6bc8/FormalConjectures/Millennium/Poincare.lean) |
| `leanprover-community/mathlib4` | 矩阵单位、单项矩阵作用与坐标恒等式 | 基向量提供有限、可执行的规格。本次在项目已有整数矩阵语义上证明了适用于任意有限维双线性系数表的判据。[矩阵基与单位](https://github.com/leanprover-community/mathlib4/blob/8ed06483967d2f045784290a954e8d762c25e179/Mathlib/Data/Matrix/Basis.lean) |

## 两份真实系数表给出的结论

一个因子计算 `(u·x)(v·y)`，再用向量 `w` 将其累加到各输出。对所有基向量对与输出分量 `i,j,k`，检查 `Σᵣ uᵢᵣ vⱼᵣ wₖᵣ = Tᵢⱼₖ`。双线性保证这组检查覆盖所有输入。Lean 的 `check_sound` 对任意有限输入输出维度成立；普通整数使用精确相等，F₂ 使用模 2 相等。2×2 实例以仓库已有的整数矩阵乘法定义为目标。七轴原例的两条表达式也经过这个检查器，先验证它们属于左右分离的双线性语法，再检查单项系数。若允许 `x²`，仅检查单位输入就可能错收候选。[独立规格](lean/TensorFactorSpec.lean) · [可靠性证明](lean/TensorFactorCheck.lean) · [系数来源与两个档案的 SHA-256](alphatensor-2x2.json)

| 公式 | 可重放的算术域 | 标量乘法 | 加减法 |
| --- | --- | ---: | ---: |
| 通常的 2×2 乘法 | 整数和 F₂ | 8 | 4 |
| AlphaTensor 普通算术档案中的实例 | 整数和 F₂ | 7 | 22 |
| AlphaTensor 模 2 档案中的实例 | F₂ | 7 | 24 |

**数学定理。** 在各线性式分别求值、符号与拷贝免费、无跨式公共子表达式复用的模型下，普通算术档案中的候选严格胜过通常乘法，当且仅当一次乘法的权重大于一次加法的 18 倍。这个阈值属于表中这份系数见证；其他七乘法实现可能有不同加法数。模 2 的实例若按整数回放，64 个系数里有 24 个出错。例如两侧都输入 `E₀₁`，正确乘积为零，候选在位置 `(0,1)` 得到 2。遗漏上游输出转置也会出错，`E₀₀ E₀₁ = E₀₁` 就能检出。[实例定理](lean/TensorFactorCerts.lean) · [反例与代价测试](test_tensor_factors.py)

**可执行验证。** 两份上游档案经 SHA-256 和逐系数比对。求值器跳过零系数，以拷贝或取负实现 ±1，再计算共享的双线性乘积。独立 Python 多项式对两侧元素取 `−1,0,1` 的 6,561 对整数矩阵，以及全部 256 对二元矩阵进行复算。矩阵乘法通过操作权重选择公式。原七轴标量核使用同一个系数判据验证两种表达式，其计时域为已有的 576 个方案。[矩阵求值入口](seven_axis.py) · [选择器](tensor_factors.py)

**独立内核。** Lean 构建检查公开命题的类型和公理。开启 `--independent` 后，程序将指定定理及其传递依赖导出，按 Lean 名称的逐段结构核对每个目标确实作为定理出现，检查导出流中的公理，再用 con-ron 的 verified 模式重放。本次从空目录编译 12 个模块，67 项定理的闭包有 3,800 项声明，均获得 con-ron 接受。它们包括原来的七轴最优性、通信误差界，以及本轮的矩阵证书。本项目由 Lean 核对固定命题类型，由 con-ron 核对证明项。上游 GRH 的 Comparator 还实施完整的外部命题对比流程。[核验入口](run_seven_axis.py)

**研究问题与硬件证据。** 若把线性组合的公共子表达式、临时寄存器和实际发射指令纳入代价，最优公式在哪些块尺寸和精度下会切换，仍需实验。本轮的运算次数和阈值没有对应的设备计时。已有的 RTX 单卡记录覆盖此前双线性标量核的算术回放。[既有设备记录](seven-axis-cuda.json)

## 复现

在 `outputs/KernelFinder` 使用 Python 标准库和 Lean 4.36.0。独立重放需要同一发行版中的 `leanexport` 和 `con-ron` 位于 Lean 的 bin 目录或 PATH 中。

```sh
python -m instruction_lab.tensor_factors --domain Z --mul-weight 19 --add-weight 1
python -m unittest instruction_lab.test_tensor_factors -v
python -m instruction_lab.run_seven_axis --lean lean --independent
```

第一条命令会返回通常乘法的加权成本 156、普通算术档案候选的 155。应用代码可以调用 `seven_axis.matmul(a, b, domain="Z", operation_weights=(19, 1))`。如需从上游复验，下载固定提交中的 `factorizations_r.npz`、`factorizations_f2.npz`，在安装 NumPy 的环境运行 `python -m instruction_lab.tensor_factors --check-archives <两份档案所在目录>`。数据摘自 Fawzi 等人的 AlphaTensor，按 CC BY 4.0 标明来源；Lean 生成文件把第三组系数换算为普通行主序输出。[上游读取约定与许可](https://github.com/google-deepmind/alphatensor/blob/1949163da3bef7e3eb268a3ac015fd1c2dbfc767/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
