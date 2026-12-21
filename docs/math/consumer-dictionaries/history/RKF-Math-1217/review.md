# 九次差距与前沿的独立检查

[导读](guide.md)从两个输出的小例开始，区分可观察信息、乘积数与可执行的前沿。

- [九次差距](ninth.md) 是核心证明，[另一组有限下界](counting.md)在较小的幂次常常更紧。
- [望远镜证明](upper.md) 解释为什么上界的首项可以做到与单读者一样。[幂级数](series.md) 和[纯字修正](word.md) 进一步改进常数。

## 复查方式

在本目录用 Python 3.10 或更新版本逐项执行。不要使用 -O 关闭断言。以下七个脚本只依赖标准库。

~~~sh
python -B -S small_cases.py
python -B -S search_seven.py
python -B -S verify_gap.py
python -B -S verify_ninth.py
python -B -S verify_upper.py
python -B -S verify_series.py
python -B -S verify_word.py
~~~

[状态数与前沿](check_frontier.py)复现了 [RKF #34](https://github.com/BTXeplore/recursive-kernel-finder/commit/7526301d4b4b80e6bd3b2eb595bf9440655b0352) 的合成图案例。在本目录运行 `python -B -S check_frontier.py --depth 10`。该版本会打印单节点图的宽度和状态预算诊断。前沿计数只验证所列合成实例。

[frontier](frontier/) 隔离存放该提交的 MinimalStateFrontier.lean、图生成与 Pareto 递推代码。只保留数学实验依赖，去掉对设备测量档案的读取。入口固定引用同目录脚本。小例独立枚举，不依赖另行检出的 #33 求解器。

[单节点反例](OneNode.lean)表明只要求支配所有实际计划可能容下一个零价伪前沿。[修复定理](FrontierRepair.lean)加入可实现性和单调评分等条件。两者使用项目已有的 [BoundaryDiscovery.lean](../../../../../outputs/KernelFinder/instruction_lab/lean/BoundaryDiscovery.lean)。在本目录运行 `python -I -B -S check_lean.py`，需要 Lean 4.36.0。该检查不覆盖 Python 优化器的全部实现。

早期对额外九次项的下极限估计为 $1/220$，后来由[两组标记法](../RKF-Limit/stronger.md)提高到 $1/2$。
