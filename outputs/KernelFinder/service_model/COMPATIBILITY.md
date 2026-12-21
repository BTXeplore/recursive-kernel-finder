# 多个消费者能否共用一套实现

从仓库根目录运行如下离线示例。命令和同名 MCP 工具读取同一份请求。

```sh
python -B -S -m rkf call rkf_global_compatibility --json outputs/KernelFinder/service_model/compatibility.json
```

每个消费者表提供一组可选实现。每次各选一行。每行的 bind 把决策名映射到字符串值。相同名字的所有读者必须取相同值，可以表示共享二进制、量化格式、舍入方式或通信次序。缺少某个名字表示该行不约束它。容量键表示一段明确的资源生命期。同一缓冲只在所有者所在的行计一次，独立同时存活的缓冲分别计费。不同时段使用不同键。成本必须是同一单位下可加的非负整数，调用方负责明确计费边界。

[示例](compatibility.json)的三个消费者若各自选最快的一行，合计为 7。共用一个二进制时两种实现都要 9，差额为 2。另一组回归让三个消费者分别接受 ab、bc、ca 中的任一实现。每两张表都有解，合并后无解。[测试](test_compatibility.py)还对 320 组小实例独立穷举。

## 证明与边界

按输入顺序处理各表。保留以后仍可能出现的绑定，以及累计用量。两个前缀如果这两项均相同，它们接受的后缀完全一致，后缀增加的成本也完全一致。归纳可知每个状态只保留最低成本和相应计数即足够。最小成本相等时累加行选择数，取按行 ID 字典序最小的一份见证。无解时尝试逐表删除，删掉约束不会制造新冲突，因此完整删除扫描得到包含极小冲突集。它不保证最少表数。

最多 512 个消费者、16384 个选项，容量与每行绑定各至多 64 个键。实现有计算预算，超限返回 unknown。若仅在缩减冲突时耗尽预算，仍保留已证明的无解子集，并把 inclusion_minimal 标为 false。空表在输入范围内无解。尚未实测的实现不能因此推断为硬件不可行。

求解只对输入的有限选项成立。它不证明选项自身数值正确，也不假定所有需求可以相加。真实端到端速度由相同工作负载的服务测量决定。数学研究中的局部到整体条件与这里的有限交集各有独立前提。

## 计时波动会推翻选择吗

对有波动的行给出可选整数区间 `"interval": [low, high]`，其中必须包含 cost。其余行视为点值。若有非退化区间，求解器也会检验所选方案在整个独立区间盒上是否始终最优，允许并列。令所选方案为 $p$，真实行代价为 $c$，所有可行方案的集合为 $F$。最大后悔值为

$$
\max_c\left(C_c(p)-\min_{q\in F} C_c(q)\right)
= C_{c^*}(p)-\min_{q\in F} C_{c^*}(q).
$$

取 $c^*$ 为 $p$ 选中的行全用上端点，其他行全用下端点。对任何固定 $q$，两方案共同选择的行抵消，只有 $p$ 独用的行取正号，只有 $q$ 独用的行取负号。同一角点同时最大化每一个差，故再求解一次即得精确答案。`stability.rival_choices` 给出反向见证，`worst_regret` 为零才表示始终最优。第二次求解超限时只将稳定性列为未知。

若不同位置共用同一次计时，应将同一读数的重复使用合并为一行并乘以次数，或显式处理相关性。区间盒若只是放宽真实联合扰动集，后悔值是上界，反向见证可能无法同时出现。样本的最小和最大值仅供情景分析，没有置信覆盖保证。这里评估给定选择，不求解极小极大后悔问题。

## 接手练习

在 outputs/KernelFinder 下运行。每张表规定相邻两端的值相反，形成一个环。先预测奇环能否交付，再试着删掉任意一张表。

~~~python
from service_model.compatibility import solve
import json
from pathlib import Path

def ring(n):
    return [dict(id=str(i), rows=[
        dict(id=str(x), cost=1, bind={str(i): str(x), str((i+1) % n): str(1-x)})
        for x in (0, 1)]) for i in range(n)]

assert solve(ring(5), {})["status"] == "incompatible"
assert solve(ring(5)[:-1], {})["optimal_count"] == 2
assert solve(ring(6), {})["optimal_count"] == 2
spec = json.loads(Path("service_model/compatibility.json").read_text())
spec["consumers"][1]["rows"][0]["interval"] = [1, 8]
assert solve(**spec)["stability"]["worst_regret"] == 4
~~~

最后一个例子中，两套绑定的名义成本都是 9。选中字典序在前的一套后，若第二张表选中行的成本从 4 涨到 8，另一套便宜 4。共同选中的行在差值中必须抵消，不能对同一读数在两套方案里分别取相反端点。
