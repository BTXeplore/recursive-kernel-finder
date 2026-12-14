# 重放复赛

[规则](PROTOCOL.md) · [两份生成器](variants) · [服务与构建指纹](experiment.json) · [揭盲前的预测](frozen.json)

## CPU 回放

在 `outputs/KernelFinder` 运行以下命令。只需 Python 3.11+ 和标准库。最后一条在仓库内执行，覆盖缺失、改序、极端值和阈值条件。回放本身不导入设备库。

~~~sh
python -B -S -m ascend.p03.forecast.review
python -B -S -c "from ascend.p03.forecast.review import frozen_forecast; print(frozen_forecast())"
python -B -m unittest ascend.p03.forecast.test_forecast
~~~

复赛开发用 [50f7931](https://github.com/BTXeplore/recursive-kernel-finder/commit/50f793144be8684457ff0705a23a7150c2539ab3) 的 RKF。两位 GPT-6.3 Astra high 各用独立空上下文、不同目录，按指令隔离。A 仅用任务书、v21 和本机常规工具。B 可以查阅该版本的 RKF，包括已有实验，实际调用情况见 [B 的记录](variants/B/rationale.md)。两组只收到各自的 27 档开发反馈，均保留初稿。裁判统一管理设备。每组仅一个独立参赛者，此设计不能隔离代码库、历史知识、采样差异各自造成的效果。

[7a229c7](https://github.com/BTXeplore/recursive-kernel-finder/commit/7a229c7be96f4f59549e4ed7a8c79851ae0a115b) 固定了程序指纹、设备留出集和两份预测。G1 已运行，预测器只能读取首场数据与本场设备记录。实际顺序是先提交预报、发出 A1 启动指令、推送提交，再读取本次各组分数。控制机的时钟比设备端快约 16 秒，跨机时间戳不能用于秒级排序。独立测试只复制预报输入，在缺少任何本次整机记录时复建同一结果。脚本和哈希能检验重放一致性，无法替代第三方的盲测监督。

## 重建与设备测量

从[组长源码](https://github.com/wio1997/Inference-Brainstorm/tree/main/todos/deepseek-v4-flash-0731-910b1-megakernel/releases/v0.3.1-p0_3/operators/p0_3_mhc_bridge)取得 v21 的 `mk_p0_3_kernel.cpp`、`mk_p0_3_binding.cpp`、`CMakeLists.txt`，放入空目录 V21。下方使用绝对路径指向 p03 目录 SRC 与独立构建目录 WORK。按[原构建说明](../../REPRODUCE.md)准备 vLLM 扩展和任务评测包。驱动 26.1.1，CANN 9.2.1，AArch64 GNU 11.4.0，毕昇 clang 15.0.5，Python 3.12.16，torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM 0.32.0+empty、vLLM-Ascend 0.32.0rc2.dev48+g87bcf5b66。

~~~sh
python3 -B "$SRC/forecast/rematch/rebuild.py" "$V21" "$WORK"
cd "$WORK"
for arm in gold plaina optb; do
  cmake -S "$arm" -B "$arm/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$arm/build" -j4
done
export PYTHONPATH="$SRC:$PYTHONPATH"
sizes="96 8 64 240 384 385 512 1035 1536"
python3 -B "$SRC/measure.py" development.jsonl --arms plaina optb --sizes $sizes --rounds 31 --repeat 16 --seed 12141
python3 -B "$SRC/measure.py" holdout.jsonl --arms plaina optb --rounds 50 --seed 23947
python3 -B "$SRC/measure.py" burst.jsonl --arms plaina optb --sizes $sizes --rounds 50 --repeat 16 --seed 7261
python3 -B "$SRC/measure.py" fuzz.jsonl --arms plaina optb --fuzz --seed 9551
python3 -B "$SRC/measure.py" dirty.jsonl --arms plaina optb --dirty --seed 3449
for arm in plaina optb; do
  python3 -B "$SRC/frozen.py" "$TASK_ROOT" "$arm" > "$arm-frozen.jsonl"
  python3 -B "$SRC/invariants.py" "$arm" > "$arm-invariants.jsonl"
done
python3 -B "$SRC/forecast/chain.py" "$SRC/forecast/graph.json" chain.json plaina optb
~~~

每个单卡进程只看到一张空闲 910B1。开发和串联代理使用第 0 卡。锁定后单次、连发、随机、连续形状、两个固定集及两个不变量集依次分配到 0–7 卡，分别与同卡 v21 比较。串联代理在这些测量结束后单独运行。所有设备事件在同步之后读取，计时不含输入生成、预热、图捕获、正确性核对和区间外的缓存干扰。单次与 16 连发的时间单位为微秒，后者原始数组记录整组用时。两份反馈表中的时延已除以 16。串联路径没有运行模型内部的 HCCL、路由和注意力。

## 八卡服务

按[模型启动与快照说明](../../abba/README.md)将构建结果挂在 `/rkf`，启用 `p0_3_mhc_bridge`，使用 `install.py` 和 `RKF_OBSERVE_SOCKET=1`。六次分别令 `RKF_ARM` 为 gold、plaina、optb、optb、plaina、gold。新容器、新缓存、只读相同权重。固定 TP8、EP8、DSpark7、FULL_DECODE_ONLY。每次先跑四个固定探针，再用同一客户端和前缀预热跑两轮 hot32，最后重复两遍探针。每轮是 48 × 1024 个输出词元，batch 12。聚合吞吐用总词元除以总计时时长。客户端计时包括服务调度、推理、通信和输出，排除冷启动、JIT 与快照。

从每次服务的导出缓存用 `python3 "$SRC/forecast/graph.py" "$CACHE" "$NAMESPACE"` 提取八卡依赖记录。命名空间为 mk_p0_3、rkf_plaina 或 rkf_optb。依赖顺序和候选注册仅证明了图结构。用 `extract.model` 与 `abba.observe.inspect_boot` 提取服务统计、摘要和回答长度。原快照程序仅改挂载路径和本地预览截断长度。公开记录不包含输入文本、回答、模型、私有镜像或设备地址。服务运行需要授权的原始环境。离线程序不能验证回答语义和图内零回退。
