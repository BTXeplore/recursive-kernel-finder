# 逐步重放与采集

## CPU

从 `outputs/KernelFinder` 执行以下命令。所需数据已脱敏，无需设备、模型或外部 Python 库。

~~~sh
python -B -S -c "from ascend.p03.delivery.study import history, pilot; print(history()); print(pilot())"
python -B -S -m ascend.p03.delivery.study
python -B -S -m ascend.p03.delivery.queue_review
python -B -S -m unittest ascend.p03.delivery.test_delivery ascend.p03.delivery.test_queue
lean -DwarningAsError=true instruction_lab/lean/Delivery.lean
~~~

首场与复赛沿用 [原档案](../forecast/README.md)，只在各自计时口径下比较。新实验 [预案](PROTOCOL.md)先固定总体口径和三种收尾预测。额外方法的设计记录在 [G1 试验说明](PILOT.md)。两次冻结都早于任何候选正式成绩。把首场或复赛的缺失记录标记为未知，不作补造。

## 设备环境与插桩

1. 使用[复赛构建方法](../forecast/rematch/REPRODUCE.md)生成 gold 和 optb。使用相同的镜像、权重和命令。一次独立启动对应一套全新临时容器及缓存。仅在获取授权且八卡空闲时进行。不要在共享安装中插桩。
2. 将 `instrument.py` 和 `probe.py` 放在同一目录。在临时容器里，原始候选注册的 `install.py` 完成后、vLLM 启动前执行一次 `python3 -B instrument.py`。脚本仅接受已核验哈希的 `async_llm.py`，在输出处理器的记录调用后插入独立观察器。探针写入容器内的 `/tmp/rkf-delivery.jsonl`，每次执行都有额外开销。若有 `RKF_delivery_failed` 标记，整次记录作废。
3. 与复赛一样执行 4 个固定探针、2 轮正式压测与重复快照，记录客户端摘要和正式窗口前后 Prometheus 快照。用原有 `extract.model`、`abba.observe.inspect_boot` 得到两份摘要，保留 `r1` 和 `r2` 的计数文件。关停前将观察器结果复制为该次启动结果目录中的 `delivery.jsonl`。
4. 运行 `python3 capture.py BOOT_DIR`。这会从两次正式窗口各自的 `iteration_tokens_total_count` 边界提取 `counts.json.gz`。若同一容器存在多个引擎、多条指标序列，或发生重启、错序、相同请求多次结束等，停止评分并保留故障原因。单卡或混用启动的记录不能计入八卡结果。
5. 主机原始目录结构为 `out/<编号>/` 和 `log/run-<编号>`。前者包括 `server.log`、启动前的 `initial.npu`、`vllm/` 导出、两份摘要和交付计数。后者包括独占行的 ISO 日期、两份库的 sha256sum 及一行 COMPLETE。四次均完成后运行 `python3 -B capture.py out --boots > boots.json`。记录每次启动的设备库和绑定摘要、日期顺序、空闲卡数、注册数、图数量、观察器源码摘要、客户端摘要哈希、观测摘要哈希与压缩包哈希。对每个 rank 的 backbone 与 dspark_head 两个 computation_graph.py 文件直接计算 SHA-256，对照复赛的主干图记录。分别使用 `trace.load_boot` 和 `study.review` 复核单次和完整实验。缺少任一启动时不输出配对结论。

## 匿名记录格式

`counts.json.gz` 解压后是 JSON。每轮的 before、after 依次为输出迭代、生成词元、草稿验证、接受词元、草稿词元的累计计数。每一行 rows 依次为迭代序号、相对 API 时间 ns、相对引擎时间 ns、生成数、计算的 prefill 数、草稿验证数、接受数、草稿词元数、调度器运行数与等待数、匿名交付列表。列表元素只有从 0 开始的轮内编号、数量与结束标志。两个时钟分别减去首个输出的时间，不能用二者的绝对差推算排队时间。

吞吐严格使用原始客户端墙钟。尾段时间从最后一条请求首次交付所在迭代算到末次交付，使用 API 单调时钟。尾段不含首次输出之前的执行和客户端收尾。校验只覆盖被观察到的这些量，无法确认不可见的图内回退、真实设备空闲率或反事实改排后的收益。
