# 910B1 复现实验

CPU 回放在 `outputs/KernelFinder` 运行。它校验全部复核种子、每个计时数组的长度和有限性、可选输出、固定任务和模型计数。不会占用 NPU。

```sh
python3 -B -m ascend.p03.select_plan
python3 -B -m ascend.p03.report > /tmp/p03-report.json
python3 -B -m unittest ascend.p03.test_schedule
```

## 构建

选择获分配的空闲逻辑设备，使用单独的工作目录。单卡测试环境为 AArch64、Ascend 910B1、CANN 9.2.1、Python 3.12.16、PyTorch 2.10.0、torch_npu 2.10.0.post7、vLLM 0.32.0 和 vLLM-Ascend 87bcf5b66。需要在 Python 启动前将 vLLM-Ascend 的 `_cann_ops_custom/vendors/custom_transformer` 加入 `ASCEND_CUSTOM_OPP_PATH`，将其中的 `op_api/lib` 加入 `LD_LIBRARY_PATH`。每个测试进程仅可见一台逻辑设备 0，使用独立 stream。

从 [v0.3.1-p0_3 源码目录](https://github.com/wio1997/Inference-Brainstorm/tree/main/todos/deepseek-v4-flash-0731-910b1-megakernel/releases/v0.3.1-p0_3/operators/p0_3_mhc_bridge) 取 `CMakeLists.txt`、`mk_p0_3_kernel.cpp` 与 `mk_p0_3_binding.cpp` 放入工作目录的 `gold/`。先核对 [SHA-256](schedule.py)。以下脚本从 RKF 的 `outputs/KernelFinder` 开始，`WORK` 指向刚准备好的工作目录。

```sh
set -eu
src="$(pwd)/ascend/p03"
cd "$WORK"
for variant in cube combo decode pair; do
  python3 "$src/schedule.py" gold "$variant" "$variant"
done
for variant in gold cube combo decode pair; do
  cmake -S "$variant" -B "$variant/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$variant/build" -j3
done
```

库、PyTorch 命名空间、启动符号全部分离。实测时部分并发编译未能通过 Python 导入找到 Torch，改用同一镜像中的 Torch、torch_npu、pybind11 与 Python 头文件绝对路径配置 CMake，设备代码不变。原版和各候选的接口都沿用每个设备一块静态工作区，仅验证了受控的单流使用。

## 测量

以下文件名要求尚不存在。开发集确定候选，独立种子用于复核。额外的 16 次组图、85 次组图与单次计时分开归档。对照 `native` 走不复制残差的直接链，Side-B 使用 `npu_rms_norm`。冻结评测使用任务书原始的四算子链，包含 `clone` 和 `npu_rms_norm_cast`。两组对照不要相互替代。

```sh
python3 "$src/measure.py" scout.jsonl --arms native cube combo decode pair \
  --sizes 96 8 64 240 384 385 512 1035 1536 3073 8192 16384 --rounds 31 --seed 2207
python3 "$src/measure.py" inner.jsonl --arms native cube combo decode pair \
  --sizes 96 8 64 240 384 385 512 1035 1536 --rounds 31 --repeat 16 --seed 3037
PYTHONPATH="$src/../.." python3 -c 'from pathlib import Path; from ascend.p03.select_plan import nominate; print(nominate(Path.cwd()))'
```

本次选出 `combo`。后续命令固定复核这个版本。若复现时另一个候选胜出，应单独记录结果和所选参数。

```sh
python3 "$src/measure.py" confirm.jsonl --arms native combo --seed 7001
python3 "$src/measure.py" audit.jsonl --arms native combo --seed 9203
python3 "$src/measure.py" repeat.jsonl --arms native combo \
  --sizes 96 8 64 240 384 385 512 1035 1536 --rounds 50 --repeat 16 --seed 8011
python3 "$src/measure.py" fuzz.jsonl --arms combo --fuzz
python3 "$src/measure.py" dirty.jsonl --arms combo --dirty
python3 "$src/invariants.py" combo > invariants.jsonl
python3 "$src/profile_bridge.py" > graph85-us.json
msprof --output="$WORK/prof" --application="python3 -B $src/profile_bridge.py" \
  --aic-mode=task-based --aic-metrics=PipeUtilization
python3 "$src/extract.py" "$WORK"/prof/PROF_*/mindstudio_profiler_output/op_summary*.csv > msprof-us.json
python3 "$src/frozen.py" "$TASK_ROOT" combo > frozen.jsonl
```

冻结测试需任务书对应的评测包，包含 `code/common/npu_acceptance_bench.py` 和评测方提供的 32 例。脚本校验评测器哈希，使用原有的输入构造和计时函数。只保留匿名序号、输出误差与计时。评测器将单次行数限制为 16,384。另用独立分块和随机验证跑更长输入。CPU 回放无需评测包、镜像或权重。

## 整机

需要原版任务的 hot32 框架、DSpark 权重、AISBench 客户端和获授权的八卡资源，未随 RKF 分发。服务镜像 ID 为 `48ba343c896ff5512870681c0c934bc07e97fe7f02920eebedd69a1a2b89cdb7`。使用独立容器网络，不对外暴露服务。两个实验分别使用空的编译缓存，权重只读。均保持原有 hot32 配置，包括 TP8、EP8、DSpark7、FULL_DECODE_ONLY、长度上限 68000、单步 16384 token、前缀缓存和批量 12。

1. 将工作目录只读挂到 `/rkf`。在一次性服务镜像内应用任务框架原有的 B 臂补丁。只开启 `p0_3_mhc_bridge`。先令 `RKF_ARM=gold`，再用新容器令 `RKF_ARM=combo`。两臂都在服务启动前通过 `TASK029_CANDIDATE_BOOTSTRAP` 执行 [install.py](install.py)。核查 8 个进程均注册对应的库及其编译图中的 85 和 3 个调用点。
2. 完成服务预热后运行任务框架 `run_snapshots.py`。再独立运行两次 `drive-public-only.py`，每次重置前缀缓存、预热相同的长前缀、完成 48 路请求的 49,152 个输出词元。框架 `parse_hot32.py` 分别写入 `r1/report.json`、`r2/report.json`。在候选两次计时完成后，再运行相同快照脚本两次，将结果命名为 `repeat1.json` 和 `repeat2.json`。它们只做同一服务稳定性检查。
3. 取 `/metrics` 的 `num_gpu_blocks="…"` 写入结果目录 `kv.txt`，注册行数写入 `registered.txt`，快照结果命名 `snapshot.json`。执行 `python3 extract.py RESULT --tag gold --cache CACHE` 或指定 `combo`。归档只记录响应摘要与哈希，不含模型权重、请求文本、设备地址和登录信息。
