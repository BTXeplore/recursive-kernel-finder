# FlashAttention-3 前向时间轴

RKF 用这份公开样本验证区间导入和计时口径。固定输入共有 **976 段**，来自 **144 条有记录的 lane、16 个有记录的 block**，启动网格声明了 132 个 block。图中每条 lane 都保留原始数组下标，并按 block 分组。摘要保留对应的线程、warp 和 warpgroup 编号。[时间轴](timeline.svg) · [数值摘要](summary.json)

| 记录范围 | 段数 | 时长直接相加 | 重叠只算一次 | 首尾跨度 |
|---|---:|---:|---:|---:|
| Lane 0 | 7 | 5,306 ns | 4,560 ns | 4,713 ns |
| 全部有记录的 lane，共用时间轴 | 976 | 810,752 ns | 9,564 ns | 9,668 ns |

`sum_ns` 累加每段时长，嵌套或并发的段各自贡献。对半开区间取并集得到 `union_ns`，用最晚结束减最早开始得到 `span_ns`。全图的并集同时合并不同 lane 的区间。采样字段按上游原值保存为 `sampledEvery=1`、`laneRepeat=1`、`totalThreads=144`，有记录的 block 数由区间实际引用的 lane 计算。[固定版本字段定义](https://github.com/G-Watch/G-Watch.github.io/blob/05382173690ec9cec31c343a4468da4645cd10a3/lib/trace-format.ts#L23-L59)

在 block 0，lane 0 的 `mainloop` 包含四段 `softmax_tail` 或 `p_convert`，并与生产者 lane 128 的 `kv_stage_all` 有 2,097 ns 的交集。交集描述已标记阶段的时间关系，空白只表示缺少区间记录，单凭这份图无法判定搬运引擎与计算单元实际并行了多久、GPU 是否空闲，或融合能否提速。

## 离线验收

从 RKF 仓库根目录运行，Python 标准库即可。测试从随仓输入在临时目录重建图和摘要，复核全部区间及逐 lane 统计，并验证未知阶段、负时长和不兼容的时钟都会报错。

```sh
python -B -m unittest outputs.KernelFinder.instruction_lab.test_xtrace_import
```

如需把两个文件导出到自己的目录，运行下列命令。

```sh
python outputs/KernelFinder/instruction_lab/xtrace_import.py outputs/KernelFinder/instruction_lab/evidence/xtrace-fa3/upstream/flash-attention-3-fwd-sm90-bf16-hdim128-b1s512h4.json --out xtrace-out
```

## 来源与时钟

上游仓库为 `G-Watch/G-Watch.github.io`，提交为 `05382173690ec9cec31c343a4468da4645cd10a3`。随仓 JSON 的 SHA-256 为 `16c454a5d14b798dc27d0b29138d768d1b5e129fc4d86e6fc288e7f6428facd2`。导入器只给字节一致的输入标注这次提交。[公开样本](https://github.com/G-Watch/G-Watch.github.io/blob/05382173690ec9cec31c343a4468da4645cd10a3/public/traces/flash-attention-3-fwd-sm90-bf16-hdim128-b1s512h4.json) · [随附上游许可](upstream/LICENSE)

样本使用 `anchor`，上游已把每个 SM 的计数锚定到可比较的纳秒时间轴。RKF 的 4060 PTX 探针保存每行两次 `%clock64` 读数的周期差，原始起止点已经丢失，无法据此恢复这类时间轴。[RKF 探针写回位置](https://github.com/BTXeplore/recursive-kernel-finder/blob/7d98f83f3de0528ea59f2a377eebf22acc19bbd5/outputs/KernelFinder/instruction_lab/ptx.py#L351-L356) · [4060 记录](https://github.com/BTXeplore/recursive-kernel-finder/blob/7d98f83f3de0528ea59f2a377eebf22acc19bbd5/outputs/KernelFinder/instruction_lab/evidence-4060/report.json#L2608-L2614) · [Xtrace 论文](https://arxiv.org/abs/2609.28769) · [上游时钟说明](https://github.com/G-Watch/G-Watch.github.io/blob/05382173690ec9cec31c343a4468da4645cd10a3/content/en/docs/xtrace/supported-dsls/sass.md#L84-L88)
