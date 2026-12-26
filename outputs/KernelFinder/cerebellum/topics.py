"""Public tasks, implementation boundaries and reproducible starting points for RKF.

Paths in references start at the repository. Python entry points are relative to
outputs/KernelFinder. A package in members covers its descendants. Membership is
for navigation only, independent of the Core/Lab review in architecture.py.
"""
from dataclasses import dataclass

K = "outputs/KernelFinder/"
L = K + "instruction_lab/"
A = K + "ascend/"


@dataclass(frozen=True)
class Topic:
    key: str
    title: str
    keywords: str
    scope: str
    entries: tuple[str, ...]
    references: tuple[str, ...]
    tests: tuple[str, ...]
    tools: tuple[str, ...] = ()
    example: tuple[str, dict | str] | None = None
    members: tuple[str, ...] = ()


def lab(names):
    return tuple("instruction_lab." + name for name in names.split())


TOPICS = (
    Topic("dependencies", "从公式推导依赖和切分边界",
          "依赖 切分 dependency graph formula SSA DAG liveness residual aliases outputs 活跃值 残差 多输出 别名 读者 归约",
          "按命名轴计算逻辑读写量。保留所有可观察输出，切分检查假设纯 SSA 和有序执行。",
          ("formula:derive", "cut_contract:verify_interfaces", "ascend.dag:ports"),
          ("docs/row-validation.md", K+"norm_formula.json"),
          ("test_formula", "test_cut_contract"),
          ("rkf_derive", "rkf_check_contract"),
          ("rkf_derive", {"recipe": {"axes": {"row": 4}, "inputs": {"x": ["row"], "skip": ["row"]},
              "equations": [["r", "x + skip"], ["y", "r * r"]], "outputs": ["r", "y"]}})),

    Topic("tensor", "核验张量分解和乘法计数",
          "张量 AlphaTensor GEMM spectrum asymptotic bilinear tensor powers XOR Z F2 rank 渐近谱 渐进谱 双线性 张量幂 数论",
          "按运算域逐项核对系数。2×2 分解、张量幂构造与渐近谱结论各有适用范围，不能推出 FP32 等价或设备加速。",
          ("instruction_lab.tensor_factors:choose", "instruction_lab.consumer.xor_power:count_table"),
          (L+"ALPHATENSOR-4060.md", L+"consumer/MATH.md", L+"MATH-SEARCH-AUDIT.md", L+"lean/TensorFactorSpec.lean"),
          ("instruction_lab.test_tensor_factors", "instruction_lab.test_gemm"),
          ("rkf_compare_factors",),
          ("rkf_compare_factors", {"domain": "Z", "mul_weight": 20, "add_weight": 1}),
          lab("gemm_candidates gemm_certificates gemm_cuda gemm_evidence gemm_program gemm_benchmark")),

    Topic("spectrum", "由线性消费者合成 XOR 卷积和线程调度",
          "Walsh Hadamard Smith quotient bit guard projection spectral shuffle 张量幂 不变因子 保护位 商空间 频谱 卷积 调度反馈",
          "有理双线性秩、加宽移位和张量幂乘积上下界。历史时延只适用于一次任务的 SM89 图回放。失败可改变试验顺序。",
          ("instruction_lab.spectral.algebra:plan", "instruction_lab.spectral.bounds:power_bound",
           "instruction_lab.spectral.cuda:emit",
           "instruction_lab.spectral.policy:learn", "instruction_lab.consumer.guarded:verify_table"),
          (L+"spectral/README.md", L+"spectral/POWERS.md", L+"lean/SpectralLift.lean", L+"consumer/evidence/guarded.json"),
          ("instruction_lab.spectral.test_spectral",),
          ("rkf_spectral_plan", "rkf_replay_evidence"), ("rkf_spectral_plan", "instruction_lab/spectral/high.json"),
          lab("spectral")),

    Topic("rewrite", "从消费者反推公式和发现变换规则",
          "共同表示 秩一 重叠 纯字 consumers synthesis egraph saturation lift GPU CUDA uint32 readout 重写 模环 并行搜索 数论",
          "四输入两读出的限定语法有独立系数核验。切换运算域要重证，局部重写的最优性只覆盖实际遍历范围。",
          ("instruction_lab.consumer.readout:plan", "instruction_lab.consumer.synthesis:compile_bank",
           "instruction_lab.consumer.block_price:price", "instruction_lab.egraph_rewriter:verify_trace"),
          (L+"consumer/README.md", L+"consumer/MATH.md", L+"consumer/BLOCKS.md", L+"lean/ConsumerWord.lean"),
          ("instruction_lab.consumer.test_readout", "instruction_lab.consumer.test_lab",
           "instruction_lab.consumer.test_block_price"),
          ("rkf_plan_readout", "rkf_block_price"), ("rkf_plan_readout", "cerebellum/examples/word.json"),
          lab("consumer egraph_rewriter ground_egraph")),

    Topic("precision", "分配混合精度预算和检查误差",
          "精度 precision quantization Hessian FP4 FP8 BF16 FP32 rounding tolerance invariant 量化 舍入 数值 反例",
          "有限分块网格上最小化搬运量。Hessian 代理值、舍入上界和实测误差要分开报告。",
          ("instruction_lab.precision_search:plan_precision", "instruction_lab.fp32_error:certificate",
           "instruction_lab.consumer.pencil:linear_conflict"),
          (L+"README.md#按误差预算搜索混合精度", L+"FP32-ERROR-4060.md", L+"examples/mixed_precision.json", L+"lean/PrecisionProjection.lean"),
          ("instruction_lab.test_precision_search", "instruction_lab.test_fp32"),
          ("rkf_plan_precision", "rkf_check_invariant"),
          ("rkf_plan_precision", {"target": "nvidia_sm89", "budgets": [0, 20],
              "operators": [{"name": "a", "m": 193, "n": 65, "k": 129, "hessian_a": 17, "hessian_b": 1}]}),
          lab("fp32_benchmark fp32_evidence fp32_probes fp4_e2m1 joint_planner")),

    Topic("communication", "选择集合通信和跨卡布局",
          "collective collectives allreduce reduce_scatter allgather NCCL HCCL Gloo NoC layout TP SP topology 通讯 通信 并行 网络 布局",
          "用同一布局和形状的调用方计时比较 SUM 交接。行不变、归约等价和副本一致性是独立条件。拓扑估计需要另行实测。",
          ("instruction_lab.collective_handoff:assess_handoff", "instruction_lab.layout_search:search",
           "instruction_lab.spatial_noc_router:optimize_multichip_comm"),
          (L+"LAYOUT-BOUNDARY.md", L+"MATH-SEARCH-AUDIT.md", L+"lean/TokenHandoff.lean", "docs/distributed-prefix.md"),
          ("instruction_lab.test_collective_handoff", "instruction_lab.test_layout_search"),
          ("rkf_choose_handoff",),
          ("rkf_choose_handoff", {"layout": "owned", "row_invariant": True, "equivalent_reduction": False,
              "costs_ns": {"allreduce_full_slice": 100, "allreduce_slice_local": 80, "scatter_local": 40}}),
          lab("foundry_layout layout_ablation g42_stage2_fused_triton")),

    Topic("search", "搜索融合、分块和流水线调度",
          "scheduling tiling partition fusion Pareto A* suffix frontier Bellman Benders treewidth seven axis maxplus tile 数论 七轴 后缀 树宽 粒度 动态规划",
          "先固定候选空间、资源上界和代价函数。有限搜索、启发式排序和整机最优是三种不同的结论。",
          ("instruction_lab.planner:plan", "instruction_lab.suffix_frontier:SuffixFrontier",
           "instruction_lab.seven_axis:solve", "instruction_lab.maxplus_scheduler:solve_maxplus_contraction"),
          ("docs/number-theory-suffix-search.md", L+"SEVEN-AXIS.md", L+"WINDOW-AND-HANDOFF.md"),
          ("test_planner_contracts", "instruction_lab.test_suffix_frontier", "instruction_lab.test_seven_axis"),
          members=lab("combinatorial_solver periodic_dispatch_benchmark run_combinatorial_atlas run_seven_axis "
                      "run_v2_showcase run_v3_v4_grand_atlas seven_axis_cuda seven_axis_reference suffix_study "
                      "summary_search tile_handoff whole_model_benders window_search")),

    Topic("cann", "核对 CANN 图融合和物理接口",
          "Ascend typed SSA admission region budget 降低 物理边界 昇腾 知识库 图优化",
          "固定资料版本、类型、形状和预算。离线可行解还需编译并在目标设备上验证。",
          ("instruction_lab.cann.ir:Graph", "instruction_lab.cann.search:RegionSearch"),
          ("docs/cann-fusion-knowledge.md", "docs/cann-multi-budget.md"),
          ("instruction_lab.cann.test_cann", "instruction_lab.cann.test_budget_search"),
          members=lab("cann")),

    Topic("codegen", "生成 CUDA、PTX 和 Ascend C",
          "emit lowering kernels GPU NPU CANN backend ROCm 加速器 后端 代码生成 昇腾",
          "区分稠密 FP32 行公式、命名轴 Ascend C 和 uint32 读出后端。核对 ABI、目标架构与全部输出。",
          ("formula_cuda:lower", "instruction_lab.ptx:emit_module", "ascend.formula_codegen:generate",
           "ascend.ideals:search", "instruction_lab.consumer.ptx:emit"),
          (A+"FORMULAS.md", L+"README.md", "docs/row-validation.md"),
          ("test_formula_cuda", "ascend.test_formula_codegen", "test_portable_trial"),
          ("rkf_plan_readout",),
          members=("cpu_backend", "norm_add_norm", "pointwise", "regions", "portable_trial", "probe_scalar_cut",
                   "ascend.validate_formula") + lab("driver pipeline reference torch_bridge")),

    Topic("feedback", "读反汇编和硬件反馈",
          "反汇编 硬件反馈 disassembly hardware FlashAttention profiling SASS ELF cubin SM89 AI Core CTA nvdisasm llvm-objdump profiler xtrace 寄存器 指令 屏障 性能",
          "绑定实际入口和对象摘要，区分静态计数、依赖估计和未知值。静态反馈可排序，不能单独决定时延或分派。",
          ("cerebellum.feedback:reduce_disassembly", "instruction_lab.hardware_feedback_v2:extract_sass_dependency_graph",
           "instruction_lab.witness_feedback:WitnessFeedbackStore"),
          (K+"cerebellum/README.md", L+"lean/HardwareGraphWitness.lean", L+"evidence/xtrace-fa3/README.md"),
          ("instruction_lab.test_hardware_feedback_v2", "test_cerebellum_agent", "test_hw_probe"),
          ("rkf_reduce_disassembly", "rkf_calibrate_hw", "rkf_witnesses", "rkf_replay_evidence"),
          ("rkf_replay_evidence", {"study": "word_910b1"}),
          ("hw_probe", "cerebellum.experiment", "cerebellum.witness_db") +
          lab("evidence feedback_portfolio targets xtrace_import")),

    Topic("memory", "共享前缀、Top-k 与 KV 读页",
          "MFlashKV SSD prefix KV paging top-k cache export torch distributed gather 访存 稀疏 多读者 缓存",
          "验证每个读者的顺序、有效长度及稀疏输出。逻辑读页数和实际设备延迟分别测量。",
          ("instruction_lab.mflashkv:compile_plans", "instruction_lab.prefix_graph:discover",
           "instruction_lab.distributed_prefix:DistributedPrefix"),
          ("docs/mflashkv.md", "docs/distributed-prefix.md", L+"mflashkv_read.hpp"),
          ("instruction_lab.test_mflashkv", "instruction_lab.test_prefix_graph"),
          members=lab("foundry_holdout frozen_prefix prefix_bench selection_fixture")),

    Topic("selection", "配对计时、独立复核和回退",
          "dispatch seed holdout baseline graph eager controls latency cache 计时 实测 分派 基线 胜率 RKF2 calibration 校准",
          "固定对照、筛选种子和独立复核输入。保留未胜出的记录，不能把一个 M 的结论插值给其他 M。",
          ("plan_selection:select", "instruction_lab.plan_audit:audit", "cerebellum.primitives:search_regime",
           "rkf2.representation:synthesize", "rkf2.planner:propose", "rkf2.planner:verify", "rkf2.productive:run",
           "rkf2.ordered:adaptive", "rkf2.ordered:fixed"),
          ("docs/row-validation.md", K+"state/generated-cuts-gemma.json", L+"FRONTIER-TRANSFER.md", K+"rkf2/README.md"),
          ("test_plan_selection", "test_selection", "rkf2.test_planner", "rkf2.test_productive", "rkf2.test_ordered"),
          ("rkf_search_regime", "rkf_replay_evidence"),
          ("rkf_replay_evidence", {"study": "word_sm89"}),
          ("cache_audit", "ascend.replay", "ascend.verified_search", "rkf2") + lab("search_loop study")),

    Topic("variants", "硬件实现搜索、分块切换与路由证书",
          "Skolem 1214 910C hardware variants 波次 递推 重根 零点 TopK 路由 并列 mHC rsqrt 实现搜索",
          "枚举四流 5120 宽实现。证明整数调度规则，重放真实正反例。样本排序不自动替换内核。",
          ("service_model.variants:search", "service_model.launch:solve", "service_model.routing:compare",
           "service_model.flash1214:replay", "service_model.rematch:replay", "service_model.counterfactual:forecast"),
          (K+"service_model/VARIANTS.md", L+"lean/WaveLaw.lean", L+"lean/RouteLaw.lean"),
          ("service_model.test_variants",),
          ("rkf_search_hardware", "rkf_solve_waves", "rkf_audit_route",
           "rkf_forecast_variants", "rkf_replay_evidence"),
          ("rkf_search_hardware", {"rows": 345, "device": "Ascend910_9382", "build": "sample",
                                   "workload": "mhc4", "boundary": "consumers", "mode": "graph"})),

    Topic("boundaries", "从消费者自动发现联合融合边界",
          "boundaries discovery 自动发现 联合融合边界 边界搜索 消费者 全局相容性 共享表示 compatibility 反推 收缩 凸集 动态规划 Bellman 专家 图捕获 1214",
          "从可观察值反向找活跃节点，枚举可安全收缩的连通区域。按共享决策与容量检查各消费者能否共用一套实现。加性成本与真实吞吐分别报告。",
          ("service_model.discover:discover", "service_model.cover:optimize",
           "service_model.compatibility:solve",
           "ascend.auto1214.layer:select", "ascend.auto1214.audit:replay", "ascend.auto1214.executor:Plan"),
          (A+"auto1214/README.md", L+"lean/BoundaryDiscovery.lean", K+"service_model/COMPATIBILITY.md"),
          ("service_model.test_discover", "service_model.test_cover", "service_model.test_compatibility", "ascend.auto1214.test_audit", "ascend.auto1214.test_executor"),
          ("rkf_discover_boundaries", "rkf_global_compatibility", "rkf_replay_evidence"),
          ("rkf_discover_boundaries", {"deps": [[], [0], [0], [1, 2]], "outputs": [3], "barriers": [0]}),
          members=("ascend.auto1214",)),

    Topic("joint", "融合 1214 FFN 混合、归一化与专家路由",
          "joint 1214 Sinkhorn TopK FFN 多消费者 联合融合 零符号 两臂对照 NPU 图捕获",
          "保持归一化与路由各自的顺序。独立核对七项输出，分开评估端到端收益和同图差异。",
          ("service_model.joint1214:attribute_joint", "service_model.joint1214:validate_schedule", "service_model.joint1214:replay",
           "ascend.joint1214.joint:JointFFN", "ascend.joint1214.sink:sink"),
          (A+"joint1214/README.md", L+"lean/JointConsumers.lean"),
          ("service_model.test_joint1214", "ascend.joint1214.test_capture"),
          ("rkf_check_joint_schedule", "rkf_attribute_joint", "rkf_replay_evidence", "rkf_grade_decode"),
          ("rkf_check_joint_schedule", {"events": ["col", "scores"]+["row", "col"]*19+["topK", "weights"]}),
          members=("ascend.joint1214",)),

    Topic("exposure", "从单桥到多词元请求的收益与反例",
          "exposure 1214 consumers decoder throughput 交互项 消费者 收益预测 自回归 多词元 吞吐 稳定性",
          "先固定调用次数、消费者和计时边界。给出盈亏临界值，再独立核验完整请求的配对证据。",
          ("service_model.exposure:project", "service_model.exposure:explain",
           "service_model.paired:grade", "service_model.decode1214:replay"),
          (K+"service_model/EXPOSURE.md", L+"lean/Exposure.lean"),
          ("service_model.test_exposure",),
          ("rkf_project_delivery", "rkf_explain_consumers", "rkf_grade_decode", "rkf_replay_evidence"),
          ("rkf_project_delivery", {"rows": [[1, 1488400, 1491780, 18861540]],
                                    "interaction_ns": [-277980, 277980]})),

    Topic("service", "联立算子代价、请求交付、动态调度、通信重叠与数值变化",
          "service Little Simpson max-plus 统一模型 通信重叠 动态调度 数值变化 算子代价 请求交付 辛普森",
          "核验固定资源顺序和离散决策界。缺界时仅给时长情景。归档时钟不能反推设备耗时。",
          ("service_model.model:evaluate", "service_model.graph:verify_trace",
           "service_model.numerics:guard", "service_model.sensitivity:envelope",
           "service_model.occupancy:occupancy", "service_model.archive:replay"),
          (K+"service_model/README.md", K+"service_model/REPORT.md", L+"lean/ServiceModel.lean",
           L+"lean/Hot32Delivery.lean"),
          ("service_model.test_model", "service_model.test_archive"),
          ("rkf_model_service", "rkf_forecast_variants", "rkf_replay_evidence"),
          ("rkf_model_service", "service_model/example.json"), members=("service_model",)),

    Topic("delivery", "定位输出迭代差异和请求收尾成本",
          "delivery occupancy queue cohort tail envelope 同时到达 剪枝 上下界 DSpark 交付 空位 尾段 剩余迭代 收尾 122步 排程 分组 负载均衡",
          "仅用已交付前缀预测封闭请求集。区分首词、草稿验证和设备执行。离线重排不能证明实测节省。",
          ("ascend.p03.delivery.envelope:envelope", "ascend.p03.delivery.envelope_study:replay",
           "ascend.p03.delivery.model:predict_tail", "ascend.p03.delivery.trace:account",
           "ascend.p03.delivery.study:history", "ascend.p03.delivery.study:review",
           "ascend.p03.delivery.shadow:plan_queue", "ascend.p03.delivery.queue_review:review"),
          (A+"p03/delivery/README.md", A+"p03/delivery/REPORT.md", A+"p03/delivery/QUEUE.md",
           A+"p03/delivery/ENVELOPE.md", L+"lean/TailEnvelope.lean", L+"lean/Delivery.lean"),
          ("ascend.p03.delivery.test_delivery", "ascend.p03.delivery.test_queue",
           "ascend.p03.delivery.test_envelope", "service_model.test_simultaneous"),
          ("rkf_predict_tail", "rkf_plan_queue", "rkf_tail_envelope", "rkf_replay_evidence"),
          ("rkf_predict_tail", {"observed_steps": 190, "requests": [[1024, 145], [800, 190], [1, 1]],
                                "capacity": 3, "decode_intervals_ns": [53000000, 55000000, 54000000]})),

    Topic("shared_post", "从真实 mHC 端口核验共享系数的精确表示",
          "shared coefficient representation post graph mHC 0731 消费者 共同表示 双线性 共享系数 端口图",
          "核验槽 0 后继和舍入前单个受限问题。禁止按站点相加或从乘积数推断浮点等价及吞吐。",
          ("ascend.p03.representation.rematch:replay", "ascend.p03.representation.ports:describe", "ascend.p03.representation.post:price_0731",
           "instruction_lab.consumer.shared_price:price"),
          (L+"consumer/SHARED.md", L+"lean/SharedPost.lean", A+"p03/representation/POST.md"),
          ("ascend.p03.representation.test_ports", "ascend.p03.representation.test_post",
           "instruction_lab.consumer.test_shared_price"),
          ("rkf_price_0731", "rkf_shared_price", "rkf_replay_evidence"), ("rkf_price_0731", {"bridge": 84, "groups": 1}),
          ("ascend.p03.representation",)),

    Topic("forecast", "预测整机收益与复查局部提速反例",
          "forecast throughput prediction DSpark7 预测 收益 反例 接受长度 消费者邻域 端到端收益预测",
          "联合情景给出有条件的精确界。设备代理与连发结果不能替代实测。缺证时不做选择。",
          ("ascend.p03.forecast.model:forecast_e2e", "ascend.p03.forecast.study:counterexample",
           "ascend.p03.forecast.graph:extract", "ascend.p03.forecast.predict:seal",
           "ascend.p03.forecast.review:review", "ascend.p03.forecast.reversal:forecast_reversal"),
          (A+"p03/forecast/README.md", A+"p03/forecast/REVERSE.md", L+"lean/Hot32Delivery.lean"),
          ("ascend.p03.forecast.test_forecast", "ascend.p03.forecast.test_reversal",
           "ascend.p03.forecast.test_lattice"),
          ("rkf_forecast_e2e", "rkf_forecast_reversal", "rkf_replay_evidence"),
          ("rkf_replay_evidence", {"study": "hot32_global_reversal"})),

    Topic("models", "接入模型和审计端到端收益",
          "end-to-end DeepSeek V4 Flash mHC 910B1 910C Gemma GLM TALA llama.cpp DSpark vLLM hot32 ABBA E2E 大模型 整机 吞吐",
          "按协议分开检查图回放、接受长度、数值、显存和吞吐。历史整机结果不外推到新版本。",
          ("ascend.p03.abba.model:report", "instruction_lab.gemma_engine.audit:audit",
           "ascend.rmsnorm_dispatch:prepare_forward_oot"),
          (A+"p03/abba/README.md", L+"gemma_engine/README.md", A+"README.md", A+"gemma_row/README.md", "docs/results.md"),
          ("ascend.p03.abba.test_study", "instruction_lab.gemma_engine.test_audit", "ascend.test_replay"),
          ("rkf_audit_e2e", "rkf_replay_evidence"),
          ("rkf_replay_evidence", {"study": "deepseek_910b1"}),
          ("engine_probe", "ascend.p03", "ascend.g42_mhc", "ascend.gemma_row", "ascend.fetch_gamma") +
          lab("deepinfer_megakernel eval_harness gemma_engine looped_gemma_tala")),

    Topic("experiments", "恢复实验和复查搜索记录",
          "scout SQLite next resume CPU offline campaign catapult atlas dashboard 续跑 侦察 中断 预算 可视化 实验",
          "一个状态库只属于一个研究。先核对程序指纹、测量范围和剩余预算，再续跑。",
          ("finder:snapshot", "instruction_lab.scout:status", "instruction_lab.scout_evidence:verify"),
          ("docs/research-loop.md", K+"README.md", K+"kernel-atlas.html", L+"evidence/offline-20261207/FINAL.md"),
          ("instruction_lab.test_scout", "instruction_lab.test_carrier_catapult"),
          members=("atlas_evidence", "atlas-source") +
          lab("build_dashboard carrier_catapult npu_scout_runner offline_campaign offline_report offline_worker review_round")),

    Topic("proof", "追溯数学证明、证书与反例",
          "Lean formal proof counterexample verifier certificate witness 数学 完备性 正确性 不变量",
          "限定语法、算术域和假设。生成证书后需要独立检查。线性不相容可以反证，通过必要条件仍不证明可行。",
          ("instruction_lab.lean_export:check_lean", "instruction_lab.pipeline_certificates:check_certificates"),
          ("docs/acceptance.md", "formal/current/RecursiveFuser.lean", L+"MATH-SEARCH-AUDIT.md", L+"lean/ConsumerBound.lean"),
          ("instruction_lab.consumer.test_lab", "instruction_lab.test_periodic_dispatch"),
          ("rkf_check_invariant",),
          ("rkf_check_invariant", "instruction_lab/consumer/examples/marginal.json"),
          lab("suffix_certificates")),

    Topic("ai", "从 AI、Python 和 CLI 调用 RKF",
          "agent MCP cerebellum Codex tools architecture registry Core Lab 小脑 模块 接口 入门 维护",
          "只读工具接受结构化输入和固定归档。运行外部工具、读取任意路径及启动设备实验留给本地命令。",
          ("cerebellum.agent:invoke", "cerebellum.server:serve", "cerebellum.architecture:architecture_summary"),
          (K+"cerebellum/README.md", K+"cerebellum/CEREBELLUM.md", "CONTRIBUTING.md"),
          ("test_cerebellum", "test_cerebellum_agent", "test_guide"),
          ("rkf_guide", "rkf_demo"), ("rkf_guide", {"query": "feedback"}),
          ("cerebellum",)),
)
