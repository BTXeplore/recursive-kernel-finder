"""Public request schemas. The Python dispatcher, MCP and CLI use this same catalog."""


def tool(name, description, required, **fields):
    return dict(name="rkf_" + name, description=description,
                inputSchema=dict(type="object", required=required, properties=fields,
                                 additionalProperties=False),
                annotations=dict(readOnlyHint=True, destructiveHint=False,
                                 idempotentHint=True, openWorldHint=False))


def catalog():
    text = {"type": "string"}
    number = {"type": "integer"}
    flag = {"type": "boolean"}
    record = {"type": "object"}
    strings = {"type": "array", "items": text}
    scalar = {"type": ["integer", "string"]}
    recipe = dict(type="object", required=["axes", "inputs", "equations", "outputs"],
                  properties=dict(axes=record, inputs=record, equations={"type": "array"}, outputs=strings),
                  additionalProperties=False)
    precision = {"type": "object", "properties": {
        "mode": {"type": "string", "enum": ["bit_exact", "atol_rtol"]},
        "atol": {"type": "number"}, "observed_upd_max_abs": {"type": "number"},
        "observed_out_max_abs": {"type": "number"}}}
    graph = {"type": "object", "properties": {
        key: {"type": "array"} for key in ("steps", "inputs", "outputs", "stages")}}
    contraction = dict(type="object", required=["name", "m", "n", "k"], additionalProperties=False,
                       properties=dict(name=text, m=number, n=number, k=number, bits_c=number,
                                       hessian_a=number, hessian_b=number))
    def array(item):
        return dict(type="array", items=item)

    def fields(required, **properties):
        return dict(type="object", required=required, properties=properties, additionalProperties=False)

    work = fields(["tokens", "steps", "elapsed_us", "drafts", "accepted"],
                  tokens=number, steps=number, elapsed_us=number, drafts=number, accepted=number)
    scenario = fields(["saving_us", "length_ratio", "residual_ratio"],
                      saving_us=array(scalar), length_ratio=array(scalar), residual_ratio=array(scalar))
    request_cost = fields(["tokens", "wall_ns", "first_ns"], tokens=array(number),
                          wall_ns=number, first_ns=number)
    paired_cost = fields(["order", "plain", "guided"], order={"type": "string", "enum": ["AB", "BA"]},
                         plain=request_cost, guided=request_cost)
    op = fields(["id", "kind", "uses", "ns", "inputs"], id=text, uses=strings, ns=number,
                kind=dict(type="string", enum=["compute", "communication", "host"]),
                per_active_ns=number, error_units=number, after=strings,
                inputs=dict(type="object", additionalProperties=number,
                            description="Source id or @state to nonnegative integer error gain"))
    arm = fields(["operators", "policy", "chunks"], operators=array(op), chunks=array(array(number)),
                 output_sha256=strings, policy=dict(type="string", enum=["fifo", "longest", "packed"]))
    contract = fields(["ideal_sha256", "budget_units", "margin_units"],
                      ideal_sha256=text, budget_units=number,
                      margin_units=dict(type=["integer", "array"], items=array(number)))
    route = fields(["reference_bits", "candidate_bits", "reference_ids", "candidate_ids",
                    "owners", "source"], reference_bits=array(number), candidate_bits=array(number),
                   reference_ids=array(number), candidate_ids=array(number), owners=array(number),
                   source=number)
    scenario = fields(["id", "fixed_ns"], id=text, fixed_ns=array(number), route=route)
    probe = fields(["id", "checks", "pairs_ns"], id=text, pairs_ns=array(array(number)),
                   checks=fields(["y", "h", "inputs", "replay"], y=flag, h=flag, inputs=flag, replay=flag))
    choice = fields(["id", "cost", "bind"], id=text, cost=number, bind=record, use=record,
                    interval=array(number))
    consumer = fields(["id", "rows"], id=text, rows=array(choice))
    return [
        tool("guide", "Start here. List RKF capabilities or look up a topic in English or Chinese. "
             "An exact topic returns entry points, example arguments, evidence limits and tests.",
             [], query=text),
        tool("demo", "Run a fixed offline example by topic id from rkf_guide. No device needed. "
             "The rewrite example requires NumPy. Example timings do not authorize dispatch.",
             ["topic"], topic=text),
        tool("derive", "Find named-axis dependencies, all live outputs and logical traffic across cuts. "
             "Supply axes, inputs, ordered [name, expression] equations and outputs in recipe.",
             ["recipe"], recipe=recipe, order={"type": "string", "enum": ["source", "dependency"]}),
        tool("check_contract", "Check SSA live values, preserved outputs, closed seams, numerical errors "
             "and hardware limits. Inspect unchecked fields even on a pass.",
             ["target"], target=text, ssa_graph=graph, closed_seams=strings, fused_seams=strings,
             precision=precision, fast_mem_bytes=number, batch_m=number, op_tags=strings,
             disasm_witness=record),
        tool("compare_factors", "Compare certified 2x2 matrix product decompositions by weighted "
             "multiply/add counts in the requested domain. The result is an operation model.",
             ["domain", "mul_weight", "add_weight"], domain={"type": "string", "enum": ["Z", "F2"]},
             mul_weight=number, add_weight=number),
        tool("shared_price", "Count exact rational products for one coefficient pair shared across blocks. "
             "Each extra lists one [A0,A1,B0,B1] per block. Optional factors for <=12 blocks. No dispatch.",
             ["blocks", "outputs"], blocks=number, outputs=array(array(array(number))),
             action=dict(type="string", enum=["rotation", "golden"]), construct=flag),
        tool("price_0731", "Attach an exact pre-round restricted product count to a verified bridge edge. "
             "Bridge 0..84. Specify paired sums (groups) or arbitrary shared_price outputs (width <=64). "
             "Use width >=2*groups for stochastic. The graph does not imply these inputs are reachable.",
             [], bridge=number, width=number, groups=number, outputs=array(array(array(number))),
             contract=dict(type="string", enum=["stochastic", "free"])),
        tool("block_price", "Count products for L independent I,J core blocks and shared block-diagonal "
             "extras. One output per row, an integer [X,Y] pair per block. Omit bits for rational "
             "rank or specify word bits. Optional positive shift can leave a gap. For word inputs, "
             "construct=true gives factors and readouts. For pure words, details=true lists all "
             "pair conflicts. No dispatch claim.",
             ["outputs"], outputs=array(array(array(number))), bits=number, shift=number,
             construct=dict(type="boolean"), details=dict(type="boolean")),
        tool("plan_readout", "Infer two observable sums of bilinear products from four [depth,row] inputs. "
             "Minimize product count for Z or uint32. Optionally return PTX, CUDA, Ascend C or Lean. "
             "No compilation, execution, or latency promise.",
             ["recipe", "domain"], recipe=recipe, domain={"type": "string", "enum": ["Z", "uint32"]},
             target={"type": "string", "enum": ["nvidia_sm89", "ascend_910b1"],
                     "description": "Look up past measurements of this source and packed shape."},
             emit={"type": "string", "enum": ["none", "ptx", "cuda", "ascend", "lean"]}),
        tool("spectral_plan", "Synthesize exact linear readers of batched XOR convolution. "
             "Supply signed integer reader rows, each of equal power-of-two length. "
             "Return the signed quotient, rank over Q, guard bits and SM89 schedules. "
             "Pass one returned schedule key to emit its CUDA code. Optional power affects only "
             "the tensor_power product bounds, returned as decimal strings. Code and timing stay at power 1.",
             ["domain", "readers"], domain={"type": "string", "enum": ["uint32"]},
             readers={"type": "array", "minItems": 1, "maxItems": 32, "items": {
                 "type": "array", "minItems": 1, "maxItems": 256,
                 "items": dict(number, minimum=-127, maximum=127)}},
             power=dict(number, minimum=1, maximum=64, default=1), schedule=text),
        tool("plan_precision", "Minimize modeled traffic for up to four independent contractions "
             "under integer Hessian proxy budgets. Numerical error and latency still need measurement.",
             ["target", "operators", "budgets"], target=text,
             operators={"type": "array", "items": contraction}, budgets={"type": "array", "items": number},
             dtype_a=strings, dtype_b=strings),
        tool("choose_handoff", "Compare collective SUM and local-consumer placements from supplied "
             "nanoseconds. Explain exclusions for layout, row invariance, reduction and replica agreement.",
             ["layout", "costs_ns", "row_invariant", "equivalent_reduction"],
             layout={"type": "string", "enum": ["owned", "replicated"]}, costs_ns=record,
             row_invariant=flag, equivalent_reduction={"type": ["boolean", "object"],
                 "description": "Attestation or integer bounds from AffineMixBudget."},
             replica_agreement=flag, repeatable_plans=strings),
        tool("check_invariant", "Can bounded element corrections repair a linear invariant? "
             "Use integer or exact decimal strings. A non-refutation does not prove feasibility.",
             ["residual_lower", "tolerance", "weights", "radii"], residual_lower=scalar, tolerance=scalar,
             weights={"type": "array", "items": scalar}, radii={"type": "array", "items": scalar}),
        tool("reduce_disassembly", "Parse literal nvdisasm SM89 or llvm-objdump AI Core text for one symbol. "
             "Return static counts, unavailable fields and heuristic estimates. Never pass a file path.",
             ["target", "entry", "assembly"], target={"type": "string", "enum": ["nvidia_sm89", "ascend_910b1"]},
             entry=text, assembly=text, cta_threads=number, fast_bytes=number),
        tool("calibrate_hw", "Compare declared hardware geometry, memory and throughput with supplied "
             "probe fields. Reject missing or conflicting topology evidence.",
             ["target", "observed_probe"], target=text, observed_probe=record, declared_spec=record),
        tool("witnesses", "Query hardware constraints and observations for a named target.",
             ["target"], target=text, fast_mem_bytes=number, batch_m=number, op_tags=strings),
        tool("search_regime", "Compare independent screening and confirmation seeds by batch size M. "
             "Keep graph and eager observations separate for small decode shapes.",
             ["records_by_m"], records_by_m=record,
             execution_mode={"type": "string", "enum": ["graph", "eager", "mixed"]},
             decode_graph_threshold_m={"type": "integer", "default": 64}),
        tool("replay_evidence", "Replay kernel studies, DeepSeek hot32 runs, a reversal, rematch or output traces. "
             "Check the exact scope before reusing an observation.",
             ["study"], study={"type": "string", "enum": ["word_sm89", "word_910b1", "deepseek_910b1", "spectral_sm89", "hot32_reversal", "hot32_global_reversal", "hot32_graph_rematch", "hot32_rematch", "hot32_slots", "hot32_delivery", "hot32_tail_envelope", "queue_0731", "service_0731", "flash_1214", "rematch_1214", "decode_1214", "joint_1214", "auto_1214"]}),
        tool("search_hardware", "Search 40 mHC4/5120 implementations. Rank paired nanosecond "
             "measurements only in the requested scope. Unmeasured probes have no speed claim.",
             ["rows", "device", "build", "workload", "boundary", "mode"],
             rows=number, device=text, build=text, workload=text, cores=number, limit=number, reserve=number,
             boundary=dict(type="string", enum=["bridge", "consumers", "service"]),
             mode=dict(type="string", enum=["graph", "eager"]), observations=array(probe)),
        tool("solve_waves", "Exact zeros and nonpositive tail for [weight,slope,offset,divisor] "
             "ceiling sums over integers. Not a timing prediction.", ["terms"],
             terms=array(array(number)), lower=number, budget=number),
        tool("audit_route", "Compare post-bias FP32 words, top-k selection and peer fanout. "
             "Strict margin certifies set membership only.", route["required"], **route["properties"]),
        tool("project_delivery", "Rows [count, isolated A, isolated B, outer A] in ns. "
             "Supply aggregate signed error endpoints for a conditional speedup range. "
             "No bound means unknown. Fixed serial outer windows only.",
             ["rows"], rows=array(array(number)), interaction_ns=array(number)),
        tool("explain_consumers", "Four matched [A,B] times in ns for bridge, +mixer, +routing, "
             "+both. Split the interaction equally between readers. Descriptive only.",
             ["cells"], cells=array(array(number))),
        tool("attribute_joint", "Compare two bridges. Each row is [eager, graph, graph with fused tail] "
             "in ns over the same call count. Split local savings across three measured paths.",
             ["plain", "guided"], plain=array(number), guided=array(number), calls=number),
        tool("global_compatibility", "Join finite consumer tables under shared string bindings and "
             "integer budgets. Minimize summed nonnegative row costs. Each row has id, cost, bind "
             "(key to value), optional use (budget to quantity) and optional interval [low, high]. "
             "Nontrivial independent row intervals test worst regret of the selected plan. "
             "Returns a witness, conflict, or explicit search limit. No speed or dispatch authority.",
             ["consumers", "capacities"], consumers=array(consumer), capacities=record),
        tool("discover_boundaries", "Enumerate every connected convex region by live consumer. Nodes "
             "are numbered topologically. Optional costs in region order give an exact additive optimum. "
             "Use null to disable an implementation. Up to 16 selectable and 18 total live nodes for pricing.",
             ["deps", "outputs", "barriers"], deps=array(array(number)), outputs=array(number),
             barriers=array(number), costs=array({"type": ["integer", "null"]})),
        tool("check_joint_schedule", "Validate a 1214 FFN interleaving. Preserve col then 19 row/col "
             "pairs and scores, topK, weights. Pure operations only, no device equivalence claim.",
             ["events"], events=array({"type": "string", "enum": ["row", "col", "scores", "topK", "weights"]})),
        tool("grade_decode", "Check 12 order-balanced request pairs for throughput and sensitivity. "
             "Require matching tokens and input evidence flags. Finite sample only.",
             ["pairs", "evidence"], pairs=array(paired_cost),
             evidence=fields(["precheck", "postcheck", "sealed", "synchronized"],
                             precheck=flag, postcheck=flag, sealed=flag, synchronized=flag)),
        tool("forecast_variants", "Replay each pair of fixed compute costs in the dynamic service model. "
             "Optional per-peer communication cost and observed route. Finite scenarios only.",
             ["service", "operator", "scenarios"], operator=text, service=record,
             scenarios=array(scenario), network=fields(["operator", "per_peer_ns"],
                                                        operator=text, per_peer_ns=number)),
        tool("model_service", "Simulate synchronous service in ns with resource and data edges. "
             "Give positive token increments per request for each arm. Timing sensitivity holds "
             "only certified prefixes fixed. Conditional on the supplied costs, ideal and error bounds. "
             "No hardware prediction or permission to dispatch. See the service demo.",
             ["requests", "width", "reference", "candidate"], width=number, reference=arm, candidate=arm,
             requests=array(fields(["tokens"], tokens=number, arrival_ns=number)),
             contract=contract, emission_cap=number),
        tool("forecast_reversal", "Freeze joint hot32 wall, acceptance and delivery scenarios. "
             "Provide historical pairs or explicit boxes. Repeat with candidate and frozen_sha256 to audit. "
             "Conditional projections only. No dispatch.", ["baseline"], baseline=work, scenarios=array(scenario),
             history=array(fields(["baseline", "candidate"], baseline=work, candidate=work)),
             candidate=work, frozen_sha256=text),
        tool("forecast_e2e", "Bound throughput under explicit joint DSpark7 scenarios. "
             "Use [low, high] pairs in each scenario. Positive saving_us reduces wall per step. "
             "Residual means delivered tokens per step divided by accept length. Optional "
             "candidate_step_us gives strict step ceilings at the assumed wall cost. Advisory only.",
             ["baseline"], candidate_step_us={"type": ["number", "string"]},
             baseline=dict(type="object", additionalProperties=False,
                 required=["tokens", "steps", "elapsed_us", "drafts", "accepted"],
                 properties=dict(tokens=number, steps=number, elapsed_us=number, drafts=number, accepted=number)),
             scenarios=dict(type="array", items=dict(type="object", additionalProperties=False,
                 required=["saving_us", "length_ratio", "residual_ratio"],
                 properties={k: {"type": "array", "items": {"type": ["number", "string"]}}
                             for k in ("saving_us", "length_ratio", "residual_ratio")}))),
        tool("tail_envelope", "Exact candidate minus reference cost bounds in ns. Closed tail only. "
             "Every unfinished request delivers 1..max_chunk each step. Give one cost per active width 1..N. "
             "Use shared_steps only if both arms preserve each request's step count. No device guarantee.",
             ["remaining", "max_chunk", "reference_ns", "candidate_ns"], remaining=array(number),
             max_chunk=number, reference_ns=array(number), candidate_ns=array(number),
             coupling=dict(type="string", enum=["independent", "shared_steps"]), setup_delta_ns=number),
        tool("predict_tail", "Predict output iterations left once every request has emitted. "
             "Send [tokens so far, positive delivery count] for every request in a closed cohort. "
             "Optional last 128 intervals in ns between two decode-only outputs. "
             "Adaptive estimate assumes first delivery has one token. No unconditional deadline.",
             ["observed_steps", "requests"], observed_steps=number,
             requests={"type": "array", "items": {"type": "array", "items": number}},
             capacity=number, target_tokens=number, max_chunk=number,
             decode_intervals_ns={"type": "array", "items": number}),
        tool("plan_queue", "Plan up to 512 known integer job lengths on 1-4096 lanes (default 12). "
             "All available from the start. Returns checked static placement and a "
             "longest-first queue for dynamic refill. No automatic selection. "
             "Token budgets are not service times. Never dispatches or predicts speed.",
             ["demand"], demand={"type": "array", "items": number}, width=number),
        tool("audit_e2e", "Check supplied full-model comparisons for baseline, JIT, repeated rounds, "
             "speculative decoding, logits parity, self-noise and memory limits.",
             ["baseline_label", "arm_a", "arm_b"], baseline_label=text, arm_a=record, arm_b=record,
             self_noise_baseline=record, hbm_cap_mib={"type": "integer", "default": 65536}),
    ]


MCP_TOOL_MANIFEST = dict(server_name="rkf-cerebellum", version="2.5.0",
                         description="Local RKF compiler checks, synthesis and measurement replay.",
                         tools=catalog())
