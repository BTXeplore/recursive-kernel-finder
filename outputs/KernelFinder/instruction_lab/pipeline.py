"""Deterministic end-to-end pipeline: math derivation -> Bellman DP -> PTX megakernel -> SASS -> Lean."""
import argparse
from array import array
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys

from formula import order_recipe
from plan_selection import select

from .driver import DevicePtr, GPU
from .evidence import disassemble_detailed, sample_board
from .lean_export import check_lean, specification
from .planner import buffer_shapes, element_count, plan_auto
from .ptx import ALLOWED_BLOCKS, MAX_SLOTS_PER_THREAD, emit_module
from .reference import evaluate, make_inputs
from .targets import ASCEND_910C, NVIDIA_SM89, emit_ascend_handoff_plan, stage_resource_profile


try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure stdlib fallback
    _np = None


GUARD_WORDS = 16
GUARD = array("I", [0x5E3279AC] * GUARD_WORDS)


class GuardedBuffer:
    """Device allocation flanked by 64-byte guard regions (16-byte aligned data pointer)."""

    def __init__(self, gpu, count):
        self.count = count
        self.start = gpu.allocate((count + 2 * GUARD_WORDS) * 4)
        self.data = DevicePtr(self.start.value + GUARD_WORDS * 4)
        self.end = DevicePtr(self.data.value + count * 4)

    def reset_guards(self, gpu):
        gpu.upload(self.start, GUARD)
        gpu.upload(self.end, GUARD)

    def check(self, gpu, name):
        if (gpu.download(self.start, GUARD_WORDS, "I") != GUARD
                or gpu.download(self.end, GUARD_WORDS, "I") != GUARD):
            raise ValueError(f"{name}: guard region around allocation was corrupted")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def choose_default_block(width, vector_io):
    """Pick the smallest power-of-two CTA block that keeps slots/thread <= 16 when possible."""
    for block in ALLOWED_BLOCKS:
        slots = ceil((width // 4) / block) * 4 if vector_io else ceil(width / block)
        if slots <= 16:
            return block
    for block in ALLOWED_BLOCKS:
        slots = ceil((width // 4) / block) * 4 if vector_io else ceil(width / block)
        if slots <= MAX_SLOTS_PER_THREAD:
            return block
    raise ValueError(f"width={width} exceeds max supported slots/thread across {ALLOWED_BLOCKS}")


def verify_plan(gpu, buffers, host, expected, replay_fn, key, seed):
    for buf in buffers.values():
        buf.reset_guards(gpu)
    for name, values in host.items():
        gpu.upload(buffers[name].data, values)
    for name in set(buffers) - set(host):
        gpu.poison(buffers[name].data, buffers[name].count)
    replay_fn()
    gpu.sync()
    errors = {}
    for name, buf in buffers.items():
        buf.check(gpu, name)
        if name in host:
            got_host = gpu.download(buf.data, buf.count)
            if got_host.tobytes() != host[name].tobytes():
                raise ValueError(f"{key}, seed {seed}, {name}: read-only input mutated")
            continue
        if name not in expected:
            continue
        actual = gpu.download(buf.data, buf.count)
        if _np is not None:
            got_arr = _np.frombuffer(actual, dtype=_np.float32).astype(_np.float64)
            want_arr = _np.asarray(expected[name], dtype=_np.float64)
            diff = _np.abs(got_arr - want_arr)
            bad = (~_np.isfinite(diff)) | (diff > 2e-5 + 1e-4 * _np.abs(want_arr))
            if _np.any(bad):
                idx = int(_np.flatnonzero(bad)[0])
                raise ValueError(f"{key}, seed {seed}, {name}[{idx}]: {got_arr[idx]} != {want_arr[idx]}")
            largest = float(_np.max(diff)) if diff.size else 0.0
        else:
            largest = 0.0
            for idx, (got, wanted) in enumerate(zip(actual, expected[name])):
                err = abs(got - wanted)
                if not isfinite(err) or err > 2e-5 + 1e-4 * abs(wanted):
                    raise ValueError(f"{key}, seed {seed}, {name}[{idx}]: {got} != {wanted}")
                if err > largest:
                    largest = err
        errors[name] = largest
    return errors


def build_and_disassemble(gpu, out_dir, ptx_text, stage_names, tools_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    ptx_path = out_dir / "kernels.ptx"
    ptx_path.write_text(ptx_text, encoding="utf-8")
    cubin = gpu.assemble(ptx_path)
    cubin_sha = sha256(cubin.read_bytes()).hexdigest()
    try:
        sass = disassemble_detailed(cubin, tools_dir)
        disasm = {"status": "saved", "cubin_sha256": cubin_sha, "stages": sass}
    except (FileNotFoundError, subprocess.CalledProcessError, OSError) as exc:
        disasm = {"status": "unavailable", "cubin_sha256": cubin_sha, "reason": str(exc)}
    kernels = gpu.load(cubin, stage_names)
    return kernels, disasm


def run_schedule_matrix(gpu, args, recipe, report, shapes, fused_stage, buffers, hosts_by_seed, expected_by_seed):
    """Compare scalar vs vector4 vs vector4+fma across valid CTA block sizes on the fused megakernel."""
    width = report["axis_sizes"]["feature"]
    rows = report["axis_sizes"]["row"]
    configs = []
    candidate_blocks = tuple(b for b in (64, 128, 256) if (
        (ceil((width // 4) / b) * 4 if width % 4 == 0 else ceil(width / b)) <= MAX_SLOTS_PER_THREAD
    ))
    if width <= 256 and 32 not in candidate_blocks:
        candidate_blocks = (32, *candidate_blocks)
    if args.block not in candidate_blocks:
        candidate_blocks = tuple(sorted({*candidate_blocks, args.block}))

    for block in candidate_blocks:
        configs.append((f"scalar_b{block}", block, False, False))
        if width % 4 == 0:
            configs.append((f"vec4_b{block}", block, True, False))
            configs.append((f"vec4_fma_b{block}", block, True, True))

    stage_args = tuple(buffers[name].data for name in (*fused_stage.reads, *fused_stage.writes))
    sched_candidates = {}
    graphs = {}
    replay_fns = {}

    for label, block, vector_io, use_fma in configs:
        ptx_text = emit_module(recipe, report, shapes, [fused_stage], gpu.arch,
                               vector_io=vector_io, block=block, use_fma=use_fma)
        kernels, disasm = build_and_disassemble(
            gpu, args.out / "schedules" / label, ptx_text, [fused_stage.name], args.tools
        )
        fn = kernels[fused_stage.name]

        def launch_once(k=fn, blk=block):
            gpu.launch(k, rows, stage_args, block=blk)

        def launch_replays(once=launch_once, n=args.replays):
            for _ in range(n):
                once()

        graphs[label] = gpu.capture(launch_replays)
        replay_fns[label] = launch_once
        sass_stage = disasm["stages"].get(fused_stage.name, {}) if disasm["status"] == "saved" else {}
        sched_candidates[label] = {
            "block": block,
            "vector_io": vector_io,
            "use_fma": use_fma,
            "segments": [list(fused_stage.equations)],
            "disassembly": disasm,
            "static_sass": sass_stage,
            "trials": [],
        }

    for seed in args.seeds:
        host = hosts_by_seed[seed]
        expected = expected_by_seed[seed]
        trials = {}
        for label in sched_candidates:
            errors = verify_plan(gpu, buffers, host, expected, replay_fns[label], label, seed)
            trials[label] = {"seed": seed, "max_abs_error": errors, "samples_us": []}
        for name, values in host.items():
            gpu.upload(buffers[name].data, values)
        order = list(graphs)
        rng = Random(seed + 7919)
        for round_index in range(args.rounds + 4):
            rng.shuffle(order)
            for label in order:
                elapsed = gpu.time_microseconds(graphs[label]) / args.replays
                if round_index >= 4:
                    trials[label]["samples_us"].append(elapsed)
        for label, trial in trials.items():
            samples = trial["samples_us"]
            trial["median_us"] = median(samples)
            trial["p95_us"] = sorted(samples)[ceil(0.95 * len(samples)) - 1]
            sched_candidates[label]["trials"].append(trial)

    # Confirm the best schedule against scalar baseline at args.block using independent holdout seeds.
    baseline_label = f"scalar_b{args.block}"
    screen_seed = args.seeds[0]
    nominee = min(sched_candidates, key=lambda k: sched_candidates[k]["trials"][0]["median_us"])
    checks = []
    for idx, seed in enumerate(args.seeds[1:], start=1):
        contender = sched_candidates[nominee]["trials"][idx]["samples_us"]
        control = sched_candidates[baseline_label]["trials"][idx]["samples_us"]
        gains = [(b - a) / b for a, b in zip(contender, control)]
        checks.append({
            "seed": seed,
            "median_gain_pct": 100.0 * median(gains),
            "faster_fraction": sum(v > 0 for v in gains) / len(gains),
            "nominee_median_us": sched_candidates[nominee]["trials"][idx]["median_us"],
            "baseline_median_us": sched_candidates[baseline_label]["trials"][idx]["median_us"],
        })
    confirmed = bool(checks) and all(c["median_gain_pct"] >= 3.0 and c["faster_fraction"] >= 0.8 for c in checks)
    return {
        "stage": fused_stage.name,
        "replays_per_sample": args.replays,
        "baseline": baseline_label,
        "screening_seed": screen_seed,
        "nominee": nominee,
        "selected": nominee if confirmed else baseline_label,
        "confirmed": confirmed,
        "confirmation": checks,
        "rule": "Screen by first-seed median; confirm on all holdout seeds with >=3% paired median gain and >=80% faster rounds.",
        "candidates": sched_candidates,
    }


def render_summary_markdown(result):
    shape = result["shape"]
    lines = [
        f"# Recursive Megakernel Pipeline Report (`{shape['row']} × {shape['feature']}`)",
        "",
        f"- **Planner mode**: `{result['planner_mode']}` ({len(result['plans'])} plans, {len(result['stages'])} unique stages)",
        f"- **Target**: `{result['device']}` (`{result['architecture']}`), CTA block=`{result['block']}`, `vector_io={result['vector_io']}`, `use_fma={result['use_fma']}`, replays/sample=`{result['replays_per_sample']}`",
        f"- **Partition selection**: `{result['selection']['selected']}` (status: `{result['selection']['status']}`, baseline: `{result['selection']['baseline']}`)",
        "",
        "> Static SASS counts (`LDG.128`, `STG.128`, `FFMA`, `BAR`, `SHI_REGISTERS`) describe compiled machine code only; dynamic DRAM/L2 traffic requires hardware counters.",
        "",
        "## Key Partition Confirmation",
        "",
        "| Plan | Kernels | Logical IO (elems) | Seed Medians (µs/launch) |",
        "| --- | ---: | ---: | --- |",
    ]
    plan_costs = result["plan_costs"]
    candidates = result["candidates"]
    ranked = sorted(candidates, key=lambda k: candidates[k]["trials"][0]["median_us"])
    shown = list(dict.fromkeys([*ranked[:5], result["selection"]["baseline"], result["selection"]["selected"]]))
    for key in shown:
        c = candidates[key]
        meds = " / ".join(f"{t['median_us']:.3f}" for t in c["trials"])
        cost = plan_costs[key]
        lines.append(f"| `{key}` | {cost['kernels']} | {cost['logical_io_elements']:,} | {meds} |")

    if result["disassembly"]["status"] == "saved":
        lines += [
            "",
            "## Static SASS Summary (Selected / Key Stages)",
            "",
            "| Stage | Regs | Frame (B) | Total Ops | `LDG.128` / `LDG.32` | `STG.128` / `STG.32` | `FFMA` | `SHFL` | `BAR` | Spill Ops |",
            "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        sass_stages = result["disassembly"]["stages"]
        focus = list(dict.fromkeys([*result["selection"]["selected"].split("/"), *sorted(sass_stages)[:6]]))
        for st in focus:
            if st not in sass_stages:
                continue
            m = sass_stages[st]
            ldg32 = m["detailed_io"].get("LDG.32", 0)
            stg32 = m["detailed_io"].get("STG.32", 0)
            lines.append(
                f"| `{st}` | {m['registers']} | {m['frame_size_bytes']} | {m['total_instructions']} | "
                f"{m['static_ldg_128']} / {ldg32} | {m['static_stg_128']} / {stg32} | "
                f"{m['static_ffma']} | {m['static_shfl']} | {m['static_bar']} | {m['static_local_spill_ops']} |"
            )

    if "schedule_matrix" in result:
        sm = result["schedule_matrix"]
        lines += [
            "",
            f"## Megakernel Schedule Matrix (`{sm['stage']}`)",
            "",
            f"- **Selected schedule**: `{sm['selected']}` (baseline: `{sm['baseline']}`, confirmed: `{sm['confirmed']}`)",
            "",
            "| Schedule | Block | Vec4 | FMA | Regs | Frame (B) | `LDG.128` / `LDG.32` | `STG.128` / `STG.32` | `FFMA` | Seed Medians (µs) |",
            "| --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: | --- |",
        ]
        for label, item in sorted(sm["candidates"].items(), key=lambda kv: kv[1]["trials"][0]["median_us"]):
            m = item.get("static_sass", {})
            meds = " / ".join(f"{t['median_us']:.3f}" for t in item["trials"])
            lines.append(
                f"| `{label}` | {item['block']} | {item['vector_io']} | {item['use_fma']} | "
                f"{m.get('registers', '-')} | {m.get('frame_size_bytes', '-')} | "
                f"{m.get('static_ldg_128', '-')} / {m.get('detailed_io', {}).get('LDG.32', 0) if m else '-'} | "
                f"{m.get('static_stg_128', '-')} / {m.get('detailed_io', {}).get('STG.32', 0) if m else '-'} | "
                f"{m.get('static_ffma', '-')} | {meds} |"
            )

    asc = result["ascend_handoff_plan"]
    lines += [
        "",
        "## Ascend 910C Planning Export (Compile/Plan Only — No NPU Execution)",
        "",
        f"- **Plan**: `{asc['plan_key']}` (`execution_status: {asc['execution_status']}`)",
        f"- **Total logical IO**: {asc['total_logical_io_bytes']:,} bytes ({len(asc['handoffs'])} cross-stage handoffs)",
        "",
    ]
    return "\n".join(lines)


def pressure_scan(gpu, out, mib):
    """One disjoint read/modify/write per word. No guarantee of complete L2 eviction."""
    words = mib * 1024 * 256
    scratch = gpu.allocate(words * 4)
    gpu.poison(scratch, words)
    path = out / "pressure.ptx"
    path.write_text(f""".version 7.8
.target {gpu.arch}
.address_size 64
.visible .entry scan(.param .u64 ptr) {{
    .reg .b32 a,b,c,d;
    .reg .b64 p,q;
    ld.param.u64 p,[ptr];
    mov.u32 a,%ctaid.x;
    mov.u32 b,%ntid.x;
    mov.u32 c,%tid.x;
    mad.lo.u32 a,a,b,c;
    mul.wide.u32 q,a,4;
    add.u64 q,q,p;
    ld.global.cg.u32 d,[q];
    add.u32 d,d,1;
    st.global.wb.u32 [q],d;
    ret;
}}
""", encoding="ascii")
    kernel = gpu.load(gpu.assemble(path), ["scan"])["scan"]
    return lambda: gpu.launch(kernel, words // 256, (scratch,), block=256)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run"))
    parser.add_argument("--formula", type=Path, default=here.parent / "norm_formula.json")
    parser.add_argument("--out", type=Path, default=Path("replay-pipeline"))
    parser.add_argument("--rows", type=int, default=724)
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--block", type=int, help="CTA threads/block (32, 64, 128, 256, 512)")
    parser.add_argument("--vector-io", action="store_true", help="enable 128-bit v4.f32 loads/stores")
    parser.add_argument("--fma", action="store_true", help="enable fma.rn.f32 (FFMA) lowering")
    parser.add_argument("--order", choices=("source", "dependency"), default="source")
    parser.add_argument("--cache-pressure-mib", type=int, default=0,
                        help="interleave a second arm with an untimed disjoint scan after priming (replays=1)")
    parser.add_argument("--max-plans", type=int, default=32, help="plan budget (switches to Bellman DP above budget)")
    parser.add_argument("--max-kernels", type=int)
    parser.add_argument("--max-stage-live", type=int, help="optional max live feature tensors per stage")
    parser.add_argument("--arch", help="PTX target for offline planning (default sm_89)")
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--replays", type=int, default=16, help="launches captured per CUDA Graph timing sample")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1009, 3011, 5011])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tools", type=Path, help="directory containing nvdisasm")
    parser.add_argument("--explore-schedules", action="store_true",
                        help="also run a block/vector4/fma schedule matrix on the fused megakernel")
    parser.add_argument("--lean", type=Path, help="optional path to lean.exe to kernel-check exported plans")
    args = parser.parse_args()

    if min(args.rows, args.width, args.rounds, args.replays, args.max_plans) < 1:
        parser.error("dimensions, rounds, replays and max-plans must be positive")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("seeds must be distinct nonnegative integers")

    if args.cache_pressure_mib < 0 or (args.cache_pressure_mib and args.replays != 1):
        parser.error("cache pressure requires nonnegative MiB and --replays 1")
    recipe = order_recipe(json.loads(args.formula.read_text(encoding="utf-8-sig")), args.order)
    sizes = {"row": args.rows, "feature": args.width}
    report, stages, plans, plan_costs, planner_mode = plan_auto(
        recipe, sizes, max_plans=args.max_plans, max_kernels=args.max_kernels,
        max_stage_live_features=args.max_stage_live,
    )
    shapes = buffer_shapes(recipe, report)
    block = args.block or choose_default_block(args.width, args.vector_io)
    args.block = block

    steps_by_name = {s["name"]: s for s in report["steps"]}
    nvidia_profiles = [stage_resource_profile(st, steps_by_name, shapes, report["axis_sizes"], NVIDIA_SM89)
                       for st in stages]
    fused_key = next((k for k, ch in plans.items() if len(ch) == 1), None)
    if args.explore_schedules and fused_key is None:
        parser.error("--explore-schedules requires a legal single-kernel plan")
    handoff_key = fused_key or min(plans, key=lambda k: (plan_costs[k]["score"], k))
    ascend_plan = emit_ascend_handoff_plan(recipe, report, plans[handoff_key], shapes, ASCEND_910C)

    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        gpu = GPU(stack, args.device) if args.mode == "run" else None
        arch = args.arch or (gpu.arch if gpu else "sm_89")
        if gpu and arch != gpu.arch:
            raise ValueError(f"run target {arch} must match device target {gpu.arch}")
        ptx_text = emit_module(recipe, report, shapes, stages, arch,
                               vector_io=args.vector_io, block=block, use_fma=args.fma)
        identity = {
            "order": args.order, "equations": recipe["equations"],
            "ptx_sha256": sha256(ptx_text.encode()).hexdigest(),
            "ascend_handoff_key": handoff_key,
        }
        plan_payload = {
            **identity,
            "planner_mode": planner_mode,
            "shape": report["axis_sizes"],
            "block": block,
            "vector_io": args.vector_io,
            "use_fma": args.fma,
            "analysis": report,
            "stages": [asdict(st) for st in stages],
            "nvidia_stage_profiles": nvidia_profiles,
            "plans": {k: [list(st.equations) for st in ch] for k, ch in plans.items()},
            "plan_costs": plan_costs,
            "ascend_handoff_plan": ascend_plan,
        }
        write_json(args.out / "plan.json", plan_payload)
        (args.out / "kernels.ptx").write_text(ptx_text, encoding="utf-8")

        lean_status = {"exported": False, "lean_checked": False}
        if args.lean or args.mode == "plan":
            lean_src, n_cases, n_neg = specification(recipe, report, plans)
            lean_file = args.out / "MeasuredPlans.lean"
            lean_file.write_text(lean_src, encoding="utf-8")
            lean_status = {"exported": True, "file": lean_file.name,
                           "generated_plans": n_cases, "negative_traces": n_neg, "lean_checked": False}
            if args.lean:
                lean_status["lean_version"] = check_lean(args.lean.resolve(), args.out.resolve(), lean_file.resolve())
                lean_status["lean_checked"] = True

        print(f"[{planner_mode}] {len(plans)} plans, {len(stages)} stages, block={block}, "
              f"vector_io={args.vector_io}, fma={args.fma}, target={arch}", flush=True)

        if not gpu:
            write_json(args.out / "lean_status.json", lean_status)
            return

        stage_names = [st.name for st in stages]
        kernels, disasm = build_and_disassemble(gpu, args.out, ptx_text, stage_names, args.tools)
        counts = {name: element_count(axes, report["axis_sizes"]) for name, axes in shapes.items()}
        buffers = {name: GuardedBuffer(gpu, count) for name, count in counts.items()}

        def make_launcher(chain):
            def run_once():
                for st in chain:
                    st_args = tuple(buffers[n].data for n in (*st.reads, *st.writes))
                    gpu.launch(kernels[st.name], args.rows, st_args, block=block)
            return run_once

        launch_once_by_plan = {k: make_launcher(ch) for k, ch in plans.items()}
        graphs = {}
        for k, once in launch_once_by_plan.items():
            def repeat(fn=once, n=args.replays):
                for _ in range(n):
                    fn()
            graphs[k] = gpu.capture(repeat)

        arms = {"primed": None}
        if args.cache_pressure_mib:
            arms["pressure"] = pressure_scan(gpu, args.out, args.cache_pressure_mib)
        measured = {arm: {k: {"segments": [list(st.equations) for st in ch], "trials": []}
                          for k, ch in plans.items()} for arm in arms}
        input_hashes = {}
        hosts_by_seed = {}
        expected_by_seed = {}

        for seed in args.seeds:
            host = make_inputs(recipe, report["axis_sizes"], seed)
            expected = evaluate(recipe, report["axis_sizes"], shapes, host)
            hosts_by_seed[seed] = host
            expected_by_seed[seed] = expected
            input_hashes[seed] = {name: sha256(buf).hexdigest() for name, buf in host.items()}
            trials = {}
            for k in plans:
                errors = verify_plan(gpu, buffers, host, expected, launch_once_by_plan[k], k, seed)
                for arm in arms:
                    trials[arm, k] = {"seed": seed, "max_abs_error": errors, "samples_us": []}
            for name, values in host.items():
                gpu.upload(buffers[name].data, values)
            order = list(trials)
            rng = Random(seed)
            for round_index in range(args.rounds + 4):
                rng.shuffle(order)
                for arm, k in order:
                    elapsed = gpu.time_microseconds(graphs[k], before_start=arms[arm]) / args.replays
                    if round_index >= 4:
                        trials[arm, k]["samples_us"].append(elapsed)
            for (arm, k), trial in trials.items():
                samples = trial["samples_us"]
                trial["median_us"] = median(samples)
                trial["p95_us"] = sorted(samples)[ceil(0.95 * len(samples)) - 1]
                measured[arm][k]["trials"].append(trial)
            print(f"seed {seed}: {len(plans)} plans verified (FP64 + guards) and timed", flush=True)

        candidates = measured["primed"]
        result = {
            **identity,
            "input_sha256": input_hashes,
            "planner_mode": planner_mode,
            "device": gpu.name,
            "architecture": gpu.arch,
            "driver_api_version": gpu.driver_version,
            "assembler": "CUDA Driver cuLink",
            "shape": report["axis_sizes"],
            "block": block,
            "vector_io": args.vector_io,
            "use_fma": args.fma,
            "replays_per_sample": args.replays,
            "rounds": args.rounds,
            "timing": f"warmed CUDA Graph containing {args.replays} launches divided by {args.replays}, randomized plan order, CUDA events",
            "validation": {
                "reference": "FP64 (NumPy if installed else pure-Python row evaluator)",
                "atol": 2e-5,
                "rtol": 1e-4,
                "guard_bytes_each_side": GUARD_WORDS * 4,
                "readonly_inputs_checked": True,
                "seeds": args.seeds,
                "outputs_checked": recipe["outputs"],
            },
            "stages": {st.name: asdict(st) for st in stages},
            "plans": {k: [list(st.equations) for st in ch] for k, ch in plans.items()},
            "plan_costs": plan_costs,
            "candidates": candidates,
            "disassembly": disasm,
            "lean_verification": lean_status,
            "ascend_handoff_plan": ascend_plan,
        }
        result["selection"] = select(result)
        if "pressure" in measured:
            pressure = measured["pressure"]
            result["cache_pressure"] = {
                "mib": args.cache_pressure_mib,
                "timing": "Randomized arms within each round. Same graph prime, disjoint PTX scan before start event.",
                "candidates": pressure,
                "selection": select({**result, "candidates": pressure}),
            }

        if args.explore_schedules:
            fused_stage = plans[fused_key][0]
            result["schedule_matrix"] = run_schedule_matrix(
                gpu, args, recipe, report, shapes, fused_stage, buffers, hosts_by_seed, expected_by_seed
            )
            print(f"schedule matrix selected: {result['schedule_matrix']['selected']}", flush=True)

        selected_key = result["selection"]["selected"]
        result["board_telemetry"] = sample_board(
            gpu.uuid, lambda: (gpu.replay(graphs[selected_key]), gpu.sync()), seconds=0.6
        )

        write_json(args.out / "report.json", result)
        (args.out / "summary.md").write_text(render_summary_markdown(result), encoding="utf-8")
        print(f"selected partition: {selected_key} ({result['selection']['status']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        sys.exit(str(exc))
