"""Try a row formula all the way from its dependency graph to NVIDIA machine code."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
from random import Random
import re
from statistics import median
import subprocess
import sys

from plan_selection import select

from .driver import GPU
from .evidence import disassemble, sample_board
from .planner import buffer_shapes, element_count, plan
from .ptx import WARP, emit_module
from .reference import evaluate, make_inputs


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def check_outputs(gpu, buffers, expected, key, seed):
    errors = {}
    for name, reference in expected.items():
        actual = gpu.download(buffers[name], len(reference))
        largest = 0
        for index, (observed, wanted) in enumerate(zip(actual, reference)):
            error = abs(observed - wanted)
            if not isfinite(error) or error > 2e-5 + 1e-4 * abs(wanted):
                raise ValueError(f"{key}, seed {seed}, {name}[{index}]: {observed} != {wanted}")
            largest = max(largest, error)
        errors[name] = largest
    return errors


def stage_args(stage, buffers):
    return tuple(buffers[name] for name in (*stage.reads, *stage.writes))


def launch_plan(gpu, chain, kernels, rows, buffers, block=WARP):
    for stage in chain:
        gpu.launch(kernels[stage.name], rows, stage_args(stage, buffers), block=block)


def contrast_plans(plans, after):
    fused = next(key for key, chain in plans.items() if len(chain) == 1)
    if after is None:
        return [fused]
    split = next((key for key, chain in plans.items()
                  if len(chain) == 2 and chain[0].equations[-1] == after), None)
    if split is None:
        raise ValueError(f"there is no two-stage plan with a cut after {after}")
    return [fused, split]


def board_replay(gpu, graph):
    for _ in range(64):
        gpu.replay(graph)
    gpu.sync()


def cycles(gpu, kernels, chain, rows, buffers, cycle_buffer):
    samples = {}
    for stage in chain:
        arguments = (*stage_args(stage, buffers), cycle_buffer)
        gpu.launch(kernels[stage.name], rows, arguments)
        gpu.sync()
        spans = gpu.download(cycle_buffer, rows, "Q")
        samples[stage.name] = {"min": min(spans), "median": median(spans),
                               "max": max(spans), "rows": list(spans)}
    return samples


def execute(gpu, args, recipe, report, stages, plans, shapes, comparison):
    sizes = report["axis_sizes"]
    rows = sizes["row"]
    ptx = args.out / "kernels.ptx"
    cycle_ptx = args.out / "cycles.ptx"
    cycle_ptx.write_text(emit_module(recipe, report, shapes, stages, gpu.arch, instrument=True),
                         encoding="utf-8")
    cubin, cycle_cubin = gpu.assemble(ptx), gpu.assemble(cycle_ptx)
    try:
        opcodes = disassemble(cubin, args.tools)
        disassembly = {"status": "saved", "static_opcodes_per_stage": opcodes}
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        disassembly = {"status": "unavailable", "reason": str(error)}
    symbols = [stage.name for stage in stages]
    kernels = {"ordinary": gpu.load(cubin, symbols), "instrumented": gpu.load(cycle_cubin, symbols)}
    counts = {name: element_count(axes, sizes) for name, axes in shapes.items()}
    buffers = {name: gpu.allocate(count * 4) for name, count in counts.items()}
    cycle_buffer = gpu.allocate(rows * 8)
    graphs = {key: gpu.capture(lambda: launch_plan(gpu, chain, kernels["ordinary"], rows, buffers))
              for key, chain in plans.items()}
    candidates = {key: {"segments": [stage.equations for stage in chain], "trials": []}
                  for key, chain in plans.items()}

    for seed in args.seeds:
        host = make_inputs(recipe, sizes, seed)
        expected = evaluate(recipe, sizes, shapes, host)
        for name, values in host.items():
            gpu.upload(buffers[name], values)
        trials = {}
        for key, graph in graphs.items():
            for name in counts.keys() - host.keys():
                gpu.poison(buffers[name], counts[name])
            gpu.replay(graph)
            gpu.sync()
            errors = check_outputs(gpu, buffers, expected, key, seed)
            trials[key] = {"seed": seed, "max_abs_error": errors, "samples_us": []}
        order = list(graphs)
        rng = Random(seed)
        for round_index in range(args.rounds + 4):
            rng.shuffle(order)
            for key in order:
                elapsed = gpu.time_microseconds(graphs[key])
                if round_index >= 4:
                    trials[key]["samples_us"].append(elapsed)
        for key, trial in trials.items():
            trial["median_us"] = median(trial["samples_us"])
            candidates[key]["trials"].append(trial)
        print(f"seed {seed}: {len(graphs)} plans validated and measured", flush=True)

    result = {
        "device": gpu.name, "architecture": gpu.arch, "driver_api_version": gpu.driver_version,
        "assembler": "CUDA Driver cuLink",
        "shape": sizes, "block": WARP,
        "timing": "single warmed whole-plan CUDA Graph replay, CUDA events, randomized plan order",
        "validation": {"reference": "Python scalar FP64", "atol": 2e-5, "rtol": 1e-4,
                       "seeds": args.seeds, "outputs_checked": recipe["outputs"]},
        "stages": {stage.name: asdict(stage) for stage in stages}, "candidates": candidates,
        "disassembly": disassembly, "comparison_plans": comparison,
        "cycle_scope": "clock64 delta inside a row's warp, reported separately from timing; "
                       "includes stalls and scheduling; rows may be scheduled on different SMs",
        "telemetry_scope": "device-level samples during a separate loop of graph replays",
    }
    result["selection"] = select(result)
    result["cycle_samples"] = {}
    result["cycle_validation"] = {}
    for key in comparison:
        for name in counts.keys() - host.keys():
            gpu.poison(buffers[name], counts[name])
        result["cycle_samples"][key] = cycles(
            gpu, kernels["instrumented"], plans[key], rows, buffers, cycle_buffer)
        result["cycle_validation"][key] = check_outputs(
            gpu, buffers, expected, key, args.seeds[-1])
    result["board_telemetry"] = {key: sample_board(gpu.uuid, lambda: board_replay(gpu, graphs[key]))
                                 for key in comparison}
    return result


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run"))
    parser.add_argument("--formula", type=Path, default=here.parent / "norm_formula.json")
    parser.add_argument("--out", type=Path, default=Path("replay"))
    parser.add_argument("--rows", type=int, default=724)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--arch", help="PTX target for offline planning, defaults to sm_89")
    parser.add_argument("--cut-after", help="which two-stage comparison to track")
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1009, 3011, 5011])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tools", type=Path, help="directory containing nvdisasm")
    args = parser.parse_args()
    if (args.rounds < 1 or args.device < 0 or min(args.seeds) < 0
            or len(set(args.seeds)) != len(args.seeds)
            or args.arch is not None and not re.fullmatch(r"sm_\d{2,3}", args.arch)):
        parser.error("use positive rounds, distinct nonnegative seeds, a device index and sm_NN target")
    recipe = json.loads(args.formula.read_text(encoding="utf-8-sig"))
    report, stages, plans = plan(recipe, {"row": args.rows, "feature": args.width})
    shapes = buffer_shapes(recipe, report)
    steps = report["steps"]
    middle = steps[(len(steps) - 1) // 2]["name"] if len(steps) > 1 else None
    comparison = contrast_plans(plans, args.cut_after or middle)
    with ExitStack() as stack:
        gpu = GPU(stack, args.device) if args.mode == "run" else None
        arch = args.arch or (gpu.arch if gpu else "sm_89")
        if gpu and arch != gpu.arch:
            raise ValueError(f"run target {arch} must match device target {gpu.arch}")
        ptx = emit_module(recipe, report, shapes, stages, arch)
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "plan.json",
                   {"analysis": report, "stages": [asdict(stage) for stage in stages],
                    "plans": {key: [stage.equations for stage in chain] for key, chain in plans.items()}})
        (args.out / "kernels.ptx").write_text(ptx, encoding="utf-8")
        print(f"{len(plans)} plans, {len(stages)} unique stages, target {arch}", flush=True)
        if gpu:
            result = execute(gpu, args, recipe, report, stages, plans, shapes, comparison)
            write_json(args.out / "report.json", result)
            print(f"selected {result['selection']['selected']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        sys.exit(str(exc))
