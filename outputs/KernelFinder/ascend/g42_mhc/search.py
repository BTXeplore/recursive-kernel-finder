"""Generate and verify a single G42 MHC projection leaf against G42 itself."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns

from .project import BASELINE, FEATURES, OUTPUTS, RMS_EPS, TILES, Tiling, native_project
from .project import parse_tiling, project_candidate, torch_control


SEEDS = {"screen": 1009, "confirm": [3011, 5011]}
ATOL = RTOL = 2e-5
SOURCE = "73a504699c908c2a4b51d2bc4f86af0baf30736b"
FUSED_CUT = "3/4/5"
PROGRAM_TARGET = 32


def candidate_options(rows):
    direct = [Tiling(tile) for tile in TILES]

    def split_priority(tiling):
        shards = (FEATURES + tiling.tile - 1) // tiling.tile
        groups = rows * shards
        return max(0, PROGRAM_TARGET - groups), abs(groups - PROGRAM_TARGET), shards * tiling.tile

    split = sorted((Tiling(tile, split=True) for tile in TILES), key=split_priority)
    first, second = (split, direct) if rows < PROGRAM_TARGET else (direct, split)
    return [tiling for pair in zip(first, second) for tiling in pair]


def split_stage_contract():
    from cut_contract import verify_interfaces

    steps = [
        {"name": "widened", "uses": ["x"]},
        {"name": "partials", "uses": ["widened"]},
        {"name": "projected", "uses": ["widened", "weight"]},
        {"name": "inverse_rms", "uses": ["partials"]},
        {"name": "mixes", "uses": ["projected", "inverse_rms"]},
    ]
    layouts = [
        {"defs": ["widened", "partials"], "reads": ["x"], "writes": ["widened", "partials"]},
        {"defs": ["projected"], "reads": ["widened", "weight"], "writes": ["projected"]},
        {"defs": ["inverse_rms", "mixes"], "reads": ["partials", "projected"], "writes": ["mixes"]},
    ]
    verify_interfaces(steps, ["x", "weight"], ["mixes"],
                      [(s["defs"], s["reads"], s["writes"]) for s in layouts])
    return layouts


def make_plan(rows, budget, compiled=None):
    from ascend.verified_search import cut_candidates
    from formula import derive

    recipe = {
        "axes": {"row": rows, "coefficient": OUTPUTS, "feature": FEATURES},
        "inputs": {"x": ["row", "feature"], "weight": ["coefficient", "feature"]},
        "equations": [
            ["widened", "x"],
            ["squared", "widened * widened"],
            ["inverse_rms", f"rsqrt(mean(squared, 'feature') + {RMS_EPS!r})"],
            ["projected", "sum(widened * weight, 'feature')"],
            ["mixes", "projected * inverse_rms"],
        ],
        "outputs": ["mixes"],
    }
    report = derive(recipe)
    cuts, _ = cut_candidates(recipe, report, budget=16)
    stages = cuts[FUSED_CUT]["stages"]
    if [s["writes"] for s in stages] != [["widened", "inverse_rms"], ["projected"], ["mixes"]]:
        raise ValueError("the verified cut no longer matches the producer and projection interfaces")

    tilings = candidate_options(rows)
    candidates = {}
    scheduled = []
    for tiling in tilings:
        shards = (FEATURES + tiling.tile - 1) // tiling.tile
        # Both variants eliminate one BF16 read and write. The split variant
        # exchanges the inverse RMS buffer for one FP32 partial per shard.
        extra_traffic = 8 * rows * (shards - 1) if tiling.split else 0
        units = [f"split_k{tiling.tile}", f"scale_s{shards}"] if tiling.split else [f"row_k{tiling.tile}"]
        build_ok = compiled is None or all(unit in compiled for unit in units)
        candidates[tiling.name] = {
            "route": tiling.route,
            "compile_units": units,
            "offline_build": "unchecked" if compiled is None else ("available" if build_ok else "unavailable"),
            "producer_programs": rows * shards if tiling.split else rows,
            "partial_workspace_bytes": 4 * rows * shards if tiling.split else 0,
            "logical_bytes_avoided": 4 * rows * FEATURES - extra_traffic,
        }
        if build_ok and len(scheduled) < budget:
            scheduled.append(tiling.name)
    return {
        "rows": rows,
        "recipe": recipe,
        "baseline": BASELINE,
        "verified_cut_count": len(cuts),
        "lowered_cut": FUSED_CUT,
        "stages": stages,
        "split_stages": split_stage_contract(),
        "scheduled_plans": scheduled,
        "candidates": candidates,
    }


def cpu_input(rows, seed):
    import torch

    rng = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((rows, FEATURES), generator=rng).bfloat16()
    if seed == SEEDS["confirm"][0]:
        x[0].fill_(0)
    elif seed == SEEDS["confirm"][1]:
        x[0].mul_(1e-10)
    return x


def check_output(torch, actual, expected):
    actual = actual.detach().cpu()
    if actual.dtype != torch.float32 or not torch.isfinite(actual).all():
        raise ValueError("expected finite FP32 mixing coefficients")
    actual = actual.double()
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    return float((actual - expected).abs().max())


def reference(torch, host_input, host_weight):
    x = host_input.double()
    return (x @ host_weight.double().T) * torch.rsqrt(x.square().mean(1, keepdim=True) + RMS_EPS)


def cpu_check(case, torch, host_weight):
    errors = {}
    for seed in (SEEDS["screen"], *SEEDS["confirm"]):
        host_input = cpu_input(case["rows"], seed)
        expected = reference(torch, host_input, host_weight)
        errors[str(seed)] = {}
        for key in case["scheduled_plans"]:
            tiling = parse_tiling(case["candidates"][key]["route"])
            widened, inv_rms = torch_control(host_input, RMS_EPS, tiling)
            torch.testing.assert_close(widened, host_input.float(), atol=0, rtol=0)
            inv_ref = torch.rsqrt(host_input.double().square().mean(1, keepdim=True) + RMS_EPS)
            torch.testing.assert_close(inv_rms.double(), inv_ref, atol=ATOL, rtol=RTOL)
            actual = (widened @ host_weight.T) * inv_rms
            errors[str(seed)][key] = check_output(torch, actual, expected)
    case.update(status="checked_cpu_control", cpu_max_abs_error=errors)


def make_runner(torch, fn, sync, stream, graph_mode):
    for _ in range(3):
        output = fn()
    sync()
    if not graph_mode:
        return fn, lambda: output

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output = fn()
    graph.replay()
    sync()
    return graph.replay, lambda: output


def measure(torch, run, sync, mode):
    if mode == "graph":
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(8):
            run()
        end.record()
        sync()
        return start.elapsed_time(end) * 1000 / 8

    sync()
    start = perf_counter_ns()
    run()
    sync()
    return (perf_counter_ns() - start) / 1000


def npu_check(case, args, torch, host_weight, device, stream):
    from ascend.replay import replay_case

    def sync():
        torch.npu.synchronize(device)

    weight = host_weight.to(device)
    gamma = torch.ones(FEATURES, dtype=torch.bfloat16, device=device)
    first = SEEDS["screen"]
    case.update(status="measured_device", timing=args.mode, trials={}, failed={})
    for seed in (first, *SEEDS["confirm"]):
        cohort = case["scheduled_plans"] if seed == first else [case["decision"]["nominee"]]
        host_input = cpu_input(case["rows"], seed)
        expected = reference(torch, host_input, host_weight)
        x = host_input.to(device)
        trials = case["trials"][str(seed)] = {}
        runners = {}
        for key in dict.fromkeys([BASELINE, *cohort]):
            try:
                if key == BASELINE:
                    def call():
                        return native_project(x, weight, gamma, RMS_EPS)
                else:
                    tiling = parse_tiling(case["candidates"][key]["route"])

                    def call(schedule=tiling):
                        return project_candidate(x, weight, RMS_EPS, schedule)
                eager = call()
                if key == BASELINE:
                    baseline_output = eager
                error = check_output(torch, eager, expected)
                torch.testing.assert_close(eager, baseline_output, atol=ATOL, rtol=RTOL)

                run, captured = make_runner(torch, call, sync, stream, args.mode == "graph")
                if args.mode == "graph":
                    # A different tensor value in the captured allocation must be consumed.
                    x.neg_()
                    run()
                    sync()
                    error = max(error, check_output(torch, captured(), -expected))
                    x.neg_()
                    run()
                    sync()
                    error = max(error, check_output(torch, captured(), expected))
                trials[key] = {"max_abs_error": {"mixes": error}, "samples_us": []}
                runners[key] = (run, captured)
            except (AssertionError, ImportError, RuntimeError, ValueError) as exc:
                if key == BASELINE:
                    raise
                x.copy_(host_input)
                sync()
                case["failed"][f"{seed}/{key}"] = str(exc)[:500]
        rng = Random(seed)
        order = list(runners)
        for _ in range(args.rounds):
            rng.shuffle(order)
            for key in order:
                elapsed = measure(torch, runners[key][0], sync, args.mode)
                trials[key]["samples_us"].append(elapsed)
        case["decision"] = replay_case(case, SEEDS)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_weight(torch, path):
    if path is None:
        generator = torch.Generator().manual_seed(1664001)
        return torch.randn((OUTPUTS, FEATURES), generator=generator) / FEATURES ** 0.5

    import numpy as np

    array = np.load(path, allow_pickle=False)
    if (not isinstance(array, np.ndarray) or array.shape != (OUTPUTS, FEATURES)
            or array.dtype != np.float32 or not np.isfinite(array).all()):
        raise ValueError("--weight must contain a finite FP32 [24,20480] NumPy array")
    return torch.from_numpy(array.copy(order="C"))


def compiled_units(report_path, kernel_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(kernel_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if report["source_sha256"] != digest:
        raise ValueError("the offline report is for a different rms_widen.py")
    available = {
        name for name, build in report["variants"].items()
        if build["status"] == "compiled" and build["artifacts"].get("npubin", {}).get("bytes", 0) > 0
    }
    return available, report["arch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finder", required=True, type=Path, help="public Recursive Kernel Finder's outputs/KernelFinder")
    parser.add_argument("--backend", choices=("plan", "cpu", "ascend"), default="plan")
    parser.add_argument("--rows", type=int, nargs="+", default=(1, 6, 24, 32, 4096))
    parser.add_argument("--budget", type=int, choices=range(1, 2 * len(TILES) + 1), default=len(TILES))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mode", choices=("graph", "eager"), default="graph")
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--weight", type=Path, help="one local FP32 hc.fn .npy tensor")
    parser.add_argument("--compile-report", type=Path, help="prune candidates using a matching target build report")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not (args.finder / "formula.py").is_file():
        parser.error("--finder must contain formula.py")
    if any(rows < 1 or rows > 4096 for rows in args.rows):
        parser.error("--rows describes one G42 leaf with 1 through 4096 rows")
    if len(set(args.rows)) != len(args.rows) or args.rounds < 1 or args.device < 0:
        parser.error("rows must be distinct, rounds positive and the device index nonnegative")
    sys.path.insert(0, str(args.finder.resolve()))

    folder = Path(__file__).resolve().parent
    files = [folder / name for name in ("search.py", "project.py", "rms_widen.py")]
    files.extend(args.finder / name for name in ("formula.py", "cut_contract.py", "formula_cuda.py",
                                                "ascend/verified_search.py", "ascend/replay.py"))
    report = {
        "source_revision": SOURCE,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "backend": args.backend,
        "contract": {"input": "BF16 contiguous [T,20480]", "weight": "FP32 [24,20480]",
                     "output": "FP32 [T,24]", "rms_eps": RMS_EPS, "atol": ATOL, "rtol": RTOL,
                     "activations": "synthetic", "scope": "projection before hc_split_sinkhorn"},
        "seed_roles": SEEDS,
        "cases": [],
    }
    build_units = None
    if args.compile_report:
        build_units, build_arch = compiled_units(args.compile_report, folder / "rms_widen.py")
        report["offline_compilation"] = {"arch": build_arch, "available": sorted(build_units)}

    if args.backend != "plan":
        import torch

        torch.set_num_threads(4)
        host_weight = checkpoint_weight(torch, args.weight)
        report["weight"] = {"source": "local_export" if args.weight else "synthetic",
                            "fp32_sha256": hashlib.sha256(host_weight.numpy().tobytes()).hexdigest()}
        report["torch_version"] = torch.__version__
    if args.backend == "ascend":
        import torch_npu

        device = torch.device(f"npu:{args.device}")
        torch.npu.set_device(device)
        stream = torch.npu.Stream(device=device)
        report.update(npu=torch.npu.get_device_name(args.device), torch_npu_version=torch_npu.__version__, mode=args.mode)
        report["sglang_trial_tiles"] = ""

    write_report(args.output, report)
    for rows in args.rows:
        case = make_plan(rows, args.budget, build_units)
        if args.backend == "cpu":
            with torch.inference_mode():
                cpu_check(case, torch, host_weight)
        elif args.backend == "ascend":
            with torch.inference_mode(), torch.npu.stream(stream):
                npu_check(case, args, torch, host_weight, device, stream)
        else:
            case["status"] = "planned"
        report["cases"].append(case)
        if args.backend == "ascend" and args.mode == "graph":
            report["sglang_trial_tiles"] = ",".join(
                f"{checked['rows']}:{checked['candidates'][checked['decision']['selected']]['route']}"
                for checked in report["cases"] if checked["decision"]["promoted"]
            )
        write_report(args.output, report)
        print(f"rows={rows} {case['status']} selected={case.get('decision', {}).get('selected', BASELINE)}", flush=True)


if __name__ == "__main__":
    main()
