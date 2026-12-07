"""Search checked RMSNorm cut plans using the Recursive Kernel Finder frontend."""

import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
from math import prod
import operator
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns


MODEL = "zai-org/GLM-5.3-Flash"
REVISION = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
SEEDS = (1009, 3011, 5011)
ROW = ["row", "feature"]


def rms_recipe(rows, repeat):
    """The second invocation, if requested, is a synthetic shared-weight loop."""
    equations = []
    previous = "x"
    outputs = []
    for i in range(repeat):
        square, inv, normalized, y = (f"{name}{i}" for name in ("square", "inv", "normalized", "y"))
        equations.extend([
            [square, f"{previous} * {previous}"],
            [inv, f"rsqrt(mean({square}, 'feature') + 0.00001)"],
            [normalized, f"{previous} * {inv}"],
            [y, f"{normalized} * gamma"],
        ])
        outputs.append(y)
        previous = y
    return {
        "axes": {"row": rows, "feature": 4096},
        "inputs": {"x": ROW, "gamma": ["feature"]},
        "equations": equations,
        "outputs": outputs,
    }


def cut_candidates(recipe, report, budget):
    from cut_contract import verify_interfaces
    from formula_cuda import partitions

    steps = report["steps"]
    dims = report["axis_sizes"]
    sizes = {**recipe["inputs"], **{step["name"]: step["axes"] for step in steps}}
    sizes = {key: 4 * prod(dims[axis] for axis in axes) for key, axes in sizes.items()}
    candidates = {}
    for plan in partitions(len(steps), None, 128):
        stages = []
        for a, b in plan:
            body = steps[a:b]
            defs = [step["name"] for step in body]
            reads = sorted({name for step in body for name in step["uses"]} - set(defs))
            needed = set(recipe["outputs"]) | {name for step in steps[b:] for name in step["uses"]}
            writes = [name for name in defs if name in needed]
            stages.append({"range": [a, b], "defs": defs, "reads": reads, "writes": writes})
        verify_interfaces(steps, recipe["inputs"], recipe["outputs"],
                          [(s["defs"], s["reads"], s["writes"]) for s in stages])
        end_positions = tuple(b for _, b in plan)
        key = "/".join(str(b) for b in end_positions)
        candidates[key] = {
            "stages": stages,
            "logical_io_bytes": sum(sizes[n] for stage in stages for n in stage["reads"] + stage["writes"]),
        }

    # Keep the one-stage and fully split controls. Take the lowest-traffic
    # candidate at each stage count before taking more from any one count.
    low_io = sorted(candidates, key=lambda key: (candidates[key]["logical_io_bytes"], key))
    full = str(len(steps))
    split = "/".join(str(i) for i in range(1, len(steps) + 1))
    queues = [[key for key in low_io if len(candidates[key]["stages"]) == count]
              for count in range(2, len(steps))]
    chosen = [full, split]
    while len(chosen) < min(budget, len(candidates)):
        for queue in queues:
            if queue and len(chosen) < budget:
                chosen.append(queue.pop(0))
    return candidates, chosen


def check_arrays(actual, expected, device, np):
    errors = {}
    for name, exact in expected.items():
        value = actual[name]
        if device is not None:
            if value.device != device:
                raise ValueError(f"{name} escaped the requested device")
            value = value.detach().cpu().numpy()
        if value.dtype != np.float32:
            raise ValueError(f"{name}: expected FP32")
        np.testing.assert_allclose(value, exact, rtol=3e-5, atol=5e-6, equal_nan=False)
        errors[name] = float(np.max(np.abs(value - exact)))
    return errors


def make_compiled_stage(ops, compiler, spec, trees):
    """Lower the validated formula directly to FX for TorchAir."""
    graph = ops.fx.Graph()
    values = {name: graph.placeholder(name) for name in spec["reads"]}
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def emit(node):
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            return graph.call_function(binary[type(node.op)], (emit(node.left), emit(node.right)))
        if isinstance(node, ast.UnaryOp):
            op = operator.neg if isinstance(node.op, ast.USub) else operator.pos
            return graph.call_function(op, (emit(node.operand),))
        name = node.func.id
        kwargs = {"dim": 1, "keepdim": True} if name in ("sum", "mean") else {}
        return graph.call_function(getattr(ops, name), (emit(node.args[0]),), kwargs)

    for name in spec["defs"]:
        values[name] = emit(trees[name])
    graph.output(tuple(values[name] for name in spec["writes"]))
    module = ops.fx.GraphModule({}, graph)
    return spec["reads"], spec["writes"], ops.compile(module, backend=compiler, fullgraph=True, dynamic=False)


def measure_search(recipe, report, chosen, candidates, args, gamma):
    import numpy as np
    from formula_cuda import reference
    from portable_trial import make_stage, runtime, shape_view

    ops, device, sync, compiler, runtime_info = runtime(args.backend, args.device, args.compile)
    dims, steps = report["axis_sizes"], report["steps"]
    shapes = {**recipe["inputs"], **{s["name"]: s["axes"] for s in steps}}
    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}
    stage_cache = {}
    for key in chosen:
        for spec in candidates[key]["stages"]:
            span = tuple(spec["range"])
            if span not in stage_cache:
                start, stop = span
                if compiler is None:
                    stage_cache[span] = make_stage(ops, device, None, steps[start:stop], trees, set(spec["writes"]))
                else:
                    stage_cache[span] = make_compiled_stage(ops, compiler, spec, trees)

    baseline = chosen[1]
    if args.backend == "ascend":
        import torch_npu
        baseline = "torch_npu.npu_rms_norm"

        def vendor(inputs):
            x, gamma = inputs["x"], inputs["gamma"].reshape(-1)
            result = {}
            for name in recipe["outputs"]:
                x = torch_npu.npu_rms_norm(x, gamma, epsilon=1e-5)[0]
                result[name] = x
            return result

    def replay(key, inputs):
        if key == "torch_npu.npu_rms_norm":
            return vendor(inputs)
        env = inputs.copy()
        for spec in candidates[key]["stages"]:
            required, produced, fn = stage_cache[tuple(spec["range"])]
            values = fn(*(env[n] for n in required))
            env.update(zip(produced, values))
        return env

    keys = list(dict.fromkeys([baseline, *chosen]))
    results = {}
    failures = {}
    winner = None
    # TorchAir binds a compiled graph to the stream used for its first execution.
    # Warmup, outer graph capture, replay, and events must all use that stream.
    stream = ops.npu.Stream() if args.graph else None
    stream_context = ops.npu.stream(stream) if stream is not None else nullcontext()
    with (nullcontext() if device is None else ops.inference_mode()), stream_context:
        for seed in SEEDS:
            host, expected = reference(np, report, recipe, shapes, trees, seed, "signed-small-row")
            if gamma is not None:
                host["gamma"] = gamma
                x = host["x"].astype(np.float64)
                for name in recipe["outputs"]:
                    x = x / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + 1e-5) * gamma
                    expected[name] = x
            inputs = {name: shape_view(value, shapes[name], dims) for name, value in host.items()}
            if device is not None:
                inputs = {name: ops.as_tensor(value, device=device) for name, value in inputs.items()}
            cohort = keys if winner is None else list(dict.fromkeys([baseline, winner]))
            trials = {}
            graphs = {}
            for key in cohort:
                try:
                    for _ in range(3):
                        actual = replay(key, inputs)
                    sync()
                    if args.graph:
                        graph = ops.npu.NPUGraph()
                        with ops.npu.graph(graph, stream=stream):
                            for _ in range(args.graph_inner):
                                actual = replay(key, inputs)
                        graph.replay()
                        sync()
                        graphs[key] = (graph, actual)  # Retain all output storage during replay.
                    checked = check_arrays(actual, expected, device, np)
                    trials[key] = {"max_abs_error": checked, "samples_us": []}
                except (AssertionError, RuntimeError, ValueError) as exc:
                    if key == baseline:
                        raise
                    failures[f"{seed}/{key}"] = str(exc)[:500]
            order = list(trials)
            rng = Random(seed)
            for _ in range(args.rounds):
                rng.shuffle(order)
                for key in order:
                    sync()
                    if args.graph:
                        start, stop = (ops.npu.Event(enable_timing=True) for _ in range(2))
                        start.record()
                        for _ in range(4):
                            graphs[key][0].replay()
                        stop.record()
                        sync()
                        elapsed_us = start.elapsed_time(stop) * 1000 / (4 * args.graph_inner)
                    else:
                        start = perf_counter_ns()
                        replay(key, inputs)
                        sync()
                        elapsed_us = (perf_counter_ns() - start) / 1000
                    if elapsed_us <= 0:
                        raise RuntimeError("timer did not report a positive duration")
                    trials[key]["samples_us"].append(elapsed_us)
            for details in trials.values():
                series = details["samples_us"]
                details["median_us"] = median(series)
                details["p95_us"] = sorted(series)[(95 * len(series) + 99) // 100 - 1]
            results[seed] = trials
            if winner is None:
                winner = min(trials, key=lambda key: trials[key]["median_us"])

    confirmation = []
    for seed in SEEDS[1:]:
        trials = results[seed]
        if winner not in trials:
            break
        base = trials[baseline]
        test = trials[winner]
        gains = [(a - b) / a for a, b in zip(base["samples_us"], test["samples_us"])]
        confirmation.append({
            "seed": seed, "median_gain": median(gains),
            "faster_fraction": sum(gain > 0 for gain in gains) / len(gains),
            "p95_ratio": test["p95_us"] / base["p95_us"],
        })
    promoted = winner != baseline and len(confirmation) == len(SEEDS) - 1 and all(
        trial["median_gain"] >= 0.05 and trial["faster_fraction"] >= 0.8 and trial["p95_ratio"] <= 1.0
        for trial in confirmation
    )
    return {
        "runtime": runtime_info,
        "timing": ("device event time per region, four ACL Graph launches per sample"
                   if args.graph else "host wall time for dispatch and final device sync"),
        "regions_per_graph_launch": args.graph_inner if args.graph else None,
        "compiled_stages": args.compile, "physical_kernel_count": None,
        "baseline": baseline, "nominee": winner,
        "selected": winner if promoted else baseline, "promoted": promoted,
        "screened_candidates": len(results[SEEDS[0]]) - 1,
        "confirmation": confirmation, "trials": results, "rejected": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finder", type=Path, required=True,
                        help="directory containing formula.py in the pinned Recursive Kernel Finder")
    parser.add_argument("--backend", choices=("numpy-control", "ascend"), default="numpy-control")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 128])
    parser.add_argument("--repeat", type=int, choices=(1, 2), default=1)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--graph", action="store_true", help="capture both sides and time them with NPU events")
    parser.add_argument("--graph-inner", type=int, default=16,
                        help="region copies captured per graph, to amortize launch costs")
    parser.add_argument("--gamma", type=Path, help="FP32 NumPy vector for the model's RMSNorm gain")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.finder / "formula.py").is_file():
        parser.error("--finder must point at outputs/KernelFinder")
    if min(args.rows) < 1 or args.budget < 2 or args.rounds < 1 or args.graph_inner < 1:
        parser.error("rows, rounds and --graph-inner must be positive, and budget >= 2")
    if args.backend != "ascend" and (args.graph or args.compile):
        parser.error("--graph and --compile require --backend ascend")
    sys.path.insert(0, str(args.finder.resolve()))
    from formula import derive
    from portable_trial import Unavailable

    scope = "published GLM-5.3-Flash RMSNorm formula, synthetic FP32 tensors"
    gamma = None
    if args.gamma:
        import numpy as np
        gamma = np.load(args.gamma, allow_pickle=False)
        if gamma.shape != (4096,) or gamma.dtype != np.float32 or not np.isfinite(gamma).all():
            parser.error("--gamma requires a finite FP32 NumPy vector with 4096 entries")
        scope = "published GLM-5.3-Flash RMSNorm formula, supplied gamma and synthetic FP32 activations"
    if args.repeat == 2:
        scope += "; two dependent invocations with shared gamma, synthetic loop only"
    finder_hashes = {
        name: hashlib.sha256((args.finder / name).read_bytes()).hexdigest()
        for name in ("formula.py", "formula_cuda.py", "cut_contract.py", "portable_trial.py", "plan_selection.py")
    }
    finder_hashes["verified_search.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    reports = {
        "scope": scope, "model": MODEL, "checkpoint_revision": REVISION,
        "source_hashes": finder_hashes, "backend_requested": args.backend,
        "seed_roles": {"screen": SEEDS[0], "confirm": SEEDS[1:]}, "cases": [],
    }
    if args.gamma:
        reports["gamma_sha256"] = hashlib.sha256(args.gamma.read_bytes()).hexdigest()
    for rows in args.rows:
        recipe = rms_recipe(rows, args.repeat)
        report = derive(recipe)
        candidates, chosen = cut_candidates(recipe, report, args.budget)
        case = {
            "rows": rows, "recipe": recipe, "candidate_count": len(candidates),
            "read_dependencies": report["output_reads"], "scheduled_plans": chosen,
            "plans": candidates, "status": "planned",
        }
        reports["cases"].append(case)
        if not args.plan_only:
            try:
                case.update(measure_search(recipe, report, chosen, candidates, args, gamma))
                case["status"] = "measured_device" if args.backend == "ascend" else "measured_control"
            except Unavailable as exc:
                case.update(status="unavailable", reason=str(exc))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(args.output)
        print(f"rows={rows} repeat={args.repeat} {case['status']} plans={len(candidates)} "
              f"screened={case.get('screened_candidates', 0)}/{len(chosen)} "
              f"choice={case.get('selected', '-')}", flush=True)
    return int(any(case["status"] == "unavailable" for case in reports["cases"]))


if __name__ == "__main__":
    sys.exit(main())
