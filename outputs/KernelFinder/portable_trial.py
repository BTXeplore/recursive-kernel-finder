"""Replay a named-axis formula on ROCm PyTorch, Ascend TorchNPU, or a NumPy control."""
import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
import operator
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from formula import derive
from formula_cuda import reference, write_atomic


HERE = Path(__file__).resolve().parent
AXES = ("row", "feature")
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class Unavailable(Exception):
    pass


def runtime(backend, index, compile_stages):
    if backend == "numpy-control":
        if compile_stages or index != 0:
            raise ValueError("the NumPy control is eager CPU and accepts device 0")
        return np, None, lambda: None, None, {"execution_device": "cpu", "numpy": np.__version__}
    if backend not in ("rocm", "ascend"):
        raise ValueError(f"unknown backend {backend}")
    try:
        import torch
        if backend == "rocm":
            if not torch.version.hip:
                raise Unavailable("this PyTorch installation does not report a HIP build")
            plug, kind, version = torch.cuda, "cuda", str(torch.version.hip)
            compiler = "inductor" if compile_stages else None
        else:
            import torch_npu
            plug, kind, version = torch.npu, "npu", str(torch_npu.__version__)
            compiler = None
            if compile_stages:
                import torchair
                compiler = torchair.get_npu_backend(compiler_config=torchair.CompilerConfig())
        if not plug.is_available() or not 0 <= index < plug.device_count():
            raise Unavailable(f"no accessible {backend} device with index {index}")
        device = torch.device(f"{kind}:{index}")
        plug.set_device(device)
        info = {"execution_device": str(device), "device_name": plug.get_device_name(index),
                "torch": str(torch.__version__), "platform_version": version}
        return torch, device, plug.synchronize, compiler, info
    except (ImportError, OSError) as exc:
        raise Unavailable(str(exc)) from exc


def shape_view(array, axes, dims):
    if axes == ["feature", "row"]:
        array = array.T
    return array.reshape(tuple(dims[k] if k in axes else 1 for k in AXES))


def lower_expr(node, ops, device):
    if isinstance(node, ast.Name):
        return operator.itemgetter(node.id)
    if isinstance(node, ast.Constant):
        value = (ops.asarray(node.value, dtype=ops.float32) if device is None else
                 ops.tensor(node.value, dtype=ops.float32, device=device))
        return lambda env: value
    if isinstance(node, ast.UnaryOp):
        unary = operator.neg if isinstance(node.op, ast.USub) else operator.pos
        inner = lower_expr(node.operand, ops, device)
        return lambda env: unary(inner(env))
    if isinstance(node, ast.BinOp):
        fn = BINARY[type(node.op)]
        left, right = lower_expr(node.left, ops, device), lower_expr(node.right, ops, device)
        return lambda env: fn(left(env), right(env))
    name = node.func.id
    inner = lower_expr(node.args[0], ops, device)
    if name in ("sum", "mean"):
        reduce = getattr(ops, name)
        if device is None:
            return lambda env: reduce(inner(env), axis=1, keepdims=True)
        return lambda env: reduce(inner(env), dim=1, keepdim=True)
    if name == "rsqrt" and device is None:
        return lambda env: ops.reciprocal(ops.sqrt(inner(env)))
    fn = getattr(ops, name)
    return lambda env: fn(inner(env))


def make_stage(ops, device, compiler, steps, trees, external):
    local = {item["name"] for item in steps}
    inputs = sorted({v for item in steps for v in item["uses"]} - local)
    outputs = [item["name"] for item in steps if item["name"] in external]
    exprs = [(item["name"], lower_expr(trees[item["name"]], ops, device)) for item in steps]

    def run(*args):
        values = dict(zip(inputs, args))
        for name, expr in exprs:
            values[name] = expr(values)
        return tuple(values[name] for name in outputs)

    if compiler is not None:
        run = ops.compile(run, backend=compiler, fullgraph=True, dynamic=False)
    return inputs, outputs, run


def trial(recipe, backend, *, sizes=None, cuts=(), index=0, compile_stages=False,
          seeds=(1009, 3011, 5011), rounds=11, input_domain="positive"):
    if rounds < 1 or not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or index < 0:
        raise ValueError("positive rounds, distinct nonnegative seeds and a nonnegative device index required")
    if input_domain not in ("positive", "signed-small-row"):
        raise ValueError("unsupported input domain")
    report = derive(recipe, sizes)
    dims, steps = report["axis_sizes"], report["steps"]
    if set(dims) != set(AXES) or any(e["axis"] != "feature" for e in report["reductions"]):
        raise ValueError("portable trial supports row / feature axes and feature reductions")
    names = [step["name"] for step in steps]
    if len(set(cuts)) != len(cuts) or set(cuts) - set(names[:-1]):
        raise ValueError("each cut must be a distinct nonterminal live equation")
    ends = [i + 1 for i, name in enumerate(names) if name in cuts] + [len(names)]
    starts = [0] + ends[:-1]
    layouts = [names[a:b] for a, b in zip(starts, ends) if a < b]
    record = {"backend_requested": backend, "requested_device_index": index, "axis_sizes": dims,
              "recipe_sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
              "stages": layouts, "physical_kernel_count": None, "input_domain": input_domain,
              "execution": "compiled_stages" if compile_stages else "eager",
              "timing_scope": "host wall time for one complete replay including dispatch and final synchronization",
              "validated_outputs": recipe["outputs"], "trials": []}
    try:
        ops, device, synchronize, compiler, info = runtime(backend, index, compile_stages)
    except Unavailable as exc:
        return {**record, "status": "unavailable", "reason": str(exc), "validated_outputs": []}
    record["runtime"] = info
    trees = {n: ast.parse(src, mode="eval").body for n, src in recipe["equations"]}
    shapes = {**recipe["inputs"], **{s["name"]: s["axes"] for s in steps}}
    stages = []
    for a, b in zip(starts, ends):
        if a < b:
            needed = set(recipe["outputs"]) | {p for s in steps[b:] for p in s["uses"]}
            stages.append(make_stage(ops, device, compiler, steps[a:b], trees, needed))
    with (nullcontext() if device is None else ops.inference_mode()):
        for seed in seeds:
            host, expected = reference(np, report, recipe, shapes, trees, seed, input_domain)
            inputs = {n: shape_view(v, shapes[n], dims) for n, v in host.items()}
            if device is not None:
                inputs = {n: ops.as_tensor(v, device=device) for n, v in inputs.items()}

            def replay():
                env = inputs.copy()
                for required, produced, function in stages:
                    got = function(*(env[n] for n in required))
                    env.update(zip(produced, got))
                return [env[n] for n in recipe["outputs"]]

            actual = replay()
            synchronize()
            errors = {}
            for name, tensor in zip(recipe["outputs"], actual):
                if device is not None:
                    if tensor.device != device:
                        raise RuntimeError(f"{name}: output on {tensor.device}, requested {device}")
                    tensor = tensor.detach().cpu().numpy()
                if tensor.dtype != np.float32:
                    raise ValueError(f"{name}: expected float32, got {tensor.dtype}")
                if shapes[name] == ["feature", "row"]:
                    tensor = tensor.T
                arr = tensor.reshape(tuple(dims[k] for k in shapes[name]))
                err = float(np.max(np.abs(expected[name] - arr)))
                np.testing.assert_allclose(arr, expected[name], rtol=3e-5, atol=5e-6, equal_nan=False)
                errors[name] = err
            replay()
            synchronize()
            samples = []
            for _ in range(rounds):
                synchronize()
                start = perf_counter_ns()
                actual = replay()
                synchronize()
                samples.append((perf_counter_ns() - start) / 1000)
            record["trials"].append({"seed": seed, "max_abs_error": errors, "samples_us": samples,
                                     "median_us": median(samples)})
    record["status"] = "measured_control" if device is None else "measured_device"
    return record


def add_arguments(p):
    p.add_argument("file", type=Path, nargs="?", default=HERE / "norm_formula.json")
    p.add_argument("--backend", required=True, choices=("numpy-control", "rocm", "ascend"))
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rows", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--cut-after", nargs="+", default=[])
    p.add_argument("--compile", action="store_true", help="compile each logical stage on the requested accelerator")
    p.add_argument("--seeds", nargs="+", type=int, default=[1009, 3011, 5011])
    p.add_argument("--input-domain", choices=("positive", "signed-small-row"), default="positive")
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--output", type=Path)


def run_from_args(args):
    if args.output and args.output.resolve() == args.file.resolve():
        raise ValueError("formula and report must have distinct file paths")
    sizes = {k: v for k, v in (("row", args.rows), ("feature", args.width)) if v is not None}
    recipe = json.loads(args.file.read_text(encoding="utf-8-sig"))
    result = trial(recipe, args.backend, sizes=sizes, cuts=args.cut_after, index=args.device,
                   compile_stages=args.compile, seeds=args.seeds, rounds=args.rounds, input_domain=args.input_domain)
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(args.output, data)
    else:
        print(data, end="")
    if result["status"] == "unavailable":
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run_from_args(parser.parse_args())
