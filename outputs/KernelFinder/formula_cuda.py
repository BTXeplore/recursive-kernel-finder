"""Generate and time contiguous kernel partitions of a dense FP32 row formula."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import random
from statistics import median
from tempfile import NamedTemporaryFile

from cut_contract import verify_allocations, verify_interfaces
from formula import derive
from plan_selection import select


HERE = Path(__file__).resolve().parent
OPS = {ast.Add: ("+", operator.add), ast.Sub: ("-", operator.sub),
       ast.Mult: ("*", operator.mul), ast.Div: ("/", operator.truediv)}


def partitions(length, max_kernels, max_plans):
    """Each increasing sequence of proper boundaries is visited exactly once."""
    if length < 1:
        raise ValueError("no live equations to compile")
    limit = length if max_kernels is None else min(length, max_kernels)
    if limit < 1 or max_plans < 1:
        raise ValueError("plan limits must be positive")
    count = sum(math.comb(length - 1, k - 1) for k in range(1, limit + 1))
    if count > max_plans:
        raise ValueError(f"{count} candidates exceed --max-plans {max_plans}, narrow --max-kernels or increase the budget")

    def visit(start, budget):
        yield ((start, length),)
        if budget > 1:
            for stop in range(start + 1, length):
                for rest in visit(stop, budget - 1):
                    yield ((start, stop), *rest)

    return list(visit(0, limit))


@dataclass
class Stage:
    tag: str
    equations: list
    inputs: list
    outputs: list
    source: str


def index_expr(axes, dims):
    position = "0LL"
    for axis in axes:
        coord = "row" if axis == "row" else "j"
        position = f"({position} * {dims[axis]} + {coord})"
    return position


def generate_stage(steps, first, last, trees, shapes, returned, dims, block):
    body = steps[first:last]
    group = [s["name"] for s in body]
    reads = list(dict.fromkeys(v for s in body for v in s["uses"] if v not in group))
    needed = set(returned).union(*(s["uses"] for s in steps[last:]))
    writes = [name for name in group if name in needed]
    ptrs = {name: f"p{i}" for i, name in enumerate([*reads, *writes])}
    args = [("const " if name in reads else "") + f"float* {ptr}" for name, ptr in ptrs.items()]
    tag = f"stage_{first}_{last}"
    width = dims["feature"]
    slots = (width + block - 1) // block
    lines = [f'extern "C" __global__ void {tag}({", ".join(args)}) {{',
             "    const int row = blockIdx.x;"]
    loop = (f"    for (int k = 0, j = threadIdx.x; k < {slots} && j < {width};"
            f" ++k, j += {block})")
    local = {}
    num_reductions = 0

    def emit(node):
        nonlocal num_reductions
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id] + ("[k]" if "feature" in shapes[node.id] else "")
            return f"{ptrs[node.id]}[{index_expr(shapes[node.id], dims)}]"
        if isinstance(node, ast.Constant):
            value = float(node.value)
            if not math.isfinite(value) or abs(value) > 3.4028234663852886e38:
                raise ValueError("constant exceeds finite FP32 range")
            return f"{value:.17e}f"
        if isinstance(node, ast.UnaryOp):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return f"({sign}{emit(node.operand)})"
        if isinstance(node, ast.BinOp):
            return f"({emit(node.left)} {OPS[type(node.op)][0]} {emit(node.right)})"
        fn = node.func.id
        arg = emit(node.args[0])
        if fn in ("exp", "tanh", "rsqrt"):
            return f"{fn}f({arg})"
        acc = f"sum{num_reductions}"
        num_reductions += 1
        lines.extend([f"    float {acc} = 0.0f;", f"{loop} {acc} += {arg};",
                      f"    {acc} = row_sum({acc});"])
        return f"({acc} / {width}.0f)" if fn == "mean" else acc

    for i, name in enumerate(group):
        value = emit(trees[name])
        tmp = f"v{i}"
        local[name] = tmp
        feature = "feature" in shapes[name]
        if feature:
            lines.extend([f"    float {tmp}[{slots}];", f"{loop} {tmp}[k] = {value};"])
        else:
            lines.append(f"    const float {tmp} = {value};")
        if name in writes:
            dst = f"{ptrs[name]}[{index_expr(shapes[name], dims)}]"
            row_guard = "row == 0" if "row" not in shapes[name] else ""
            if feature:
                condition = f"if ({row_guard}) " if row_guard else ""
                lines.append(f"{loop} {condition}{dst} = {tmp}[k];")
            else:
                conditions = " && ".join(x for x in (row_guard, "threadIdx.x == 0") if x)
                lines.append(f"    if ({conditions}) {dst} = {tmp};")
    return Stage(tag, group, reads, writes, "\n".join([*lines, "}"]))


REDUCE = """
__device__ float row_sum(float v) {
    __shared__ float scratch[@BLOCK@];
    unsigned lane = threadIdx.x;
    scratch[lane] = v;
    __syncthreads();
    for (unsigned span = @BLOCK@ / 2; span; span /= 2) {
        if (lane < span) scratch[lane] += scratch[lane + span];
        __syncthreads();
    }
    v = scratch[0];
    __syncthreads();
    return v;
}
"""


def lower(recipe, sizes=None, block=256, max_kernels=None, max_plans=256):
    report = derive(recipe, sizes)
    dims = report["axis_sizes"]
    if set(dims) != {"row", "feature"}:
        raise ValueError("CUDA row lowering requires named dimensions row and feature")
    if any(e["axis"] != "feature" for e in report["reductions"]):
        raise ValueError("CUDA row lowering supports feature-axis reductions only")
    if block not in (32, 64, 128, 256, 512, 1024):
        raise ValueError("block must be a power of two from 32 to 1024")
    if max(dims.values()) >= 2**31 - block:
        raise ValueError("axis exceeds the CUDA loop index range")
    steps = report["steps"]
    plans = partitions(len(steps), max_kernels, max_plans)
    shapes = {**recipe["inputs"], **{s["name"]: s["axes"] for s in steps}}
    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}
    unique = sorted({pair for plan in plans for pair in plan})
    stages = {pair: generate_stage(steps, *pair, trees, shapes, recipe["outputs"], dims, block)
              for pair in unique}
    for plan in plans:
        verify_interfaces(steps, recipe["inputs"], recipe["outputs"],
                          ((stages[p].equations, stages[p].inputs, stages[p].outputs) for p in plan))
    return report, shapes, trees, stages, plans


def reference(np, report, recipe, shapes, trees, seed, input_domain):
    """Evaluate the same allowed AST via independent FP64 NumPy operations."""
    dims = report["axis_sizes"]
    rng = np.random.default_rng(seed)
    host = {}
    for n, axes in recipe["inputs"].items():
        shape = tuple(dims[a] for a in axes)
        if input_domain == "signed-small-row" and len(axes) == 2:
            value = rng.normal(size=shape)
            first_row = [slice(None)] * 2
            first_row[axes.index("row")] = 0
            value[tuple(first_row)] *= 1e-3
        else:
            value = rng.uniform(0.125, 1.125, shape)
        host[n] = np.asarray(value, dtype=np.float32)
    def align(a, axes):
        if axes == ["feature", "row"]:
            a = a.T
        return a.reshape(tuple(dims[k] if k in axes else 1 for k in ("row", "feature")))
    vals = {n: align(a.astype(np.float64), shapes[n]) for n, a in host.items()}
    def evaluate(node):
        if isinstance(node, ast.Name):
            return vals[node.id]
        if isinstance(node, ast.Constant):
            return np.float64(node.value)
        if isinstance(node, ast.UnaryOp):
            x = evaluate(node.operand)
            return -x if isinstance(node.op, ast.USub) else x
        if isinstance(node, ast.BinOp):
            return OPS[type(node.op)][1](evaluate(node.left), evaluate(node.right))
        op = node.func.id
        a = evaluate(node.args[0])
        if op == "rsqrt":
            return 1 / np.sqrt(a)
        if op in ("exp", "tanh"):
            return getattr(np, op)(a)
        return getattr(np, op)(a, axis=1, keepdims=True)
    for step in report["steps"]:
        n = step["name"]
        vals[n] = evaluate(trees[n])
    expected = {}
    for n in recipe["outputs"]:
        arr = np.asarray(vals[n])
        if shapes[n] == ["feature", "row"]:
            arr = arr.T
        expected[n] = arr.reshape(tuple(dims[k] for k in shapes[n]))
        if not np.isfinite(expected[n]).all():
            raise ValueError(f"nonfinite reference for {n} with generated inputs, seed {seed}")
    return host, expected


def benchmark(recipe, sizes, block, max_kernels, max_plans, rounds, seeds, input_domain="positive", emit_cu=None):
    if rounds < 1 or not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
        raise ValueError("rounds must be positive and seeds must be distinct nonnegative integers")
    if input_domain not in ("positive", "signed-small-row"):
        raise ValueError("invalid input domain")
    report, shapes, trees, stages, plans = lower(recipe, sizes, block, max_kernels, max_plans)
    from regions import cp, np
    dims = report["axis_sizes"]
    src = REDUCE.replace("@BLOCK@", str(block)) + "\n".join(stage.source for stage in stages.values()) + "\n"
    options = ("--std=c++14", "--fmad=false")
    module = cp.RawModule(code=src, options=options)
    kernels = {k: module.get_function(s.tag) for k, s in stages.items()}
    names = {k: "/".join(stages[p].tag for p in k) for k in plans}
    candidates = {names[p]: {"segments": [stages[i].equations for i in p], "trials": []} for p in plans}
    stream = cp.cuda.Stream(non_blocking=True)
    for seed in seeds:
        host, expected = reference(np, report, recipe, shapes, trees, seed, input_domain)
        with stream:
            buffers = {n: cp.asarray(v) for n, v in host.items()}
            for s in stages.values():
                for n in s.outputs:
                    if n not in buffers:
                        buffers[n] = cp.empty(tuple(dims[a] for a in shapes[n]), dtype=cp.float32)
            verify_allocations(buffers, shapes, dims)
            calls = {k: (kernels[k], tuple(buffers[n] for n in s.inputs + s.outputs)) for k, s in stages.items()}
            def launch(plan):
                for stage in plan:
                    fn, args = calls[stage]
                    fn((dims["row"],), (block,), args, stream=stream)
            graphs = {}
            for p in plans:
                for n in set(buffers) - set(host):
                    buffers[n].fill(cp.nan)
                launch(p)
                errors = {}
                for n, ref in expected.items():
                    actual = buffers[n].get()
                    if not np.isfinite(actual).all():
                        raise ValueError(f"nonfinite CUDA output {n} in {names[p]} with seed {seed}")
                    np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=1e-4, err_msg=f"{names[p]} / {n}")
                    errors[n] = float(np.max(np.abs(actual - ref)))
                candidates[names[p]]["trials"].append({"seed": seed, "max_abs_error": errors, "samples_us": []})
                stream.begin_capture()
                launch(p)
                graphs[p] = stream.end_capture()
            order = list(plans)
            shuffle = random.Random(seed)
            start, end = cp.cuda.Event(), cp.cuda.Event()
            for rep in range(rounds + 3):
                shuffle.shuffle(order)
                for p in order:
                    graph = graphs[p]
                    graph.launch(stream)
                    start.record(stream)
                    graph.launch(stream)
                    end.record(stream)
                    end.synchronize()
                    if rep >= 3:
                        candidates[names[p]]["trials"][-1]["samples_us"].append(1000 * cp.cuda.get_elapsed_time(start, end))
            # Drop old captures while all buffers used by those graphs are still alive.
            graphs.clear()
    ranking = []
    for i, seed in enumerate(seeds):
        for c in candidates.values():
            trial = c["trials"][i]
            trial["median_us"] = median(trial["samples_us"])
        ordered = sorted(candidates, key=lambda n: candidates[n]["trials"][i]["median_us"])
        ranking.append({"seed": seed, "by_median": ordered})
    attributes = ("num_regs", "local_size_bytes", "shared_size_bytes", "max_threads_per_block")
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    if emit_cu is not None:
        write_atomic(emit_cu, src)
    return {"schema": 1, "backend": "cuda_fp32_row", "recipe": recipe, "shape": dims, "block": block,
            "outputs": recipe["outputs"], "rounds": rounds, "timing": "same graph primed, single CUDA Graph replay, randomized order, CUDA events",
            "validation": {"reference": "numpy_float64", "atol": 2e-5, "rtol": 1e-4, "seeds": seeds,
                           "input_domain": input_domain, "stage_interfaces_checked": True,
                           "dense_disjoint_allocations_checked": True,
                           "input_distribution": ("2-axis arrays: standard normal, first row scaled by 0.001; other inputs: uniform [0.125, 1.125)"
                                                  if input_domain == "signed-small-row" else "independent uniform [0.125, 1.125)")},
            "gpu": props["name"].decode(), "cuda_driver": cp.cuda.runtime.driverGetVersion(),
            "cupy": cp.__version__, "compile_options": options, "cuda_source_sha256": hashlib.sha256(src.encode()).hexdigest(),
            "cuda_source_file": Path(emit_cu).name if emit_cu is not None else None,
            "launch": {"grid": [dims["row"], 1, 1], "threads": [block, 1, 1], "dynamic_shared_bytes": 0,
                       "symbols": "candidate key lists extern C symbols in execution order, separated by /",
                       "arguments": "each symbol takes FP32 contiguous device pointers in reads then writes order",
                       "buffers": {n: {"axes": axes, "shape": [dims[a] for a in axes]} for n, axes in shapes.items()},
                       "contract": "use distinct buffers per name, keep all buffers live through the last stage, launch on one ordered stream"},
            "stages": {s.tag: {"equations": s.equations, "reads": s.inputs, "writes": s.outputs,
                               "compiled_resources": {a: kernels[k].attributes[a] for a in attributes}}
                       for k, s in stages.items()},
            "candidate_count": len(plans), "candidates": candidates, "ranking": ranking}


def add_arguments(parser):
    parser.add_argument("file", nargs="?", type=Path, default=HERE / "norm_formula.json")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--max-kernels", type=int)
    parser.add_argument("--max-plans", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1009, 3011])
    parser.add_argument("--input-domain", choices=("positive", "signed-small-row"), default="positive")
    parser.add_argument("--emit-cu", type=Path, help="write the exact CUDA translation unit that was compiled")
    parser.add_argument("--output", type=Path)


def write_atomic(path, content):
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        temporary.write_bytes(content.encode("utf-8"))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_from_args(args):
    paths = [p.resolve() for p in (args.file, args.output, args.emit_cu) if p is not None]
    if len(paths) != len(set(paths)):
        raise ValueError("formula, CUDA source and report must have distinct file paths")
    recipe = json.loads(args.file.read_text(encoding="utf-8-sig"))
    sizes = {k: v for k, v in (("row", args.rows), ("feature", args.width)) if v is not None}
    record = benchmark(recipe, sizes, args.block, args.max_kernels, args.max_plans, args.rounds, args.seeds,
                       args.input_domain, args.emit_cu)
    record["decision"] = select(record)
    data = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        write_atomic(args.output, data + "\n")
        print(f"{record['candidate_count']} validated CUDA layouts -> {args.output}")
    else:
        print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        run_from_args(parser.parse_args())
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
