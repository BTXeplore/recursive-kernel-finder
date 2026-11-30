"""Measure actual CUDA kernel cuts for residual addition and row-wise RMSNorm.

Requires Python 3.10+, NumPy, CuPy for the installed CUDA version, and a GPU.
Example: python kernel_boundary_probe.py --output boundary_results.json
A adds a residual, B computes each row's reciprocal RMS, C scales the result.
Both the residual sum and the weighted normalized result are observable outputs.
"""

import argparse
import importlib.util
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path
from statistics import median


def load_local_dependencies():
    # The workspace has an isolated CUDA wheel installation. A configured
    # system CuPy installation takes precedence when the script is copied.
    work = Path(__file__).resolve().parent.parent / "work"
    wheels = work / "boundary_deps"
    if importlib.util.find_spec("cupy") is not None or not wheels.is_dir():
        return []
    sys.path.insert(0, str(wheels))
    os.environ.setdefault("CUPY_CACHE_DIR", str(work / "boundary_cache"))
    if os.name == "nt":
        os.environ.setdefault("CUDA_PATH", str(wheels / "nvidia" / "cuda_runtime"))
        bin_dirs = [str(path) for path in (wheels / "nvidia").glob("*/bin")]
        # NVRTC's internal loader looks up its built-ins through the process PATH.
        os.environ["PATH"] = os.pathsep.join([*bin_dirs, os.environ.get("PATH", "")])
        return [os.add_dll_directory(path) for path in bin_dirs]
    return []


_dll_handles = load_local_dependencies()
import cupy as cp
import numpy as np


KERNELS = r"""
#define COLS __COLS__
#define ROW_THREADS __ROW_THREADS__

extern "C" __global__ void add(const float* x, const float* skip, float* r, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = x[i] + skip[i];
}

extern "C" __global__ void scale(const float* r, const float* inv, const float* w,
                                 float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (r[i] * inv[i / COLS]) * w[i % COLS];
}

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

// One cooperative block computes a row's statistic. Optionally fuse A and/or C.
template<bool add_first, bool scale_last>
__device__ void row_op(const float* x, const float* skip, float* r, const float* w,
                       float* inv, float* y) {
    const int tid = threadIdx.x;
    const int base = blockIdx.x * COLS;
    const int lane = tid % 32;
    const int warp = tid / 32;
    constexpr int per_thread = (COLS + ROW_THREADS - 1) / ROW_THREADS;
    __shared__ float partial[ROW_THREADS / 32];
    __shared__ float factor;
    // Keep short rows in registers. For long rows, reuse the observable output r.
    float cached[(scale_last && per_thread <= 32) ? per_thread : 1];
    float sum = 0.0f;
    for (int slot = 0; slot < per_thread; ++slot) {
        int col = slot * ROW_THREADS + tid;
        if (col >= COLS) continue;
        int i = base + col;
        float v = add_first ? x[i] + skip[i] : r[i];
        if (add_first) r[i] = v;
        if (scale_last && per_thread <= 32) cached[slot] = v;
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = warp_sum(lane < ROW_THREADS / 32 ? partial[lane] : 0.0f);
        if (lane == 0) {
            factor = rsqrtf(sum / COLS + __EPS__);
            if (!scale_last) inv[blockIdx.x] = factor;
        }
    }
    if (scale_last) {
        __syncthreads();
        for (int slot = 0; slot < per_thread; ++slot) {
            int col = slot * ROW_THREADS + tid;
            if (col >= COLS) continue;
            float v = per_thread <= 32 ? cached[slot] : r[base + col];
            y[base + col] = (v * factor) * w[col];
        }
    }
}
"""

ROW_ENTRY = """
extern "C" __global__ void {name}(const float* x, const float* skip, float* r,
                                  const float* w, float* inv, float* y) {{
    row_op<{add_first}, {scale_last}>(x, skip, r, w, inv, y);
}}
"""

ROW_MODES = {"B": ("false", "false"), "AB": ("true", "false"),
             "BC": ("false", "true"), "ABC": ("true", "true")}
DEFAULT_SHAPES = [(1, 4096), (128, 4096), (1, 16384), (128, 16384)]
BLOCK_SIZES = (128, 256, 512, 1024)


def contiguous_partitions(ops):
    for cuts in itertools.product((False, True), repeat=len(ops) - 1):
        segments = [ops[0]]
        for cut, op in zip(cuts, ops[1:]):
            if cut:
                segments.append(op)
            else:
                segments[-1] += op
        yield segments


def compile_module(cols, block, epsilon=1e-5):
    source = KERNELS.replace("__COLS__", str(cols)).replace("__ROW_THREADS__", str(block))
    source = source.replace("__EPS__", f"{epsilon:.16e}f")
    for name, (add_first, scale_last) in ROW_MODES.items():
        source += ROW_ENTRY.format(name=name, add_first=add_first, scale_last=scale_last)
    return cp.RawModule(code=source, options=("--std=c++14",))


def input_data(rows, cols, seed=2026, epsilon=1e-5):
    rng = np.random.default_rng(seed)
    x, skip = (rng.standard_normal((rows, cols), dtype=np.float32) for _ in range(2))
    w = rng.uniform(0.5, 1.5, cols).astype(np.float32)
    r_ref = x + skip
    square_mean = np.mean(np.square(r_ref, dtype=np.float64), axis=1, keepdims=True)
    y_ref = (r_ref / np.sqrt(square_mean + epsilon) * w).astype(np.float32)
    x_gpu, skip_gpu, w_gpu = (cp.asarray(v) for v in (x, skip, w))
    arrays = (x_gpu, skip_gpu, cp.empty_like(x_gpu), w_gpu,
              cp.empty(rows, cp.float32), cp.empty_like(x_gpu))
    cp.cuda.Device().synchronize()
    return arrays, r_ref, y_ref


def capture_plan(module, segments, block, arrays, stream, copies, r_ref, y_ref):
    x, skip, r, w, inv, y = arrays
    rows, _ = x.shape
    total = np.int32(x.size)
    grid = ((x.size + 255) // 256,)
    launches = []
    for part in segments:
        if part == "A":
            launches.append((module.get_function("add"), grid, (256,), (x, skip, r, total)))
        elif part == "C":
            launches.append((module.get_function("scale"), grid, (256,), (r, inv, w, y, total)))
        else:
            launches.append((module.get_function(part), (rows,), (block,), arrays))

    def run_once():
        for kernel, blocks, threads, args in launches:
            kernel(blocks, threads, args, stream=stream)

    with stream:
        r.fill(cp.nan)
        inv.fill(cp.nan)
        y.fill(cp.nan)
        run_once()
        stream.synchronize()
        np.testing.assert_array_equal(r.get(), r_ref)
        np.testing.assert_allclose(y.get(), y_ref, rtol=2e-5, atol=3e-6)
        stream.begin_capture()
        for _ in range(copies):
            run_once()
        graph = stream.end_capture()
        graph.launch(stream)
        stream.synchronize()
    return graph


def timed_rounds(graphs, stream, copies, rounds, seed):
    rng = random.Random(seed)
    samples = {key: [] for key in graphs}
    order = list(graphs)
    start, end = cp.cuda.Event(), cp.cuda.Event()
    for _ in range(rounds):
        rng.shuffle(order)
        for key in order:
            start.record(stream)
            graphs[key].launch(stream)
            end.record(stream)
            end.synchronize()
            samples[key].append(float(cp.cuda.get_elapsed_time(start, end)) * 1000 / copies)
    return samples


def probe(rows, cols, copies, tune_rounds, test_rounds, trial):
    arrays, r_ref, y_ref = input_data(rows, cols)
    stream = cp.cuda.Stream(non_blocking=True)
    graphs = {}
    layouts = list(contiguous_partitions("ABC"))
    modules = {block: compile_module(cols, block) for block in BLOCK_SIZES}
    for parts in layouts:
        for block, module in modules.items():
            key = ("|".join(parts), block)
            graphs[key] = capture_plan(module, parts, block, arrays, stream, copies, r_ref, y_ref)

    # Warm up the device, then interleave layouts and thread counts to reduce drift.
    deadline = time.monotonic() + 0.45
    while time.monotonic() < deadline:
        for graph in graphs.values():
            graph.launch(stream)
        stream.synchronize()
    tuning = timed_rounds(graphs, stream, copies, tune_rounds, 3201 + trial)
    finalists = {}
    for parts in layouts:
        layout = "|".join(parts)
        key = min(((layout, b) for b in BLOCK_SIZES), key=lambda k: median(tuning[k]))
        finalists[key] = graphs[key]
    measured = timed_rounds(finalists, stream, copies, test_rounds, 4201 + trial)
    plans = {}
    for (layout, block), values in measured.items():
        plans[layout] = {"row_threads": block, "median_us": median(values), "samples_us": values}

    best = min(plans, key=lambda name: plans[name]["median_us"])
    edges = {}
    for edge, joined in [("A/B", "AB"), ("B/C", "BC")]:
        inside = min((p for p in plans if joined in p), key=lambda p: plans[p]["median_us"])
        across = min((p for p in plans if joined not in p), key=lambda p: plans[p]["median_us"])
        paired = np.subtract(plans[across]["samples_us"], plans[inside]["samples_us"])
        p10, p90 = np.quantile(paired, (0.1, 0.9))
        edges[edge] = {"best_join": inside, "best_cut": across,
                       "cut_minus_join_us": plans[across]["median_us"] - plans[inside]["median_us"],
                       "paired_p10_p90_us": [float(p10), float(p90)]}
    return {"rows": rows, "cols": cols, "best_by_median": best, "plans": plans, "edges": edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save settings and all held-out timing samples as JSON")
    parser.add_argument("--shape", type=int, nargs=2, action="append", metavar=("ROWS", "COLS"),
                        help="Repeatable. COLS must be a positive multiple of 1024.")
    parser.add_argument("--copies", type=int, default=24, help="Serial plan copies per CUDA Graph")
    parser.add_argument("--tune-rounds", type=int, default=9)
    parser.add_argument("--test-rounds", type=int, default=31)
    parser.add_argument("--runs", type=int, default=2, help="Retune, validate and time every layout again")
    args = parser.parse_args()
    shapes = args.shape or DEFAULT_SHAPES
    if min(args.copies, args.tune_rounds, args.test_rounds, args.runs) < 1:
        parser.error("All timing counts must be positive.")
    for rows, cols in shapes:
        if rows < 1 or cols < 1 or cols % 1024 or rows * cols >= 2**31:
            parser.error("Use positive shapes with COLS divisible by 1024 and less than 2^31 elements.")
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    gpu = props["name"]
    if isinstance(gpu, bytes):
        gpu = gpu.decode()
    report = {"device": gpu, "driver_api_version": cp.cuda.runtime.driverGetVersion(),
              "cupy": cp.__version__, "dtype": "float32", "warm_same_buffers": True,
              "copies_per_graph": args.copies, "tune_rounds": args.tune_rounds,
              "test_rounds": args.test_rounds, "block_sizes": BLOCK_SIZES, "runs": []}
    print(gpu, flush=True)
    for trial in range(args.runs):
        cases = []
        for rows, cols in shapes:
            case = probe(rows, cols, args.copies, args.tune_rounds, args.test_rounds, trial)
            cases.append(case)
            times = {name: round(p["median_us"], 3) for name, p in case["plans"].items()}
            print(f"Run {trial + 1}, {rows} x {cols}: {times} -> {case['best_by_median']}", flush=True)
        report["runs"].append({"run": trial + 1, "cases": cases})
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
