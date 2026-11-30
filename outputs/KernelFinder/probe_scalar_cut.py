"""Compare the row-scalar cut in norm_formula.json to two existing CUDA layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median

from cache_audit import graphs_for_case
from formula import derive
from norm_add_norm import SOURCE
from regions import BLOCKS, comparison, cp, np


HERE = Path(__file__).resolve().parent
SCALAR = "after_s"
KERNELS = r"""
extern "C" __global__ void scale(const float* x, float* scales) {
    const int base = blockIdx.x * WIDTH;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < WIDTH; j += BLOCK) {
        const float v = x[base + j];
        sum = fmaf(v, v, sum);
    }
    float s = factor(sum);
    if (threadIdx.x == 0) scales[blockIdx.x] = s;
}
extern "C" __global__ void finish(const float* x, const float* skip,
        const float* w1, const float* w2, const float* scales, float* r, float* y) {
    const int base = blockIdx.x * WIDTH;
    const float s = scales[blockIdx.x];
    float values[(WIDTH + BLOCK - 1) / BLOCK], sum = 0.0f;
    for (int j = threadIdx.x, k = 0; j < WIDTH; j += BLOCK, ++k) {
        float v = ((x[base + j] * s) * w1[j]) + skip[base + j];
        r[base + j] = values[k] = v;
        sum = fmaf(v, v, sum);
    }
    float t = factor(sum);
    for (int j = threadIdx.x, k = 0; j < WIDTH; j += BLOCK, ++k)
        y[base + j] = (values[k] * t) * w2[j];
}
"""


def trial(model, rows, block, seed, rounds, sweep_bytes):
    stream = cp.cuda.Stream(non_blocking=True)
    graphs, _, keepalive = graphs_for_case(model, rows, {"ABC": block, "AB|C": block}, seed, stream)
    args, _ = keepalive
    x, skip, w1, w2, _, r, y = args
    code = (SOURCE + KERNELS).replace("@WIDTH@", str(model["hidden_size"])).replace("@BLOCK@", str(block))
    code = code.replace("@EPS@", f"{model['epsilon']:.16e}f")
    module = cp.RawModule(code=code, options=("--std=c++14", "--fmad=false"))
    first, rest = (module.get_function(name) for name in ("scale", "finish"))
    with stream:
        # The baseline has already checked both arrays against its float64 reference.
        expected_r, expected_y = r.get(), y.get()
        scales = cp.full(rows, cp.nan, cp.float32)
        r.fill(cp.nan)
        y.fill(cp.nan)
        def launch():
            first((rows,), (block,), (x, scales), stream=stream)
            rest((rows,), (block,), (x, skip, w1, w2, scales, r, y), stream=stream)
        launch()
        for actual, expected in ((r, expected_r), (y, expected_y)):
            np.testing.assert_array_equal(actual.get().view(np.uint32), expected.view(np.uint32))
        stream.begin_capture()
        launch()
        graphs[SCALAR, 1] = stream.end_capture()
        sweep = cp.ones(sweep_bytes // 4, cp.float32)
        samples = {mode: {layout: [] for layout in (SCALAR, "AB|C", "ABC")}
                   for mode in ("reused", "after_sweep")}
        order = [(mode, layout) for mode, layouts in samples.items() for layout in layouts]
        rng = random.Random(seed)
        start, end = cp.cuda.Event(), cp.cuda.Event()
        for rep in range(rounds + 5):
            rng.shuffle(order)
            for mode, layout in order:
                graph = graphs[layout, 1]
                graph.launch(stream)
                if mode == "after_sweep":
                    cp.add(sweep, np.float32(1), out=sweep)
                start.record(stream)
                graph.launch(stream)
                end.record(stream)
                end.synchronize()
                if rep >= 5:
                    samples[mode][layout].append(1000 * cp.cuda.get_elapsed_time(start, end))
    return {"seed": seed, "bitwise_checked_outputs": ["r", "y"], "samples_us": samples,
            "median_us": {mode: {k: median(v) for k, v in layouts.items()} for mode, layouts in samples.items()},
            "comparisons": {mode: [comparison(layouts, SCALAR, ref) for ref in ("AB|C", "ABC")]
                            for mode, layouts in samples.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=724)
    p.add_argument("--block", type=int, choices=BLOCKS, default=512)
    p.add_argument("--rounds", type=int, default=31)
    p.add_argument("--seeds", nargs="+", type=int, default=[1009, 3011, 5011])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.rows < 1 or args.rounds < 1:
        p.error("rows and rounds must be positive")
    formula = HERE / "norm_formula.json"
    raw = formula.read_bytes()
    recipe = json.loads(raw)
    report = derive(recipe, {"row": args.rows})
    # The CUDA adapter is handwritten. Bind its claim to these exact equations and outputs.
    contract = [list(recipe["axes"]), recipe["inputs"], recipe["equations"], recipe["outputs"]]
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != "3784fac037ff1b7605697135488e3c54a6d287c40d752341f382069498afb339":
        p.error("the CUDA probe implements only the bundled Gemma equations and output contract")
    model = {"hidden_size": report["axis_sizes"]["feature"], "epsilon": 1e-6}
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    sweep_bytes = max(16 * 1024**2, 4 * int(props["l2CacheSize"]))
    record = {"scope": "bundled Gemma norm formula, float32, one CUDA Graph replay",
              "formula_sha256": hashlib.sha256(raw).hexdigest(),
              "sources_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                                 for name in ("probe_scalar_cut.py", "norm_add_norm.py", "cache_audit.py", "formula.py")},
              "rows": args.rows, "cols": model["hidden_size"], "block": args.block, "rounds": args.rounds,
              "gpu": props["name"].decode(), "device_id": cp.cuda.Device().id, "cupy": cp.__version__,
              "cuda_driver": cp.cuda.runtime.driverGetVersion(), "sweep_bytes": sweep_bytes,
              "cuts": report["cuts"], "minimum_cuts_after": report["minimum_cuts_after"],
              "trials": [trial(model, args.rows, args.block, seed, args.rounds, sweep_bytes) for seed in args.seeds]}
    result = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
