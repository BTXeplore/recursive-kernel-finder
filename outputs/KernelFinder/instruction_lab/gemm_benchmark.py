"""Measure native modular-integer GEMMs and hold out paired trials on fresh matrices."""

import argparse
import json
import platform
import random
import subprocess
from contextlib import ExitStack
from datetime import UTC, datetime
from fractions import Fraction
from functools import partial
from hashlib import sha256
from math import comb
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .driver import GPU, Int
from .gemm_candidates import TILES, Plan, plans, select
from .gemm_cuda import Nvrtc, kernel_source, module_images

SHAPES = ((96, 96, 96), (256, 256, 256), (129, 257, 193), (384, 384, 384))  # M,N,K
BITS = (32, 64)
LAYOUTS = ("row", "bt")
TUNE = 5
PAIRS = 25
REPLAYS = 4
SEED = 4060716


def paired_decision(samples, tests):
    """One-sided exact sign test against a 5% speedup, ties counted as failures."""
    wins = sum(100 * a > 105 * b for a, b in samples)
    n = len(samples)
    tail = sum(comb(n, i) for i in range(wins, n + 1))
    return {
        "median_ratio": round(float(median([Fraction(a, b) for a, b in samples])), 6),
        "above_margin": wins,
        "tail_numerator": tail,
        "switch": 20 * tests * tail <= 2**n,
    }


def telemetry():
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw",
            "--format=csv,noheader,nounits",
        ]
        return subprocess.check_output(cmd, encoding="utf-8", timeout=8).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def float_counterexample(cache, library=None):
    """Replay the IEEE binary32 identity-matrix counterexample with the actual CUDA kernel."""
    from array import array

    a = array("f", [0, 0, 1, 2**24])
    b = array("f", [1, 0, 0, 1])
    programs = [Plan(f, "early", 32, "a", "level", "row", "direct") for f in ("ordinary", "seven_cse")]
    source = "".join(kernel_source(p, float_counterexample=True) for p in programs)
    with ExitStack() as stack:
        gpu = GPU(stack, 0)
        compiler = Nvrtc(library)
        image = compiler.compile(source, gpu.arch)
        path = Path(stack.enter_context(TemporaryDirectory(dir=cache))) / "float-counterexample.cubin"
        path.write_bytes(image)
        kernels = gpu.load(path, [p.name for p in programs])
        x, y, z = (gpu.allocate(16) for _ in range(3))
        gpu.upload(x, a)
        gpu.upload(y, b)
        outputs = {}
        for p in programs:
            gpu.poison(z, 4)
            gpu.launch(kernels[p.name], 1, [x, y, z, Int(2), Int(2), Int(2)], p.block)
            outputs[p.formula] = gpu.download(z, 4).tolist()
        if outputs["ordinary"] != a.tolist() or outputs["seven_cse"] != [0, 0, 0, 2**24]:
            raise ValueError(f"unexpected binary32 replay: {outputs}")
        return {
            "gpu": gpu.name,
            "arch": gpu.arch,
            "cuda_driver_api": gpu.driver_version,
            "nvrtc": compiler.version,
            "source": sha256(source.encode()).hexdigest(),
            "cubin": sha256(image).hexdigest(),
            "mnk": [2, 2, 2],
            "input_a": a.tolist(),
            "input_b": b.tolist(),
            "output": outputs,
        }


def _measure_shape(gpu, kernels, by_name, result, rng, idx, seed, fixed, *, full_width):
    import numpy as np

    m, n, k = idx
    # Inputs are initially row-major, transposed copies represent a separate input contract.
    a_dev = {w: gpu.allocate(m * k * w // 8) for w in BITS}
    b_dev = {(w, l): gpu.allocate(k * n * w // 8) for w in BITS for l in LAYOUTS}
    out = {w: gpu.allocate(m * n * w // 8) for w in BITS}

    def data(seed, full=False):
        gen = np.random.default_rng(seed)
        aa = gen.integers(-7, 8, (m, k), dtype=np.int64)
        bb = gen.integers(-7, 8, (k, n), dtype=np.int64)
        reference = aa @ bb
        expected = {}
        for w in BITS:
            dtype = np.dtype(f"uint{w}")
            if full:
                a = np.frombuffer(gen.bytes(m * k * dtype.itemsize), dtype=dtype).copy().reshape(m, k)
                b = np.frombuffer(gen.bytes(k * n * dtype.itemsize), dtype=dtype).copy().reshape(k, n)
                wide = a.astype(object) @ b.astype(object)
                want = (wide % (1 << w)).astype(dtype)
            else:
                a, b, want = aa.astype(dtype), bb.astype(dtype), reference.astype(dtype)
            expected[w] = want.ravel()
            gpu.upload(a_dev[w], a.ravel())
            for layout in LAYOUTS:
                host = (b if layout == "row" else b.T).copy(order="C").ravel()
                gpu.upload(b_dev[w, layout], host)
        return expected

    def launch(p):
        args = [a_dev[p.bits], b_dev[p.bits, p.layout], out[p.bits], Int(m), Int(n), Int(k)]
        gpu.launch(kernels[p.name], p.grid(m, n), args, p.block)

    def validate(names, reference):
        for name in names:
            p = by_name[name]
            gpu.poison(out[p.bits], m * n * (p.bits // 32))
            launch(p)
            raw = gpu.download(out[p.bits], m * n, "I" if p.bits == 32 else "Q")
            if not np.array_equal(np.asarray(raw), reference[p.bits]):
                raise AssertionError(f"GPU output mismatch {name} at shape {idx}")

    def digests(reference):
        return {str(w): sha256(x.tobytes()).hexdigest() for w, x in reference.items()}

    reference = data(seed, full=full_width)
    validate(by_name, reference)
    if full_width:
        result["full_width_check"] = {
            "mnk": idx,
            "seed": seed,
            "kernels": len(by_name),
            "sha256": digests(reference),
        }
        return
    graphs = {}

    def repeated(plan):
        for _ in range(REPLAYS):
            launch(plan)

    for p in by_name.values():
        graphs[p.name] = gpu.capture(partial(repeated, p))

    def timed(name):
        return max(1, round(gpu.time_microseconds(graphs[name]) * 1000 / REPLAYS))

    names = list(by_name)
    times = {name: [] for name in by_name}
    for _ in range(TUNE):
        rng.shuffle(names)
        for name in names:
            times[name].append(timed(name))
    row = {
        "mnk": idx,
        "seed": seed,
        "reference": digests(reference),
        "calibration_ns": times,
        "holdout": [],
    }
    result["shapes"].append(row)
    reference = data(seed + 1)
    row["holdout_reference"] = digests(reference)
    finalists = set()
    for w in BITS:
        for layout in LAYOUTS:
            for tile in (*TILES, None):
                if fixed:
                    pick = fixed[idx, w, layout, tile or "any"]
                else:
                    pick = [
                        select(
                            times,
                            result["resources"],
                            bits=w,
                            layout=layout,
                            tile=tile,
                            family=f,
                        )
                        for f in ("ordinary", "seven")
                    ]
                finalists.update(pick)
                row["holdout"].append(
                    {
                        "bits": w,
                        "layout": layout,
                        "tile": tile or "any",
                        "ordinary": pick[0],
                        "seven": pick[1],
                        "samples_ns": [],
                    }
                )
    validate(sorted(finalists), reference)
    row["holdout_kernels"] = sorted(finalists)
    # Interleave cells across trials and balance AB/BA within each cell.
    orders = [[0, 1] * (PAIRS // 2) + [rng.randrange(2)] for _ in row["holdout"]]
    for order in orders:
        rng.shuffle(order)
    for trial in range(PAIRS):
        indices = list(range(len(orders)))
        rng.shuffle(indices)
        for i in indices:
            block = row["holdout"][i]
            first, second = block["ordinary"], block["seven"]
            if orders[i][trial]:
                b, a = timed(second), timed(first)
            else:
                a, b = timed(first), timed(second)
            block["samples_ns"].append([a, b])
    for block, order in zip(row["holdout"], orders):
        block["seven_first"] = "".join(map(str, order))
        block.update(paired_decision(block["samples_ns"], result["tests"]))
    row["telemetry_end"] = telemetry()


def _attributes(gpu, kernel, block):
    def attr(key):
        return gpu.output("cuFuncGetAttribute", Int, key, kernel).value

    return {
        "regs": attr(4),
        "local_bytes": attr(3),
        "shared_bytes": attr(1),
        "active_blocks": gpu.output(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor", Int, kernel, block, 0
        ).value,
    }


def run(cache, library=None, seed_base=SEED, reverse_shapes=False, confirm=None):
    import numpy as np

    rng = random.Random(seed_base)
    candidates = plans()
    by_name = {p.name: p for p in candidates}
    cells = len(SHAPES) * len(BITS) * len(LAYOUTS) * (len(TILES) + 1)
    result = {
        "schema": 1,
        "utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "seed": seed_base,
        "tune_rounds": TUNE,
        "pairs": PAIRS,
        "launches_per_graph": REPLAYS,
        "tests": cells,
        "axes": ["formula", "fusion", "bits", "tile", "schedule", "layout", "comm"],
        "unit": "ns per kernel, rounded from CUDA event around a graph of repeated launches",
        "telemetry_start": telemetry(),
        "modules": [],
        "resources": {},
        "shapes": [],
    }
    fixed = {}
    if confirm:
        base = json.loads(confirm.read_bytes())
        if base["seed"] == seed_base:
            raise ValueError("confirmation requires a separate seed")
        fixed = {
            (tuple(r["mnk"]), b["bits"], b["layout"], b["tile"]): [b["ordinary"], b["seven"]]
            for r in base["shapes"]
            for b in r["holdout"]
        }
        result["confirmation_of"] = sha256(confirm.read_bytes()).hexdigest()
    with ExitStack() as stack:
        gpu = GPU(stack, 0)
        c = Nvrtc(library)
        result.update(gpu=gpu.name, arch=gpu.arch, cuda_driver_api=gpu.driver_version, nvrtc=c.version)
        kernels = {}
        for group, path, hashes in module_images(candidates, cache, c, gpu.arch):
            kernels.update(gpu.load(path, [p.name for p in group]))
            result["modules"].append(hashes)
        result["resources"] = {p.name: _attributes(gpu, kernels[p.name], p.block) for p in candidates}
        shape_order = reversed(SHAPES) if reverse_shapes else SHAPES
        for s, idx in enumerate(((13, 17, 9), *shape_order)):
            print(
                f"GPU {idx} {'full-width validation' if s == 0 else 'calibration and holdout'}", flush=True
            )
            with ExitStack() as scope:
                gpu.resources = scope
                _measure_shape(
                    gpu, kernels, by_name, result, rng, idx, seed_base + 2 * s, fixed, full_width=s == 0
                )
        gpu.resources = stack
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--nvrtc", help="absolute NVRTC library path")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--reverse-shapes", action="store_true")
    ap.add_argument(
        "--confirm", type=Path, help="freeze both finalists in every cell from this earlier run"
    )
    ap.add_argument(
        "--float-counterexample", action="store_true", help="replay the binary32 rounding example"
    )
    args = ap.parse_args()
    with TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)
        cache.mkdir(parents=True, exist_ok=True)
        if args.float_counterexample:
            result = float_counterexample(cache, args.nvrtc)
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
            print(result["output"])
            return
        result = run(cache, args.nvrtc, args.seed, args.reverse_shapes, args.confirm)
    args.out.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}, {len(result['resources'])} kernels, {result['tests']} paired comparisons.")


if __name__ == "__main__":
    main()
