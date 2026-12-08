"""Replay cancellation, final-store and subnormal witnesses on the measured CUDA binaries."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .driver import GPU, Int
from .fp32_benchmark import HERE
from .gemm_candidates import plans
from .gemm_cuda import FLOAT_FLAGS, Nvrtc, module_images
from .gemm_program import compile_program

RECORD = HERE / "fp32-witnesses-4060.json"
WITNESSES = {
    "original": ([0, 0, 1, 2**24], [1, 0, 0, 1]),
    "unit_cancellation": ([0, 0, 2**-24, 1], [1, 0, 0, 1]),
    "final_store": ([1, 2**-24, 0, 0], [1, 0, 1, 0]),
    "half_subnormals": ([2**-149, 0, 0, 3 * 2**-149], [0.5, 0, 0, 0.5]),
}


def numerical_oracle(plan, a, b):
    """2x2 has one live panel. Other tile iterations add zero. Compare real-valued zeros equally."""
    import numpy as np

    dtype = np.float32 if plan.bits == 32 else np.float64
    dag = compile_program(plan.formula, plan.schedule)
    v = [dtype(0), *map(dtype, a), *map(dtype, b)]

    def read(ref):
        return v[ref] if ref > 0 else -v[-ref]

    for op in dag.steps:
        lhs, rhs = read(op.a), read(op.b)
        v.append(lhs * rhs if op.op == "mul" else lhs + rhs)
    return np.asarray([read(j) for j in dag.outputs], dtype=np.float32)


def collect(cache):
    import numpy as np

    from .fp32_evidence import measured

    base, _ = measured()
    chosen = [
        p
        for p in plans()
        if p.tile == "a" and p.comm == "direct" and p.layout == "row" and p.schedule == "level"
    ]
    names = {p.name for p in chosen}

    def words(a):
        return [f"{int(x):08x}" for x in np.asarray(a, dtype=np.float32).view(np.uint32)]

    with ExitStack() as stack:
        gpu = GPU(stack, 0)
        if (gpu.name, gpu.arch) != (base["device"], base["arch"]):
            raise ValueError("the FP32 witness run requires the measured GPU")
        compiler = Nvrtc()
        table = {
            "device": gpu.name,
            "arch": gpu.arch,
            "nvrtc": compiler.version,
            "flags": FLOAT_FLAGS,
            "modules": [],
            "examples": {},
        }
        kernels = {}
        groups = [p for p in plans() if p.tile == "a" and p.comm == "direct"]
        for group, path, identity in module_images(groups, cache, compiler, gpu.arch, floating=True):
            if identity not in base["modules"]:
                raise ValueError("unexpected witness binary")
            table["modules"].append(identity)
            kernels.update(gpu.load(path, [p.name for p in group if p.name in names]))
        da, db, dc = [gpu.allocate(16) for _ in range(3)]
        for tag, (a, b) in WITNESSES.items():
            gpu.upload(da, np.asarray(a, dtype=np.float32))
            gpu.upload(db, np.asarray(b, dtype=np.float32))
            outputs = {}
            for p in chosen:
                gpu.poison(dc, 4)
                gpu.launch(kernels[p.name], p.grid(2, 2), [da, db, dc, Int(2), Int(2), Int(2)], p.block)
                out = np.asarray(gpu.download(dc, 4))
                if not np.array_equal(out, numerical_oracle(p, a, b)):
                    raise ValueError(f"GPU differs from scalar rounding replay for {p.name}, {tag}")
                outputs[p.name] = words(out)
            table["examples"][tag] = {
                "a_binary32": words(a),
                "b_binary32": words(b),
                "outputs_binary32": outputs,
            }
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--out", type=Path, help="write a new record; otherwise compare the tracked one")
    args = ap.parse_args()
    with TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)
        cache.mkdir(parents=True, exist_ok=True)
        record = json.dumps(collect(cache), indent=2) + "\n"
    if args.out:
        args.out.write_text(record, encoding="utf-8", newline="\n")
    elif json.loads(record) != json.loads(RECORD.read_bytes()):
        raise ValueError("witness record differs")
    print(f"{len(WITNESSES)} hardware witnesses agree with per-operation CPU rounding.")


if __name__ == "__main__":
    main()
