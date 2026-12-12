"""Replay all new guard-bit programs on GPU or recompute their CPU receipts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .bench import check_numpy
from .discover import SIZE, target
from .guarded import alternative, emit


def verify(cuda=False):
    seed, depth, width = 1013, 7, 131
    data = np.random.default_rng(seed).integers(0, 2**32, (depth, 4, width), dtype=np.uint32)
    data[:, :, :4] = 0
    for j in range(4):
        data[0, j//2, j], data[0, 2+j%2, j] = 1, 1 << 31
    data[:, :, -1] = 0xffffffff
    if cuda:
        import cupy as cp
        inp, out = cp.asarray(data), cp.empty((2, width), dtype=cp.uint32)
    keys = [k for k in range(SIZE) if alternative(target(k)) is not None]
    code, answers = sha256(), sha256()
    for start in range(0, len(keys), 16):
        group = keys[start:start+16]
        # Change only the public entry name to compile a group in one module.
        src = "".join(emit(target(k)).replace("void run(", f"void run_{k}(") for k in group)
        code.update(src.encode())
        if cuda:
            mod = cp.RawModule(code=src, options=("--std=c++17",))
        for k in group:
            expected = check_numpy(data, target(k))
            answers.update(expected.tobytes())
            if cuda:
                out.fill(0xdeadbeef)
                mod.get_function(f"run_{k}")((2,), (128,), (inp, out, np.uint32(width), np.uint32(depth)))
                np.testing.assert_array_equal(out.get(), expected, err_msg=f"target {k}")
    result = dict(keys=len(keys), input_shape=list(data.shape), seed=seed,
                  input_sha256=sha256(data.tobytes()).hexdigest(), code_sha256=code.hexdigest(),
                  expected_sha256=answers.hexdigest())
    if cuda:
        np.testing.assert_array_equal(inp.get(), data)
        result["device"] = dict(name=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                                driver=cp.cuda.runtime.driverGetVersion(), nvrtc=list(cp.cuda.nvrtc.getVersion()),
                                cupy=cp.__version__, bitwise_checked=len(keys), input_preserved=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.cuda), indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(result+"\n")
    print(result)
