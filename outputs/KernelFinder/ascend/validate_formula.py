"""Run a locally built Ascend C module against a named-axis NumPy FP64 oracle."""
import argparse
import ast
import ctypes
from hashlib import sha256
import json
from pathlib import Path


def reference(recipe, meta, seed):
    import numpy as np

    axes = list(meta["dims"])
    dims = meta["dims"]
    rng = np.random.default_rng(seed)
    inputs = {}
    values = {}
    for name, shape in recipe["inputs"].items():
        a = np.asarray(rng.uniform(.125, 1.125, tuple(dims[k] for k in shape)), dtype=np.float32)
        inputs[name] = a
        perm = [shape.index(k) for k in axes if k in shape]
        values[name] = a.astype(np.float64).transpose(perm).reshape(
            tuple(dims[k] if k in shape else 1 for k in axes))

    def calc(n):
        if isinstance(n, ast.Name):
            return values[n.id]
        if isinstance(n, ast.Constant):
            return np.float64(n.value)
        if isinstance(n, ast.UnaryOp):
            v = calc(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            op = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
            return op[type(n.op)](calc(n.left), calc(n.right))
        v = calc(n.args[0])
        op = n.func.id
        if op == "rsqrt":
            return 1.0 / np.sqrt(v)
        if op in ("exp", "tanh"):
            return getattr(np, op)(v)
        return getattr(np, op)(v, axis=axes.index(n.args[1].value), keepdims=True)

    sources = dict(recipe["equations"])
    for stage in meta["stages"]:
        for x in stage["nodes"]:
            values[x] = calc(ast.parse(sources[x], mode="eval").body)
    expected = {}
    for name in recipe["outputs"]:
        shape = tuple(dims[k] for k in meta["axes"][name])
        expected[name] = inputs[name] if name in inputs else np.asarray(values[name]).reshape(shape)
    return inputs, expected


def execute(path, seed):
    import torch
    import torch_npu  # noqa: F401
    import numpy as np

    meta = json.loads((path / "plan.json").read_text(encoding="utf8"))
    if sha256((path / "program.asc").read_bytes()).hexdigest() != meta["source_sha256"]:
        raise ValueError("wrong generated source")
    data, expected = reference(meta["recipe"], meta, seed)
    lib = ctypes.CDLL(str((path / "program.so").resolve()))
    lib.rkf_run.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
    lib.rkf_run.restype = None
    tensors = []
    for port in meta["slots"]:
        if port["role"] == "input":
            t = torch.from_numpy(data[port["name"]]).to("npu")
        else:
            t = torch.full(port["shape"], float("nan"), device="npu", dtype=torch.float32)
        tensors.append(t)
    ptrs = (ctypes.c_void_p * len(tensors))(*(x.data_ptr() for x in tensors))
    stream = torch.npu.current_stream()
    stream.synchronize()
    lib.rkf_run(ptrs, stream.npu_stream)
    stream.synchronize()
    errors = {}
    for t, port in zip(tensors, meta["slots"], strict=True):
        name = port["name"]
        if port["role"] == "input":
            np.testing.assert_array_equal(t.cpu().numpy(), data[name])
        if port["role"] == "output":
            got, want = t.cpu().numpy(), expected[name]
            if not np.isfinite(got).all() or not np.isfinite(want).all():
                raise ValueError("non-finite result")
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=2e-5, equal_nan=False)
            errors[name] = float(np.abs(got - want).max())
    if set(errors) != set(expected):
        raise ValueError("missing output")
    return dict(seed=seed, device=torch.npu.get_device_name(), source=meta["source_sha256"],
                index=meta["index"], errors=errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    for path in args.paths:
        for seed in (1009, 3011, 5011):
            print(json.dumps(execute(path, seed), allow_nan=False), flush=True)
