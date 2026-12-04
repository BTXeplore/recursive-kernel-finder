"""FP64 reference evaluator for row formulas (fast NumPy path + pure-stdlib fallback)."""
from array import array
import ast
from math import exp, fsum, sqrt, tanh
import operator
import random

try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure stdlib fallback
    _np = None

from .planner import element_count


OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def make_inputs(recipe, dimensions, seed):
    rng = random.Random(seed)
    return {name: array("f", (rng.uniform(-1, 1) if axes == ["row", "feature"]
                             else rng.uniform(0.25, 1.25)
                             for _ in range(element_count(axes, dimensions))))
            for name, axes in recipe["inputs"].items()}


def _evaluate_numpy(recipe, dimensions, shapes, host):
    np = _np
    rows, width = dimensions["row"], dimensions["feature"]
    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}

    def to_grid(buf, axes):
        arr = np.frombuffer(buf, dtype=np.float32).astype(np.float64)
        if axes == ["row", "feature"]:
            return arr.reshape(rows, width)
        if axes == ["feature", "row"]:
            return arr.reshape(width, rows).T
        if axes == ["row"]:
            return arr.reshape(rows, 1)
        if axes == ["feature"]:
            return arr.reshape(1, width)
        return arr.reshape(1, 1)

    vals = {name: to_grid(buf, shapes[name]) for name, buf in host.items()}

    def eval_node(node):
        if isinstance(node, ast.Name):
            return vals[node.id]
        if isinstance(node, ast.Constant):
            return np.float64(node.value)
        if isinstance(node, ast.UnaryOp):
            operand = eval_node(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp):
            return OPS[type(node.op)](eval_node(node.left), eval_node(node.right))
        method = node.func.id
        operand = eval_node(node.args[0])
        if method == "rsqrt":
            return 1.0 / np.sqrt(operand)
        if method == "exp":
            return np.exp(operand)
        if method == "tanh":
            return np.tanh(operand)
        if method == "sum":
            return np.sum(operand, axis=1, keepdims=True)
        if method == "mean":
            return np.mean(operand, axis=1, keepdims=True)
        raise ValueError(f"reference does not support {method}")

    for name, _ in recipe["equations"]:
        vals[name] = eval_node(trees[name])

    result = {}
    for name in recipe["outputs"]:
        axes = shapes[name]
        arr = np.broadcast_to(
            vals[name],
            (rows if "row" in axes else 1, width if "feature" in axes else 1),
        )
        if axes == ["feature", "row"]:
            arr = arr.T
        result[name] = arr.reshape(-1).tolist()
    return result


def _evaluate_python(recipe, dimensions, shapes, host):
    """Row-streaming pure-Python FP64 evaluator (O(width) memory, no external deps)."""
    rows, width = dimensions["row"], dimensions["feature"]
    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}
    out_lists = {name: [] for name in recipe["outputs"]}
    feature_inputs = {
        name: [float(v) for v in host[name]]
        for name, axes in shapes.items()
        if name in host and axes == ["feature"]
    }
    scalar_inputs = {
        name: float(host[name][0])
        for name, axes in shapes.items()
        if name in host and axes == []
    }

    for row in range(rows):
        row_vals = {}
        for name, buf in host.items():
            axes = shapes[name]
            if axes == ["row", "feature"]:
                start = row * width
                row_vals[name] = [float(v) for v in buf[start:start + width]]
            elif axes == ["row"]:
                row_vals[name] = float(buf[row])
            elif axes == ["feature"]:
                row_vals[name] = feature_inputs[name]
            elif axes == []:
                row_vals[name] = scalar_inputs[name]
            else:
                raise ValueError(f"unsupported input axes for pure-Python reference: {axes}")

        def eval_node(node):
            if isinstance(node, ast.Name):
                return row_vals[node.id]
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.UnaryOp):
                operand = eval_node(node.operand)
                if isinstance(node.op, ast.UAdd):
                    return operand
                return [-v for v in operand] if isinstance(operand, list) else -operand
            if isinstance(node, ast.BinOp):
                fn = OPS[type(node.op)]
                left, right = eval_node(node.left), eval_node(node.right)
                if isinstance(left, list) and isinstance(right, list):
                    return [fn(a, b) for a, b in zip(left, right)]
                if isinstance(left, list):
                    return [fn(a, right) for a in left]
                if isinstance(right, list):
                    return [fn(left, b) for b in right]
                return fn(left, right)
            method = node.func.id
            operand = eval_node(node.args[0])
            if method == "rsqrt":
                return [1.0 / sqrt(v) for v in operand] if isinstance(operand, list) else 1.0 / sqrt(operand)
            if method == "exp":
                return [exp(v) for v in operand] if isinstance(operand, list) else exp(operand)
            if method == "tanh":
                return [tanh(v) for v in operand] if isinstance(operand, list) else tanh(operand)
            if method in ("sum", "mean"):
                total = fsum(operand) if isinstance(operand, list) else operand * width
                return total / width if method == "mean" else total
            raise ValueError(f"reference does not support {method}")

        for name, _ in recipe["equations"]:
            val = eval_node(trees[name])
            if "feature" in shapes[name] and not isinstance(val, list):
                val = [val] * width
            row_vals[name] = val

        for name in recipe["outputs"]:
            axes = shapes[name]
            if "row" not in axes and row > 0:
                continue
            val = row_vals[name]
            if isinstance(val, list):
                out_lists[name].extend(val)
            else:
                out_lists[name].append(val)
    return out_lists


def evaluate(recipe, dimensions, shapes, host, pure_python=False):
    if _np is not None and not pure_python:
        return _evaluate_numpy(recipe, dimensions, shapes, host)
    return _evaluate_python(recipe, dimensions, shapes, host)
