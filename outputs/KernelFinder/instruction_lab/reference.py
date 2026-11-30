"""FP64 scalar reference for the teaching backend's formula subset."""
from array import array
import ast
from functools import cache
from math import fsum, sqrt
import operator
import random

from .planner import element_count


OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def make_inputs(recipe, dimensions, seed):
    rng = random.Random(seed)
    return {name: array("f", (rng.uniform(-1, 1) if axes == ["row", "feature"]
                             else rng.uniform(0.25, 1.25)
                             for _ in range(element_count(axes, dimensions))))
            for name, axes in recipe["inputs"].items()}


def evaluate(recipe, dimensions, shapes, host):
    rows, width = dimensions["row"], dimensions["feature"]
    trees = {name: ast.parse(expr, mode="eval").body for name, expr in recipe["equations"]}

    def value(name, row, col):
        axes = shapes[name]
        return compute(name, row if "row" in axes else 0, col if "feature" in axes else 0)

    @cache
    def compute(name, row, col):
        if name in host:
            index = row * width + col if shapes[name] == ["row", "feature"] else row + col
            return float(host[name][index])
        return expression(trees[name], row, col)

    def expression(node, row, col):
        if isinstance(node, ast.Name):
            return value(node.id, row, col)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            operand = expression(node.operand, row, col)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp):
            return OPS[type(node.op)](expression(node.left, row, col),
                                       expression(node.right, row, col))
        method = node.func.id
        inner = node.args[0]
        if method == "rsqrt":
            return 1 / sqrt(expression(inner, row, col))
        total = fsum(expression(inner, row, index) for index in range(width))
        return total / width if method == "mean" else total

    return {name: [value(name, row, col)
                   for row in range(rows if "row" in shapes[name] else 1)
                   for col in range(width if "feature" in shapes[name] else 1)]
            for name in recipe["outputs"]}
