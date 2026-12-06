"""Exact replay and operation counts for signed-unit bilinear programs."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from operator import index
from pathlib import Path
from types import MappingProxyType


HERE = Path(__file__).resolve().parent
DATA = HERE / "alphatensor-2x2.json"


@dataclass(frozen=True)
class Factor:
    left: tuple[int, ...]
    right: tuple[int, ...]
    output: tuple[int, ...]


def representative(value, domain):
    value = index(value)
    if domain == "Z":
        return value
    if domain == "F2":
        return value % 2
    raise ValueError(f"unknown arithmetic domain {domain!r}")


def _checked_terms(terms, shape):
    shape = tuple(map(index, shape))
    if len(shape) != 3 or any(n < 0 for n in shape):
        raise ValueError("expected three nonnegative dimensions")
    result = []
    for term in terms:
        rows = (term.left, term.right, term.output)
        if tuple(map(len, rows)) != shape:
            raise ValueError("factor dimensions disagree with the specification")
        result.append(Factor(*(tuple(map(index, row)) for row in rows)))
    return tuple(result)


def mismatch(terms, shape, target, domain):
    """First failing coefficient and its values, or None. Only accepts bilinear factors."""
    representative(0, domain)
    terms = _checked_terms(terms, shape)
    for i, j, k in product(*(range(n) for n in shape)):
        got = representative(sum(t.left[i] * t.right[j] * t.output[k] for t in terms), domain)
        want = representative(target(i, j, k), domain)
        if got != want:
            return i, j, k, got, want
    return None


def matmul_coefficient(i, j, k):
    return int(i % 2 == j // 2 and k == (i // 2) * 2 + j % 2)


def basis(size, i):
    return tuple(int(j == i) for j in range(size))


def schoolbook():
    return tuple(Factor(basis(4, 2*i+h), basis(4, 2*h+j), basis(4, 2*i+j))
                 for i, h, j in product(range(2), repeat=3))


def read_columns(tables):
    """The source's W rows index (column, row); the public target indexes (row, column)."""
    u, v, wt = tables
    if any(len(table) != 4 for table in (u, v, wt)):
        raise ValueError("expected four coordinates per factor matrix")
    rank = len(u[0])
    if not rank or any(len(row) != rank for table in tables for row in table):
        raise ValueError("all factor matrices must have the same positive number of columns")
    w = [wt[0], wt[2], wt[1], wt[3]]
    return tuple(Factor(a, b, c) for a, b, c in zip(zip(*u), zip(*v), zip(*w)))


@lru_cache(maxsize=1)
def schemes():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    result = {"schoolbook": schoolbook()}
    for domain in ("Z", "F2"):
        terms = read_columns(data["archives"][domain]["factors"])
        bad = mismatch(terms, (4, 4, 4), matmul_coefficient, domain)
        if bad is not None:
            raise ValueError(f"invalid {domain} witness at {bad}")
        result[domain] = terms
    return MappingProxyType(result)


def additions(terms, outputs):
    """Separate linear forms, free copies/signs, unit coefficients, no common-subexpression reuse."""
    def count(row):
        if any(abs(c) > 1 for c in row):
            raise ValueError("non-unit scales require an explicit multiplication cost")
        return max(0, sum(c != 0 for c in row) - 1)

    ins = sum(count(t.left) + count(t.right) for t in terms)
    return ins + sum(count([t.output[k] for t in terms]) for k in range(outputs))


def choose(domain, mul_weight, add_weight):
    """Choose among certificates valid in the requested ring, with schoolbook first on ties."""
    mul_weight, add_weight = index(mul_weight), index(add_weight)
    if min(mul_weight, add_weight) < 0:
        raise ValueError("operation weights must be nonnegative")
    costs = {}
    for name, terms in schemes().items():
        if mismatch(terms, (4, 4, 4), matmul_coefficient, domain) is None:
            costs[name] = len(terms) * mul_weight + additions(terms, 4) * add_weight
    return min(costs, key=costs.get), costs


def execute(terms, left, right, outputs, domain):
    """Execute the factor program, skipping zero weights and implementing ±1 by copy or sign."""
    left, right = tuple(map(index, left)), tuple(map(index, right))
    terms = _checked_terms(terms, (len(left), len(right), outputs))
    representative(0, domain)

    def scale(weight, value):
        if weight == 1:
            return value
        if weight == -1:
            return -value
        return weight * value

    def linear_form(weights, values):
        summands = (scale(w, v) for w, v in zip(weights, values, strict=True) if w)
        first = next(summands, 0)
        return sum(summands, first)

    products = [linear_form(t.left, left) * linear_form(t.right, right) for t in terms]
    return tuple(representative(linear_form((t.output[k] for t in terms), products), domain)
                 for k in range(outputs))


def check_seven_axis_formula(expr):
    """Compile the two-site grammar (sum of left-linear times right-linear forms) into factors."""
    def linear(node, offset):
        if node.kind == "var" and offset <= node.a < offset + 2:
            return basis(2, node.a - offset)
        if node.kind == "add":
            return tuple(a+b for a,b in zip(linear(node.a, offset), linear(node.b, offset)))
        raise ValueError("operand is outside its site's linear grammar")

    def terms(node):
        if node.kind == "add":
            return terms(node.a) + terms(node.b)
        if node.kind == "mul":
            return [Factor(linear(node.a, 0), linear(node.b, 2), (1,))]
        raise ValueError("expected a sum of separated products")

    factors = terms(expr)
    if mismatch(factors, (2, 2, 1), lambda i,j,k: 1, "Z") is not None:
        raise ValueError("formula disagrees with the all-ones bilinear kernel")
    return tuple(factors)


def check_archives(directory):
    """Optional upstream reproduction. The ordinary offline verifier uses only the standard library."""
    import numpy as np

    data = json.loads(DATA.read_text(encoding="utf-8"))
    for record in data["archives"].values():
        path = directory / record["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"archive digest mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as archive:
            if archive[data["key"]].tolist() != record["factors"]:
                raise ValueError(f"factor table differs from {path.name}")


def lean_data():
    names = {"schoolbook": "ordinary", "Z": "fromIntegerArchive", "F2": "fromBinaryArchive"}
    lines = ["/- Generated from alphatensor-2x2.json. Source tables by Fawzi et al., DeepMind,",
             "   CC BY 4.0. Output coordinates converted from transposed to row-major AB. -/",
             "import TensorFactorSpec", "", "namespace TensorFactor", ""]
    for name, factors in schemes().items():
        lines.append(f"def {names[name]} : List Factor := [")
        rows = [f"  ⟨{list(t.left)}, {list(t.right)}, {list(t.output)}⟩" for t in factors]
        lines.append(",\n".join(rows) + "]")
        lines.append("")
    return "\n".join(lines + ["end TensorFactor", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("Z", "F2"), default="Z")
    parser.add_argument("--mul-weight", type=int, default=1)
    parser.add_argument("--add-weight", type=int, default=1)
    parser.add_argument("--check-archives", type=Path, help="directory holding the two pinned AlphaTensor NPZs")
    args = parser.parse_args()
    if args.check_archives:
        check_archives(args.check_archives)
    name, costs = choose(args.domain, args.mul_weight, args.add_weight)
    print(json.dumps({"arithmetic": args.domain, "weighted_operation_counts": costs, "selected": name}))


if __name__ == "__main__":
    main()
