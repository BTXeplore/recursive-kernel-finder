"""Straight-line signed-unit 2×2 programs and allocation of their scalar temporaries."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations

from .tensor_factors import schemes


@dataclass(frozen=True)
class Step:
    op: str
    a: int
    b: int


@dataclass(frozen=True)
class Program:
    steps: tuple
    outputs: tuple
    products: tuple

    def run(self, inputs):
        values = [0, *inputs]
        if len(values) != 9:
            raise ValueError("expected four row-major entries from each site")

        def read(ref):
            return values[abs(ref)] if ref > 0 else -values[-ref]

        for step in self.steps:
            a, b = read(step.a), read(step.b)
            values.append(a * b if step.op == "mul" else a + b)
        return tuple(read(ref) for ref in self.outputs)


def _pair(a, b):
    pair = tuple(sorted((a, b), key=abs))
    sign = 1 if pair[0] > 0 else -1
    return tuple(sign * x for x in pair), sign


def _linear_forms(rows, emit, share):
    """Replace a repeated signed pair, including its global negative, in every matching form."""
    rows = [list(row) for row in rows]
    while share:
        counts = Counter(_pair(a, b)[0] for row in rows for a, b in combinations(row, 2))
        frequent = [p for p, n in counts.items() if n >= 2]
        if not frequent:
            break
        pair = min(frequent, key=lambda p: (-counts[p], p))
        shared = emit("add", *pair)
        for row in rows:
            for sign in (1, -1):
                a, b = (sign * x for x in pair)
                if a in row and b in row:
                    row.remove(a)
                    row.remove(b)
                    row.append(sign * shared)
                    break
    result = []
    for first, *rest in rows:
        for ref in rest:
            first = emit("add", first, ref)
        result.append(first)
    return result


@cache
def compile_program(formula, schedule):
    if formula not in ("ordinary", "seven_plain", "seven_cse") or schedule not in ("level", "depth"):
        raise ValueError("unknown formula or schedule")
    factors = schemes()["schoolbook" if formula == "ordinary" else "Z"]
    steps = []

    def emit(op, a, b):
        steps.append(Step(op, a, b))
        return 8 + len(steps)

    def refs(row, base):
        return [v * (i + base) for i, v in enumerate(row) if v]

    share = formula == "seven_cse"
    left = _linear_forms([refs(t.left, 1) for t in factors], emit, share)
    right = _linear_forms([refs(t.right, 5) for t in factors], emit, share)
    products = tuple(emit("mul", a, b) for a, b in zip(left, right))
    out_forms = [[t.output[k] * v for t, v in zip(factors, products) if t.output[k]] for k in range(4)]
    outputs = _linear_forms(out_forms, emit, share)
    return ordered(Program(tuple(steps), tuple(outputs), products), schedule)


def ordered(program, schedule):
    if schedule == "level":
        return program
    order = []
    mapping = {i: i for i in range(1, 9)}

    def visit(ref):
        i = abs(ref)
        if i not in mapping:
            op = program.steps[i - 9]
            a, b = visit(op.a), visit(op.b)
            order.append(Step(op.op, a, b))
            mapping[i] = 8 + len(order)
        return mapping[i] if ref > 0 else -mapping[i]

    outputs = tuple(visit(r) for r in program.outputs)
    return Program(tuple(order), outputs, tuple(mapping[r] for r in program.products))


def split_phases(program):
    """Stable topological subsequences before/through products and after products."""
    prepared = set(range(1, 9))
    pre, post = [], []
    for i, step in enumerate(program.steps, 9):
        if step.op == "mul":
            pre.append((i, step))
        elif abs(step.a) in prepared and abs(step.b) in prepared:
            pre.append((i, step))
            prepared.add(i)
        else:
            post.append((i, step))
    return pre, post


def allocate(code, outputs, initial=()):
    """Allocate last-use intervals. Reads finish before the destination is written.

    Input leaves outside the instruction sequence are supplied by the caller. Initial
    virtual results, when present, are live on entry. Outputs survive to the final read.
    """
    code = list(code)
    initial = tuple(initial)
    last = {i: 0 for i in initial}
    for t, (i, op) in enumerate(code, 1):
        last[i] = t
        for r in (op.a, op.b):
            if abs(r) in last:
                last[abs(r)] = t
    for r in outputs:
        if abs(r) in last:
            last[abs(r)] = len(code) + 1
    live = {v: i for i, v in enumerate(initial)}
    slots = dict(live)
    peak = len(live)
    for t, (v, _) in enumerate(code, 1):
        live = {i: s for i, s in live.items() if last[i] > t}
        slot = next(s for s in range(len(live) + 1) if s not in live.values())
        live[v] = slots[v] = slot
        peak = max(peak, len(live))
    return slots, peak


def allocation(program):
    return allocate(enumerate(program.steps, 9), program.outputs)
