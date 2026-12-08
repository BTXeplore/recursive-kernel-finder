"""Exact-integer forward bounds for binary32 GEMM input/output and RN scalar instructions."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from .gemm_candidates import TILES
from .gemm_program import compile_program, split_phases


@dataclass(frozen=True)
class Domain:
    # Inputs are stored binary32, with |a| <= a_cap/2**a_scale and the indicated dyadic grid.
    a_cap: int
    a_scale: int
    b_cap: int
    b_scale: int

    def __post_init__(self):
        if min(self.a_cap, self.b_cap) < 0 or not (0 <= self.a_scale <= 149 and 0 <= self.b_scale <= 149):
            raise ValueError("invalid input magnitude or binary32 grid")


DOMAINS = {
    "grid": Domain(16, 4, 16, 4),
    "unit": Domain(1 << 149, 149, 1 << 149, 149),
    "wide": Domain(16 << 149, 149, 16 << 149, 149),
}
BUDGETS = (Fraction(0), Fraction(1, 1 << 14), Fraction(1, 256), Fraction(1, 4), Fraction(16))
FORMATS = {32: (24, 149, 104), 64: (53, 1074, 971)}


@dataclass(frozen=True)
class Bound:
    scale: int
    mag: int
    err: int = 0
    finite: bool = True


def spacing(bits, scale, magnitude):
    precision, subscale, _ = FORMATS[bits]
    return 1 << max(0, magnitude.bit_length() - precision, scale - subscale)


def round_integer(value, bits, scale):
    """Round a scaled signed integer to nearest, ties to even. Reject overflow."""
    precision, _, emax = FORMATS[bits]
    stride = spacing(bits, scale, abs(value))
    q, r = divmod(abs(value), stride)
    q += 2 * r > stride or (2 * r == stride and q % 2 == 1)
    magnitude = q * stride
    if magnitude > ((1 << precision) - 1) << (emax + scale):
        raise OverflowError("rounded value exceeds the finite format")
    return -magnitude if value < 0 else magnitude


def rounded(x, bits):
    precision, _, emax = FORMATS[bits]
    limit = ((1 << precision) - 1) << (emax + x.scale)
    err = x.err + spacing(bits, x.scale, x.mag + x.err) // 2
    return Bound(x.scale, x.mag, err, x.finite and x.mag + err <= limit)


def operator(a, b, multiply, bits):
    finite = a.finite and b.finite
    if multiply:
        raw = Bound(a.scale + b.scale, a.mag * b.mag, a.mag * b.err + b.mag * a.err + a.err * b.err, finite)
    else:
        if a.scale != b.scale:
            raise ValueError("addition requires like dyadic units")
        raw = Bound(a.scale, a.mag + b.mag, a.err + b.err, finite)
    return rounded(raw, bits)


def _phase(code, values, bits):
    for i, op in code:
        values[i] = operator(values[abs(op.a)], values[abs(op.b)], op.op == "mul", bits)
    return values


@cache
def certificate(formula, schedule, fusion, bits, iterations, domain):
    if iterations < 0 or fusion not in ("early", "late"):
        raise ValueError("invalid contraction")
    p = compile_program(formula, schedule)
    values = {
        i + 1: Bound(domain.a_scale, domain.a_cap) if i < 4 else Bound(domain.b_scale, domain.b_cap)
        for i in range(8)
    }
    pre, post = split_phases(p)
    if fusion == "early":
        values = _phase(enumerate(p.steps, 9), values, bits)
        refs = tuple(abs(j) for j in p.outputs)
    else:
        values = _phase(pre, values, bits)
        refs = p.products
    scale = domain.a_scale + domain.b_scale
    sums = {j: Bound(scale, 0) for j in refs}
    for _ in range(iterations):
        sums = {j: operator(sums[j], values[j], False, bits) for j in refs}
    if fusion == "late":
        _phase(post, sums, bits)
    result = [sums[abs(j)] for j in p.outputs]
    # Early and late outputs are already in the working format. FP64 needs one FP32 store.
    if bits == 64:
        result = [rounded(x, 32) for x in result]
    if not all(x.finite and x.scale == scale for x in result):
        return None
    return Fraction(max(x.err for x in result), 1 << scale)


def bound_for(plan, k, domain):
    if k <= 0:
        raise ValueError("K must be positive")
    kp = TILES[plan.tile][-1]
    iterations = ((k + 2 * kp - 1) // (2 * kp)) * kp
    return certificate(plan.formula, plan.schedule, plan.fusion, plan.bits, iterations, domain)


def check_inputs(array, cap, scale):
    """Check the stored bits, including subnormals, without rounding the specified contract."""
    import numpy as np

    a = np.asarray(array)
    if a.dtype != np.float32:
        return False
    raw = a.view(np.uint32) & 0x7FFFFFFF
    exponent = (raw >> 23).astype(np.int32)
    if np.any(exponent == 255):
        return False
    fraction = raw & 0x7FFFFF
    mant = np.where(exponent == 0, fraction, fraction | 0x800000)
    # mant * 2**(e-150), with e=1 for subnormals.
    power = np.maximum(1, exponent) - 150 + scale
    for shift in np.unique(power):
        vals = mant[power == shift]
        s = int(shift)
        if s >= 0:
            if int(vals.max()) << s > cap:
                return False
        else:
            if int(vals.max()) > cap << -s or int(np.bitwise_or.reduce(vals)) & ((1 << min(-s, 24)) - 1):
                return False
    return True
