"""Two-site bilinear compilation on a finite seven-axis domain. Time units are abstract ticks."""

from dataclasses import dataclass
from itertools import product

from .combinatorial_solver import ceil_div
from .ground_egraph import bilinear_formulas
from .maxplus_scheduler import overlap2, serial2
from .spatial_noc_router import Coord2D, manhattan
from .tensor_factors import choose, execute, schemes


@dataclass(frozen=True)
class Limits:
    scratch_bits: int
    error_budget: int

    def __post_init__(self):
        if min(self.scratch_bits, self.error_budget) < 0:
            raise ValueError("resource limits must be nonnegative")


@dataclass(frozen=True)
class Plan:
    formula: str
    fusion: str
    step: int
    tile: int
    schedule: str
    layout: str
    message: str


WORDS = {1: 3, 2: 2, 4: 1}
LAYOUTS = {
    "nearL": (0, 1, 2), "nearR": (3, 2, 2),
    "wideL": (0, 3, 8), "wideR": (3, 0, 8),
}
KEYS = tuple(product(WORDS, (1, 2, 4), ("raw", "sum")))
LOCALS = tuple(product(("expanded", "factored"), ("staged", "fused"), ("serial", "overlap")))


def payload_bits(step, message):
    if message == "raw":
        return 2 * WORDS[step]
    if message == "sum":
        return (2 * (7 // step)).bit_length()
    raise ValueError(message)


def encode(step, message, x, y):
    if not (0 <= x <= 7 and 0 <= y <= 7):
        raise ValueError("components must fit three unsigned bits")
    a, b = x // step, y // step
    if message == "raw":
        return (a << WORDS[step]) | b
    if message == "sum":
        return a + b
    raise ValueError(message)


def receive(plan, token, z, w):
    q = plan.step
    if not (0 <= token < 1 << payload_bits(q, plan.message) and 0 <= z <= 7 and 0 <= w <= 7):
        raise ValueError("packet or receiver input out of range")
    c, d = z // q, w // q
    if plan.message == "sum":
        if plan.formula != "factored" or token > 2 * (7 // q):
            raise ValueError("sum packet requires a reachable sum and a factored receiver")
        value = token * (c + d)
    else:
        a, b = divmod(token, 1 << WORDS[q])
        if plan.formula == "expanded":
            value = a*c + a*d + b*c + b*d
        elif plan.formula == "factored":
            value = (a+b)*(c+d)
        else:
            raise ValueError(plan.formula)
    return q*q*value


def run_batch(plan, rows):
    """Return rows in order. A staged tile materializes its fixed-width packets before use."""
    if plan.tile not in (1, 2, 4) or plan.fusion not in ("staged", "fused"):
        raise ValueError("unsupported tile or fusion")
    output = []
    for i in range(0, len(rows), plan.tile):
        packets = ((encode(plan.step, plan.message, x, y), z, w) for x,y,z,w in rows[i:i+plan.tile])
        if plan.fusion == "staged":
            packets = tuple(packets)
        output.extend(receive(plan, token, z, w) for token,z,w in packets)
    return output


def worst_error(step):
    retained = 2 * step * (7 // step)
    return 14**2 - retained**2


def resources(key, local):
    q, tile, _ = key
    formula, fusion, schedule = local
    dense, staged = formula == "expanded", fusion == "staged"
    slots = 1 if schedule == "serial" else 2
    scratch = tile * ((2 if staged else 5) * WORDS[q] + (4 if dense else 2)) * slots
    dma = 2 + ceil_div(tile * (6 if staged else 4) * WORDS[q], 8)
    compute = 1 + tile * (2 if dense else 3) + int(staged)
    return scratch, dma, compute


def local_cost(limits, key, local):
    q, tile, message = key
    formula, _, schedule = local
    scratch, dma, compute = resources(key, local)
    if (worst_error(q) > limits.error_budget or scratch > limits.scratch_bits
            or (message == "sum" and formula != "factored")):
        return None
    engine = serial2 if schedule == "serial" else overlap2
    return engine(12 // tile, dma, compute)


def network_cost(key, layout):
    q, tile, message = key
    src, dst, bw = LAYOUTS[layout]
    hops = manhattan(Coord2D(src, 0), Coord2D(dst, 0))
    return (12 // tile) * (hops + ceil_div(tile * payload_bits(q, message), bw))


def solve(limits):
    """Eliminate local choices and reflection orbits at a shared (precision, tile, message)."""
    bilinear_formulas()  # The two admitted formulas must have a replayable equality.
    best = None
    for key in KEYS:
        left = [(ticks, local) for local in LOCALS if (ticks := local_cost(limits, key, local)) is not None]
        if not left:
            continue
        local_ticks, (r, f, s) = min(left, key=lambda pair: pair[0])
        net_ticks, layout = min(((network_cost(key, l), l) for l in ("nearL", "wideL")),
                                key=lambda pair: pair[0])
        cost = local_ticks + net_ticks
        if best is None or cost < best[0]:
            q, tile, message = key
            best = cost, Plan(r, f, q, tile, s, layout, message)
    return best


def prepare_token_handoff(rows, layout, costs_ns, kernel, *, row_invariant,
                          equivalent_reduction, repeatable_plans=None, group=None,
                          replica_agreement=False):
    """Select and build a distributed token reduction and its downstream consumer.

    Supply the same calibrated costs and numerical conditions on every group
    member. The callable consumes a fresh partial and the selected layout's
    side tensors as documented in collective_handoff.prepare_handoff. Returns
    (None, None) when no measured plan meets the requested contracts.
    """
    from .collective_handoff import choose_handoff, prepare_handoff

    plan = choose_handoff(layout, costs_ns, row_invariant=row_invariant,
                          equivalent_reduction=equivalent_reduction, repeatable_plans=repeatable_plans,
                          replica_agreement=replica_agreement)
    if plan is None:
        return None, None
    return plan, prepare_handoff(plan, rows, kernel, group=group)


def matmul(a, b, *, domain="Z", operation_weights=None):
    """2×2 product. Optional (multiply, add) weights select a verified bilinear formula."""
    if domain == "Z" and operation_weights is None:
        return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2)) for i in range(2))
    if any(len(m) != 2 or any(len(row) != 2 for row in m) for m in (a, b)):
        raise ValueError("the factor catalog covers 2x2 matrices")
    mul, add = (1, 1) if operation_weights is None else operation_weights
    name, _ = choose(domain, mul, add)
    left, right = (tuple(v for row in m for v in row) for m in (a, b))
    result = execute(schemes()[name], left, right, 4, domain)
    return result[:2], result[2:]


def gram(a):
    return matmul(tuple(zip(*a)), a)


def prepare_modular_gemm(
    gpu,
    mnk,
    *,
    bits,
    layout,
    cache,
    tile=None,
    max_slots=None,
    max_registers=None,
    min_blocks=1,
    nvrtc=None,
):
    """Prepare the measured seven-axis plan. Launch with device pointers (A, B, C).

    Matrices must be disjoint contiguous buffers with the selected unsigned dtype.
    A and C are row-major. Supply B already transposed for layout='bt'.
    The CUDA context and its resource stack must remain live through the launch.
    """
    from pathlib import Path
    from .driver import Int
    from .gemm_candidates import plans
    from .gemm_cuda import Nvrtc, module_images
    from .gemm_evidence import FIRST, dispatch, read_pair, verify

    base, confirmation = read_pair()
    if (gpu.name, gpu.arch) != (base["gpu"], base["arch"]):
        raise ValueError("no measured device policy for this GPU")
    verify(base, confirmation, FIRST.read_bytes(), check_inputs=False)
    choice = dispatch(
        base,
        confirmation,
        mnk,
        bits,
        layout,
        tile,
        max_slots=max_slots,
        max_registers=max_registers,
        min_blocks=min_blocks,
    )
    if not choice["kernel"]:
        raise ValueError(choice["reason"])
    candidates = plans()
    p = next(p for p in candidates if p.name == choice["kernel"])
    group = [q for q in candidates if (q.bits, q.tile, q.comm) == (p.bits, p.tile, p.comm)]
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    _, path, digests = next(module_images(group, cache, Nvrtc(nvrtc), gpu.arch))
    if digests not in base["modules"]:
        raise ValueError("compiled module differs from the measured binary")
    kernel = gpu.load(path, [p.name])[p.name]
    m, n, k = mnk

    def launch(a, b, c):
        gpu.launch(kernel, p.grid(m, n), [a, b, c, Int(m), Int(n), Int(k)], p.block)

    return choice,launch


def execute_fp32_gemm(gpu, a, b, *, profile, budget, cache, layout="row", max_registers=None, nvrtc=None):
    """Return (choice, binary32 C) for a measured shape and a per-entry absolute error budget.

    A and B are stored binary32 host matrices. Supply a (N,K) B for the 'bt' layout.
    The checked input snapshots, compilation and transfers are outside the calibration timing.
    """
    from contextlib import ExitStack
    from copy import copy
    from pathlib import Path

    import numpy as np

    from .driver import Int
    from .fp32_error import DOMAINS, check_inputs
    from .fp32_evidence import dispatch, measured
    from .gemm_candidates import plans
    from .gemm_cuda import Nvrtc, module_images

    if profile not in DOMAINS or layout not in ("row", "bt"):
        raise ValueError("unknown FP32 domain or layout")
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or b.ndim != 2 or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError("two binary32 matrices required")
    m, k = a.shape
    inner, n = b.shape if layout == "row" else b.shape[::-1]
    if k != inner or min(m, n, k) <= 0:
        raise ValueError("incompatible matrix dimensions")
    base, repeat = measured()
    if (gpu.name, gpu.arch, gpu.driver_version) != (base["device"], base["arch"], base["driver_api"]):
        raise ValueError("no measured FP32 policy for this device and driver API")
    choice = dispatch(base, repeat, (m, n, k), profile, layout, budget, max_registers=max_registers)
    if not choice["kernel"]:
        raise ValueError(choice["reason"])
    domain = DOMAINS[profile]
    a, b = a.copy(order="C"), b.copy(order="C")
    if not (
        check_inputs(a, domain.a_cap, domain.a_scale) and check_inputs(b, domain.b_cap, domain.b_scale)
    ):
        raise ValueError("stored matrix violates the declared FP32 range or grid")
    candidates = plans()
    p = next(p for p in candidates if p.name == choice["kernel"])
    group = [q for q in candidates if (q.bits, q.tile, q.comm) == (p.bits, p.tile, p.comm)]
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    compiler = Nvrtc(nvrtc)
    if compiler.version != base["nvrtc"]:
        raise ValueError("unmeasured NVRTC version")
    _, path, identity = next(module_images(group, cache, compiler, gpu.arch, floating=True))
    if identity not in base["modules"]:
        raise ValueError("compiled FP32 module differs from the measured binary")
    with ExitStack() as resources:
        # Use the caller's context and stream, with allocations owned by this call.
        local = copy(gpu)
        local.resources = resources
        kernel = local.load(path, [p.name])[p.name]
        da, db, dc = (local.allocate(size) for size in (a.nbytes, b.nbytes, m * n * 4))
        local.upload(da, a.ravel())
        local.upload(db, b.ravel())
        local.launch(kernel, p.grid(m, n), [da, db, dc, Int(m), Int(n), Int(k)], p.block)
        output = np.asarray(local.download(dc, m * n)).reshape(m, n)
    return choice, output


def rank_price(matrix):
    (a, b), (c, d) = matrix
    return 2 if a*d != b*c else int(any((a, b, c, d)))


def exchange_channels(a, b, x, y, z, w):
    """Twice the bilinear form, in integral sum/difference coordinates."""
    return (a+b)*(x+y)*(z+w) + (a-b)*(x-y)*(z-w)


def diagonal_labels(radix, copies):
    if min(radix, copies) < 0:
        raise ValueError("dimensions must be natural numbers")
    return radix**copies


def packing_labels(values, error):
    """An increasing set whose radius-error output intervals are pairwise disjoint."""
    if error < 0:
        raise ValueError("a worst-case error must be nonnegative")
    chosen = []
    for value in sorted(set(values)):
        if not chosen or chosen[-1] + 2*error < value:
            chosen.append(value)
    return tuple(chosen)


def midpoint_packet(bits, x, y):
    """Pack an original (unquantized) sender sum into one of at most 2**bits buckets."""
    if bits < 0 or not (0 <= x <= 7 and 0 <= y <= 7):
        raise ValueError("invalid bit width or components")
    size = ceil_div(15, 1 << min(bits,4))
    return (x+y)//size


def midpoint_receive(bits, token, z, w):
    if bits < 0 or not (0 <= z <= 7 and 0 <= w <= 7):
        raise ValueError("invalid bit width or components")
    size = ceil_div(15, 1 << min(bits,4))
    lo = token*size
    if not 0 <= lo <= 14:
        raise ValueError("unreachable bucket")
    hi = min(14,lo+size-1)
    return ((lo+hi)*(z+w))//2
