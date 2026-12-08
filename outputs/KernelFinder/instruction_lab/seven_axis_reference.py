"""Independent enumerator. Import only the witness record from the optimizing implementation."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from .seven_axis import Plan


def exact_polynomial(x, y, z, w):
    return x*z + x*w + y*z + y*w


@lru_cache(maxsize=None)
def reference_loss(q):
    worst = 0
    for row in product(range(8), repeat=4):
        truncated = tuple(a - a % q for a in row)
        worst = max(worst, abs(exact_polynomial(*row) - exact_polynomial(*truncated)))
    return worst


def event_finish(tiles, dma, compute, slots):
    """ASAP event simulation with engine exclusion and per-slot release after compute."""
    reads_until = works_until = 0
    reusable = [0]*slots
    for i in range(tiles):
        j = i % slots
        reads_until = max(reads_until, reusable[j]) + dma
        works_until = max(reads_until, works_until) + compute
        reusable[j] = works_until
    return works_until


@dataclass(frozen=True)
class Entry:
    plan: Plan
    bits: int
    error: int
    ticks: int
    compatible: bool


def enumerate_entry(p):
    # Derive word and packet sizes from the reachable source and message alphabets.
    alphabet = range(8 // p.step)
    word = max(alphabet).bit_length()
    codes = {x+y for x in alphabet for y in alphabet} if p.message == "sum" else set(product(alphabet, repeat=2))
    packet = (len(codes)-1).bit_length()
    group = p.tile
    buffers = {"serial": 1, "overlap": 2}[p.schedule]
    live_words, transferred = {"staged": (2, 6), "fused": (5, 4)}[p.fusion]
    registers, row_cycles = {"expanded": (4, 2), "factored": (2, 3)}[p.formula]
    bits = buffers * (group*word*live_words + group*registers)
    read_ticks = 2 + len(range(0, transferred*word*group, 8))
    work_ticks = 1 + group*row_cycles + int(p.fusion == "staged")
    path, link_rate = {
        "nearL": ((0, 1), 2), "nearR": ((3, 2), 2),
        "wideL": ((0, 1, 2, 3), 8), "wideR": ((3, 2, 1, 0), 8),
    }[p.layout]
    network = 0
    for _ in range(0, 12, group):
        network += len(path)-1
        network += len(range(0, group*packet, link_rate))
    time = event_finish(12 // group, read_ticks, work_ticks, buffers) + network
    return Entry(p, bits, reference_loss(p.step), time, p.message == "raw" or p.formula == "factored")


@lru_cache(maxsize=1)
def full_table():
    domain = product(("factored", "expanded"), ("fused", "staged"), (1, 2, 4), (1, 2, 4),
                     ("serial", "overlap"), ("nearL", "nearR", "wideL", "wideR"), ("sum", "raw"))
    return tuple(enumerate_entry(Plan(*values)) for values in domain)


def exhaustive(limits):
    legal = [row for row in full_table() if row.compatible and row.bits <= limits.scratch_bits
             and row.error <= limits.error_budget]
    best = min((row.ticks for row in legal), default=None)
    return best, {row.plan for row in legal if row.ticks == best}, len(legal)


@lru_cache(maxsize=None)
def minimax_probe_error(bits):
    """Exact 1-D k-center DP at the (7,7) probe, independent of the midpoint codec.

    In sorted output order a covering interval also covers all intermediate outputs.
    A consecutive group is feasible at its integer minimax radius. Allow unused codes.
    """
    if bits < 0:
        raise ValueError("negative bit width")
    values = sorted({exact_polynomial(x,y,7,7) for x,y in product(range(8),repeat=2)})
    n = len(values)
    previous = [0] + [values[-1]+1]*n
    for _ in range(min(2**min(bits,4),n)):
        current = previous.copy()
        for end in range(1,n+1):
            for start in range(end):
                radius = (values[end-1]-values[start]+1)//2
                current[end] = min(current[end],max(previous[start],radius))
        previous = current
    return previous[n]
