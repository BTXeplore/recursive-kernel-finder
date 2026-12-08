"""Finite seven-axis GEMM domain and resource-constrained selection."""

from dataclasses import dataclass
from itertools import product
from statistics import median

from .gemm_program import allocate, allocation, compile_program, split_phases

# lane rows, lane columns, per-thread rows, per-thread columns, contracted panel.
# The four quadrants double both logical tile dimensions and the contracted panel.
TILES = {"a": (4, 16, 1, 1, 4), "b": (8, 16, 1, 1, 8), "c": (8, 16, 1, 2, 8), "d": (8, 16, 2, 2, 16)}
FORMULAS = ("ordinary", "seven_plain", "seven_cse")
SCHEDULES = ("level", "depth")


@dataclass(frozen=True, order=True)
class Plan:
    formula: str
    fusion: str
    bits: int
    tile: str
    schedule: str
    layout: str
    comm: str

    @property
    def name(self):
        return f"gemm_{self.formula}_{self.fusion}_{self.bits}_{self.tile}_{self.schedule}_{self.layout}_{self.comm}"

    @property
    def block(self):
        r, c, *_ = TILES[self.tile]
        return r * c

    def grid(self, m, n):
        r, c, u, v, _ = TILES[self.tile]
        return ((m + 2 * r * u - 1) // (2 * r * u)) * ((n + 2 * c * v - 1) // (2 * c * v))

    def model(self):
        """Scalar DAG slots and persistent per-thread accumulators are separate metrics."""
        p = compile_program(self.formula, self.schedule)
        if self.fusion == "early":
            slots = allocation(p)[1]
            accum = 4
        else:
            pre, post = split_phases(p)
            slots = max(allocate(pre, p.products)[1], allocate(post, p.outputs, p.products)[1])
            accum = len(p.products)
        _, _, u, v, _ = TILES[self.tile]
        return {
            "multiplications": len(p.products),
            "additions": len(p.steps) - len(p.products),
            "dag_slots": slots,
            "accumulators": u * v * accum,
        }


def plans():
    return [
        Plan(*x)
        for x in product(
            FORMULAS, ("early", "late"), (32, 64), TILES, SCHEDULES, ("row", "bt"), ("direct", "shared")
        )
    ]


def select(
    rows,
    resources,
    *,
    bits,
    layout,
    tile=None,
    family=None,
    max_slots=None,
    max_registers=None,
    min_blocks=1,
):
    """Return the exact finite minimum of median calibration time, ties by kernel name."""
    if family not in (None, "ordinary", "seven"):
        raise ValueError("unknown multiplication family")
    feasible = []
    for p in plans():
        if p.name not in rows or (p.bits, p.layout) != (bits, layout):
            continue
        if (tile and tile != p.tile) or (family and (p.formula == "ordinary") != (family == "ordinary")):
            continue
        r = resources[p.name]
        if (
            (max_slots is not None and p.model()["dag_slots"] > max_slots)
            or (max_registers is not None and r["regs"] > max_registers)
            or r["active_blocks"] < min_blocks
        ):
            continue
        feasible.append((median(rows[p.name]), p.name))
    return min(feasible)[1] if feasible else None
