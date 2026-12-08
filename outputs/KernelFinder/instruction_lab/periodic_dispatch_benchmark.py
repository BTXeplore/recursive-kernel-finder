"""CPU replay of the complete contraction solve, including ties, bounds and frontier."""
import argparse
from dataclasses import replace
import json
import platform
from statistics import median
from time import perf_counter_ns

from .combinatorial_solver import solve_contraction_tiling
from .pipeline_certificates import ATLAS_LAYER


WORK_COUNTERS = ("evaluated_tiles", "capacity_rejected", "periodic_dtype_pairs")


def decision(result):
    """Only search-work counters may differ between equivalent solves."""
    stats = {key: value for key, value in result["stats"].items() if key not in WORK_COUNTERS}
    return {**result, "stats": stats}


def run(shapes, formats, repeats):
    projection = next(op for op in ATLAS_LAYER if op.name == "Attn_Q_Proj")
    ops = [replace(projection, m=m) for m in shapes]

    def batch(enable):
        return [
            solve_contraction_tiling(op, "nvidia_sm89", formats, formats, use_periodic_dispatch=enable)
            for op in ops
        ]

    # One warm-up per mode, including any grid-cache population, before timing.
    warm = {"grid": batch(False), "dispatch": batch(True)}
    reference = [decision(row) for row in warm["grid"]]
    times = {key: [] for key in warm}
    for turn in range(repeats):
        order = ("grid", "dispatch") if turn % 2 == 0 else ("dispatch", "grid")
        for name in order:
            start = perf_counter_ns()
            rows = batch(name == "dispatch")
            elapsed = perf_counter_ns() - start
            for op, expected, row in zip(ops, reference, rows, strict=True):
                if expected != decision(row):
                    raise ValueError(f"{name} differs from grid on M={op.m}")
            times[name].append(elapsed)
            del rows

    totals = {
        name: {key: sum(row["stats"][key] for row in rows) for key in WORK_COUNTERS}
        for name, rows in warm.items()
    }
    if totals["dispatch"]["periodic_dtype_pairs"] != len(ops):
        raise ValueError("expected the BF16 input pair to use the periodic rule on every shape")
    medians = {name: median(values) / 1_000_000 for name, values in times.items()}
    return {
        "shape_count": len(shapes), "first_shape": shapes[0], "last_shape": shapes[-1],
        "allowed_dtypes": formats, "full_results_matched": len(reference),
        "work_per_batch": totals, "batch_time_ns": times, "median_ms": medians,
        "speedup": medians["grid"] / medians["dispatch"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    # Every residue class occurs once in the first batch. The second batch
    # also exercises the shape-dependent row grid and the 16-pair default.
    shapes = [512 + (73 * i) % 1536 for i in range(192)]
    default_shapes = [145, 192, 255, 511, 512, 1024, 1025, 1152]
    print(json.dumps({
        "python": platform.python_version(), "platform": platform.platform(),
        "machine": platform.machine(), "workload": "SM89 model, CPU solver wall time",
        "repeats": args.repeats,
        "bf16": run(shapes, ("bf16",), args.repeats),
        "bf16_rows": "512 + (73 * i) % 1536 for i in range(192)",
        "default_rows": default_shapes,
        "default_dtypes": run(default_shapes, None, args.repeats),
    }, indent=2))


if __name__ == "__main__":
    main()
