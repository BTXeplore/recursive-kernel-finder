"""Exact budget queries over independent contractions with fixed output representations."""
from bisect import bisect_left
import json
from pathlib import Path

from .combinatorial_solver import ContractionOp, solve_contraction_tiling
from .joint_planner import DEFAULT_DTYPES_BY_TARGET, _prune_2d_entries


def _palette(allowed, native):
    if allowed is None:
        return native
    if isinstance(allowed, str):
        raise ValueError("pass a sequence of input formats")
    formats = tuple(dict.fromkeys(allowed))
    if any(name not in native for name in formats):
        raise ValueError(f"format outside the target model palette {native}")
    return formats


def build_precision_frontier(operators, target_name, *, allowed_dtypes_a=None, allowed_dtypes_b=None):
    """Return one attainable schedule per Pareto score in increasing traffic order."""
    if target_name not in DEFAULT_DTYPES_BY_TARGET:
        raise ValueError(f"unknown precision target {target_name}")
    native = DEFAULT_DTYPES_BY_TARGET[target_name]
    formats_a = _palette(allowed_dtypes_a, native)
    formats_b = _palette(allowed_dtypes_b, native)
    operators = tuple(operators)
    if not operators:
        raise ValueError("expected at least one contraction")
    for op in operators:
        if not isinstance(op, ContractionOp) or not isinstance(op.name, str) or not op.name.strip():
            raise ValueError("each contraction needs a name")
        if any(type(x) is not int or x <= 0 for x in (op.m, op.n, op.k, op.bits_c)):
            raise ValueError("contraction extents and output width must be positive integers")
        if any(type(x) is not int or x < 0 for x in (op.hessian_a, op.hessian_b)):
            raise ValueError("Hessian sensitivities must be nonnegative integers")
        if op.fused_epilogue_bytes_saved != 0:
            raise ValueError("the independent-stage traffic model requires zero fused epilogue savings")
    if not formats_a or not formats_b:
        return []
    points = [(0, 0, ())]
    stages = []
    for op in operators:
        choices = solve_contraction_tiling(op, target_name, formats_a, formats_b)["frontier"]
        if not choices:
            return []
        stages.append(choices)
        candidates = ((cost + row["traffic_bytes"], error + row["err"], path + (j,))
                      for cost, error, path in points for j, row in enumerate(choices))
        points = _prune_2d_entries(candidates, record_pruned=False)[0]
    return [{"cost": cost, "err": error, "ops": [stage[j] for stage, j in zip(stages, path, strict=True)]}
            for cost, error, path in points]


def select_precision_plan(frontier, budget):
    """Find the lowest-traffic schedule under this integer model-error budget."""
    if type(budget) is not int:
        raise ValueError("error budget must be an integer")
    i = bisect_left(frontier, -budget, key=lambda row: -row["err"])
    return frontier[i] if i < len(frontier) else None


def add_arguments(sub):
    parser = sub.add_parser("precision", help="search input precisions and tiles under an error budget")
    parser.add_argument("--target", required=True, choices=DEFAULT_DTYPES_BY_TARGET)
    parser.add_argument("--error-budget", required=True, type=int, nargs="+", action="extend")
    parser.add_argument("--ops", type=Path, help="JSON list of independent contractions (default: eight-op atlas)")
    parser.add_argument("--dtype-a", nargs="+", help="allowed formats for the first operand")
    parser.add_argument("--dtype-b", nargs="+", help="allowed formats for the second operand")


def run(args):
    from .pipeline_certificates import ATLAS_LAYER

    operators = ATLAS_LAYER
    if args.ops is not None:
        records = json.loads(args.ops.read_text(encoding="utf-8-sig"))
        if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
            raise ValueError("--ops expects a JSON list of named contractions")
        try:
            operators = [ContractionOp(**row) for row in records]
        except TypeError as exc:
            raise ValueError(f"invalid contraction in --ops: {exc}") from exc
    frontier = build_precision_frontier(operators, args.target, allowed_dtypes_a=args.dtype_a,
                                        allowed_dtypes_b=args.dtype_b)
    results = []
    for b in args.error_budget:
        plan = select_precision_plan(frontier, b)
        row = {"error_budget": b, "status": "infeasible" if plan is None else "optimal"}
        if plan is not None:
            row.update(plan)
        results.append(row)
    return {"target": args.target, "objective": "modeled traffic bytes", "error_model": "additive Hessian proxy",
            "frontier_size": len(frontier), "results": results}
