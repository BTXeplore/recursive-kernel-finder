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


def _precision_stages(operators, target_name, allowed_dtypes_a, allowed_dtypes_b, score_table):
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
    stages = []
    for op in operators:
        choices = solve_contraction_tiling(op, target_name, formats_a, formats_b)[score_table]
        if not choices:
            return []
        stages.append(choices)
    return stages


def build_precision_frontier(operators, target_name, *, allowed_dtypes_a=None, allowed_dtypes_b=None):
    """Return one attainable schedule per Pareto score in increasing traffic order."""
    stages = _precision_stages(operators, target_name, allowed_dtypes_a, allowed_dtypes_b, "frontier")
    if not stages:
        return []
    points = [(0, 0, ())]
    for choices in stages:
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


def _coverage_frontier(candidates):
    """Sweep increasing cost, then error. Prefix maxima track the best coverage at ≤ error."""
    ordered = sorted(candidates)  # (cost, error, negative coverage, path)
    error_index = {e: i for i, e in enumerate(sorted({row[1] for row in ordered}), start=1)}
    tree = [-1] * (len(error_index) + 1)
    frontier = []
    for row in ordered:
        index = error_index[row[1]]
        coverage = -row[2]
        i = index
        best = -1
        while i:
            best = max(best, tree[i])
            i -= i & -i
        if best >= coverage:
            continue
        frontier.append(row)
        i = index
        while i < len(tree):
            tree[i] = max(tree[i], coverage)
            i += i & -i
    return frontier


def fp4_budget_plans(operators, target_name, error_budgets, traffic_budget, *,
                     allowed_dtypes_a=None, allowed_dtypes_b=None):
    """Maximize E2M1 operand elements, breaking ties by least traffic then least error."""
    operators, budgets = tuple(operators), tuple(error_budgets)
    if not budgets or type(traffic_budget) is not int or any(type(b) is not int for b in budgets):
        raise ValueError("expected integer traffic and error budgets")
    stages = _precision_stages(operators, target_name, allowed_dtypes_a, allowed_dtypes_b, "all_feasible")
    points = [(0, 0, 0, ())] if stages else []
    error_cap = max(budgets)
    for op, rows in zip(operators, stages):
        # Tile choice changes traffic but not the coverage of a fixed format pair.
        choices = []
        for j, row in enumerate(rows):
            count = op.m * op.k if row["dtype_a"] == "fp4_e2m1" else 0
            if row["dtype_b"] == "fp4_e2m1":
                count += op.k * op.n
            choices.append((row["traffic_bytes"], row["err"], count, j))
        points = _coverage_frontier(
            (cost + c, error + e, neg_count - count, path + (j,))
            for cost, error, neg_count, path in points for c, e, count, j in choices
            if cost + c <= traffic_budget and error + e <= error_cap
        )
    total = sum(op.k * (op.m + op.n) for op in operators)
    results = []
    for budget in budgets:
        best = min(((neg, c, e, p) for c, e, neg, p in points if e <= budget), default=None)
        result = {"error_budget": budget, "status": "infeasible" if best is None else "optimal"}
        if best is not None:
            neg, cost, error, path = best
            result.update(cost=cost, err=error, fp4_elements=-neg, input_elements=total,
                          ops=[rows[j] for rows, j in zip(stages, path, strict=True)])
        results.append(result)
    return {"target": target_name, "objective": "maximum E2M1 logical A+B operand elements",
            "error_model": "additive Hessian proxy", "traffic_budget_bytes": traffic_budget, "results": results}


def add_arguments(sub):
    parser = sub.add_parser("precision", help="search input precisions and tiles under an error budget")
    parser.add_argument("--target", required=True, choices=DEFAULT_DTYPES_BY_TARGET)
    parser.add_argument("--error-budget", required=True, type=int, nargs="+", action="extend")
    parser.add_argument("--ops", type=Path, help="JSON list of independent contractions (default: eight-op atlas)")
    parser.add_argument("--dtype-a", nargs="+", help="allowed formats for the first operand")
    parser.add_argument("--dtype-b", nargs="+", help="allowed formats for the second operand")
    parser.add_argument("--maximize-fp4-within-bytes", type=int, metavar="BYTES",
                        help="maximize E2M1 input elements under this modeled traffic cap and the error budget")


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
    return plan_precision(operators, args.target, args.error_budget, args.dtype_a, args.dtype_b,
                          args.maximize_fp4_within_bytes)


def plan_precision(operators, target, budgets, dtype_a=None, dtype_b=None, maximize_fp4_within_bytes=None):
    """Share a single frontier across budget queries from the CLI and AI tools."""
    if maximize_fp4_within_bytes is not None:
        return fp4_budget_plans(operators, target, budgets, maximize_fp4_within_bytes,
                                allowed_dtypes_a=dtype_a, allowed_dtypes_b=dtype_b)
    frontier = build_precision_frontier(operators, target, allowed_dtypes_a=dtype_a,
                                        allowed_dtypes_b=dtype_b)
    results = []
    for b in budgets:
        plan = select_precision_plan(frontier, b)
        row = {"error_budget": b, "status": "infeasible" if plan is None else "optimal"}
        if plan is not None:
            row.update(plan)
        results.append(row)
    return {"target": target, "objective": "modeled traffic bytes", "error_model": "additive Hessian proxy",
            "frontier_size": len(frontier), "results": results}
