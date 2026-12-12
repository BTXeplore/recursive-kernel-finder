"""Exact Combinatorial Co-Search Engine: Contraction Tiling, A* Branch-and-Bound, & Lagrangian Duality.

Brings classic exact combinatorial optimization algorithms into Recursive Kernel Finder:
1. Cold and capacity-constrained strip traffic bounds for output-stationary tiles.
2. Budget-constrained A* over a finite pipeline, with exact rational suffix bounds.
3. Kernel-checkable atlas witnesses and integer dual bounds (AtlasPipelineCerts.lean).
4. Stage-2 G42 MHC zero-materialization K-tiled fused contraction planner, parity verifier,
   and Triton-Ascend kernel emitter.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
import heapq

from .joint_planner import DTYPES, DEFAULT_DTYPES_BY_TARGET
from .suffix_frontier import SuffixFrontier
from .targets import TargetSpec, get_target


def ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError("divisor must be positive")
    return (a + b - 1) // b


@dataclass(frozen=True)
class ContractionOp:
    name: str
    m: int
    n: int
    k: int
    hessian_a: int = 10
    hessian_b: int = 10
    bits_c: int = 32
    fused_epilogue_bytes_saved: int = 0  # e.g. eliminating FP32 [M, K] widened HBM roundtrip


@dataclass(frozen=True)
class TileSpec:
    tm: int
    tn: int
    tk: int
    bufs: int = 2


def pad_up(x: int, align: int) -> int:
    """Exact Python mirror of `ContractionTiling.padUp`."""
    if align <= 1:
        return x
    return ceil_div(x, align) * align


def storage_bytes(elems: int, bits: int, scale_group: int = 0) -> int:
    """Exact Python mirror of `ContractionTiling.storageBytes`."""
    payload = (elems * bits + 7) // 8
    scales = 0 if scale_group == 0 else ceil_div(elems, scale_group)
    return payload + scales


def matrix_bytes(rows: int, cols: int, bits: int, scale_group: int = 0, tile_align: int = 1) -> int:
    """Exact Python mirror of `ContractionTiling.matrixBytes`."""
    return storage_bytes(pad_up(rows, tile_align) * pad_up(cols, tile_align), bits, scale_group)


def tile_onchip_bytes(
    m_tile: int,
    n_tile: int,
    k_tile: int,
    bits_a: int,
    bits_b: int,
    bits_c: int,
    bufs: int = 2,
    scale_a: int = 0,
    scale_b: int = 0,
    scale_c: int = 0,
    tile_align: int = 1,
) -> int:
    """Exact Python mirror of `ContractionTiling.tileOnChipBytes`."""
    pa = matrix_bytes(m_tile, k_tile, bits_a, scale_a, tile_align)
    pb = matrix_bytes(n_tile, k_tile, bits_b, scale_b, tile_align)
    pc = matrix_bytes(m_tile, n_tile, bits_c, scale_c, tile_align)
    return bufs * (pa + pb) + pc


def tiled_traffic_bytes(
    op: ContractionOp,
    tile: TileSpec,
    bits_a: int,
    bits_b: int,
    scale_a: int = 0,
    scale_b: int = 0,
    scale_c: int = 0,
    tile_align: int = 1,
) -> int:
    """Exact Python mirror of `ContractionTiling.tiledTraffic`."""
    bytes_a = matrix_bytes(op.m, op.k, bits_a, scale_a, tile_align)
    bytes_b = matrix_bytes(op.n, op.k, bits_b, scale_b, tile_align)
    bytes_c = matrix_bytes(op.m, op.n, op.bits_c, scale_c, tile_align)
    return ceil_div(op.n, tile.tn) * bytes_a + ceil_div(op.m, tile.tm) * bytes_b + bytes_c


def cold_traffic_lb(
    op: ContractionOp,
    bits_a: int,
    bits_b: int,
    scale_a: int = 0,
    scale_b: int = 0,
    scale_c: int = 0,
    tile_align: int = 1,
) -> int:
    """Exact Python mirror of `ContractionTiling.coldTrafficLB`."""
    return (
        matrix_bytes(op.m, op.k, bits_a, scale_a, tile_align)
        + matrix_bytes(op.n, op.k, bits_b, scale_b, tile_align)
        + matrix_bytes(op.m, op.n, op.bits_c, scale_c, tile_align)
    )


def capacity_traffic_lb(
    op: ContractionOp,
    max_tm: int,
    max_tn: int,
    bits_a: int,
    bits_b: int,
    scale_a: int = 0,
    scale_b: int = 0,
    scale_c: int = 0,
    tile_align: int = 1,
) -> int:
    """Exact Python mirror of `ContractionTiling.capacityTrafficLB`."""
    bytes_a = matrix_bytes(op.m, op.k, bits_a, scale_a, tile_align)
    bytes_b = matrix_bytes(op.n, op.k, bits_b, scale_b, tile_align)
    bytes_c = matrix_bytes(op.m, op.n, op.bits_c, scale_c, tile_align)
    return ceil_div(op.n, max_tn) * bytes_a + ceil_div(op.m, max_tm) * bytes_b + bytes_c


def _candidate_dims(limit: int, base_grid=(1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096)) -> list[int]:
    vals = sorted({v for v in base_grid if 1 <= v <= limit} | {limit})
    return vals


DEFAULT_BUFFERS = (2, 1)


def contraction_grid(op: ContractionOp) -> tuple[list[int], list[int], list[int]]:
    return (
        _candidate_dims(min(op.m, 512)),
        _candidate_dims(min(op.n, 512)),
        _candidate_dims(min(op.k, 4096), base_grid=(64, 128, 256, 512, 1024, 2048, 4096)),
    )


def _periodic_projection_tile(
    op: ContractionOp, target: TargetSpec, bufs: tuple,
    rows: list[int], cols: list[int], depths: list[int],
) -> TileSpec | None:
    """Match the SM89Projection certificate against the actual search domain."""
    if target.name != "nvidia_sm89" or target.onchip_fast_bytes != 49152 or target.tile_align != 1:
        return None
    if (any(type(value) is not int for value in (op.m, op.n, op.k, op.bits_c))
            or op.m < 145 or (op.n, op.k, op.bits_c) != (3840, 3840, 32)):
        return None
    if (not isinstance(bufs, (tuple, list)) or 1 not in bufs
            or not all(type(count) is int and count > 0 for count in bufs)):
        return None

    # These are the proof's hypotheses. A change to the production grid must
    # either satisfy a new certificate or go through ordinary enumeration.
    dims = [1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512]
    row_cap = min(op.m, 512)
    if (rows != [x for x in dims if x < row_cap] + [row_cap] or cols != dims
            or depths != [64, 128, 256, 512, 1024, 2048, 3840]):
        return None

    r = op.m % 192
    if 65 <= r <= 96 or r >= 129:
        return TileSpec(96, 64, 64, 1)
    # Both shapes tie at r=0. The lexicographic rank favors the smaller tm.
    return TileSpec(64, 96, 64, 1)


def _projection_capacity_extent(grid: list[int]) -> int:
    # In this symmetric BF16 footprint the largest feasible coordinate is
    # attained with the other extent, depth and buffer count at their minima.
    return next(x for x in reversed(grid) if tile_onchip_bytes(x, 1, 64, 16, 16, 32, 1) <= 49152)


def solve_contraction_tiling(
    op: ContractionOp,
    target_name: str,
    allowed_dtypes_a: tuple | None = None,
    allowed_dtypes_b: tuple | None = None,
    bufs_options: tuple = DEFAULT_BUFFERS,
    *,
    use_periodic_dispatch: bool = True,
) -> dict:
    """Exact capacity-constrained `(tm, tn, tk, bufs, dtype_a, dtype_b)` contraction co-optimizer.

    Select the canonical best tile for each dtype pair, report its capacity
    strip bound, and return the non-dominated (traffic, error) scores. Disable
    use_periodic_dispatch to enumerate the original grid for every pair.
    """
    target = get_target(target_name)
    fast_cap = target.onchip_fast_bytes
    align = target.tile_align
    dtypes_a = tuple(allowed_dtypes_a or DEFAULT_DTYPES_BY_TARGET[target_name])
    dtypes_b = tuple(allowed_dtypes_b or DEFAULT_DTYPES_BY_TARGET[target_name])

    tm_grid, tn_grid, tk_grid = contraction_grid(op)
    projection = None
    if use_periodic_dispatch and "bf16" in dtypes_a and "bf16" in dtypes_b:
        projection = _periodic_projection_tile(op, target, bufs_options, tm_grid, tn_grid, tk_grid)

    evaluated = 0
    infeasible_cap = 0
    periodic_pairs = 0
    best_per_dtype_pair = []

    for da in dtypes_a:
        spec_a = DTYPES[da]
        for db in dtypes_b:
            spec_b = DTYPES[db]
            err = op.hessian_a * spec_a.err_unit + op.hessian_b * spec_b.err_unit
            best_opt = None
            max_feasible_tm = 0
            max_feasible_tn = 0
            rows, cols, depths, buffers = tm_grid, tn_grid, tk_grid, bufs_options
            if (projection is not None and da == db == "bf16"
                    and spec_a.bits == spec_b.bits == 16 and spec_a.scale_group == spec_b.scale_group == 0):
                rows, cols = (projection.tm,), (projection.tn,)
                depths, buffers = (projection.tk,), (projection.bufs,)
                max_feasible_tm = _projection_capacity_extent(tm_grid)
                max_feasible_tn = _projection_capacity_extent(tn_grid)
                periodic_pairs += 1
            for bufs in buffers:
                for tm in rows:
                    for tn in cols:
                        # Quick check with smallest tk to skip impossible (tm, tn).
                        if tile_onchip_bytes(
                            tm, tn, depths[0], spec_a.bits, spec_b.bits, op.bits_c, bufs,
                            scale_a=spec_a.scale_group, scale_b=spec_b.scale_group, tile_align=align,
                        ) > fast_cap:
                            infeasible_cap += len(depths)
                            continue
                        # Pick largest feasible tk for streaming efficiency (minimizes loop overhead).
                        best_tk = None
                        for tk in reversed(depths):
                            evaluated += 1
                            oc = tile_onchip_bytes(
                                tm, tn, tk, spec_a.bits, spec_b.bits, op.bits_c, bufs,
                                scale_a=spec_a.scale_group, scale_b=spec_b.scale_group, tile_align=align,
                            )
                            if oc <= fast_cap:
                                best_tk = (tk, oc)
                                break
                            infeasible_cap += 1
                        if best_tk is None:
                            continue
                        tk, oc = best_tk
                        max_feasible_tm = max(max_feasible_tm, tm)
                        max_feasible_tn = max(max_feasible_tn, tn)
                        tile = TileSpec(tm, tn, tk, bufs)
                        traffic = tiled_traffic_bytes(
                            op, tile, spec_a.bits, spec_b.bits,
                            scale_a=spec_a.scale_group, scale_b=spec_b.scale_group, tile_align=align,
                        )
                        rank = (traffic, -tk, -bufs, oc, tm, tn)
                        if best_opt is None or rank < best_opt[0]:
                            best_opt = (rank, tile, traffic, oc)
            if best_opt is not None:
                _, tile, traffic, oc = best_opt
                cold_lb = cold_traffic_lb(
                    op, spec_a.bits, spec_b.bits,
                    scale_a=spec_a.scale_group, scale_b=spec_b.scale_group, tile_align=align,
                )
                cap_lb = capacity_traffic_lb(
                    op, max_feasible_tm, max_feasible_tn, spec_a.bits, spec_b.bits,
                    scale_a=spec_a.scale_group, scale_b=spec_b.scale_group, tile_align=align,
                )
                best_per_dtype_pair.append({
                    "op": op.name,
                    "dtype_a": da,
                    "dtype_b": db,
                    "bits_a": spec_a.bits,
                    "bits_b": spec_b.bits,
                    "tile": asdict(tile),
                    "onchip_bytes": oc,
                    "cap_bytes": fast_cap,
                    "traffic_bytes": traffic,
                    "cold_lb_bytes": cold_lb,
                    "capacity_lb_bytes": cap_lb,
                    "lb_efficiency": round(cap_lb / max(1, traffic), 4),
                    "err": err,
                })

    # Exact 2D Pareto prune over (traffic_bytes, err).
    best_per_dtype_pair.sort(key=lambda x: (x["traffic_bytes"], x["err"], x["dtype_a"], x["dtype_b"]))
    frontier = []
    min_err = None
    pruned = 0
    for item in best_per_dtype_pair:
        if min_err is None or item["err"] < min_err:
            frontier.append(item)
            min_err = item["err"]
        else:
            pruned += 1

    return {
        "op": asdict(op),
        "target": target.to_dict(),
        "stats": {
            "evaluated_tiles": evaluated,
            "capacity_rejected": infeasible_cap,
            "periodic_dtype_pairs": periodic_pairs,
            "dtype_pairs_feasible": len(best_per_dtype_pair),
            "pareto_frontier_size": len(frontier),
            "pareto_pruned_pairs": pruned,
        },
        "all_feasible": best_per_dtype_pair,
        "frontier": frontier,
    }


def branch_and_bound_pipeline(
    block_options: list[list[dict]],
    error_budget: int,
    max_expansions: int = 50000,
    *,
    tail_stages: int = 0,
    tail_pair_budget: int = 4096,
) -> dict:
    """Exact A* / Branch-and-Bound solver over a multi-block neural pipeline under an error budget.

    Each block `i` has a Pareto-pruned list of feasible `(cost, err, option)` choices.
    Bound each suffix by its minimum cost, minimum error, and a separable
    Lagrangian evaluated at the remaining error budget (PipelineBounds.lean).
    With tail_stages > 0, compile the final independent stages into an exact
    budget-to-witness table, stopping before the pair budget would be exceeded.
    """
    n = len(block_options)
    if n == 0:
        raise ValueError("pipeline must contain at least one block")
    if type(tail_stages) is not int or not 0 <= tail_stages <= n:
        raise ValueError("tail_stages must lie within the pipeline")
    if type(tail_pair_budget) is not int or tail_pair_budget < 0:
        raise ValueError("tail_pair_budget must be a nonnegative integer")

    # Sort each block's Pareto options by ascending cost (descending err).
    sorted_blocks = [sorted(opts, key=lambda o: (o["cost"], o["err"])) for opts in block_options]
    raw_space = 1
    for opts in sorted_blocks:
        if not opts:
            raise ValueError("a pipeline block has zero feasible options")
        raw_space *= len(opts)

    # Exact admissible suffix lower bounds.
    min_rem_cost = [0] * (n + 1)
    min_rem_err = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        min_rem_cost[i] = min_rem_cost[i + 1] + min(o["cost"] for o in sorted_blocks[i])
        min_rem_err[i] = min_rem_err[i + 1] + min(o["err"] for o in sorted_blocks[i])

    if min_rem_err[0] > error_budget:
        return {
            "status": "infeasible",
            "reason": f"minimum achievable error {min_rem_err[0]} exceeds budget {error_budget}",
            "raw_combinatorial_space": raw_space,
        }

    dual = lagrangian_dual_certificate(sorted_blocks, error_budget)
    p, q = dual["lambda_numerator"], dual["lambda_denominator"]
    min_rem_weight = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        block_min = min(q * o["cost"] + p * o["err"] for o in sorted_blocks[i])
        min_rem_weight[i] = block_min + min_rem_weight[i + 1]

    def lower_bound(depth: int, cost: int, err: int) -> int:
        residual = min_rem_weight[depth] - p * (error_budget - err)
        return cost + max(min_rem_cost[depth], ceil_div(residual, q))

    # Start from a feasible minimum-error completion.
    incumbent_cost = sum(min(opts, key=lambda o: (o["err"], o["cost"]))["cost"] for opts in sorted_blocks)
    incumbent_err = min_rem_err[0]
    incumbent_choice = tuple(
        min(range(len(opts)), key=lambda idx: (opts[idx]["err"], opts[idx]["cost"]))
        for opts in sorted_blocks
    )

    tail = SuffixFrontier.build(sorted_blocks, tail_stages, tail_pair_budget) if tail_stages else None
    cut_at = n - tail.stages if tail else n
    tail_queries = options_tested = 0

    # A* min-heap: (f_cost_lb, -depth, tie_id, depth, g_cost, g_err, choice_tuple)
    # Also keep per-depth 2D dominance table to prune dominated partial states immediately.
    pq = [(lower_bound(0, 0, 0), 0, 0, 0, 0, 0, ())]
    best_err_seen_at = {}  # (depth, g_cost) -> min g_err
    tie = 1
    nodes_expanded = 0
    fathomed_by_bound = 0
    fathomed_by_budget = 0
    fathomed_by_dominance = 0
    proved_optimal = False

    while pq and nodes_expanded < max_expansions:
        f_lb, _, _, depth, g_cost, g_err, chosen = heapq.heappop(pq)
        if f_lb >= incumbent_cost:
            # Because heap pops minimum f_lb, every remaining node in pq also has f_lb >= incumbent_cost!
            fathomed_by_bound += 1 + len(pq)
            proved_optimal = True
            break

        if depth == n:
            if g_err <= error_budget and g_cost < incumbent_cost:
                incumbent_cost = g_cost
                incumbent_err = g_err
                incumbent_choice = chosen
                proved_optimal = True
                break
            continue

        # Dominance check against previously popped states at the same depth with equal/lower cost.
        prev_e = best_err_seen_at.get((depth, g_cost))
        if prev_e is not None and g_err >= prev_e:
            fathomed_by_dominance += 1
            continue
        best_err_seen_at[(depth, g_cost)] = g_err

        if tail and depth == cut_at:
            tail_queries += 1
            point = tail.best(error_budget - g_err)
            if point is not None:
                c, e, witness = point
                if g_cost + c < incumbent_cost:
                    incumbent_cost = g_cost + c
                    incumbent_err = g_err + e
                    incumbent_choice = (*chosen, *witness)
            continue

        nodes_expanded += 1
        options_tested += len(sorted_blocks[depth])
        for opt_idx, opt in enumerate(sorted_blocks[depth]):
            next_cost = g_cost + opt["cost"]
            next_err = g_err + opt["err"]
            if next_err + min_rem_err[depth + 1] > error_budget:
                fathomed_by_budget += 1
                continue
            next_f = lower_bound(depth + 1, next_cost, next_err)
            if next_f >= incumbent_cost:
                fathomed_by_bound += 1
                continue
            if depth + 1 == n:
                # Reached a strictly better feasible leaf!
                incumbent_cost = next_cost
                incumbent_err = next_err
                incumbent_choice = (*chosen, opt_idx)
                continue
            tie += 1
            heapq.heappush(pq, (next_f, -(depth + 1), tie, depth + 1, next_cost, next_err, (*chosen, opt_idx)))

    if not pq:
        proved_optimal = True

    selected = [sorted_blocks[i][idx] for i, idx in enumerate(incumbent_choice)]
    # Retained for older reports. This compares expanded prefixes with the product of leaf counts.
    pruning_pct = round(100.0 * (1.0 - nodes_expanded / max(1, raw_space)), 6)
    return {
        "status": "optimal" if proved_optimal else "feasible_budget_cap",
        "proved_optimal": proved_optimal,
        "error_budget": error_budget,
        "optimal_cost": incumbent_cost,
        "optimal_err": incumbent_err,
        "selected": selected,
        "stats": {
            "blocks": n,
            "raw_combinatorial_space": raw_space,
            "nodes_expanded": nodes_expanded,
            "option_tests": options_tested,
            "tail_pairs": tail.pairs_scored if tail else 0,
            "tail_queries": tail_queries,
            "tail_points": len(tail.points) if tail else 0,
            "tail_stages": tail.stages if tail else 0,
            "fathomed_by_bound": fathomed_by_bound,
            "fathomed_by_budget": fathomed_by_budget,
            "fathomed_by_dominance": fathomed_by_dominance,
            "effective_pruning_pct": pruning_pct,
        },
    }


def pipeline_budget_sweep(block_options, budgets, *, pair_budget=65536, max_expansions=50000):
    """Solve many budgets on exactly the same option tables. Return one indexed witness per optimum.

    The compiled table must cover the entire pipeline. Otherwise route the requests to the
    existing bounded solver and propagate its individual completion statuses.
    """
    if not block_options or any(not opts for opts in block_options):
        raise ValueError("expected a nonempty pipeline with options for each block")
    if type(pair_budget) is not int or pair_budget < 0:
        raise ValueError("pair_budget must be a nonnegative integer")
    budgets = list(budgets)
    if any(type(b) is not int for b in budgets):
        raise ValueError("expected integer error budgets")
    if not budgets:
        return {"method": "empty", "pairs_scored": 0, "points": 0, "results": []}
    table = SuffixFrontier.build(block_options, len(block_options), pair_budget)
    if table.stages != len(block_options):
        return {"method": "bounded_search", "pairs_scored": table.pairs_scored, "points": 0,
                "results": [branch_and_bound_pipeline(block_options, b, max_expansions) for b in budgets]}
    results = []
    for b in budgets:
        point = table.best(b)
        if point is None:
            results.append({"status": "infeasible", "error_budget": b})
        else:
            cost, err, ids = point
            results.append({"status": "optimal", "proved_optimal": True, "error_budget": b,
                            "optimal_cost": cost, "optimal_err": err,
                            "selected": [opts[j] for opts, j in zip(block_options, ids, strict=True)]})
    return {"method": "table", "pairs_scored": table.pairs_scored, "points": len(table.points), "results": results}


def lagrangian_dual_certificate(
    block_options: list[list[dict]],
    error_budget: int,
    primal_cost: int | None = None,
    steps: int = 80,
) -> dict:
    """Certify ceil(D(lambda)) using integers. primal_cost is a supplied feasible upper bound.

    D is the lower envelope of lines c + lambda * (e - budget). Two plans
    with opposite slopes give a tent-shaped upper bound. Query its apex
    exactly and replace one line until the bound is tight or steps runs out.
    Each queried value is a valid dual bound even at the iteration limit.
    """
    def totals(key):
        chosen = [min(opts, key=key) for opts in block_options]
        return sum(o["cost"] for o in chosen), sum(o["err"] for o in chosen)

    left_c, left_e = totals(lambda o: (o["cost"], o["err"]))
    right_c, right_e = totals(lambda o: (o["err"], o["cost"]))
    best_lam, best_dual = Fraction(0), Fraction(left_c)
    best_c, best_e = left_c, left_e
    if left_e <= error_budget:
        status = "maximized"
    elif right_e > error_budget:
        status = "unbounded_infeasible"
    else:
        status = "iteration_limit"
        for _ in range(steps):
            lam = Fraction(right_c - left_c, left_e - right_e)
            p, q = lam.numerator, lam.denominator
            cost, err = totals(lambda o: (q * o["cost"] + p * o["err"], o["err"]))
            value = cost + lam * (err - error_budget)
            if value >= best_dual:
                best_lam, best_dual, best_c, best_e = lam, value, cost, err
            if err == error_budget or q * cost + p * err == q * left_c + p * left_e:
                status = "maximized"
                break
            if err > error_budget:
                left_c, left_e = cost, err
            else:
                right_c, right_e = cost, err

    dual_lb = ceil_div(best_dual.numerator, best_dual.denominator)
    gap_pct = None
    zero_gap = None
    if primal_cost is not None and status != "unbounded_infeasible":
        if primal_cost < dual_lb:
            raise ValueError("supplied primal cost is below the certified lower bound")
        zero_gap = primal_cost == dual_lb
        if zero_gap:
            gap_pct = 0.0
        elif primal_cost > 0:
            gap_pct = round(100 * (primal_cost - dual_lb) / primal_cost, 4)

    return {
        "best_lambda": round(float(best_lam), 6) if best_lam < 2**53 else round(best_lam),
        "lambda_numerator": best_lam.numerator,
        "lambda_denominator": best_lam.denominator,
        "dual_status": status,
        "dual_lower_bound": dual_lb,
        "dual_primal_cost_at_lam": best_c,
        "dual_primal_err_at_lam": best_e,
        "error_budget": error_budget,
        "primal_cost": primal_cost,
        "certified_duality_gap_pct": gap_pct,
        "zero_gap_global_optimum": zero_gap,
    }


def g42_stage2_tiled_reference(x_bf16, weight_fp32, eps: float = 1e-20, tm: int = 32, tk: int = 512):
    """CPU/PyTorch exact algorithmic reference for Stage-2 zero-materialization G42 MHC projection.

    Never materializes an FP32 [T, 20480] intermediate tensor: streams BF16 [tm, tk] chunks,
    accumulates both `sum_sq[tm]` and `proj[tm, 24]` in FP32, then scales by `rsqrt(mean + eps)`.
    """
    import torch

    rows, features = x_bf16.shape
    outputs = weight_fp32.shape[0]
    out = torch.empty((rows, outputs), dtype=torch.float32, device=x_bf16.device)
    for r0 in range(0, rows, tm):
        r1 = min(rows, r0 + tm)
        acc_sq = torch.zeros((r1 - r0, 1), dtype=torch.float32, device=x_bf16.device)
        acc_proj = torch.zeros((r1 - r0, outputs), dtype=torch.float32, device=x_bf16.device)
        for k0 in range(0, features, tk):
            k1 = min(features, k0 + tk)
            x_tile = x_bf16[r0:r1, k0:k1].float()       # resident in UB/L1 only, never written to HBM!
            w_tile = weight_fp32[:, k0:k1]              # [24, tk]
            acc_sq.add_(x_tile.square().sum(dim=1, keepdim=True))
            acc_proj.add_(x_tile @ w_tile.T)
        inv_rms = torch.rsqrt(acc_sq / float(features) + eps)
        out[r0:r1] = acc_proj * inv_rms
    return out


def g42_stage2_dual_bf16_reference(x_bf16, weight_fp32, eps: float = 1e-20, tm: int = 4, tk: int = 512):
    """Exact CPU reference for 3-slice Ozaki BF16 Cube `tl.dot` (`W = W_hi + W_mid + W_lo`) on Ascend 910B3.

    DaVinci A2 Cube units have no native IEEE FP32xFP32 matmul. A 2-slice BF16 split (~16-bit mantissa)
    reaches ~2.5e-5 on near-`eps` (`1e-10`) rows, exceeding the 2e-5 Sinkhorn contract; a 3-slice BF16
    split (`W_hi + W_mid + W_lo`, 24-bit full FP32 mantissa, streamed one slice at a time in UB) recovers
    full FP32 parity (< 5e-6) using only native BF16xBF16->FP32 Cube contractions.
    """
    import torch

    rows, features = x_bf16.shape
    outputs = weight_fp32.shape[0]
    w_hi = weight_fp32.to(torch.bfloat16)
    rem1 = weight_fp32 - w_hi.float()
    w_mid = rem1.to(torch.bfloat16)
    w_lo = (rem1 - w_mid.float()).to(torch.bfloat16)
    out = torch.empty((rows, outputs), dtype=torch.float32, device=x_bf16.device)
    for r0 in range(0, rows, tm):
        r1 = min(rows, r0 + tm)
        acc_sq = torch.zeros((r1 - r0, 1), dtype=torch.float32, device=x_bf16.device)
        acc_proj = torch.zeros((r1 - r0, outputs), dtype=torch.float32, device=x_bf16.device)
        for k0 in range(0, features, tk):
            k1 = min(features, k0 + tk)
            x_b = x_bf16[r0:r1, k0:k1]
            x_f = x_b.float()
            acc_sq.add_(x_f.square().sum(dim=1, keepdim=True))
            # Three sequential native BF16->FP32 Cube dot products (only 1 W-slice live in UB at a time).
            acc_proj.add_(x_f @ w_hi[:, k0:k1].float().T)
            acc_proj.add_(x_f @ w_mid[:, k0:k1].float().T)
            acc_proj.add_(x_f @ w_lo[:, k0:k1].float().T)
        inv_rms = torch.rsqrt(acc_sq / float(features) + eps)
        out[r0:r1] = acc_proj * inv_rms
    return out


def select_g42_stage2_910b3_config(rows: int, outputs: int = 24, block_k: int = 512) -> dict:
    """Adaptive Ascend 910B3 (192 KiB UB / ~168 KiB usable, 40 AIV / 20 AIC) launch policy.

    Avoids both UB overflow (legacy BLOCK_M=32 -> ~345 KiB!) and small-T core starvation.
    """
    output_pad = 1 << (outputs - 1).bit_length()  # next power of 2 (24 -> 32)
    if rows <= 16:
        block_m, mode = 1, "aiv_fp32"
    elif rows <= 64:
        block_m, mode = 2, "aiv_fp32"
    elif rows <= 256:
        block_m, mode = 4, "aiv_fp32"
    else:
        block_m, mode = 8, "cube_dual_bf16"
    return {
        "target": "ascend_910b3",
        "mode": mode,
        "block_m": block_m,
        "block_k": block_k,
        "outputs": outputs,
        "output_pad": output_pad,
        "bufs": 1,
        "pretransposed_w": True,
        "nd_format_guard": True,
    }


def emit_g42_stage2_triton_kernel(block_m: int = 4, block_k: int = 512, outputs: int = 24) -> str:
    """Emit Ascend 910B3-hardened Stage-2 zero-materialization Triton-Ascend kernels.

    Fixes all 6 hardware hazards audited against HiDevLab 910B3:
    1. Power-of-2 `OUTPUT_PAD = 32` (`tl.arange(0, OUTPUT_PAD)`) + `mask_n = offs_n < OUTPUTS`
       on both weight loads and output stores (zero OOB HBM corruption).
    2. Pure AIV Vector IEEE FP32 route (`g42_stage2_aiv_fp32_rms_proj_kernel`) avoiding DaVinci A2
       non-native FP32 Cube degradation & AIC:AIV cross-core sync.
    3. Ozaki dual-BF16 Cube route (`g42_stage2_fused_rms_proj_kernel`) using native BF16 `tl.dot`
       on `W = W_hi + W_lo` with FP32 accumulation to satisfy `< 2e-5` Sinkhorn parity at large T.
    4. Pre-transposed padded static weights `[FEATURES, OUTPUT_PAD]` (zero inner-loop `tl.trans`).
    5. UB-safe adaptive `BLOCK_M` selector (`<= 168 KiB` usable UB on 910B3 192 KiB physical UB).
    6. Explicit `ND_FORMAT = 2` runtime guard against upstream `FRACTAL_NZ` tensors.
    """
    output_pad = 1 << (outputs - 1).bit_length()
    return f'''"""Auto-generated Stage-2 G42 MHC Zero-Materialization Fused Kernels (Ascend 910B3-Hardened).
Eliminates the entire FP32 [T, 20480] HBM write+read roundtrip by streaming K in {block_k}-wide
chunks into UB/L1, with power-of-2 OUTPUT_PAD={output_pad} + mask_n, pre-transposed static weights,
and both Pure-AIV IEEE FP32 and Ozaki Dual-BF16 Cube `tl.dot` execution paths.
Default tile hint: BLOCK_M={block_m}, BLOCK_K={block_k}, OUTPUTS={outputs}, OUTPUT_PAD={output_pad}.
"""
import triton
import triton.language as tl

ND_FORMAT = 2


def assert_ascend_nd_format(tensor) -> None:
    """Guard against upstream FRACTAL_NZ tensors on torch_npu before launching Triton-Ascend."""
    try:
        import torch_npu  # type: ignore
    except ImportError:
        return
    fmt = torch_npu.get_npu_format(tensor)
    if fmt != ND_FORMAT:
        raise ValueError(f"Expected Ascend ND format ({{ND_FORMAT}}), got format={{fmt}}")


def select_stage2_block_m(rows: int) -> tuple[int, str]:
    """Adaptive 910B3 (192 KiB physical / 168 KiB usable UB, 40 AIV / 20 AIC) schedule selector."""
    if rows <= 16:
        return 1, "aiv_fp32"
    if rows <= 64:
        return 2, "aiv_fp32"
    if rows <= 256:
        return 4, "aiv_fp32"
    return 8, "cube_dual_bf16"


@triton.jit
def g42_stage2_aiv_fp32_rms_proj_kernel(
    x_ptr,          # BF16 [T, 20480] (ND format)
    w_t_ptr,        # FP32 pre-transposed & zero-padded [20480, OUTPUT_PAD]
    out_ptr,        # FP32 [T, OUTPUTS]
    rows,
    eps,
    FEATURES: tl.constexpr,
    OUTPUTS: tl.constexpr,
    OUTPUT_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pure AIV Vector IEEE FP32 fused RMS+Projection kernel (zero Cube FP32 degradation, zero CV sync)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    offs_n = tl.arange(0, OUTPUT_PAD)
    mask_n = offs_n < OUTPUTS

    acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_proj = tl.zeros((BLOCK_M, OUTPUT_PAD), dtype=tl.float32)

    for k0 in range(0, FEATURES, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < FEATURES
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * FEATURES + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_sq += tl.sum(x_tile * x_tile, axis=1)

        # Pre-transposed [BLOCK_K, OUTPUT_PAD]: eliminates 40x inner-loop tl.trans.
        w_tile = tl.load(
            w_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        # Pure AIV vector contraction: exact IEEE FP32 accumulation inside UB (no Cube fallback).
        acc_proj += tl.sum(x_tile[:, :, None] * w_tile[None, :, :], axis=1)

    inv_rms = tl.rsqrt(acc_sq / FEATURES + eps)
    scaled = acc_proj * inv_rms[:, None]
    tl.store(
        out_ptr + offs_m[:, None] * OUTPUTS + offs_n[None, :],
        scaled,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def g42_stage2_fused_rms_proj_kernel(
    x_ptr,          # BF16 [T, 20480] (ND format)
    w_hi_t_ptr,     # BF16 pre-transposed & zero-padded slice 0 [20480, OUTPUT_PAD]
    w_mid_t_ptr,    # BF16 pre-transposed & zero-padded slice 1 [20480, OUTPUT_PAD]
    w_lo_t_ptr,     # BF16 pre-transposed & zero-padded slice 2 [20480, OUTPUT_PAD]
    out_ptr,        # FP32 [T, OUTPUTS]
    rows,
    eps,
    FEATURES: tl.constexpr,
    OUTPUTS: tl.constexpr,
    OUTPUT_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """3-Slice Ozaki BF16 Cube `tl.dot` fused RMS+Projection kernel (24-bit FP32 mantissa on 910B3)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    offs_n = tl.arange(0, OUTPUT_PAD)
    mask_n = offs_n < OUTPUTS

    acc_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_proj = tl.zeros((BLOCK_M, OUTPUT_PAD), dtype=tl.float32)

    for k0 in range(0, FEATURES, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < FEATURES
        x_bf16 = tl.load(
            x_ptr + offs_m[:, None] * FEATURES + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        x_f32 = x_bf16.to(tl.float32)
        acc_sq += tl.sum(x_f32 * x_f32, axis=1)

        # Stream one BF16 weight slice at a time into UB/L0 to keep peak UB bounded while
        # preserving full 24-bit IEEE FP32 accuracy (< 5e-6 even on 1e-10 near-eps rows).
        w_hi = tl.load(
            w_hi_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc_proj += tl.dot(x_bf16, w_hi, out_dtype=tl.float32)

        w_mid = tl.load(
            w_mid_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc_proj += tl.dot(x_bf16, w_mid, out_dtype=tl.float32)

        w_lo = tl.load(
            w_lo_t_ptr + offs_k[:, None] * OUTPUT_PAD + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc_proj += tl.dot(x_bf16, w_lo, out_dtype=tl.float32)

    inv_rms = tl.rsqrt(acc_sq / FEATURES + eps)
    scaled = acc_proj * inv_rms[:, None]
    tl.store(
        out_ptr + offs_m[:, None] * OUTPUTS + offs_n[None, :],
        scaled,
        mask=mask_m[:, None] & mask_n[None, :],
    )
'''
