"""Monoid-valued Pareto Bellman DP and amortized horizon analysis for large DAGs.

Implements the executable counterpart of `MinimalStateFrontier.lean`:

- Solves exact multi-objective Pareto frontiers over the mixed ordered monoid
  `(exec_ns, setup_ns, graphs, route_graphs, peak_bytes)` where the first four
  axes add (`+`) and `peak_bytes` takes the tropical maximum (`max`).
- Supports optional hardware state `hw` transitions and hard resource budgets
  (`max_setup_ns`, `max_graphs`, `max_route_graphs`, `max_peak_bytes`).
- Indexes ready regions by their topological minimum vertex so exact DP over the
  order-ideal lattice `J(P)` scales to 40-layer (442-node) DeepSeek-1214 models
  in milliseconds rather than hitting the 18-node bitmask wall.
- Computes the exact piecewise-linear amortized horizon envelope
  `Total(N) = N * exec_ns + setup_ns` over all request counts `N >= 1`.
"""

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

if __package__:
    from .convex_frontier import (
        _graph_structure,
        _indices,
        build_multilayer_1214,
        discover_convex_regions,
        frontier_antichain,
    )
else:
    from convex_frontier import (
        _graph_structure,
        _indices,
        build_multilayer_1214,
        discover_convex_regions,
        frontier_antichain,
    )


COST_AXES = ("exec_ns", "setup_ns", "graphs", "route_graphs", "peak_bytes")
ZERO_COST = (0, 0, 0, 0, 0)


def combine_cost(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Mixed monoid operation: `(+, +, +, +, max)` verified in `MinimalStateFrontier.lean`."""
    return (
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] if a[4] >= b[4] else b[4],
    )


def dominates(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """Componentwise dominance `a ≼ b`."""
    return (
        a[0] <= b[0]
        and a[1] <= b[1]
        and a[2] <= b[2]
        and a[3] <= b[3]
        and a[4] <= b[4]
    )


def _normalize_cost(raw) -> tuple[int, int, int, int, int]:
    if type(raw) is int:
        if raw < 0:
            raise ValueError("cost entries must be nonnegative integers")
        return (raw, 0, 0, 0, 0)
    if isinstance(raw, dict):
        vals = []
        for k in COST_AXES:
            v = raw.get(k, 0)
            if type(v) is not int or v < 0:
                raise ValueError(f"cost[{k!r}] must be a nonnegative integer")
            vals.append(v)
        return tuple(vals)
    if isinstance(raw, (list, tuple)) and len(raw) == 5:
        for v in raw:
            if type(v) is not int or v < 0:
                raise ValueError("vector cost entries must be nonnegative integers")
        return tuple(raw)
    raise TypeError("cost must be a nonnegative int, 5-tuple, or dict of COST_AXES")


def _within_budgets(cost: tuple[int, ...], budgets: tuple[int | None, ...]) -> bool:
    for c, b in zip(cost, budgets):
        if b is not None and c > b:
            return False
    return True


def _insert_pareto(
    frontier: list[tuple[tuple[int, ...], object]],
    cand_cost: tuple[int, ...],
    cand_witness: object,
) -> list[tuple[tuple[int, ...], object]]:
    """Maintain an exact Pareto antichain, breaking exact ties deterministically."""
    for existing_cost, existing_witness in frontier:
        if dominates(existing_cost, cand_cost):
            if existing_cost == cand_cost and cand_witness < existing_witness:
                break
            return frontier
    kept = [
        item for item in frontier
        if not (dominates(cand_cost, item[0]) and (cand_cost != item[0] or cand_witness <= item[1]))
    ]
    kept.append((cand_cost, cand_witness))
    return kept


def _live_roots(live: int, parents: list[int]) -> int:
    roots = 0
    for u in _indices(live):
        if parents[u] == 0:
            roots |= 1 << u
    return roots


def pareto_optimize(
    deps: list[list[int]],
    outputs: list[int],
    barriers: list[int],
    region_variants: dict[tuple[int, ...], list[dict]],
    *,
    initial_hw: str = "init",
    budgets: dict[str, int | None] | None = None,
    max_states: int = 200_000,
) -> dict:
    """Compute the exact global Pareto frontier of executable covers on an arbitrary DAG.

    Parameters
    ----------
    deps, outputs, barriers:
        Topological DAG specification (arbitrary node count, no 18-node cap).
    region_variants:
        Mapping from `tuple(sorted_nodes)` -> list of implementation dicts, each with:
        - `cost`: int, 5-tuple, or dict of `(exec_ns, setup_ns, graphs, route_graphs, peak_bytes)`
        - optional `id`: label/variant identifier
        - optional `req_hw`: required hardware state tag (or None for any)
        - optional `next_hw`: resulting hardware state tag (or None to preserve current `hw`)
    initial_hw:
        Initial hardware state tag.
    budgets:
        Optional hard ceilings on any subset of `COST_AXES`.
    max_states:
        Safety limit on explored `(done, hw)` states (raises `ValueError` instead of
        silently truncating).

    Returns
    -------
    Exact Pareto frontier sorted by `(exec_ns, setup_ns, graphs, route_graphs, peak_bytes)`,
    plus state-space and frontier-width diagnostics.
    """
    info = _graph_structure(deps, outputs, barriers)
    n = info["n"]
    live = info["live"]
    opaque = info["opaque"]
    parents = info["parents"]
    live_children = info["children"]
    descendants = info["descendants"]

    budget_vec = tuple(
        None if not budgets else budgets.get(axis) for axis in COST_AXES
    )
    for axis, b in zip(COST_AXES, budget_vec):
        if b is not None and (type(b) is not int or b < 0):
            raise ValueError(f"budget[{axis!r}] must be a nonnegative integer or None")

    if not live:
        return {
            "frontier": [{
                "cost": dict(zip(COST_AXES, ZERO_COST)),
                "steps": [],
                "final_hw": initial_hw,
            }],
            "explored_states": 1,
            "max_antichain_width": 0,
            "live_nodes": 0,
            "can_dispatch": False,
            "authorizes_speed_claim": False,
        }

    live_roots = _live_roots(live, parents)
    by_min_node: dict[int, list[dict]] = defaultdict(list)

    for b in _indices(live & opaque):
        by_min_node[b].append({
            "nodes": (b,),
            "mask": 1 << b,
            "inputs": parents[b],
            "cost": ZERO_COST,
            "id": f"barrier:{b}",
            "req_hw": None,
            "next_hw": None,
        })

    for nodes_key, impls in region_variants.items():
        if not nodes_key:
            continue
        nodes_sorted = tuple(sorted(nodes_key))
        mask = 0
        for u in nodes_sorted:
            if not (0 <= u < n):
                raise ValueError(f"region node {u} out of range [0, {n})")
            if not (live & (1 << u)):
                raise ValueError(f"region contains dead node {u}")
            if opaque & (1 << u):
                raise ValueError(f"region cannot contain barrier node {u}")
            mask |= 1 << u
        ext_inputs = 0
        for u in nodes_sorted:
            ext_inputs |= parents[u] & ~mask
        min_u = nodes_sorted[0]
        for idx, impl in enumerate(impls):
            cost_vec = _normalize_cost(impl["cost"])
            if not _within_budgets(cost_vec, budget_vec):
                continue
            by_min_node[min_u].append({
                "nodes": nodes_sorted,
                "mask": mask,
                "inputs": ext_inputs,
                "cost": cost_vec,
                "id": impl.get("id", f"impl:{min_u}:{idx}"),
                "req_hw": impl.get("req_hw"),
                "next_hw": impl.get("next_hw"),
            })

    layers: dict[int, dict[tuple[int, str], list[tuple[tuple[int, ...], tuple]]]] = defaultdict(dict)
    layers[0][(0, initial_hw)] = [(ZERO_COST, ())]

    total_live = live.bit_count()
    explored_states = 0
    max_width = 0

    for popcount in range(total_live):
        layer_states = layers.pop(popcount, None)
        if not layer_states:
            continue
        for (done, hw), frontier in layer_states.items():
            explored_states += 1
            if explored_states > max_states:
                raise ValueError(f"exceeded max_states={max_states}; refuse silent truncation")
            width = len(frontier_antichain(done, descendants))
            if width > max_width:
                max_width = width

            cand_nodes = live_roots
            if done:
                for u in _indices(done):
                    cand_nodes |= live_children[u]
                cand_nodes &= ~done

            ready_steps = []
            for u in _indices(cand_nodes):
                if (parents[u] & ~done) != 0:
                    continue
                for step in by_min_node.get(u, ()):
                    if (done & step["mask"]) == 0 and (step["inputs"] & ~done) == 0:
                        req = step["req_hw"]
                        if req is None or req == hw:
                            ready_steps.append(step)

            for step in ready_steps:
                next_done = done | step["mask"]
                next_hw = hw if step["next_hw"] is None else step["next_hw"]
                next_pop = next_done.bit_count()
                bucket = layers[next_pop]
                key = (next_done, next_hw)
                existing = bucket.get(key, [])
                step_cost = step["cost"]
                step_tag = (step["nodes"], str(step["id"]))
                for base_cost, witness in frontier:
                    new_cost = combine_cost(base_cost, step_cost)
                    if not _within_budgets(new_cost, budget_vec):
                        continue
                    existing = _insert_pareto(existing, new_cost, witness + (step_tag,))
                if existing:
                    bucket[key] = existing

    final_layer = layers.pop(total_live, {})
    explored_states += len(final_layer)
    global_frontier: list[tuple[tuple[int, ...], tuple]] = []
    for (_, final_hw), frontier in sorted(final_layer.items()):
        for cost_vec, witness in frontier:
            global_frontier = _insert_pareto(global_frontier, cost_vec, (witness, final_hw))

    if not global_frontier:
        raise ValueError("no feasible executable cover satisfies the supplied variants and budgets")

    global_frontier.sort(key=lambda item: item[0])
    formatted = []
    for cost_vec, (witness, final_hw) in global_frontier:
        formatted.append({
            "cost": dict(zip(COST_AXES, cost_vec)),
            "steps": [{"nodes": list(nodes), "id": vid} for nodes, vid in witness],
            "final_hw": final_hw,
        })

    return {
        "frontier": formatted,
        "explored_states": explored_states,
        "max_antichain_width": max_width,
        "live_nodes": total_live,
        "can_dispatch": False,
        "authorizes_speed_claim": False,
    }


def amortized_horizon_envelope(frontier: list[dict]) -> list[dict]:
    """Compute exact piecewise-linear lower envelope of `N * exec_ns + setup_ns` for `N >= 1`.

    By `horizon_optimal_on_frontier` (`MinimalStateFrontier.lean`), every finite
    request horizon `N >= 1` attains its global minimum on the `(exec_ns, setup_ns)`
    lower convex hull of the Pareto frontier.
    """
    if not frontier:
        return []

    # Reduce to unique `(exec_ns, setup_ns)` keeping minimal setup for each exec slope.
    by_exec: dict[int, tuple[int, int]] = {}
    for idx, entry in enumerate(frontier):
        c = entry["cost"]
        e, s = int(c["exec_ns"]), int(c["setup_ns"])
        if e not in by_exec or s < by_exec[e][0]:
            by_exec[e] = (s, idx)

    # Sort by decreasing slope `exec_ns` (smallest setup first for small N -> steepest saving for large N).
    lines = sorted(((e, s, idx) for e, (s, idx) in by_exec.items()), key=lambda x: (-x[0], x[1]))

    # Standard exact rational lower-envelope hull for lines y = e * N + s.
    hull: list[tuple[int, int, int, Fraction]] = []  # (exec, setup, idx, x_start)
    for e, s, idx in lines:
        while hull:
            pe, ps, _, px = hull[-1]
            if pe == e:
                if s < ps:
                    hull.pop()
                    continue
                break
            # Intersection N* where pe*N + ps == e*N + s => N* = (s - ps) / (pe - e).
            x_inter = Fraction(s - ps, pe - e)
            if x_inter <= px:
                hull.pop()
            else:
                hull.append((e, s, idx, x_inter))
                break
        else:
            hull.append((e, s, idx, Fraction(0)))

    # Clip to integer request horizons N >= 1.
    regimes = []
    for i, (e, s, idx, x_start) in enumerate(hull):
        x_end = hull[i + 1][3] if i + 1 < len(hull) else None
        if x_end is not None and x_end < 1:
            continue
        min_req = max(1, int(x_start) if x_start.denominator == 1 else int(x_start) + 1)
        if x_end is None:
            max_req = None
        else:
            max_req = int(x_end)
            if max_req < min_req:
                continue
        regimes.append({
            "frontier_index": idx,
            "exec_ns": e,
            "setup_ns": s,
            "switch_from_exact": str(x_start),
            "switch_to_exact": None if x_end is None else str(x_end),
            "min_requests": min_req,
            "max_requests": max_req,
        })
    return regimes


def analyze_1214_archive_frontier(
    *,
    num_layers_scale: int = 40,
    steps_per_request: int = 5,
    setup_ns_per_static_graph: int = 100_000_000,
    setup_ns_per_route_graph: int = 38_000_000,
    distinct_routes_per_layer: int = 5,
    max_route_graphs: int | None = None,
) -> dict:
    """Compute the exact Pareto frontier and horizon switch curves from archived PR #32 910C data.

    Reads the real frozen 910C calibration measurements in `ascend/auto1214/measurements.json`.
    Each graph capture carries an explicit `setup_ns` and `graphs` / `route_graphs` cost,
    separating universal route-agnostic plans (`route_graphs == 0`) from route-specialized
    warm-cache plans (`route_graphs > 0`). No hardware dispatch is authorized.
    """
    kf_root = Path(__file__).resolve().parents[1]
    meas_path = kf_root / "ascend" / "auto1214" / "measurements.json"
    data = json.loads(meas_path.read_bytes())
    records = data["calibration"]
    meta = records[0]
    deps = meta["deps"]
    outputs = meta["outputs"]
    barriers = meta["barriers"]

    from ascend.auto1214.layer import NAMES, candidates

    specs = candidates()
    trials = records[3:-1]
    calls_per_req = num_layers_scale * steps_per_request
    routed_idx = NAMES.index("routed")

    # Map each calibrated variant onto our 5-axis mixed cost monoid:
    # (exec_ns_per_request, setup_ns_whole_model, static_graphs, route_graphs, peak_bytes_proxy).
    region_variants: dict[tuple[int, ...], list[dict]] = defaultdict(list)
    for spec, row in zip(specs, trials, strict=True):
        if not row["matched"]:
            continue
        nodes = tuple(spec["nodes"])
        # Raw calibration sum over 2 probe layers of 3-call batch medians (denominator = 6).
        per_call_ns = round(sum(median(p) for p in row["samples"]) / 6)
        exec_ns = per_call_ns * calls_per_req
        uses_routed = routed_idx in nodes
        if spec["capture"]:
            if uses_routed:
                r_graphs = num_layers_scale * distinct_routes_per_layer
                s_graphs = 0
                setup_ns = r_graphs * setup_ns_per_route_graph
            else:
                s_graphs = num_layers_scale
                r_graphs = 0
                setup_ns = s_graphs * setup_ns_per_static_graph
        else:
            s_graphs = 0
            r_graphs = 0
            setup_ns = 0
        # Peak working-set proxy in KiB-scale bytes (monotone max axis).
        peak_bytes = 5120 * 2 * (4 if uses_routed else 2) * len(nodes)
        region_variants[nodes].append({
            "id": f"v{row['id']}:{'G' if spec['capture'] else 'E'}",
            "cost": (exec_ns, setup_ns, s_graphs, r_graphs, peak_bytes),
        })

    budgets = {"route_graphs": max_route_graphs} if max_route_graphs is not None else None
    solved = pareto_optimize(deps, outputs, barriers, region_variants, budgets=budgets)
    regimes = amortized_horizon_envelope(solved["frontier"])
    return {
        "source": "ascend/auto1214/measurements.json",
        "scope": "single-layer 910C archived calibration scaled to 40L x 5 steps (additive proxy)",
        "measured_e2e_generalization": False,
        "frontier_size": len(solved["frontier"]),
        "frontier": solved["frontier"],
        "horizon_regimes": regimes,
        "explored_states": solved["explored_states"],
        "max_antichain_width": solved["max_antichain_width"],
        "can_dispatch": False,
        "authorizes_speed_claim": False,
    }
