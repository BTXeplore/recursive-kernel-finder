"""Turn formula dependencies into ordered, device-independent stages and Bellman-DP plans."""
from dataclasses import dataclass
from math import comb, prod

from cut_contract import verify_interfaces
from formula import derive, partitions


@dataclass(frozen=True)
class Stage:
    name: str
    equations: tuple
    reads: tuple
    writes: tuple


def buffer_shapes(recipe, report):
    return {**recipe["inputs"], **{step["name"]: step["axes"] for step in report["steps"]}}


def element_count(axes, dimensions):
    return prod(dimensions[axis] for axis in axes)


def stage_catalog(recipe, report):
    """Build all O(N^2) contiguous SSA stages and their exact additive logical I/O costs."""
    steps = report["steps"]
    dims = report["axis_sizes"]
    shapes = buffer_shapes(recipe, report)
    n = len(steps)
    if n < 1:
        raise ValueError("no live equations to compile")

    # Suffix liveness: values needed by outputs or any equation in steps[stop:].
    suffix_needed = [set(recipe["outputs"]) for _ in range(n + 1)]
    for stop in range(n - 1, -1, -1):
        suffix_needed[stop] = suffix_needed[stop + 1] | set(steps[stop]["uses"])

    elem_sizes = {name: element_count(axes, dims) for name, axes in shapes.items()}
    stages = {}
    metrics = {}
    for first in range(n):
        for stop in range(first + 1, n + 1):
            group = steps[first:stop]
            names = tuple(step["name"] for step in group)
            name_set = set(names)
            reads = tuple(dict.fromkeys(
                value for step in group for value in step["uses"] if value not in name_set
            ))
            needed = suffix_needed[stop]
            writes = tuple(name for name in names if name in needed)
            stage = Stage(f"stage_{first}_{stop}", names, reads, writes)
            stages[first, stop] = stage

            # Peak live feature-axis tensors inside this stage (used for optional resource pruning).
            live = {v for v in reads if "feature" in shapes[v]}
            peak_live = len(live)
            for idx, step in enumerate(group):
                if "feature" in shapes[step["name"]]:
                    live.add(step["name"])
                    peak_live = max(peak_live, len(live))
                later_uses = {u for s in group[idx + 1:] for u in s["uses"]}
                live = {v for v in live if v in later_uses}

            io_elems = sum(elem_sizes[v] for v in reads) + sum(elem_sizes[v] for v in writes)
            metrics[first, stop] = {
                "logical_io_elements": io_elems,
                "peak_live_features": peak_live,
            }
    return stages, metrics


def plan(recipe, sizes, max_plans=256, max_kernels=None):
    report = derive(recipe, sizes)
    steps = report["steps"]
    intervals_by_plan = partitions(len(steps), max_kernels, max_plans)
    stages, _ = stage_catalog(recipe, report)

    plans = {}
    for intervals in intervals_by_plan:
        chain = tuple(stages[interval] for interval in intervals)
        verify_interfaces(steps, recipe["inputs"], recipe["outputs"],
                          ((stage.equations, stage.reads, stage.writes) for stage in chain))
        plans["/".join(stage.name for stage in chain)] = chain
    used = {s.name for chain in plans.values() for s in chain}
    return report, [s for s in stages.values() if s.name in used], plans


def pareto_plan_dp(recipe, sizes, max_plans=64, max_kernels=None,
                   launch_penalty_elements=0, max_stage_live_features=None,
                   top_k_per_depth=4, witness_store=None, dtype_bits=32):
    """Exact Bellman-DP planner over additive stage logical I/O and optional witness feedback.

    Because reads(stage[i, j)) and writes(stage[i, j)) depend only on the boundary (i, j)
    and external outputs, total logical memory traffic (plus per-stage disassembly feedback
    penalties) is additive across cuts. Only a matching store whose entire declared
    schedule domain fails the resource policy can exclude a stage.
    """
    report = derive(recipe, sizes)
    stages, metrics = stage_catalog(recipe, report)
    return pareto_from_catalog(recipe, report, stages, metrics, max_plans, max_kernels, launch_penalty_elements,
                               max_stage_live_features, top_k_per_depth, witness_store, dtype_bits)


def pareto_from_catalog(recipe, report, stages, metrics, max_plans=64, max_kernels=None, launch_penalty_elements=0,
                        max_stage_live_features=None, top_k_per_depth=4, witness_store=None, dtype_bits=32,
                        io_metric="logical_io_elements"):
    """Bellman replay on a supplied catalog. Sparse catalogs restrict cuts to complete physical stages."""
    if witness_store is not None and not witness_store.matches(recipe, report["axis_sizes"], "nvidia_sm89"):
        witness_store = None
    if max_plans < 1 or top_k_per_depth < 1 or launch_penalty_elements < 0:
        raise ValueError("DP limits must be positive and launch penalty nonnegative")
    steps = report["steps"]
    n = len(steps)
    limit = n if max_kernels is None else min(n, max_kernels)
    if limit < 1:
        raise ValueError("max_kernels must be positive")

    # dp[pos][k] = sorted list of up to top_k_per_depth entries: (score, logical_io, intervals_tuple)
    dp = [{} for _ in range(n + 1)]
    dp[0][0] = [(0, 0, ())]

    for stop in range(1, n + 1):
        buckets = {}
        for first in range(stop):
            stage = stages.get((first, stop))
            if stage is None:
                continue
            stage_info = metrics[first, stop]
            if (max_stage_live_features is not None
                    and stage_info["peak_live_features"] > max_stage_live_features):
                continue
            if witness_store is not None and witness_store.rejects_stage(stage.name, dtype_bits=dtype_bits):
                continue
            stage_io = stage_info[io_metric]
            feedback_pen = (
                witness_store.stage_feedback_penalty(stage.name, dtype_bits=dtype_bits)
                if witness_store is not None else 0
            )
            for prev_k, entries in dp[first].items():
                next_k = prev_k + 1
                if next_k > limit:
                    continue
                penalty = launch_penalty_elements if prev_k > 0 else 0
                target = buckets.setdefault(next_k, [])
                for prev_score, prev_io, prev_intervals in entries:
                    target.append((
                        prev_score + stage_io + feedback_pen + penalty,
                        prev_io + stage_io,
                        (*prev_intervals, (first, stop)),
                    ))
        for k, candidates in buckets.items():
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            dp[stop][k] = candidates[:top_k_per_depth]

    # Collect Pareto frontier across kernel counts plus top candidates up to max_plans.
    all_final = []
    for k in sorted(dp[n]):
        for score, io_elems, intervals in dp[n][k]:
            all_final.append((score, k, io_elems, intervals))
    if not all_final:
        raise ValueError("no legal partition satisfies the stage resource constraint")

    # Preserve short control diversity before expanding into longer chains.
    # At budget 1 use only the minimum score. Thereafter keep a stable prefix.
    chosen = []
    seen = set()

    def add_entry(entry):
        intervals = entry[3]
        if intervals not in seen and len(chosen) < max_plans:
            seen.add(intervals)
            chosen.append(entry)

    if max_plans > 1:
        for k in dict.fromkeys((1, 2, n, *sorted(dp[n]))):
            for score, io_elems, intervals in dp[n].get(k, ())[:3 if k == 2 else 1]:
                add_entry((score, k, io_elems, intervals))

    for entry in sorted(all_final, key=lambda e: (e[0], e[1], e[3])):
        add_entry(entry)

    plans = {}
    plan_costs = {}
    used_stages = {}
    for score, k, io_elems, intervals in chosen:
        chain = tuple(stages[interval] for interval in intervals)
        verify_interfaces(steps, recipe["inputs"], recipe["outputs"],
                          ((stage.equations, stage.reads, stage.writes) for stage in chain))
        key = "/".join(stage.name for stage in chain)
        plans[key] = chain
        plan_costs[key] = {
            "kernels": k,
            io_metric: io_elems,
            "score": score,
            "intervals": [list(iv) for iv in intervals],
        }
        for iv in intervals:
            used_stages[iv] = stages[iv]

    ordered_stages = [used_stages[iv] for iv in sorted(used_stages)]
    return report, ordered_stages, plans, plan_costs


def plan_auto(recipe, sizes, max_plans=256, max_kernels=None,
              launch_penalty_elements=0, max_stage_live_features=None,
              top_k_per_depth=4, witness_store=None, dtype_bits=32):
    """Use exhaustive enumeration when small, and exact Bellman DP when above budget or constrained."""
    report = derive(recipe, sizes)
    if witness_store is not None and not witness_store.matches(recipe, report["axis_sizes"], "nvidia_sm89"):
        witness_store = None
    n = len(report["steps"])
    limit = n if max_kernels is None else min(n, max_kernels)
    if limit < 1 or max_plans < 1 or top_k_per_depth < 1 or launch_penalty_elements < 0:
        raise ValueError("expected live equations, positive limits and nonnegative launch penalty")
    exhaustive_count = sum(comb(n - 1, k - 1) for k in range(1, limit + 1))
    if witness_store is None and max_stage_live_features is None and exhaustive_count <= max_plans:
        report, stages, plans = plan(recipe, sizes, max_plans=max_plans, max_kernels=max_kernels)
        stages_map, metrics = stage_catalog(recipe, report)
        stage_by_name = {s.name: iv for iv, s in stages_map.items()}
        plan_costs = {}
        for key, chain in plans.items():
            ivs = [stage_by_name[s.name] for s in chain]
            io_elems = sum(metrics[iv]["logical_io_elements"] for iv in ivs)
            plan_costs[key] = {
                "kernels": len(chain),
                "logical_io_elements": io_elems,
                "score": io_elems + launch_penalty_elements * (len(chain) - 1),
                "intervals": [list(iv) for iv in ivs],
            }
        return report, stages, plans, plan_costs, "exhaustive"
    report, stages, plans, plan_costs = pareto_plan_dp(
        recipe, sizes, max_plans=max_plans, max_kernels=max_kernels,
        launch_penalty_elements=launch_penalty_elements,
        max_stage_live_features=max_stage_live_features,
        top_k_per_depth=top_k_per_depth,
        witness_store=witness_store,
        dtype_bits=dtype_bits,
    )
    return report, stages, plans, plan_costs, "bellman_dp"
