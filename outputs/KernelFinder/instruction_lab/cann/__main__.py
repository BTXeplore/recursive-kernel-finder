"""Inspect the census or search a typed graph on CPU."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from .device_model import add_arguments as add_model_arguments, from_arguments as model_overrides
from .ir import Graph
from .multi import proposals
from .records import DATA, read
from .search import RegionSearch


def add_arguments(p):
    commands = p.add_subparsers(dest="cann_command", required=True)
    commands.add_parser("coverage")
    verify = commands.add_parser("check", help="replay a graph and proposed stage programs with the Lean kernel")
    verify.add_argument("request", type=Path)
    verify.add_argument("--lean-out", type=Path, help="emit independent Lean kernel replay of these exact verdicts")
    find = commands.add_parser("search")
    find.add_argument("graph", type=Path)
    find.add_argument("--max-nodes", type=int, default=8)
    find.add_argument("--budget", type=int, default=10000)
    capacity = find.add_mutually_exclusive_group()
    capacity.add_argument("--capacity-bytes", type=int)
    capacity.add_argument("--capacity-budgets", nargs="+", type=int,
                          help="search the same admitted graph across peak on-chip byte limits")
    find.add_argument("--error-budgets", nargs="+", type=int,
                      help="numerical error limits to cross with capacity budgets (current stages are exact)")
    find.add_argument("--memory-model", choices=("materialized", "persistent", "streaming"),
                      default="materialized")
    find.add_argument("--tile-rows", type=int, default=64,
                      help="rows per tile for the streaming working-set capacity model")
    find.add_argument("--frontier-work-limit", type=int, default=250000)
    find.add_argument("--soc", default="unknown")
    find.add_argument("--partition", action="store_true", help="rank whole-node contiguous partitions by logical bytes")
    find.add_argument("--emit-check", type=Path, help="save the independent Lean replay input")
    add_model_arguments(find)


def execute(a):
    if a.cann_command == "coverage":
        result = read(DATA / "coverage.json")
    elif a.cann_command == "check":
        from .admission import check
        request = read(a.request)
        result = check(request)
        if a.lean_out:
            from .lean_replay import emit
            emit(a.lean_out, request, result)
    else:
        from .lowerings import certified_search, propose_regions
        if not a.capacity_budgets and (a.error_budgets is not None or a.memory_model != "materialized"):
            raise ValueError("--error-budgets and --memory-model require --capacity-budgets")
        g = Graph.from_record(read(a.graph))
        profiles = read(DATA / "profiles.json")
        preferred, hints = propose_regions(g, profiles, a.max_nodes, a.budget)
        regions, stats = RegionSearch(g).enumerate(max_nodes=a.max_nodes, budget=a.budget,
                                                   capacity=a.capacity_bytes, preferred=preferred)
        stats["knowledge_hints"] = hints
        v = profiles["MultiAddRmsNormDynamicQuant"]["variants"]
        implementations = certified_search(g, regions, profiles, emit=a.emit_check, capacity=a.capacity_bytes,
                                           model=model_overrides(a))
        result = {"stats": stats, "regions": [asdict(r) for r in regions.values()],
                  "vendor_proposals": proposals(g, v, a.soc), "rkf_lowerings": implementations}
        if a.partition:
            from .partition import partition
            result["partitions"] = partition(g, regions, implementations["admitted"])
        if a.capacity_budgets:
            from .budget_search import budget_sweep
            complete = stats["complete"] and implementations["status"] not in ("checker_unavailable", "checker_error")
            result["budget_search"] = budget_sweep(
                g, regions, implementations["admitted"], a.capacity_budgets, errors=a.error_budgets or (0,),
                mode=a.memory_model, complete=complete, work_limit=a.frontier_work_limit,
                tile_rows=a.tile_rows)
            result["budget_search"]["max_region_nodes"] = a.max_nodes
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    execute(parser.parse_args())
