"""Inspect the census or search a typed graph on CPU."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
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
    find.add_argument("--capacity-bytes", type=int)
    find.add_argument("--soc", default="unknown")
    find.add_argument("--partition", action="store_true", help="rank whole-node contiguous partitions by logical bytes")
    find.add_argument("--emit-check", type=Path, help="save the independent Lean replay input")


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
        g = Graph.from_record(read(a.graph))
        profiles = read(DATA / "profiles.json")
        preferred, hints = propose_regions(g, profiles, a.max_nodes, a.budget)
        regions, stats = RegionSearch(g).enumerate(max_nodes=a.max_nodes, budget=a.budget,
                                                   capacity=a.capacity_bytes, preferred=preferred)
        stats["knowledge_hints"] = hints
        v = profiles["MultiAddRmsNormDynamicQuant"]["variants"]
        implementations = certified_search(g, regions, profiles, emit=a.emit_check, capacity=a.capacity_bytes)
        result = {"stats": stats, "regions": [asdict(r) for r in regions.values()],
                  "vendor_proposals": proposals(g, v, a.soc), "rkf_lowerings": implementations}
        if a.partition:
            from .partition import partition
            result["partitions"] = partition(g, regions, implementations["admitted"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    execute(parser.parse_args())
