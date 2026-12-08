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
    find = commands.add_parser("search")
    find.add_argument("graph", type=Path)
    find.add_argument("--max-nodes", type=int, default=8)
    find.add_argument("--budget", type=int, default=10000)
    find.add_argument("--capacity-bytes", type=int)
    find.add_argument("--soc", default="unknown")
    find.add_argument("--partition", action="store_true", help="rank whole-node contiguous partitions by logical bytes")


def execute(a):
    if a.cann_command == "coverage":
        result = read(DATA / "coverage.json")
    else:
        g = Graph.from_record(read(a.graph))
        regions, stats = RegionSearch(g).enumerate(max_nodes=a.max_nodes, budget=a.budget, capacity=a.capacity_bytes)
        v = read(DATA / "profiles.json")["MultiAddRmsNormDynamicQuant"]["variants"]
        result = {"stats": stats, "regions": [asdict(r) for r in regions.values()],
                  "vendor_proposals": proposals(g, v, a.soc)}
        if a.partition:
            from .partition import partition
            result["partitions"] = partition(g, regions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    execute(parser.parse_args())
