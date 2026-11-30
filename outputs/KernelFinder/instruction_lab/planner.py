"""Turn formula dependencies into ordered, device-independent stages."""
from dataclasses import dataclass
from math import prod

from cut_contract import verify_interfaces
from formula import derive, partitions


@dataclass(frozen=True)
class Stage:
    name: str
    equations: tuple
    reads: tuple
    writes: tuple


def plan(recipe, sizes, max_plans=256):
    report = derive(recipe, sizes)
    steps = report["steps"]
    intervals_by_plan = partitions(len(steps), None, max_plans)

    stages = {}
    for first in range(len(steps)):
        for stop in range(first + 1, len(steps) + 1):
            group = steps[first:stop]
            names = tuple(step["name"] for step in group)
            reads = tuple(dict.fromkeys(value for step in group for value in step["uses"]
                                        if value not in names))
            needed = set(recipe["outputs"])
            needed.update(value for step in steps[stop:] for value in step["uses"])
            writes = tuple(name for name in names if name in needed)
            stages[first, stop] = Stage(f"stage_{first}_{stop}", names, reads, writes)

    plans = {}
    for intervals in intervals_by_plan:
        chain = tuple(stages[interval] for interval in intervals)
        verify_interfaces(steps, recipe["inputs"], recipe["outputs"],
                          ((stage.equations, stage.reads, stage.writes) for stage in chain))
        plans["/".join(stage.name for stage in chain)] = chain
    return report, list(stages.values()), plans


def buffer_shapes(recipe, report):
    return {**recipe["inputs"], **{step["name"]: step["axes"] for step in report["steps"]}}


def element_count(axes, dimensions):
    return prod(dimensions[axis] for axis in axes)
