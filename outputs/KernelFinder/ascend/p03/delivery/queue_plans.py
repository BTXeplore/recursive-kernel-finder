"""Precomputed 0731 synthetic queues. One seed per permutation of three policies."""
import json
from random import Random

from .shadow import plan_lengths

WIDTH = 12
SEEDS = range(17201, 17207)
ORDERS = ("FPL", "PLF", "LPF", "LFP", "FLP", "PFL")
MODES = dict(F="fifo", P="packed", L="longest")


def plans():
    records = []
    for seed, order in zip(SEEDS, ORDERS, strict=True):
        demand = list(range(64, 289, 32))*6
        Random(seed).shuffle(demand)
        proposal = plan_lengths(demand, WIDTH)
        for code in order:
            lanes = proposal["balanced"]["placement"] if code == "P" else None
            queue = (sorted(range(len(demand)), key=lambda j: -demand[j])
                     if code == "L" else list(range(len(demand))))
            units = dict(F=proposal["first_observed"], L=proposal["longest_first"],
                         P=proposal["balanced"]["achievable"])
            records.append(dict(seed=seed, mode=MODES[code], demand=demand, width=WIDTH,
                                lanes=lanes, queue=queue if lanes is None else None,
                                units_if_uniform=units[code]))
    return records


if __name__ == "__main__":
    print(json.dumps(plans(), separators=(",", ":")))
