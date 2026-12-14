"""Offline schedules with unknown-in-advance job sizes. Never a service benchmark."""
from heapq import heapify, heappop, heappush

from ..forecast.graph import check
from .model import integer


def certificate(demand, placement, width):
    """Witness for nonpreemptive packing with all jobs available at step zero."""
    integer(width, 1, 4096)
    check(0 < len(demand) <= 65536, "empty or excessive demand")
    for n in demand:
        integer(n, 1)
    check(len(placement) == width, "lane count")
    jobs = [integer(j, 0, len(demand)-1) for lane in placement for j in lane]
    check(sorted(jobs) == list(range(len(demand))), "missing or duplicated job")
    loads = [sum(demand[j] for j in lane) for lane in placement]
    lower = max(max(demand), (sum(demand)+width-1)//width)
    return dict(lower=lower, achievable=max(loads), optimal=max(loads) == lower,
                loads=loads, placement=placement, offline_only=True)


def greedy(demand, width, order):
    lanes = [(0, j) for j in range(width)]
    heapify(lanes)
    placement = [[] for _ in lanes]
    for j in order:
        load, k = heappop(lanes)
        placement[k].append(j)
        heappush(lanes, (load+demand[j], k))
    return certificate(demand, placement, width)


def pack(spans, width=12):
    """Compare first-emission order and longest first with deterministic pair swaps.

    Jobs cost exactly their count of positive deliveries in this thought experiment.
    The arrival time, token stream and gap behavior of a real reschedule are unknown.
    """
    integer(width, 1, 4096)
    check(0 < len(spans) <= 512, "bad cohort size")
    demand = [integer(n, 1) for _, _, n in spans]
    for first, last, n in spans:
        check(1 <= integer(first) <= integer(last) and n <= last-first+1, "infeasible span")
    fifo = greedy(demand, width, sorted(range(len(spans)), key=lambda j: (spans[j][0], j)))
    lpt = greedy(demand, width, sorted(range(len(spans)), key=lambda j: -demand[j]))
    plan = [lane[:] for lane in lpt["placement"]]
    loads = lpt["loads"][:]
    for _ in range(256):
        i = max(range(width), key=loads.__getitem__)
        # Swap only from a heaviest lane to a lighter lane. Every accepted
        # exchange strictly decreases sum of squared loads.
        moves = []
        for j, lane in enumerate(plan):
            if loads[i] <= loads[j]:
                continue
            for a in plan[i]:
                for b in [None, *lane]:
                    delta = demand[a]-(demand[b] if b is not None else 0)
                    gain = delta*(loads[i]-loads[j]-delta)
                    if gain > 0:
                        moves.append((gain, a, b, j, delta))
        if not moves:
            break
        _, a, b, j, delta = max(moves, key=lambda item: item[0])
        plan[i].remove(a)
        plan[j].append(a)
        if b is not None:
            plan[j].remove(b)
            plan[i].append(b)
        loads[i] -= delta
        loads[j] += delta
    return dict(first_observed=fifo["achievable"], longest_first=lpt["achievable"],
                balanced=certificate(demand, plan, width))
