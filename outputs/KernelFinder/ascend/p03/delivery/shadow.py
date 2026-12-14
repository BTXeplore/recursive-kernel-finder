"""Certify integer workloads, including retrospective jobs and known budgets."""
from heapq import heapify, heappop, heappush
from itertools import combinations
from math import gcd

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
    return dict(lower=lower, achievable=max(loads), optimal=True if max(loads) == lower else None,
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


def balanced_quartets(demand, width, budget=4096):
    """Look for a witness at the work bound, never infer infeasibility on failure.

    The restricted search groups four jobs per lane with floor/ceiling loads.
    The independently checked lower bound applies even without that restriction.
    """
    if len(demand) != 4*width or len(demand) > 48:
        return None
    floor, high_count = divmod(sum(demand), width)
    ceiling = floor+bool(high_count)
    if max(demand) > ceiling:
        return None
    ids = sorted(range(len(demand)), key=lambda i: -demand[i])
    bins = {j: [] for j in ids}
    for a, b, c, d in combinations(ids, 4):
        load = demand[a]+demand[b]+demand[c]+demand[d]
        if floor <= load <= ceiling:
            bits = (1 << a) | (1 << b) | (1 << c) | (1 << d)
            bins[a].append((bits, (a,b,c,d), load-floor))

    def find(live, count, high):
        nonlocal budget
        if not live:
            return [] if high == count == 0 else None
        if budget <= 0:
            return None
        budget -= 1
        j = next(i for i in ids if (1 << i) & live)
        for mask, lane, extra in bins[j]:
            if not budget:
                break
            if mask & live != mask or not 0 <= high-extra < count:
                continue
            tail = find(live ^ mask, count-1, high-extra)
            if tail is not None:
                return [list(lane), *tail]
        return None

    return find((1 << len(demand))-1, width, high_count)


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
    order = sorted(range(len(spans)), key=lambda j: (spans[j][0], j))
    return plan_lengths(demand, width, order)


def plan_lengths(demand, width=12, order=None):
    """Pack supplied positive integer budgets. These may be known before service."""
    integer(width, 1, 4096)
    check(isinstance(demand, list) and 0 < len(demand) <= 512, "bad demand")
    for n in demand:
        integer(n, 1)
    if order is None:
        order = list(range(len(demand)))
    check(isinstance(order, list) and all(type(i) is int for i in order)
          and sorted(order) == list(range(len(demand))), "invalid queue order")
    fifo = greedy(demand, width, order)
    refill_order = sorted(range(len(demand)), key=lambda j: -demand[j])
    lpt = greedy(demand, width, refill_order)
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
    result = certificate(demand, plan, width)
    if not result["optimal"]:
        witness = balanced_quartets(demand, width)
        if witness is not None:
            result = certificate(demand, witness, width)
    return dict(first_observed=fifo["achievable"], longest_first=lpt["achievable"],
                refill_order=refill_order, balanced=result)


def attainable_bound(demand, lower, upper):
    """Tighten a valid bound. The heaviest lane must itself be a subset sum.

    All work is integral. If the scaled range is too large for the bitset,
    use only divisibility. The empty set seeds a left-to-right 0/1 recurrence.
    """
    scale = gcd(*demand)
    lo = (lower+scale-1)//scale
    hi = upper//scale
    check(lo <= hi and upper % scale == 0, "infeasible load bounds")
    if lo == hi or hi > 131072:
        return lo*scale
    possible = 1
    mask = (1 << (hi+1))-1
    for cost in demand:
        possible |= (possible << (cost//scale)) & mask
    eligible = possible >> lo
    check(eligible > 0, "witness load is not a subset sum")
    return (lo+(eligible & -eligible).bit_length()-1)*scale


def plan_queue(demand, width=12):
    """Advisory only. Durations are user-supplied positive, nonpreemptive work units."""
    from ..forecast.model import LIMITS
    plan = plan_lengths(demand, width)
    choice = plan["balanced"]
    lower = attainable_bound(demand, choice["lower"], choice["achievable"])
    return dict(**LIMITS, offline_only=True, width=width,
                boundary="fixed independent durations, all available at time zero",
                fifo_units=plan["first_observed"], longest_first_units=plan["longest_first"],
                longest_first_refill_order=plan["refill_order"], automatic_policy=None,
                work_bound=choice["lower"], lower_bound=lower, feasible_units=choice["achievable"],
                optimum_proved=lower == choice["achievable"], placement=choice["placement"],
                loads=choice["loads"], optimum_interval=[lower, choice["achievable"]])
