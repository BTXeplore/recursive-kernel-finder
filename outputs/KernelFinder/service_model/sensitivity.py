"""Timing uncertainty after the first unguarded emission of each request."""

from heapq import heapreplace
from itertools import product
from math import prod

from ascend.p03.delivery.envelope import wall
from ascend.p03.delivery.shadow import plan_queue
from .graph import analyze_batch, check, natural
from .schedule import simulate


def _simultaneous(ops, policy, demand, arrival, width, bounds, profiles, report, vectors):
    """Exact endpoints without enumerating event counts or expanding long traces."""
    check(policy in ("fifo", "longest", "packed"), "fixed admission order required")
    placement = None
    order = list(range(len(demand)))
    if policy == "packed":
        placement = plan_queue(demand, width)["placement"]
    elif policy == "longest":
        order.sort(key=lambda j: -demand[j])  # Stable tie-break by request id.

    # The declared graph is a longest path of nonnegative affine durations.
    # Check its actual price table as well, including communication overlap.
    costs = []
    for k in range(1, min(width, len(demand))+1):
        if k not in profiles:
            profiles[k] = analyze_batch(ops, k)
        costs.append(profiles[k]["wall_ns"])
    check(costs == sorted(costs), "nonmonotone service curve")

    def price(counts):
        if placement is None:
            # The sorted load vector updates by dropping the smallest entry,
            # adding the next job to that entry and sorting. Every operation
            # preserves componentwise order between the two endpoint runs.
            loads = [0]*width
            for j in order:
                heapreplace(loads, loads[0] + counts[j])
        else:
            loads = [sum(counts[j] for j in lane) for lane in placement]
        occupied = sorted((x for x in loads if x), reverse=True)
        return arrival + wall(occupied, costs[:len(occupied)]), occupied

    first, last = zip(*bounds)
    lo, low_loads = price(first)
    hi, high_loads = price(last)
    check(len(low_loads) == len(high_loads) and all(x <= y for x, y in zip(low_loads, high_loads))
          and report["lower_ns"] <= lo <= hi <= report["upper_ns"], "load certificate")
    if vectors <= 256:
        report["schedules"] = vectors  # legacy count of possible event vectors
    # Large legal workloads can exceed Python's decimal conversion limit.
    if vectors.bit_length() <= 2048:
        report["event_count_vectors"] = str(vectors)
    else:
        report["event_count_vectors_hex"] = hex(vectors)
    return dict(report, lower_ns=lo, upper_ns=hi, exact=True, method="simultaneous_arrivals",
                minimizing_counts=first, maximizing_counts=last,
                minimum_loads=low_loads, maximum_loads=high_loads)


def envelope(ops, policy, demand, arrivals, chunks, width, prefixes, cap=None):
    """Hold the certified prefixes, then allow any 1..cap positive tokens per event.

    Dispatch only uses arrivals, budgets, lane availability and the clock. Therefore
    all suffixes of a fixed event count induce the same schedule. For R > 0 every
    count from ceil(R/cap) to R is attainable by distributing the R-count extras.
    These are model possibilities, with no claim that a decoder realizes them.
    """
    if cap is not None:
        natural(cap, 1, 10**6)
        check(all(max(seq) <= cap for seq in chunks), "emission exceeds cap")
    else:
        cap = 10**6  # input language limit
    bounds = []
    for seq, i in zip(chunks, prefixes, strict=True):
        remaining = sum(seq[i:])
        bounds.append((i + (remaining + cap - 1) // cap, i + remaining))
    # Batch costs are nondecreasing with active count. Every event costs at
    # least d_min time on its own lane. All stalls end by the final arrival.
    profiles = {}
    for active in {1, min(len(demand), width)}:
        profiles[active] = analyze_batch(ops, active)
    fast = profiles[1]["wall_ns"]
    slow = profiles[min(len(demand), width)]["wall_ns"]
    lo = max(
        max(t + a * fast for t, (a, _) in zip(arrivals, bounds, strict=True)),
        ((sum(a for a, _ in bounds) + width - 1) // width) * fast,
    )
    hi = max(arrivals) + sum(b for _, b in bounds) * slow
    feasible = prod(b - a + 1 for a, b in bounds)
    report = dict(
        scope="candidate time only, no output guarantee beyond certified prefixes",
        emission_cap=cap,
        event_intervals=bounds,
        lower_ns=lo,
        upper_ns=hi,
        exact=False,
    )
    if all(t == arrivals[0] for t in arrivals):
        return _simultaneous(ops, policy, demand, arrivals[0], width, bounds, profiles, report, feasible)
    if len(bounds) > 8 or feasible > 256 or feasible * sum(b for _, b in bounds) > 65536:
        return report

    values = []
    for counts in product(*(range(a, b + 1) for a, b in bounds)):
        trajectory = []
        for seq, i, n in zip(chunks, prefixes, counts, strict=True):
            k = n - i
            q, r = divmod(sum(seq[i:]), k) if k else (0, 0)
            trajectory.append(seq[:i] + [q + 1] * r + [q] * (k - r))
        row = simulate(ops, policy, demand, arrivals, trajectory, width, profiles)
        values.append((row["wall_ns"], counts))
    first, last = min(values), max(values)
    check(lo <= first[0] <= last[0] <= hi, "invalid timing bounds")
    return dict(
        report,
        lower_ns=first[0],
        upper_ns=last[0],
        exact=True,
        schedules=feasible,
        minimizing_counts=first[1],
        maximizing_counts=last[1],
    )
