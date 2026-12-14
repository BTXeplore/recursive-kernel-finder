"""Timing uncertainty after the first unguarded emission of each request."""

from itertools import product
from math import prod

from .graph import analyze_batch, check, natural
from .schedule import simulate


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
