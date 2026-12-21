"""Exact duration differences for a closed, fully progressing tail.

Clocks are integer ns. One synchronous round serves every unfinished request,
with any integer delivery from one to max_chunk, capped by remaining work.
An arm pays its quoted cost for the number active *before* that delivery.
The two arms share a work vector, not necessarily a completion schedule.
"""
from collections import Counter

from ..forecast.graph import check
from ..forecast.model import LIMITS
from .model import integer


def _windows(remaining, chunk):
    # One constant interval for each run of rounds, including empty suffixes.
    lower = Counter((x+chunk-1)//chunk for x in remaining)
    upper = Counter(remaining)
    prev, lo, hi = 0, len(remaining), len(remaining)
    for end in sorted(lower.keys() | upper.keys()):
        yield end-prev, lo, hi
        lo -= lower[end]
        hi -= upper[end]
        prev = end


def _extreme(windows, costs, order):
    # Tie-break by the smallest index. Both ends move left, so the selected
    # width cannot increase, even when costs are signed and nonmonotone.
    total, prev = 0, len(order)
    final = [0]*(len(order)+1)
    for count, lo, hi in windows:
        width = min(range(lo, hi+1), key=costs.__getitem__)
        check(width <= prev, "nonmonotone optimizer")
        final[width] += count
        total += count*costs[width]
        prev = width
    # Conjugate the occupancy counts into per-request durations. Larger
    # remainders have both larger lower bounds and larger upper bounds.
    steps, duration = [0]*len(order), 0
    for width in range(len(order), 0, -1):
        duration += final[width]
        steps[order[width-1]] = duration
    return total, steps


def wall(steps, costs_ns):
    """Reconstruct one clock directly from individual completion steps."""
    counts = sorted(steps, reverse=True) + [0]
    return sum((counts[i]-counts[i+1])*c for i, c in enumerate(costs_ns))


def _prices(values, n):
    check(type(values) is list and len(values) == n, "one cost per positive active width")
    return [0] + [integer(x, 0, 10**15) for x in values]


def _one_slow_width(remaining, chunk, differences, max_steps, worst):
    """One positive width penalty, shared steps, excluding any setup charge."""
    slow = [j for j, d in enumerate(differences) if d > 0]
    if len(slow) != 1:
        return None
    j, = slow
    penalty = differences[j]
    r = sorted(remaining, reverse=True) + [0]
    # Width j is possible exactly at rounds left+1..right. Everywhere in
    # this interval it is uniquely worst. Outside it all prices are <= 0.
    left, right = (r[j]+chunk-1)//chunk, r[j-1]
    span = max(0, right-left)
    ordered = sorted(max_steps, reverse=True) + [0]
    check(ordered[j-1]-ordered[j] == span, "missing worst-width exposure")
    credit = span*penalty-worst
    check(credit >= 0, "invalid saving outside the slow width")
    needed = (credit+penalty-1)//penalty
    # If clipping the extremizer stays feasible and hits the bound, the
    # necessary count is also sufficient. Otherwise leave sharpness open.
    example = None
    if needed <= span:
        clipped = [min(x, left+needed) for x in max_steps]
        if all(x <= t*chunk for x, t in zip(remaining, clipped)):
            sizes = sorted(clipped, reverse=True) + [0]
            if sizes[j-1]-sizes[j] == needed and wall(clipped, differences[1:]) >= 0:
                example = clipped
    return dict(width=j, penalty_ns=penalty, max_rounds=span,
                guaranteed_saving_outside_width_ns=credit,
                rounds_required_for_tie_or_loss=needed, threshold_witness=example)


def envelope(remaining, max_chunk, reference_ns, candidate_ns, coupling="independent",
             setup_delta_ns=0):
    """Return tight bounds and two witnesses under the explicit progress model.

    shared_steps requires an independent guarantee of identical completion
    steps per request. An identical prompt or token count is insufficient.
    """
    check(type(remaining) is list and 1 <= len(remaining) <= 256, "expected 1..256 unfinished requests")
    n = len(remaining)
    for r in remaining:
        integer(r, 1)
    chunk = integer(max_chunk, 1, 1024)
    fixed = integer(setup_delta_ns, -10**18, 10**18)
    check(coupling in ("independent", "shared_steps"), "unknown coupling")
    ref, alt = _prices(reference_ns, n), _prices(candidate_ns, n)
    order = sorted(range(n), key=remaining.__getitem__, reverse=True)
    windows = list(_windows(remaining, chunk))

    def witness(sign):
        if coupling == "shared_steps":
            value, a = _extreme(windows, [sign*(x-y) for x, y in zip(alt, ref)], order)
            b = a.copy()
        else:
            first, a = _extreme(windows, [sign*x for x in alt], order)
            second, b = _extreme(windows, [-sign*x for x in ref], order)
            value = first+second
        for steps in (a, b):
            check(all(s <= r <= chunk*s for s, r in zip(steps, remaining)), "unreachable duration")
        g, t = wall(b, reference_ns), wall(a, candidate_ns)
        check(sign*value == t-g, "witness cost mismatch")
        return dict(delta_ns=t-g+fixed, candidate_steps=a, reference_steps=b,
                    candidate_tail_ns=t, reference_tail_ns=g)

    low, high = witness(1), witness(-1)
    lower, upper = low["delta_ns"], high["delta_ns"]
    check(lower <= upper, "reversed range")
    per_tail_saving = fixed - upper
    # One setup difference followed by N tails obeying the same bounds.
    # If the worst case is a tie or worse no eventual strict guarantee exists.
    repeats = max(1, fixed//per_tail_saving + 1) if per_tail_saving > 0 else None
    slow = None
    if coupling == "shared_steps":
        slow = _one_slow_width(remaining, chunk, [x-y for x, y in zip(alt, ref)],
                               high["candidate_steps"], upper-fixed)
    return dict(single_slow_width_excluding_setup=slow, boundary="closed_tail_every_unfinished_request_progresses",
                coupling=coupling, setup_delta_ns=fixed, windows=len(windows), exact_in_model=True,
                minimum=low, maximum=high, strictly_dominated_in_model=lower > 0,
                strict_win_impossible_in_model=lower >= 0, guaranteed_strict_win_in_model=upper < 0,
                max_setup_delta_ns_for_strict_win=per_tail_saving-1,
                guaranteed_strict_win_from_repetitions=repeats, **LIMITS)
