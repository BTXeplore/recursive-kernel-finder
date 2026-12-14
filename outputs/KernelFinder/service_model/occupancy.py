"""Finite-window occupancy and counter factors, adapted from Gemini 8d29c02."""

from collections import Counter
from fractions import Fraction as Q

from ascend.p03.forecast.model import rational

from .graph import check


def factors(work, wall, area):
    """Y = (T/W)(W/D). Interpreting W as an area requires a separate witness."""
    check(all(type(n) is int and n > 0 for n in (work, wall, area)), "bad counters")
    return dict(
        tokens=work,
        elapsed_ns=wall,
        area_ns=area,
        tokens_per_busy_s=str(Q(10**9 * work, area)),
        mean_parallelism=str(Q(area, wall)),
        tokens_per_s=str(Q(10**9 * work, wall)),
    )


def ratios(a, b):
    check(a["tokens"] == b["tokens"], "different work")
    efficiency, concurrency, rate = (
        Q(b[k]) / Q(a[k]) for k in ("tokens_per_busy_s", "mean_parallelism", "tokens_per_s")
    )
    check(efficiency * concurrency == rate, "inconsistent factors")
    return dict(
        efficiency_ratio=str(efficiency),
        parallelism_ratio=str(concurrency),
        rate_ratio=str(rate),
        faster_per_busy_s_slower_wall=efficiency > 1 > rate,
    )


def counter_proxy(rows, tokens):
    """Historical prefill + decode sums, with no observed request lifetimes."""

    def ns(field):
        values = [rational(r[field]) * 10**9 for r in rows]
        check(values and all(v >= 0 and v.denominator == 1 for v in values), "bad counter precision")
        return int(sum(values))

    return factors(
        tokens * len(rows), ns("duration_s"), ns("prefill_time_sum_s") + ns("decode_time_sum_s")
    )


def occupancy(spans, width, wall, emissions=None):
    """Sweep complete lifetimes within [0,wall]. Count a delivery at t on (previous,t].

    The delivered chunks are optional per-request lists of (absolute ns, token count).
    Never impute tokens or assume a single contiguous full window. At shared endpoints
    an ending job occupies the preceding interval, a starting job the following one.
    """
    check(
        type(width) is int and width > 0 and type(wall) is int and wall > 0 and spans,
        "missing observation window",
    )
    changes = Counter({0: 0, wall: 0})
    by_time = Counter()
    area = 0
    if emissions is not None:
        check(len(emissions) == len(spans), "incomplete chunk trace")
    for j, (a, b) in enumerate(spans):
        check(type(a) is type(b) is int and 0 <= a < b <= wall, "invalid request interval")
        changes[a] += 1
        changes[b] -= 1
        area += b - a
        if emissions is not None:
            previous = a
            check(emissions[j], "missing chunks")
            for t, n in emissions[j]:
                check(type(t) is type(n) is int and a < t <= b and previous <= t and n > 0, "bad chunk")
                by_time[t] += n
                previous = t
    live = last = full_tokens = full_runs = 0
    histogram = Counter()
    was_full = False
    for t in sorted(changes.keys() | by_time.keys()):
        if t > last:
            histogram[live] += t - last
            if live == width:
                full_tokens += by_time[t]
                full_runs += int(not was_full)
            was_full = live == width
        live += changes[t]
        check(0 <= live <= width, "capacity exceeded")
        last = t
    check(
        live == 0
        and sum(histogram.values()) == wall
        and sum(k * v for k, v in histogram.items()) == area,
        "occupation identity",
    )
    count = len(spans)
    rate, mean = Q(count * 10**9, wall), Q(area, count * 10**9)
    check(rate * mean == Q(area, wall), "finite Little identity")
    return dict(
        window_ns=wall,
        requests=count,
        area_ns=area,
        arrivals_per_s=str(rate),
        mean_sojourn_s=str(mean),
        mean_in_flight=str(rate * mean),
        histogram_ns=dict(histogram),
        full_runs=full_runs,
        full_ns=histogram[width],
        full_tokens=full_tokens if emissions is not None else None,
        full_tok_s=str(Q(10**9 * full_tokens, histogram[width]))
        if histogram[width] and emissions is not None
        else None,
    )
