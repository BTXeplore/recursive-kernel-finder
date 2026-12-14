"""Model the *observed delivery* boundary, not device time or an admission policy."""
from fractions import Fraction as Q
from math import ceil
from statistics import median

from ..forecast.graph import check
from ..forecast.model import HISTORY, LIMITS, rational


def integer(n, lo=0, hi=10**15):
    check(type(n) is int and lo <= n <= hi, "out of range integer")
    return n


def draft_account(steps, drafts, accepted, tokens, capacity=12):
    """Exact accounting even when draft trials differ from positive deliveries."""
    for v in (steps, drafts, tokens, capacity):
        integer(v, 1)
    integer(accepted, 0, 7*drafts)
    return dict(steps=steps, drafts=drafts, accepted=accepted,
                excess=drafts+accepted-tokens, slots_minus_drafts=capacity*steps-drafts)


def predict_tail(observed_steps, requests, capacity=12, target_tokens=1024, max_chunk=8,
                 decode_intervals_ns=None):
    """Closed cohort. Each [tokens, positive deliveries] pair uses prefix data only."""
    steps = integer(observed_steps, 1)
    width = integer(capacity, 1, 4096)
    target = integer(target_tokens, 1)
    chunk = integer(max_chunk, 1, 1024)
    check(isinstance(requests, list) and 1 <= len(requests) <= 16384, "need all request prefixes")
    delivered = events = 0
    jobs = []
    unit_start_possible = True
    for pair in requests:
        check(isinstance(pair, list) and len(pair) == 2, "expected [tokens, deliveries]")
        n = integer(pair[0], 1, target)
        count = integer(pair[1], 1, steps)
        check(count <= n <= chunk*count, "infeasible prefix")
        unit_start_possible &= n-1 <= (count-1)*chunk
        events += count
        delivered += n
        if n < target:
            jobs.append((target-n, n, count))
    check(len(jobs) <= width and events <= width*steps, "capacity exceeded")
    remaining = sum(x for x, _, _ in jobs)
    largest = max((x for x, _, _ in jobs), default=0)
    # Prior of 16 emissions with the DSpark7 midpoint 4, capped by the declared chunk.
    def estimate(x, n, count):
        return ceil(Q(x*(count+16), n+16*min(4, chunk)))

    # Revised after the pilot. Treat the first token as a special event.
    # If there is no steady-state history, refuse to infer a steady-state rate.
    adaptive = None
    if unit_start_possible and events > len(requests):
        prior = Q(delivered-len(requests), events-len(requests))
        adaptive = max((ceil(x*(count-1+16)/(n-1+16*prior)) for x, n, count in jobs), default=0)
    delay = None
    if decode_intervals_ns is not None:
        check(type(decode_intervals_ns) is list and len(decode_intervals_ns) <= min(128, steps-1),
              "use only observed intervals from the last 128 steps")
        intervals = [Q(integer(x, 1)) for x in decode_intervals_ns]
        if adaptive is not None and intervals:
            delay = round(median(intervals)*adaptive)

    return dict(**LIMITS, boundary="closed_cohort_positive_outputs",
                unit_first_assumption_possible=unit_start_possible,
                adaptive_steps=adaptive, adaptive_ns=delay,
                outstanding=len(jobs), remaining_tokens=remaining,
                unconditional_lower=ceil(Q(largest, chunk)),
                upper_if_every_active_request_progresses=largest,
                unconditional_upper=None if largest else 0,
                aggregate_steps=ceil(Q(remaining*steps, delivered)),
                common_rate_steps=ceil(Q(largest*events, delivered)),
                per_request_steps=max((estimate(*job) for job in jobs), default=0))


def step_budget(base, candidate_step_us):
    """Strict per-run throughput thresholds for fixed work and an assumed wall per step."""
    cost = rational(candidate_step_us)
    check(cost > 0, "positive microseconds per output step required")

    def limit(budget):
        ratio = budget / cost
        last = (ratio.numerator-1)//ratio.denominator
        check(cost*last < budget <= cost*(last+1), "strict boundary")
        return last

    same = limit(Q(base.elapsed_us))
    historic = limit(1_000_000*base.tokens/HISTORY)
    return dict(candidate_step_us=str(cost), history_tok_s=str(HISTORY),
                max_steps_same_host=same, max_steps_history=historic,
                max_steps_both=min(same, historic),
                step_headroom_vs_baseline=min(same, historic)-base.steps,
                fixed_output_tokens=base.tokens, conditional_on_cost=True, **LIMITS)


def compare_drafts(gold, candidate, width=12):
    """The two-way draft split is identifiable even for the earlier summary-only study."""
    check(gold.tokens == candidate.tokens, "work mismatch")

    def fields(row):
        return draft_account(row.steps, row.drafts, row.accepted, row.tokens, width)

    a, b = fields(gold), fields(candidate)
    delta = {k: b[k]-a[k] for k in a}
    check(delta["drafts"]+delta["slots_minus_drafts"] == width*delta["steps"], "slot identity")
    return dict(gold=a, candidate=b, delta=delta, **LIMITS)
