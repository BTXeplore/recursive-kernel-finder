"""Model the *observed delivery* boundary, not device time or an admission policy."""
from fractions import Fraction as Q
from math import ceil

from ..forecast.graph import check
from ..forecast.model import LIMITS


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


def predict_tail(observed_steps, requests, capacity=12, target_tokens=1024, max_chunk=8):
    """Closed cohort. Each [tokens, positive deliveries] pair uses prefix data only."""
    steps = integer(observed_steps, 1)
    width = integer(capacity, 1, 4096)
    target = integer(target_tokens, 1)
    chunk = integer(max_chunk, 1, 1024)
    check(isinstance(requests, list) and 1 <= len(requests) <= 16384, "need all request prefixes")
    delivered = events = 0
    jobs = []
    for pair in requests:
        check(isinstance(pair, list) and len(pair) == 2, "expected [tokens, deliveries]")
        n = integer(pair[0], 1, target)
        count = integer(pair[1], 1, steps)
        check(count <= n <= chunk*count, "infeasible prefix")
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

    return dict(**LIMITS, boundary="last_first_positive_output",
                outstanding=len(jobs), remaining_tokens=remaining,
                unconditional_lower=ceil(Q(largest, chunk)),
                upper_if_every_active_request_progresses=largest,
                unconditional_upper=None if largest else 0,
                aggregate_steps=ceil(Q(remaining*steps, delivered)),
                common_rate_steps=ceil(Q(largest*events, delivered)),
                per_request_steps=max((estimate(*job) for job in jobs), default=0))


def compare_drafts(gold, candidate, width=12):
    """The two-way draft split is identifiable even for the earlier summary-only study."""
    check(gold.tokens == candidate.tokens, "work mismatch")

    def fields(row):
        return draft_account(row.steps, row.drafts, row.accepted, row.tokens, width)

    a, b = fields(gold), fields(candidate)
    delta = {k: b[k]-a[k] for k in a}
    check(delta["drafts"]+delta["slots_minus_drafts"] == width*delta["steps"], "slot identity")
    return dict(gold=a, candidate=b, delta=delta, **LIMITS)
