"""An exact accounting identity shared by simulated schedules and recorded executions."""

from collections import Counter
from fractions import Fraction as Q

from .graph import check


def split(left, right, groups=False):
    """Each bucket maps to (number of intervals, total ns). Never invent a missing rate."""
    contribution = dict(cost=Q(0), mix=Q(0), unmatched=Q(0))
    details = {}
    for key in sorted(left.keys() | right.keys()):
        n, a = left.get(key, (0, 0))
        m, b = right.get(key, (0, 0))
        for count, duration in ((n, a), (m, b)):
            check(
                type(count) is int
                and count >= 0
                and type(duration) is int
                and duration >= 0
                and (count or not duration),
                "invalid time bucket",
            )
        if n and m:
            x, y = Q(a, n), Q(b, m)
            cost = (n + m) * (y - x) / 2
            mix = (m - n) * (x + y) / 2
            check(cost + mix == b - a, "wall split")
            contribution["cost"] += cost
            contribution["mix"] += mix
        else:
            cost = mix = None
            contribution["unmatched"] += b - a
        if groups:
            details[str(key)] = dict(
                reference=[n, a],
                candidate=[m, b],
                cost_ns=None if cost is None else str(cost),
                mix_ns=None if mix is None else str(mix),
            )
    return contribution, details


def stratified(left, right):
    """Strict Simpson reversal of the *same* mean duration within and across buckets."""
    if (
        len(left) < 2
        or left.keys() != right.keys()
        or any(n <= 0 for table in (left, right) for n, _ in table.values())
    ):
        return dict(strict_reversal=None, reason="need at least two fully shared nonempty strata")

    def direction(x, y):
        n, a = x
        m, b = y
        return int(b * n > a * m) - int(b * n < a * m)

    def pooled(table):
        return tuple(map(sum, zip(*table.values(), strict=True)))

    signs = Counter(direction(x, right[k]) for k, x in left.items())
    overall = direction(pooled(left), pooled(right))
    return dict(
        strict_reversal=bool(overall and signs[-overall] == len(left)),
        lower=signs[-1],
        unchanged=signs[0],
        higher=signs[1],
        pooled_sign=overall,
    )


def compare_time(a, b, left, right, details=False):
    """a,b are (delivered tokens, total wall ns). Exclude uncovered boundary time."""
    for tokens, elapsed in (a, b):
        check(
            type(tokens) is int and tokens > 0 and type(elapsed) is int and elapsed > 0,
            "invalid measured work",
        )
    check(a[0] == b[0], "unmatched output budgets")
    fixed = [x[1] - sum(ns for _, ns in table.values()) for x, table in ((a, left), (b, right))]
    check(min(fixed) >= 0, "accounted intervals exceed wall")
    components, bins = split(left, right, details)
    components["boundary"] = fixed[1] - fixed[0]
    check(sum(components.values()) == b[1] - a[1], "unreconciled wall difference")
    return dict(
        mean_interval_check=stratified(left, right),
        reference_ns=a[1],
        candidate_ns=b[1],
        work_tokens=a[0],
        delta_ns=b[1] - a[1],
        reference_tok_s=float(Q(10**9 * a[0], a[1])),
        candidate_tok_s=float(Q(10**9 * b[0], b[1])),
        gain=str(Q(a[1], b[1]) - 1),
        faster=b[1] < a[1],
        boundary_ns=fixed,
        contributions_ns={k: str(v) for k, v in components.items()},
        buckets=bins,
    )
