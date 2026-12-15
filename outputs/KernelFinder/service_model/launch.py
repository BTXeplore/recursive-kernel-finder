"""Exact decisions for signed sums of affine ceilings. Never a latency bound."""

from math import gcd, lcm

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural


def score(terms, n):
    return sum(-w * ((-a * n - b) // q) for w, a, b, q in terms)


def solve(terms, lower=1, budget=65536):
    """Return every zero and the earliest nonpositive suffix, relative to lower.

    On each residue mod L the value at n + j*L is g + j*d. For d<0
    and g>0, the last strictly positive index has j=(g-1)//(-d).
    For d=0, zeros repeat and one positive residue defeats any suffix.
    The proof checks the entire period or reports unknown, never a prefix.
    """
    natural(lower, 1)
    natural(budget, 1, 65536)
    check(type(terms) is list and 1 <= len(terms) <= 64, "expected 1..64 terms")
    period = 1
    for t in terms:
        check(type(t) is list and len(t) == 4, "term [weight,slope,offset,divisor]")
        check(all(type(x) is int and x.bit_length() <= 63 for x in t), "signed integer terms")
        w, a, _, q = t
        natural(q, 1)
        if w:
            period = lcm(period, q // gcd(a, q))
    if period > budget:
        return dict(status="unknown", reason="period_exceeds_budget", period=period, **LIMITS)
    drift = sum(w * (a * period // q) for w, a, _, q in terms)
    points, progressions = [], []
    last = lower - 1
    unbounded = False
    for n in range(lower, lower + period):
        g = score(terms, n)
        if drift == 0:
            if g == 0:
                progressions.append([n, period])
            unbounded |= g > 0
        else:
            j, r = divmod(-g, drift)
            if r == 0 and j >= 0:
                points.append(n + period * j)
            if drift > 0:
                unbounded = True
            elif g > 0:
                last = max(last, n + ((g - 1) // -drift) * period)
    return dict(
        status="exact", domain="integer schedule predicate", first=lower,
        period=period, drift=drift, isolated_zeros=sorted(points),
        zero_progressions=progressions, nonpositive_from=None if unbounded else last + 1,
        **LIMITS,
    )


def grouping(rows, cores=48, parts=5, reserve=0):
    """Identify probes on both sides of switches, including the last one."""
    natural(cores, 1, 1024)
    natural(parts, 1, 1024)
    natural(rows, 1)
    terms = [[10 * parts, 1, 0, cores], [-11, parts, 0, cores]]
    natural(reserve)
    gap = score(terms, rows)
    certificate = solve(terms + [[reserve, 0, 1, 1]], lower=cores)
    stop = certificate["nonpositive_from"]
    probes = {cores - 1, cores, cores + 1, rows}
    if stop is not None:
        probes.update({stop - 1, stop, stop + 1})
    return dict(gap=gap, reserve=reserve, suggest_reuse=rows >= cores and gap <= -reserve,
                probes=sorted(probes - {0}), certificate=certificate)
