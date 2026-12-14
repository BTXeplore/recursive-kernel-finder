"""Exact work / wall accounting and *conditional* end-to-end bounds.

Inputs use integral counters, microseconds and dimensionless rational ratios.
A step means one client-reported scheduler step throughout, not a device event.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction as Q
from itertools import product
from math import isfinite
from statistics import median

from .graph import check

HISTORY = Q(63111, 100)
LIMITS = dict(can_dispatch=False, can_prune=False, authorizes_speed_claim=False)


def rational(v):
    if isinstance(v, Q):
        return v
    check(type(v) in (int, float, str), "expected a rational, not a flag")
    if type(v) is float:
        check(isfinite(v), "non-finite input")
    if type(v) is str:
        # Bound the size of decimal powers before expanding CLI/MCP inputs.
        check(len(v) <= 256, "ratio too long")
        try:
            for part in v.split("/"):
                n = Decimal(part)
                check(n.is_finite() and abs(n.as_tuple().exponent) <= 324, "invalid scale")
        except InvalidOperation as exc:
            raise ValueError("invalid ratio") from exc
    try:
        return Q(str(v))
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError("invalid ratio") from e


@dataclass(frozen=True)
class Work:
    tokens: int
    steps: int
    elapsed_us: int
    drafts: int
    accepted: int

    def __post_init__(self):
        check(all(type(n) is int and n > 0 for n in
                  (self.tokens, self.steps, self.elapsed_us, self.drafts)), "bad counters")
        check(type(self.accepted) is int and 0 <= self.accepted <= 7*self.drafts, "DSpark7")

    @property
    def wall(self):
        return Q(self.elapsed_us, self.steps)

    @property
    def delivery(self):
        return Q(self.tokens, self.steps)

    @property
    def length(self):
        return 1 + Q(self.accepted, self.drafts)

    @property
    def residual(self):
        # Includes packing, tails, concurrency and accounting differences.
        # This is not an independent estimate of batch size.
        return self.delivery / self.length

    @property
    def rate(self):
        return 1_000_000 * self.delivery / self.wall


def pool(rows, tokens):
    rows = list(rows)
    check(type(tokens) is int and tokens > 0, "expected fixed work")
    for r in rows:
        us = rational(r["duration_s"])*1_000_000
        check(us.denominator == 1, "sub-microsecond duration")
        Work(tokens, r["total_steps"], int(us), r["drafts"], r["accepted"])
    return Work(tokens*len(rows), sum(r["total_steps"] for r in rows),
                int(sum(rational(r["duration_s"])*1_000_000 for r in rows)),
                sum(r["drafts"] for r in rows), sum(r["accepted"] for r in rows))


def gates(base, rate, length):
    return dict(same_host=rate > base.rate, history=rate > HISTORY,
                acceptance=length >= Q(406, 100) and length >= Q(97, 100)*base.length)


def explain(base, candidate):
    a = candidate.length / base.length
    o = candidate.residual / base.residual
    t = candidate.wall / base.wall
    ratio = candidate.rate / base.rate
    check(a*o == candidate.delivery/base.delivery == t*ratio, "work identity")
    return dict(length_ratio=str(a), residual_ratio=str(o), delivery_ratio=str(a*o),
                wall_ratio=str(t), rate_ratio=str(ratio),
                faster_step_slower_run=t < 1 and a*o < t,
                required_wall_saving_us_exclusive=str(base.wall*(1-a*o)),
                **gates(base, candidate.rate, candidate.length))


def bounds(pair):
    check(isinstance(pair, (list, tuple)) and len(pair) == 2, "expected [low, high]")
    lo, hi = map(rational, pair)
    check(lo <= hi, "reversed interval")
    return lo, hi


def envelope(base, saving_us, length_ratio, residual_ratio):
    """One joint scenario. Union of boxes keeps dependent boot observations paired."""
    saving, length, residual = map(bounds, (saving_us, length_ratio, residual_ratio))
    check(saving[1] < base.wall and residual[0] > 0, "nonpositive wall or work")
    check(1 <= length[0]*base.length <= length[1]*base.length <= 8, "impossible acceptance")
    corners = []
    for d, a, o in product(saving, length, residual):
        rate = 1_000_000*base.delivery*a*o/(base.wall-d)
        corners.append((rate, gates(base, rate, a*base.length)))
    return corners


def forecast_e2e(baseline, scenarios=None):
    """All three bounds required per scenario. Missing evidence means abstain."""
    check(isinstance(baseline, dict) and set(baseline) == set(Work.__annotations__), "baseline fields")
    base = Work(**baseline)
    result = dict(**LIMITS, baseline_tok_s=str(base.rate), step_us=str(base.wall),
                  decision="insufficient_evidence", source="conditional_scenarios")
    if scenarios is None or scenarios == []:
        return result
    check(type(scenarios) is list and 1 <= len(scenarios) <= 4096, "bad scenario count")
    fields = {"saving_us", "length_ratio", "residual_ratio"}
    corners = []
    for s in scenarios:
        check(isinstance(s, dict) and set(s) == fields, "expected three ratio/time intervals")
        corners.extend(envelope(base, **s))
    lo, hi = min(x for x, _ in corners), max(x for x, _ in corners)
    passed = [all(g.values()) for _, g in corners]
    # Corner monotonicity holds within each box. Never mix different boot corners.
    decision = "all_scenarios_clear" if all(passed) else (
        "no_scenario_clears" if not any(passed) else "inconclusive")
    return dict(result, decision=decision, tok_s=[str(lo), str(hi)],
                gain=[str(lo/base.rate-1), str(hi/base.rate-1)],
                guaranteed={k: all(g[k] for _, g in corners) for k in corners[0][1]},
                scenario_count=len(scenarios))


def predict(base, paired_savings, calibration):
    """Forecast from a device proxy and independent historical paired round triples.

    Point: constant delivered work, median saving. Stress: no transfer to full
    transfer of any observed saving, plus each observed wall drift tied to its
    observed work. This is a sensitivity set, never a confidence interval.
    """
    if not paired_savings or not calibration:
        return forecast_e2e(vars(base))
    samples = list(map(rational, paired_savings))
    lo, point, hi = min([0]+samples), median(samples), max([0]+samples)
    scenarios = [dict(saving_us=[lo, hi], length_ratio=[1, 1], residual_ratio=[1, 1])]
    for g, c in calibration:
        a, o = c.length/g.length, c.residual/g.residual
        drift = base.wall*(1-c.wall/g.wall)
        scenarios.append(dict(saving_us=[lo+drift, hi+drift], length_ratio=[a, a],
                              residual_ratio=[o, o]))
    result = forecast_e2e(vars(base), scenarios)
    rate = base.rate*base.wall/(base.wall-point)
    return dict(result, point_tok_s=str(rate), point_gain=str(rate/base.rate-1),
                neutral_tok_s=str(base.rate), median_saving_us=str(point),
                required_saving_us_at_fixed_work_exclusive=str(max(0, base.wall*(1-base.rate/HISTORY))))
