"""Can the exact historical points be hit by any integer Work counters?

The check is independent of the frozen continuous projection. It neither
filters the input scenarios nor asserts a physically executable schedule.
"""
from fractions import Fraction as Q

from .graph import check
from .model import LIMITS
from .reversal import _work


def _counter_errors(value, field):
    if value.denominator != 1:
        return [field + "_nonintegral"]
    if value.numerator.bit_length() > 256:
        return [field + "_overflow"]
    return []


def _point(base, pair, index):
    check(type(pair) is dict and set(pair) == {"baseline", "candidate"}, "historical pair")
    g, t = _work(pair["baseline"]), _work(pair["candidate"])
    check(g.tokens == t.tokens == base.tokens, "historical output mismatch")

    # Fixed output makes relative throughput the inverse duration ratio.
    # Matching delivery per step further fixes the step count. Together
    # these also determine the required wall per step exactly.
    time_ratio = Q(t.elapsed_us, g.elapsed_us)
    steps_ratio = Q(t.steps, g.steps)
    elapsed = base.elapsed_us * time_ratio
    steps = base.steps * steps_ratio
    length = base.length * t.length / g.length

    # A rate-only match may retain all the other baseline counters.
    rate_errors = _counter_errors(elapsed, "elapsed_us")
    joint_errors = rate_errors + _counter_errors(steps, "steps")
    # All possible (accepted, drafts) pairs are positive integer multiples
    # of this reduced pair, including (0, 1) at the lower endpoint.
    fraction = length - 1
    accepted, drafts = fraction.numerator, fraction.denominator
    if not 1 <= length <= 8:
        joint_errors.append("acceptance_out_of_range")
    if accepted.bit_length() > 256:
        joint_errors.append("accepted_overflow")
    if drafts.bit_length() > 256:
        joint_errors.append("drafts_overflow")
    witness = None
    if not joint_errors:
        witness = dict(tokens=base.tokens, elapsed_us=int(elapsed), steps=int(steps),
                       drafts=drafts, accepted=accepted)
        trial = _work(witness)
        check(trial.wall / base.wall == t.wall / g.wall and trial.length == length
              and trial.residual / base.residual == t.residual / g.residual, "joint witness drift")
    return dict(index=index, elapsed_us=str(elapsed), steps=str(steps), acceptance=str(length),
                elapsed_divisor=time_ratio.denominator, step_divisor=steps_ratio.denominator,
                rate_possible=not rate_errors, joint_possible=not joint_errors,
                rate_blockers=rate_errors, joint_blockers=joint_errors, joint_witness=witness)


def assess(baseline, history):
    """Check the history portion of a forecast_reversal request, in input order.

    A scorable flag means at least one modeled point has an integer witness.
    A false flag makes exact-hit scoring uninformative even before the run.
    Each supplied observation counts once, including repeated observations.
    Only the one-microsecond Work grid and its 256-bit input limits apply.
    """
    base = _work(baseline)
    history = [] if history is None else history
    check(type(history) is list and len(history) <= 4096, "history list or count")
    points = [_point(base, pair, i) for i, pair in enumerate(history)]
    rates = sum(p["rate_possible"] for p in points)
    joint = sum(p["joint_possible"] for p in points)
    return dict(rate_points_possible=rates, joint_points_possible=joint,
                rate_scorable=rates > 0, joint_scorable=joint > 0, points=points,
                scope="integer_work_counters_only", clock_quantum_us=1,
                physical_feasibility=None, **LIMITS)
