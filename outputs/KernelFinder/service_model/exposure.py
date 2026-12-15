"""Matched timing windows. All costs are integer nanoseconds, all ratios exact."""
from fractions import Fraction

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural


def _costs(values, count):
    check(type(values) is list and len(values) == count, "wrong number of timing cells")
    return [natural(t, 1) for t in values]


def project(rows, interaction_ns=None):
    """Bound total B time for a fixed trace. No measured B outer time enters here.

    Each row is [multiplicity, isolated A, isolated B, outer A]. Multiplicities
    count serial, non-overlapping outer windows, not launch repetitions inside
    a single capture. Interaction is the *aggregate* signed error in the B
    projection. With no bound, return the required break-even condition only.
    """
    check(type(rows) is list and 1 <= len(rows) <= 4096, "1..4096 timing rows")
    a = b = c = 0
    for row in rows:
        weight, x, y, z = _costs(row, 4)
        a += weight*x
        b += weight*y
        c += weight*z
    delta = a-b
    base = c-delta
    out = dict(
        local_ratio=str(Fraction(a, b)), isolated_to_outer=str(Fraction(a, c)),
        additive_saving_fraction=str(Fraction(delta, c)), projected_ns=base,
        outer_reference_ns=c, strictly_faster_if_error_below_ns=delta,
        speedup_range=None, interaction_ns=None, conclusion="unknown", measured_service=False,
        output_equivalence=False, **LIMITS,
    )
    if interaction_ns is None:
        return out
    check(type(interaction_ns) is list and len(interaction_ns) == 2
          and all(type(r) is int and r.bit_length() <= 63 for r in interaction_ns),
          "signed interaction endpoints")
    low, high = interaction_ns
    check(low <= high and base + low > 0, "invalid or nonpositive timing interval")
    return dict(out, interaction_ns=[low, high], speedup_range=[str(Fraction(c, base+high)), str(Fraction(c, base+low))],
                conclusion=("conditional_faster" if high < delta else
                            "conditional_slower" if low > delta else "inconclusive"))


def explain(cells):
    """Two-reader factorial contrast for the same timed inputs.

    Rows are [A, B] for isolated bridge, mixer, router and both. Split the
    interaction equally between the two readers by averaging both orders.
    The resulting accounting identity alone cannot attribute physical causes.
    """
    check(type(cells) is list and len(cells) == 4, "base, mixer, router, both")
    times = [_costs(row, 2) for row in cells]
    base, mix, route, both = [a-b for a, b in times]
    cross = both-mix-route+base
    mixer = Fraction(2*(mix-base)+cross, 2)
    router = Fraction(2*(route-base)+cross, 2)
    check(base+mixer+router == both, "attribution mismatch")
    return dict(
        isolated_saved_ns=base, outer_saved_ns=both, interaction_ns=cross,
        mixer_contribution_ns=str(mixer), router_contribution_ns=str(router),
        residual_ns=base-both, reversed=base*both < 0,
        outer_saving_fraction=str(Fraction(both, times[3][0])),
        additive_projection=project([[1, *times[0], times[3][0]]]),
        physical_cause_proved=False, **LIMITS,
    )
