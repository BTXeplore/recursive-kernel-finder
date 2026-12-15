"""Compact replay of measured counterexamples. No inference engine is loaded."""

from fractions import Fraction
import json
from pathlib import Path

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural
from .launch import grouping
from .routing import compare


def transfer(rows):
    """Test the hypothesis that all saved ns transfer to the two consumers.

    The candidate consumer-inclusive time is held out of the estimate. This
    comparison tests estimation error at a fixed boundary, not online service.
    """
    check(type(rows) is list and 1 <= len(rows) <= 4096, "paired windows")
    totals = [0] * 5
    for row in rows:
        check(type(row) is list and len(row) == 4, "four matched medians in ns")
        a, b, c, d = [natural(x, 1) for x in row]
        projected = c - a + b
        check(projected > 0, "invalid additive projection")
        totals = [x + y for x, y in zip(totals, (a, b, c, d, projected), strict=True)]
    a, b, c, d, projected = totals
    return dict(
        local=str(Fraction(a, b)), predicted=str(Fraction(c, projected)),
        observed=str(Fraction(c, d)), residual_ns=d - projected,
        direction_reversed=(a-b)*(c-d) < 0, summed_medians_ns=totals[:4],
        measured_service=False, **LIMITS,
    )


def replay():
    data = json.loads(Path(__file__).with_name("flash1214.json").read_bytes())
    probes = data["waves_ns"]
    misses = []
    for n, split, reuse in probes:
        plan = grouping(n)
        if (split < reuse and plan["suggest_reuse"]) or (reuse < split and not plan["suggest_reuse"]):
            misses.append(n)
    witness = compare(**data["route"])
    layers = data["windows_ns"]
    comparisons = {}
    for title, i, j in (("control", 0, 1), ("assisted", 0, 2), ("control_vs_assisted", 1, 2)):
        comparisons[title] = transfer([[x[i], x[j], x[i+3], x[j+3]] for x in layers])
    return dict(
        boundary="1214, Ascend910_9382, graph replay, 40 fixed BOS inputs, layer medians",
        calibration=comparisons, policy_misses=misses, policy_samples=len(probes),
        route=witness, route_location=data["route_location"], lost_rounding=data["lost_rounding"],
        ablation=data["ablation"], rsqrt=data["rsqrt"], topk_tie=data["topk_tie"],
        evidence_sha256=data["source_sha256"], **LIMITS,
    )
