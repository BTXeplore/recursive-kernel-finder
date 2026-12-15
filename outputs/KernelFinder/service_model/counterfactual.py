"""Replay finite *paired* cost scenarios, including resource order and arrivals."""

from copy import deepcopy
from fractions import Fraction

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural, symbol
from .model import evaluate
from .routing import compare


def _operator(arm, name, kind):
    check(type(arm) is dict and type(arm.get("operators")) is list, "arm requires operators")
    found = [op for op in arm["operators"] if type(op) is dict and op.get("id") == name]
    check(len(found) == 1 and found[0].get("kind") == kind, "ambiguous or missing operator")
    return found[0]


def _run(service, operator, network, sample):
    check(type(sample) is dict and {"id", "fixed_ns"} <= sample.keys() <=
          {"id", "fixed_ns", "route"}, "paired scenario fields")
    times = sample["fixed_ns"]
    check(type(times) is list and len(times) == 2, "one cost per arm")
    task = deepcopy(service)
    route = None
    if network is not None:
        check(type(sample.get("route")) is dict and set(sample["route"]) == {
            "reference_bits", "candidate_bits", "reference_ids", "candidate_ids", "owners", "source"
        }, "missing or invalid route")
        route = compare(**sample["route"])
    else:
        check("route" not in sample, "route requires explicit network cost")
    for i, key in enumerate(("reference", "candidate")):
        arm = task[key]
        op = _operator(arm, operator, "compute")
        op["ns"] = natural(times[i], 1)
        if route:
            transfer = _operator(arm, network["operator"], "communication")
            extra = len(route["destinations"][i]) * network["per_peer_ns"]
            transfer["ns"] = natural(natural(transfer.get("ns")) + extra)

    # A local strict-set check cannot certify weights, order or subsequent inputs.
    # Drop the contract *before* exploring future emitted chunks if the witness
    # contradicts route equality or permits a boundary tie.
    reliable = not route or (route["same_order"] and route["same_scores"]
                             and route["strict_set_certificate"])
    if not reliable:
        task.pop("contract", None)
    result = evaluate(**task)
    ref, alt = result["reference"], result["candidate"]
    numeric = result["numerics"]["status"]
    span = result["candidate_sensitivity"]
    observed = Fraction(ref["wall_ns"], alt["wall_ns"])
    return dict(
        id=symbol(sample["id"]), reference_ns=ref["wall_ns"], candidate_ns=alt["wall_ns"],
        speedup=str(observed), overlap_ns=[ref["simultaneous_ns"], alt["simultaneous_ns"]],
        active_batches=[ref["active_batches"], alt["active_batches"]],
        exposure_ns=[span["lower_ns"], span["upper_ns"]], route=route, numerics=numeric,
        equal_output_speedup=str(observed) if reliable and numeric == "stable_under_assumptions"
        else None,
    )


def forecast(service, operator, scenarios, network=None):
    """Exact enumeration over the supplied list, not over an uncertainty box.

    Each paired observation substitutes the fixed cost of one compute event
    per batch. Other costs, per-active slopes, queue policy and resource edges
    are those declared by the caller. Optional network fanout is a fixed
    placement scenario repeated per batch, not a measured transport price.
    """
    check(type(service) is dict and {"width", "requests", "reference", "candidate"}
          <= service.keys() <= {"width", "requests", "reference", "candidate",
                               "emission_cap", "contract"}, "invalid service")
    symbol(operator)
    check(type(scenarios) is list and 1 <= len(scenarios) <= 64, "1..64 paired scenarios")
    if network is not None:
        check(type(network) is dict and set(network) == {"operator", "per_peer_ns"}, "network")
        symbol(network["operator"])
        natural(network["per_peer_ns"])
    rows = [_run(service, operator, network, s) for s in scenarios]
    check(len(set(r["id"] for r in rows)) == len(rows), "duplicate scenario")
    ratios = [Fraction(row["speedup"]) for row in rows]
    bounds = [str(min(ratios)), str(max(ratios))]
    certified = all(row["equal_output_speedup"] is not None for row in rows)
    return dict(
        scope="provided paired scenarios only, fixed per-batch peer pattern",
        scenarios=rows, speedup_range=bounds,
        equal_output_range=bounds if certified else None,
        faster_in_all_declared_cases=certified and min(ratios) > 1,
        potential_reversal=min(ratios) < 1 < max(ratios),
        measured_service=False, **LIMITS,
    )
