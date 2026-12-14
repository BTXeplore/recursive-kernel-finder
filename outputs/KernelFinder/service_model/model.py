"""Joint service ledger. A conditional scenario, not measured device latency."""

from ascend.p03.forecast.model import LIMITS

from .account import compare_time
from .graph import check, compile_batch
from .numerics import guard
from .occupancy import ratios
from .schedule import run, validate_chunks, validate_jobs
from .sensitivity import envelope


def evaluate(requests, width, reference, candidate, contract=None, emission_cap=None):
    """Compare two explicitly supplied schedules on the same released request list."""
    demand, arrivals = validate_jobs(requests, width)
    required = {"operators", "policy", "chunks"}
    runs, batches, costs = [], [], []
    for arm in (reference, candidate):
        check(
            type(arm) is dict and required <= arm.keys() <= required | {"output_sha256"}, "arm fields"
        )
        validate_chunks(demand, arm["chunks"])
        ops = compile_batch(arm["operators"])
        result = run(ops, arm["policy"], demand, arrivals, arm["chunks"], width)
        costs.append(
            {
                n: (count, count * result["profiles"][n]["wall_ns"])
                for n, count in result["active_batches"].items()
            }
        )
        batches.append(ops)
        runs.append(result)
    numbers = guard(reference, candidate, *batches, contract)
    future = envelope(
        batches[1],
        candidate["policy"],
        demand,
        arrivals,
        candidate["chunks"],
        width,
        numbers["prefix_by_request"],
        emission_cap,
    )
    check(future["lower_ns"] <= runs[1]["wall_ns"] <= future["upper_ns"], "excluded scenario")
    if all(a == b for a, b in future["event_intervals"]):
        future.update(lower_ns=runs[1]["wall_ns"], upper_ns=runs[1]["wall_ns"], exact=True)
    wall = compare_time(*[(r["tokens"], r["wall_ns"]) for r in runs], *costs, details=True)
    return dict(
        candidate_sensitivity=future,
        factor_ratios=ratios(*(r["factors"] for r in runs)),
        boundary="synchronous batch barriers, declared arrivals, costs and positive token chunks",
        reference=runs[0],
        candidate=runs[1],
        timing=wall,
        numerics=numbers,
        equal_output_model_gain=wall["gain"]
        if numbers["status"] == "stable_under_assumptions"
        else None,
        measured_device_latency=False,
        **LIMITS,
    )
