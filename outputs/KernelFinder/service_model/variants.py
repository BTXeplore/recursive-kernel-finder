"""Finite mHC implementation search. Observations are not transferable proofs."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from statistics import median

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural, symbol
from .launch import grouping

# Keep implementation identity and measurement scope separate. Changing the
# compiler or reduction ABI invalidates even a seemingly identical schedule.
ABI = "mhc4-5120/ordered0123/bf16-y-z/fp32-mean-eps1e-20/y+h/v1"
SCOPES = ("bridge", "consumers", "service")
TAILS = (("vector", 8), ("library", 1), ("vector", 4), ("vector", 16), ("scalar", 1))


def _key(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _space(n, plan):
    preferred = 5 if plan["suggest_reuse"] else 1
    # A prior orders probes. Include both sides even at and after a proved threshold.
    width = 512 if n <= 4 else 1024
    if n == 1:
        width = 128
    elif n == 2:
        width = 256
    widths = sorted((128, 256, 512, 1024), key=lambda w: (w != width, -w))
    tails = 128 if n <= 8 else 256 if n <= 16 else 512
    for w, (backend, lanes), count in product(widths, TAILS, (preferred, 6 - preferred)):
        yield dict(tile=w, parts=count, programs=n * (5120 // (w * count)),
                   rsqrt=backend, rows_per_program=lanes, output_tile=tails if lanes > 1 else w)


def _row(records, params, key, prior):
    r = dict(id=key, parameters=params, prior=prior, status="unmeasured", paired_ratio=None)
    if not records:
        return r
    # Exact observations on both outputs. A single failure defeats any fast samples.
    if any(not all(x["checks"].values()) for x in records):
        return dict(r, status="counterexample")
    ratios = [Fraction(a, b) for x in records for a, b in x["pairs_ns"]]
    return dict(r, status="observed_only", paired_ratio=str(median(ratios)),
                pairs=len(ratios), wins=sum(v > 1 for v in ratios))


def search(rows, device, build, workload, boundary, mode, observations=None, cores=48, limit=8, reserve=0):
    """Order an exhaustive finite space, group evidence by experiment and ABI.

    build includes toolchain, emitter and candidate source revision. workload
    identifies the fixed inputs and reference. Pairs are [ref_ns,candidate_ns].
    """
    natural(rows, 1, 1 << 30)
    natural(cores, 1, 1024)
    natural(limit, 1, 40)
    check(boundary in SCOPES and mode in ("graph", "eager"), "timing scope")
    target = dict(device=symbol(device), build=symbol(build), workload=symbol(workload),
                  rows=rows, cores=cores, boundary=boundary, mode=mode, abi=ABI)
    plan = grouping(rows, cores, reserve=reserve)
    space = {_key([target, p]): p for p in _space(rows, plan)}
    check(len(space) == 40, "nonunique search space")
    logs = {}
    foreign = 0
    if observations is None:
        observations = []
    check(type(observations) is list and len(observations) <= 256, "observation budget")
    for obs in observations:
        check(type(obs) is dict and set(obs) == {"id", "checks", "pairs_ns"}, "observation fields")
        key = symbol(obs["id"])
        checks, pairs = obs["checks"], obs["pairs_ns"]
        check(type(checks) is dict and set(checks) == {"y", "h", "inputs", "replay"} and
              all(type(v) is bool for v in checks.values()), "all four checks required")
        check(type(pairs) is list and len(pairs) <= 1024, "paired observations")
        check(not all(checks.values()) or pairs, "missing paired timing")
        for pair in pairs:
            check(type(pair) is list and len(pair) == 2, "paired samples")
            for ns in pair:
                natural(ns, 1)
        if key not in space:
            foreign += 1
        else:
            logs.setdefault(key, []).append(obs)
    trials = [_row(logs.get(k), p, k, i) for i, (k, p) in enumerate(space.items())]
    measured = [x for x in trials if x["status"] == "observed_only"]
    measured.sort(key=lambda r: -Fraction(r["paired_ratio"]))
    pending = [x for x in trials if x["status"] == "unmeasured"]
    return dict(
        target=target, policy=plan, space_size=len(trials),
        required=["two independent BF16 outputs", "round y before pre", "round z before mean",
                  "preserve reduction order and zero sign", "replay changed input and restore"],
        next_probes=pending[:limit], remaining=len(pending), measured=measured,
        failed_ids=[x["id"] for x in trials if x["status"] == "counterexample"],
        out_of_scope=foreign, universal_equivalence=False, **LIMITS,
    )
