"""Freeze a three-arm trial before recording any held-out timings.

One record covers a fresh, isolated run of the whole ordered workload. Its
prepare_ns includes capture and qualification, hot_ns excludes both. The
external harness attests plan identities, synchronized wall time, fresh caches,
the calibration split, and the semantic and delivery digests. This module
checks their consistency, not the authenticity of those attestations.
"""

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from statistics import median


ARMS = ("A", "A+", "B")
_SPEC = {"chip", "runtime", "inputs", "semantics", "snapshot", "requests",
         "reference", "tokens"}
_RECEIPT = {"arm", "plan", "lock", "workload", "cache_id", "reference",
            "before", "after", "delivered", "tokens", "prepare_ns", "hot_ns"}


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _label(value):
    return type(value) is str and value and value.strip() == value


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def _positive_list(values, count):
    return (type(values) is list and len(values) == count
            and all(type(v) is int and v > 0 for v in values))


def _workload(spec):
    _check(type(spec) is dict and _SPEC <= set(spec) <= _SPEC | {"delivery"},
           "incomplete or unknown workload fields")
    for key in ("chip", "runtime", "inputs", "semantics", "snapshot"):
        _check(_label(spec[key]), f"missing {key} identity")
    for key in ("reference", "delivery"):
        value = spec.get(key, spec["reference"])
        _check(type(value) is str and len(value) == 64 and
               all(c in "0123456789abcdef" for c in value), f"invalid {key} SHA256")
    n = spec["requests"]
    _check(type(n) is int and n > 0 and _positive_list(spec["tokens"], n),
           "expected one positive token count per request")


def freeze(plans, *, workload, calibration, confirmation, seed=17, source="synthetic"):
    """Return a JSON lock. Save its digest independently before confirmation.

    plans maps A/A+/B to canonical executable fingerprints excluding scores
    and arm names. The workload identifies the ordered inputs and reference
    run. reference covers all observable boundaries, routes, and final states.
    Optional delivery separately binds the token sequence. Both are SHA256.
    """
    _check(type(plans) is dict and set(plans) == set(ARMS) and
           all(_label(p) for p in plans.values()), "expected three plan fingerprints")
    _check(type(seed) is int and source in ("device", "synthetic"), "invalid seed or source")
    _workload(workload)
    for group in (calibration, confirmation):
        _check(type(group) is list and group and all(_label(i) for i in group)
               and len(set(group)) == len(group), "invalid or repeated evidence IDs")
    _check(set(calibration).isdisjoint(confirmation), "calibration reused for confirmation")
    # Stable permutation ordering independent of Python's shuffle implementation.
    orders = []
    for block in range(2):
        orders.extend([list(p) for p in sorted(permutations(ARMS),
                                               key=lambda p: _digest([seed, block, p]))])
    lock = dict(protocol="rkf2.trial.v1", source=source, seed=seed, orders=orders,
                plans=plans, workload=workload, calibration=calibration,
                confirmation=confirmation)
    return deepcopy(dict(lock, digest=_digest(lock)))


def _collect(lock, records):
    """Check receipts in sequence, without sorting away an order violation."""
    n = lock["workload"]["requests"]
    orders = lock["orders"]
    _check(type(records) is list and len(records) == len(orders)*3,
           "twelve complete triplets required")
    batches = {arm: [] for arm in ARMS}
    caches = set()
    spec = lock["workload"]
    for i, row in enumerate(records):
        _check(type(row) is dict and set(row) == _RECEIPT, "incomplete or unknown record fields")
        arm = orders[i//3][i % 3]
        _check(row["arm"] == arm and row["plan"] == lock["plans"][arm] and
               row["lock"] == lock["digest"], "trial order, executable or lock changed")
        _workload(row["workload"])
        _check(row["workload"] == spec, "changed chip, runtime, inputs, semantics or snapshot")
        cache = row["cache_id"]
        _check(_label(cache) and cache not in caches, "expected fresh isolated cache")
        caches.add(cache)
        _check(row["reference"] == row["before"] == row["after"] == spec["reference"],
               "qualification or postcheck mismatch")
        _check(row["delivered"] == spec.get("delivery", spec["reference"]) and
               _positive_list(row["tokens"], n) and row["tokens"] == spec["tokens"],
               "token counts or delivery mismatch")
        _check(type(row["prepare_ns"]) is int and row["prepare_ns"] >= 0 and
               _positive_list(row["hot_ns"], n), "expected integer nanosecond timings")
        batches[arm].append(row)
    return batches


def _arm(rows):
    setup = [r["prepare_ns"] for r in rows]
    hot = [sum(r["hot_ns"]) for r in rows]
    totals = [a + b for a, b in zip(setup, hot)]
    times = sorted(ns for r in rows for ns in r["hot_ns"])
    tokens = sum(sum(r["tokens"]) for r in rows)
    return dict(prepare_ns=setup, hot_ns=hot, total_ns=totals,
                hot_p95_ns=times[(95*len(times)-1)//100],
                hot_tokens_per_s=str(Fraction(tokens*10**9, sum(hot))),
                total_tokens_per_s=str(Fraction(tokens*10**9, sum(totals))))


def _compare(lock, arms, new, old):
    if lock["plans"][new] == lock["plans"][old]:
        return dict(status="same_plan", wins=0)
    rows = list(zip(arms[old]["total_ns"], arms[new]["total_ns"]))
    wins = sum(x > y for x, y in rows)
    med = median(Fraction(x, y) for x, y in rows)

    def ratio(pairs):
        return Fraction(sum(x for x, _ in pairs), sum(y for _, y in pairs))

    first = [order.index(new) < order.index(old) for order in lock["orders"]]
    by_order = {label: ratio([pair for flag, pair in zip(first, rows) if flag == earlier])
                for label, earlier in (("earlier", True), ("later", False))}
    drop = [ratio(rows[:i] + rows[i+1:]) for i in range(len(rows))]
    tail = Fraction(arms[new]["hot_p95_ns"], arms[old]["hot_p95_ns"])
    passes = (wins >= 10 and min(by_order.values()) > 1 and min(drop) > 1
              and med >= Fraction(101, 100) and tail <= Fraction(101, 100))
    return dict(status="passes_timing" if passes else "inconclusive",
                wins=wins, ties=sum(x == y for x, y in rows),
                total_speedup=str(ratio(rows)), median_paired_speedup=str(med),
                by_order={k: str(v) for k, v in by_order.items()},
                leave_one_out_range=[str(min(drop)), str(max(drop))],
                hot_p95_ratio=str(tail))


def analyze(lock, records, *, expected_digest):
    """Verify the external precommitment and report paired descriptive gates.

    The primary price is setup plus all requests. A device review candidate
    requires B to beat both distinct comparators at least 10/12 times, win in
    both relative orders and after every single omission, reach >=1% median
    speedup, and regress hot nearest-rank p95 by <=1%. No dispatch authority.
    """
    keys = {"plans", "workload", "calibration", "confirmation", "seed", "source"}
    _check(type(lock) is dict and set(lock) == keys | {"protocol", "orders", "digest"},
           "invalid lock fields")
    checked = freeze(**{k: lock[k] for k in keys})
    _check(lock == checked and checked["digest"] == expected_digest,
           "lock differs from the precommitted trial")
    arms = {name: _arm(rows) for name, rows in _collect(checked, records).items()}
    comparisons = {f"{new}_vs_{old}": _compare(checked, arms, new, old)
                   for new, old in (("B", "A"), ("B", "A+"), ("A+", "A"))}
    status = [comparisons[f"B_vs_{old}"]["status"] for old in ("A", "A+")]
    if "same_plan" in status:
        decision = "indistinguishable"
    elif checked["source"] == "synthetic":
        decision = "synthetic_only"
    elif all(s == "passes_timing" for s in status):
        decision = "device_candidate_for_review"
    else:
        decision = "inconclusive"
    return dict(source=checked["source"], digest=expected_digest, arms=arms,
                comparisons=comparisons, decision=decision, can_dispatch=False)
