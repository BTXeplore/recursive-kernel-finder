"""Only pass prices to the estimator. Consult graph internals after recovery."""
from collections import Counter
import json

from inverse import from_table, peel, price, recover
from retention import closed, from_free_tests, states, transition
from tensor_trace import CASES, build_trace


def audit(trace):
    full = (1 << trace.n) - 1
    results = {}
    for name, estimate in [("prefix", recover), ("peel", peel)]:
        asked = []

        def ask(mask):
            asked.append(mask)
            return trace.quote(mask)

        weights = estimate(trace.n, ask)
        results[name] = (weights, asked)
    # All remaining reads are held-out verification or graph-side audit.
    truth = trace.truth()
    table = [trace.quote(s) for s in range(full+1)]
    if from_table(trace.n, table) != truth:
        raise AssertionError("full inverse disagrees with the graph")
    report = {"labels": trace.labels, "calls": trace.calls, "reachable": table[-1],
              "checked_subsets": trace.checked_masks, "signatures": len(truth),
              "weights": {str(s): v for s, v in sorted(truth.items())}}
    for name, (weights, asked) in results.items():
        if weights != truth or any(price(weights, s) != x for s, x in enumerate(table)):
            raise AssertionError(f"{name} failed its independent check")
        report[name] = {"requests": len(asked),
                        "orders": dict(sorted(Counter(s.bit_count() for s in asked).items()))}
    # Verify all permanent-reuse experiments against set differences of call IDs.
    model = results["prefix"][0]
    basis = from_free_tests(trace.n, lambda a, i: trace.additional(a, 1 << i) == 0)
    canonical = [closed(trace.n, model, a) for a in range(full+1)]
    if set(canonical) != states(trace.n, model) or set(canonical) != states(
            trace.n, dict.fromkeys(basis, 1)):
        raise AssertionError("inconsistent price and zero-test state spaces")
    for a, state in enumerate(canonical):
        for c in range(full+1):
            if transition(trace.n, model, state, c) != (trace.additional(a, c), canonical[a | c]):
                raise AssertionError(f"wrong incremental prediction for {a}, {c}")
    report["retention"] = {"states": len(set(canonical)), "checked_pairs": (full+1)**2,
                           "irreducible_supports": sorted(basis)}
    return report


if __name__ == "__main__":
    import torch

    result = {case: audit(build_trace(case)) for case in CASES}
    print(json.dumps({"torch": torch.__version__, "device": "cpu", "cases": result}, indent=2))
