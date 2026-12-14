"""Sufficient decision conditions. No equality inferred from counts or failed bounds."""

from ascend.p03.abba.model import digest

from .graph import check, natural, weighted


def digest_match(a, b, size):
    for values in (a, b):
        if values is not None:
            check(
                type(values) is list and len(values) == size and all(map(digest, values)),
                "digest coverage",
            )
    if a is None or b is None:
        return dict(observed_match_count=None, observed_count=0, observed_equal=None)
    hits = sum(x == y for x, y in zip(a, b, strict=True))
    return dict(observed_match_count=hits, observed_count=size, observed_equal=hits == size)


def next_error(sink, previous):
    if sink.state_gain is None:
        return None
    return weighted(((sink.state_gain, previous), (1, sink.injection)))


def guard(a, b, ops_a, ops_b, contract=None):
    """Induction along each paired request, stopping at its first uncertified decision.

    Both arithmetic paths are assumed to approximate one specified ideal, independent
    of co-batching. Each state/output error is in a common integer unit. The caller's
    gap is the minimum reference gap over all discrete decisions in a chunk.
    """
    first, second = a["chunks"], b["chunks"]
    observed = digest_match(a.get("output_sha256"), b.get("output_sha256"), len(first))
    checks = 0
    counts = [0] * len(first)
    failure = None
    peak = None
    if contract is None:
        failure = dict(reason="missing_contract")
    else:
        check(
            type(contract) is dict
            and set(contract) == {"ideal_sha256", "margin_units", "budget_units"}
            and digest(contract["ideal_sha256"]),
            "joint arithmetic contract",
        )
        budget = natural(contract["budget_units"])
        margins = contract["margin_units"]
        if type(margins) is int:
            natural(margins)
        else:
            check(type(margins) is list and len(margins) == len(first), "request margins")
            for row, seq in zip(margins, first, strict=True):
                check(type(row) is list and len(row) == len(seq), "decision margin coverage")
                for v in row:
                    natural(v)
        for j, (x, y) in enumerate(zip(first, second, strict=True)):
            e0 = e1 = 0
            for i in range(max(len(x), len(y))):
                where = dict(job=j, emission=i)
                if i >= min(len(x), len(y)) or x[i] != y[i]:
                    failure = failure or dict(where, reason="delivery_path_changed")
                    break
                e0 = next_error(ops_a[-1], e0)
                e1 = next_error(ops_b[-1], e1)
                err = weighted(((1, e0), (1, e1)))
                if err is None:
                    failure = failure or dict(where, reason="missing_or_overflowing_bound")
                    break
                peak = max(peak or 0, err)
                margin = margins if type(margins) is int else margins[j][i]
                if err > budget or 2 * err >= margin:
                    reason = "insufficient_budget" if err > budget else "uncertain_decision"
                    failure = failure or dict(where, reason=reason, bound=err, margin=margin)
                    break
                checks += 1
                counts[j] += 1
    status = (
        "observed_mismatch"
        if observed["observed_equal"] is False
        else "stable_under_assumptions"
        if failure is None
        else "observed_equal_only"
        if observed["observed_equal"]
        else "unknown"
    )
    if status == "observed_mismatch":
        # The data contradicts equality. Do not retain a conditional certificate.
        counts, checks = [0] * len(first), 0
        failure = dict(reason="conflicting_output_hashes")
    return dict(
        status=status,
        first_unresolved=failure,
        certified_prefix_events=checks,
        prefix_by_request=counts,
        peak_checked_bound=peak,
        ideal_sha256=contract["ideal_sha256"] if contract is not None else None,
        ideal_verified=False,
        **observed,
    )
