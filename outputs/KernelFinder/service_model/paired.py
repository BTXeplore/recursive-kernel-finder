"""Paired, fixed-output request throughput. No inference from operator timing alone."""
from fractions import Fraction
from statistics import median

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural


def _ratio(samples):
    return Fraction(sum(x for x, _ in samples), sum(y for _, y in samples))


def _margin(samples):
    """Uniform additive B penalty at which at least one gate ceases to hold."""
    gaps = [a-b for _, (a, b) in samples]
    by_order = {
        tag: Fraction(sum(a-b for o, (a, b) in samples if o == tag), 6)
        for tag in ("AB", "BA")
    }
    ceilings = dict(
        tenth_win=Fraction(sorted(gaps, reverse=True)[9]),
        **by_order, leave_one_out=Fraction(sum(gaps)-max(gaps), 11),
    )
    limit = min(ceilings.values())
    return dict(strict_penalty_ceiling_ns=str(limit),
                binding_gates=[key for key, value in ceilings.items() if value == limit],
                stable_in_sample=limit > 0)


def _summary(samples, n_tokens):
    pairs = [pair for _, pair in samples]
    ratios = [Fraction(a, b) for a, b in pairs]
    by_order = {order: _ratio([pair for o, pair in samples if o == order]) for order in ("AB", "BA")}
    drop = [_ratio(pairs[:i]+pairs[i+1:]) for i in range(len(pairs))]
    wins = sum(r > 1 for r in ratios)
    margins = _margin(samples)
    check(margins["stable_in_sample"] == (wins >= 10 and min(by_order.values()) > 1
          and min(drop) > 1), "stability margin mismatch")
    return dict(
        token_per_second=[str(Fraction(n_tokens*len(pairs)*10**9, sum(col))) for col in zip(*pairs)],
        throughput_ratio=str(_ratio(pairs)), median_paired_ratio=str(median(ratios)),
        by_order={k: str(v) for k, v in by_order.items()},
        leave_one_out_range=[str(min(drop)), str(max(drop))],
        wins=wins, ties=ratios.count(1),
        **margins,
    )


def grade(pairs, evidence):
    """Exactly twelve adjacent, order-balanced pairs with an identical generated sequence.

    evidence is supplied by the harness. It covers a three-way output check,
    each measured token sequence, postchecks, timing scope and zero weight misses.
    """
    check(type(evidence) is dict and set(evidence) == {
        "precheck", "postcheck", "sealed", "synchronized"
    } and all(type(v) is bool for v in evidence.values()), "require all evidence flags")
    check(type(pairs) is list and len(pairs) == 12, "expected twelve complete pairs")
    walls, tails, first = [], [], []
    sequence = None
    for row in pairs:
        check(type(row) is dict and set(row) == {"order", "plain", "guided"}, "pair fields")
        order = row["order"]
        check(order in ("AB", "BA"), "unknown order")
        costs = []
        for arm in ("plain", "guided"):
            v = row[arm]
            check(type(v) is dict and set(v) == {"tokens", "wall_ns", "first_ns"}, "request fields")
            tokens = v["tokens"]
            check(type(tokens) is list and 3 <= len(tokens) <= 4096, "multi-token requests")
            for tok in tokens:
                natural(tok)
            if sequence is None:
                sequence = tokens
            check(tokens == sequence, "unmatched output sequence")
            wall, head = natural(v["wall_ns"], 2), natural(v["first_ns"], 1)
            check(wall > head, "empty decode interval")
            costs.append((wall, head, wall-head))
        for rows, metric in zip((walls, first, tails), zip(*costs), strict=True):
            rows.append((order, metric))
    check(sum(o == "AB" for o, _ in walls) == 6, "unbalanced orders")
    if not all(evidence.values()):
        return dict(status="missing_evidence", entire_request=None, first_token=None,
                    after_first=None, **LIMITS)
    n = len(sequence)
    return dict(status="finite_sample", requests=24, tokens_per_request=n,
                entire_request=_summary(walls, n), first_token=_summary(first, 1),
                after_first=_summary(tails, n-1), **LIMITS)
