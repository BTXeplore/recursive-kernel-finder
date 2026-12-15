"""Strict route certificates and exact integer accounting for recorded gate changes."""

from collections import Counter

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural


def binary32(word):
    """Signed 2**-149 units without a float round trip. Signed zeros tie."""
    natural(word, 0, (1 << 32) - 1)
    exponent, mantissa = (word >> 23) & 255, word & 0x7fffff
    check(exponent != 255, "nonfinite score")
    value = ((2**23 + mantissa) << (exponent - 1)) if exponent else mantissa
    return -value if word >> 31 else value


def _cut(values, ids):
    check(type(ids) is list and 0 < len(ids) < len(values), "proper nonempty top-k")
    for i in ids:
        natural(i, 0, len(values) - 1)
    selected = set(ids)
    check(len(selected) == len(ids), "duplicate selection")
    check(all(values[i] >= values[j] for i, j in zip(ids, ids[1:])), "unordered top-k")
    gap = values[ids[-1]] - max(x for i, x in enumerate(values) if i not in selected)
    check(gap >= 0, "selected score below cutoff")
    return gap


def compare(reference_bits, candidate_bits, reference_ids, candidate_ids, owners, source):
    """Compare supplied post-bias FP32 scores and actual top-k lists.

    This is an a posteriori decision certificate. Counts are logical sends
    with one transmission per distinct remote destination per input.
    """
    check(all(type(x) is list for x in
              (reference_bits, candidate_bits, owners, reference_ids, candidate_ids)), "lists")
    check(1 < len(owners) == len(reference_bits) == len(candidate_bits) <= 65536, "score coverage")
    check(len(reference_ids) == len(candidate_ids), "different k")
    natural(source)
    for owner in owners:
        natural(owner)
    a, b = (list(map(binary32, v)) for v in (reference_bits, candidate_bits))
    gap = _cut(a, reference_ids)
    next_gap = _cut(b, candidate_ids)
    err = max(abs(x - y) for x, y in zip(a, b, strict=True))
    certified = gap > 2 * err
    same_set = set(reference_ids) == set(candidate_ids)
    check(not certified or same_set, "inconsistent strict cut")
    counts = [Counter(owners[i] for i in ids) for ids in (reference_ids, candidate_ids)]
    peers = [sorted(set(row) - {source}) for row in counts]
    return dict(
        score_unit="2^-149", gap=str(gap), candidate_gap=str(next_gap), max_error=str(err),
        strict_set_certificate=certified, tie_at_boundary=not gap or not next_gap,
        same_set=same_set, same_order=reference_ids == candidate_ids,
        same_scores=reference_bits == candidate_bits, rank_counts_changed=counts[0] != counts[1],
        destinations=peers, peer_delta=len(peers[1]) - len(peers[0]),
        weights_certified=False, service_equivalence=False, **LIMITS,
    )
