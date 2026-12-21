"""Permanent reuse of the entire slice for each served output, no evictions."""
from inverse import _all, _natural


def _masks(n, weights):
    full = _all(n)
    groups = tuple(weights)
    if any(not 0 < _natural(m) <= full or not _natural(weights[m]) for m in groups):
        raise ValueError("expected nonempty supports with positive weights")
    return full, groups


def closed(n, weights, served):
    """All ports that are now free. The canonical prediction state."""
    full, groups = _masks(n, weights)
    if _natural(served) > full:
        raise ValueError("unknown consumer")
    for b in groups:
        if not b & served:
            full &= ~b
    return full


def transition(n, weights, state, request):
    """Use a history mask or its closure. Return incremental cost, new closure."""
    if type(state) is not int or type(request) is not int or min(state, request) < 0:
        raise ValueError("expected two unsigned masks")
    nxt = closed(n, weights, state | request)
    return sum(w for b, w in weights.items() if b & request and not b & state), nxt


def states(n, weights):
    """Enumerate precisely the reachable minimal states, output-sensitive."""
    full, groups = _masks(n, weights)
    unions = {0}
    for b in groups:
        unions.update({s | b for s in unions})
    return {full ^ m for m in unions}


def _basis(groups):
    result = set()
    for b in sorted(groups, key=int.bit_count):
        union = 0
        for a in result:
            if a & b == a:
                union |= a
        if b != union:
            result.add(b)
    return result


def from_free_tests(n, free):
    """Unique smallest support family from every one-bit zero-cost test.

    free(history, i) -> bool for the next individual port i (zero-based).
    Weights and additional redundant supports cannot be inferred this way.
    """
    full = _all(n)
    answers = {}
    for history in range(full + 1):
        mask = history
        for i in range(n):
            if not history & (1 << i):
                bit = free(history, i)
                if type(bit) is not bool:
                    raise ValueError("expected a Boolean free test")
                if bit:
                    mask |= 1 << i
        answers[history] = mask
    basis = _basis({full ^ mask for mask in answers.values()})
    model = dict.fromkeys(basis, 1)
    if any(closed(n, model, h) != c for h, c in answers.items()):
        raise ValueError("inconsistent free tests")
    return basis
