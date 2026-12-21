"""Exact finite closure for arbitrary finite, freely branching request trees.

See behavior.zh.md. All exits are picked before the successor is revealed.
This module does not assume padding requests or synchronous leaf depths.
"""
from dataclasses import dataclass
from functools import cache
from itertools import product


def _actions(cost, future):
    values, choices = [], []
    for row in cost:
        prices = [c + f for c, f in zip(row, future, strict=True)]
        best = min(prices)
        values.append(best)
        choices.append(sum(1 << i for i, x in enumerate(prices) if x == best))
    return tuple(values), tuple(choices)


def _joins(rows):
    """Pointwise maxima of nonempty finite subfamilies."""
    seen = set()
    for v in rows:
        added = {tuple(map(max, u, v)) for u in seen}
        seen.add(v)
        seen.update(added)
    return seen


def _validate(matrices):
    if not matrices or not matrices[0]:
        raise ValueError("supply a nonempty model")
    m = len(matrices[0])
    for a in matrices:
        if len(a) != m or any(len(row) != m for row in a):
            raise ValueError("each cost table must be square on the same dictionary")
        if any(type(x) is not int or not 0 <= x <= 4 for row in a for x in row):
            raise ValueError("expected integral costs in [0,4]")
        if any(max(col)-min(col) > 2 for col in zip(*a)):
            raise ValueError("entry oscillation exceeds two")
    # Serving an extra earlier request cannot make a continuation cheaper.
    for i, j in product(range(m), repeat=2):
        first = min(a[i][j] for a in matrices)
        if any(first + a[j][k] < a[i][k] for a in matrices for k in range(m)):
            raise ValueError("prepending a request can reduce the price")
    return m


@dataclass(frozen=True)
class Behavior:
    layers: tuple
    cycle_at: int
    period: int
    scenarios: tuple

    def prices(self):
        """Price classes under every legal future tree."""
        by_signature = {}
        for i in range(len(next(iter(self.layers[0])))):
            key = tuple(v[i] for v, _ in self.scenarios)
            by_signature.setdefault(key, []).append(i)
        return tuple(tuple(row) for row in by_signature.values())

    def common(self, block):
        """Can every future use a single optimal exit for this whole block?"""
        block = tuple(block)
        if not block:
            raise ValueError("empty block")
        for value, actions in self.scenarios:
            targets = actions[block[0]]
            for i in block[1:]:
                if value[i] != value[block[0]]:
                    return False
                targets &= actions[i]
            if not targets:
                return False
        return True

    def partition(self):
        """One smallest price-preserving partition allowing common optimal exits."""
        answer = []
        for group in self.prices():
            @cache
            def solve(mask):
                if not mask:
                    return ()
                first = mask & -mask
                sub = mask
                best = None
                while sub:
                    block = tuple(i for i in group if (1 << i) & sub)
                    if sub & first and self.common(block):
                        candidate = (block, *solve(mask ^ sub))
                        if best is None or len(candidate) < len(best):
                            best = candidate
                            if len(best) == 1:
                                break
                    sub = (sub - 1) & mask
                return best
            answer.extend(solve(sum(1 << i for i in group)))
        return tuple(answer)


def closure(cost_tables):
    """Return every realizable normalized value and optimal exit mask tuple."""
    matrices = tuple(tuple(tuple(row) for row in a) for a in cost_tables)
    m = _validate(matrices)
    history = (frozenset(),) * 4
    seen, layers, scenarios = {}, [], set()
    while True:
        a = len(layers)
        if a and history in seen:
            start = seen[history]
            return Behavior(tuple(layers), start, a - start, tuple(sorted(scenarios)))
        if a:
            seen[history] = a
        current = {(0,)*m} if a == 0 else set()
        older = {tuple(x - gap for x in v)
                 for gap, layer in enumerate(history, 1) for v in layer}
        while True:
            before = len(current)
            for future in _joins(older | current):
                for cost in matrices:
                    values, choices = _actions(cost, future)
                    if max(values) == 0:
                        current.add(values)
                        scenarios.add((values, choices))
            if len(current) == before:
                break
        history = (frozenset(current), *history[:3])
        layers.append(history[0])
