"""Exhaustive one-block mod-four checks for selection.md. Run with python -B -S."""
from itertools import combinations, product
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "outputs" / "KernelFinder"))
from instruction_lab.consumer.word_plan import CONFLICT, I, J, direction, merge


def outer(x, y):
    return tuple(a*b % 4 for a in x for b in y)


def combinations_mod4(triple):
    return {tuple(sum(x*y for x, y in zip(weights, row)) % 4 for row in zip(*triple))
            for weights in product(range(4), repeat=3)}


def maximal(states):
    return {s for s in states if not any(t != s and merge(s, t) == t for t in states)}


def main():
    primitive = [p for p in product(range(4), repeat=2) if (p[0] | p[1]) & 1]
    forms = {min(m, tuple(-a % 4 for a in m))
             for m in (outer(x, y) for x, y in product(primitive, repeat=2))}
    signatures = {direction(2, (x, y, 0, 0)): (x, y, 0, 0)
                  for x, y in product(range(4), repeat=2) if x or y}
    good = []
    offers = set()
    for triple in combinations(forms, 3):
        span = combinations_mod4(triple)
        if not {I, J} <= span:
            continue
        dirs = {direction(2, m) for m in triple}
        assert len(span) == 64 and len(dirs) == 1
        full, = dirs
        assert full[0] == 2
        supported = frozenset(s for s, value in signatures.items() if value in span)
        assert supported == {s for s in signatures if merge(s, full) == full}
        offers.add(supported)
        good.append((set(triple), full))
    for (p, s), (q, t) in combinations(good, 2):
        assert not (p & q) or s == t
    # Brute-force cover by the actual supports of the valid triples.
    covers = [(set().union(*choice), length) for length in range(len(offers)+1)
              for choice in combinations(offers, length)]
    nsets = nmerges = 0
    for size in range(len(signatures)+1):
        for choice in combinations(signatures, size):
            S = set(choice)
            leaves = maximal(S)
            k = min(length for covered, length in covers if S <= covered)
            assert k == len(leaves)
            nsets += 1
            for s, t in combinations(S, 2):
                u = merge(s, t)
                if u != CONFLICT:
                    assert maximal((S - {s, t}) | {u}) == leaves
                    nmerges += 1
    print("forms", len(forms), "valid triples", len(good), "directions", len(offers),
          "state sets", nsets, "compatible pair merges", nmerges)


if __name__ == "__main__":
    main()
