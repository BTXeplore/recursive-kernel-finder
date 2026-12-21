"""Exhaust the two-block shared core over F2. Run with python -I -B -S core_planes.py."""

from collections import Counter
from itertools import combinations
import json


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def span(rows):
    space = {0}
    for row in rows:
        if row not in space:
            space.update({v ^ row for v in space})
    return frozenset(space)


def golden(v):
    # Low bit first. Right multiplication by J sends each (x,y) to (y,x+y).
    x, y = v & 0b0101, v & 0b1010
    return (y >> 1) ^ (x << 1) ^ y


def quotient(p):
    # A | (B << 4) encodes a*A*v + b*B*v. Here J inverse is J squared.
    return (p & 15) ^ golden(golden(p >> 4))


def main():
    rows = range(1, 16)
    core = frozenset(v | (golden(v) << 4) for v in range(16))
    atoms = {v * mask for v in rows for mask in (1, 16, 17)}
    planes = {span(pair) for pair in combinations(rows, 2)}
    require(len(core) == 16 and len(atoms) == 45 and len(planes) == 35, "counts")
    require({p for p in range(256) if quotient(p) == 0} == core, "kernel")

    # Five products containing the four-dimensional core would project to
    # at most a line. Even all atoms projecting to each such line fail.
    for v in rows:
        raw = span(p for p in atoms if quotient(p) in (0, v))
        require(not core <= raw, f"unexpected short representation on line {v}")

    # Six independent products covering the core span a whole plane preimage.
    # Conversely a spanning set of atoms contains a six-element basis.
    reachable = {}
    for plane in planes:
        h = frozenset(p for p in range(256) if quotient(p) in plane)
        require(len(h) == 64, "preimage size")
        if span(atoms & h) == h:
            reachable[plane] = h
    transverse = {t for t in planes if t.isdisjoint(golden(v) for v in t if v)}
    require(reachable.keys() == transverse and len(reachable) == 30, "reachable planes")

    # A single a*v query costs zero exactly when its slice is already present.
    signatures = {tuple(int(v not in h) for v in rows) for h in reachable.values()}
    require(len(signatures) == 30, "indistinguishable planes")

    # Request a times the first coordinate of each block. The two slices are
    # atoms, so at most two more products suffice. Test every one-product fix.
    target = {1, 4}
    require(target <= atoms, "missing target products")
    costs = Counter()
    for h in reachable.values():
        if target <= h:
            cost = 0
        elif any(target <= span(h | {p}) for p in atoms):
            cost = 1
        else:
            cost = 2
        require(len(span(h | target)) == len(h) << cost, "dimension mismatch")
        costs[cost] += 1
    require(costs == {0: 1, 1: 15, 2: 14}, "extra product histogram")
    print(json.dumps(dict(planes=len(planes), rank_one=len(atoms), core_rank=6,
                          reachable=len(reachable), signatures=len(signatures),
                          extra_products=dict(sorted(costs.items())))))


if __name__ == "__main__":
    main()
