"""Exact, conditional identifiability on the old ring. Standard library only."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parents[1] / "outputs" / "KernelFinder"))
from rkf2 import ordered
from prior.check import freeze, load, panel_test, MARGIN
from shift import design

KINDS = "WPIHCR"


def word(seq, start, count):
    return tuple(seq[(start+i) % len(seq)] for i in range(count))


def memory(seq):
    return next((m for m in range(1,len(seq)+1)
                 if len({word(seq,s,m) for s in range(len(seq))}) == len(seq)), None)


def trace(ring, schedule, mask, start):
    """Start is where the next observation would fall with no insertions."""
    pos = start - 1
    result = []
    for k in schedule:
        extra = 0 if k == "N" else (mask >> KINDS.index(k)) & 1
        pos = (pos + 1 + extra) % len(ring)
        result.append(ring[pos])
    return tuple(result)


def code(ring, schedule, starts):
    return {(s, m): trace(ring, schedule, m, s) for s in starts for m in range(64)}


def distance(a,b):
    return sum(x != y for x,y in zip(a,b))


def identify(traces, observed):
    if not traces or any(len(v) != len(observed) for v in traces.values()):
        raise ValueError("missing or incomplete observations")
    scores = {k:distance(v,observed) for k,v in traces.items()}
    d = min(scores.values())
    return d, [k for k,v in scores.items() if v == d]


def diagnose(diffs, schedule, base, anchored):
    """On a compatible prefix, test the frozen family. Never accept an inexact fit."""
    if len(diffs) != 72:
        raise ValueError("expected the full schedule")
    trits = tuple(min(2,y) for _,y in base)
    measured = tuple(1 if v > 2.4 else 0 if v < -2.4 else 2 for v in diffs)
    rotations = [i for i in range(15) if measured[:30] == word(trits, i, 30)]
    if len(rotations) != 1 or rotations[0] != anchored:
        return {"status":"prefix rejected"}
    table = code(trits, schedule, rotations)
    d, best = identify(table, measured[30:])
    if d or len(best) != 1:
        return {"status":"no exact unique match", "nearest_errors":d}
    return {"status":"consistent within restricted family", "rotation":rotations[0],
            "extra_step":bits(best[0][1])}


def bits(m):
    return "".join(k for j,k in enumerate(KINDS) if m >> j & 1) or "-"


def optimum(trits, schedule, n):
    # Columns index the post-prefix observation times, not the graph numbers.
    rows = list(code(trits, schedule, range(n)).values())
    plan = ordered.fixed(rows)
    policy = ordered.adaptive(rows)
    assert len({tuple(row[j] for j in plan) for row in rows}) == 64*n
    counts = []
    for i, row in enumerate(rows):
        node, prev, count = policy["tree"], -1, 0
        while "column" in node:
            j = node["column"]
            assert j > prev
            node, prev, count = node["next"][row[j]], j, count+1
        assert node["row"] == i
        counts.append(count)
    assert max(counts) == policy["worst"]
    assert (len(plan), max(counts)) == {1:(7,6), 15:(13,9)}[n]
    print("three-way readout", len(rows), "fixed", plan, "adaptive worst", max(counts))
    # A second cost model keeps all 42 forward decisions for free.
    flags = [tuple(int(x==1) for x in row) for row in rows]
    reverse = [tuple(int(x==0) for x in row) for row in rows]
    plan = ordered.refine(flags, reverse)
    assert (len(plan["fixed"]),plan["worst"]) == {1:(2,1),15:(6,2)}[n]
    assert len({(a,tuple(b[j] for j in plan["fixed"])) for a,b in zip(flags,reverse)}) == len(rows)
    for i,(a,b) in enumerate(zip(flags,reverse)):
        node, j, cost = plan["tree"], -1, 0
        while "row" not in node:
            if "free" in node:
                j += 1
                assert node["free"] == j
                node = node["next"][a[j]]
            else:
                assert node["read"] == j
                node = node["next"][b[j]]
                cost += 1
        assert node["row"] == i and cost <= plan["worst"]
    print("extra opposite flags",len(rows),"fixed",plan["fixed"],"adaptive worst",plan["worst"])
    if n == 1:
        # One explicit, causal solution. All indices are relative to the suffix.
        assert len({(a,b[17 if a[9] else 14]) for a,b in zip(flags,reverse)}) == 64
        assert len({(a,b[5],b[8]) for a,b in zip(flags,reverse)}) == 64
        assert all(len({(a,b[j]) for a,b in zip(flags,reverse)}) < 64 for j in range(42))


def main():
    if not __debug__:
        raise RuntimeError("checks require assertions")
    _, panels = load()
    ring = freeze(panel_test(panels, 0)[0][:30])
    assert len(ring) == 15
    pre, post = zip(*ring)
    decision = tuple(int(x==1) for x in post)
    lengths = [memory(x) for x in (ring, pre, post, decision)]
    print("minimal windows (pair, pre, post, binary)", lengths)
    assert lengths == [2,4,5,11]
    schedule = "".join(r[-1] for r in design()[30:])
    print("suffix", schedule)
    # The two active graph groups are 1 (25) and 0 (26).
    trits = tuple(min(2,y) for y in post)
    diffs = [row[22][1] - row[23][1] for row in panels]
    measured = tuple(1 if x > MARGIN else 0 if x < -MARGIN else 2 for x in diffs)
    assert measured == word(trits, 0, len(panels))
    for n in (1,15):
        traces = list(code(trits, schedule, range(n)).values())
        earliest = next(i for i in range(43) if len({t[:i] for t in traces}) == len(traces))
        coded = [(sum(1 << j for j,x in enumerate(t) if x == 0),
                  sum(1 << j for j,x in enumerate(t) if x == 1)) for t in traces]
        gap = min(((a^u) | (b^v)).bit_count() for (a,b),(u,v) in combinations(coded,2))
        print("three-way prefix length and minimum distance", earliest, gap)
        assert (earliest, gap) == {1:(16,3), 15:(24,2)}[n]
        optimum(trits, schedule, n)
    for label, seq in [("pair", ring), ("post", post), ("binary", decision),
                       ("opposite binary", tuple(int(y==0) for y in post))]:
        all_traces = code(seq, schedule, range(15))
        aligned = {k:v for k,v in all_traces.items() if k[0] == 0}
        n = len(set(all_traces.values()))
        groups = defaultdict(list)
        for (_,m),v in aligned.items():
            groups[v].append(bits(m))
        d = min(distance(a,b) for a,b in combinations(aligned.values(),2))
        length = next((l for l in range(43) if len({t[:l] for t in aligned.values()})==64),None)
        print(label, "distinct (phase known / unknown)", len(groups), n,
              "aligned minimum distance", d, "first separating length", length)
        print("aligned collisions", [v for v in groups.values() if len(v)>1])
        if label in ("pair", "post"):
            assert (len(groups), n, d, length) == (64,960,6,8)
            for k,obs in aligned.items():
                assert identify(aligned, obs) == (0,[k])
        elif label == "binary":
            assert (len(groups), n, d, length) == (61,872,0,None)
        else:
            assert (len(groups), n, d, length) == (64,960,2,25)


if __name__ == "__main__":
    main()
