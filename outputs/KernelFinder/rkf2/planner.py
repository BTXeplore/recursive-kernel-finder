"""Exact covers of a small dependency graph under three setup pricing rules.

Each variant implements all its nodes atomically and exposes every required
output. Variants have independent setup keys. The caller certifies semantics.
"""
from functools import lru_cache
from hashlib import sha256
import json

ARMS = ("A", "A+", "B")


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _positive(x):
    return type(x) is int and x > 0


def forecast(lengths, reset_every, bindings=None):
    """Requests start at position zero and may share keys until the next reset."""
    if (type(lengths) is not list or not lengths or not all(map(_positive, lengths))
            or not _positive(reset_every) or reset_every > len(lengths)):
        raise ValueError("expected positive lengths and a valid reset interval")
    width = max(lengths)
    if bindings is not None and (
        type(bindings) is not list or len(bindings) != width
        or any(type(x) is not list or not x or any(type(i) is not int for i in x)
               for x in bindings)
    ):
        raise ValueError("expected one nonempty integer sequence per position")
    peaks = [max(lengths[i:i + reset_every]) for i in range(0, len(lengths), reset_every)]
    ordered = (sum(peaks) if bindings is None else
               sum(len({tuple(b) for b in bindings[:p]}) for p in peaks))
    return dict(calls=sum(lengths), epochs=len(peaks), full=width*len(peaks),
                qualify=sum(peaks), ordered=ordered)


def _problem(deps, variants, lengths, reset_every, bindings):
    def indices(xs, limit):
        return (type(xs) is list and all(type(i) is int and 0 <= i < limit for i in xs)
                and len(xs) == len(set(xs)))

    if (type(deps) is not list or not deps or
            any(not indices(row, i) for i, row in enumerate(deps))):
        raise ValueError("list prerequisites in topological order")
    if type(variants) is not list or not variants:
        raise ValueError("need at least one variant")
    blocks = []
    for row in variants:
        if (type(row) is not dict or set(row) != {"nodes", "hot", "setup", "key"}
                or not row["nodes"] or not indices(row["nodes"], len(deps))
                or any(type(row[k]) is not int or row[k] < 0 for k in ("hot", "setup"))
                or row["key"] not in ("none", "constant", "ordered")
                or (row["key"] == "none" and row["setup"])):
            raise ValueError("invalid variant")
        group = set(row["nodes"])
        needs = set().union(*(deps[i] for i in group)) - group
        blocks.append((sum(1 << i for i in group), sum(1 << i for i in needs)))
    history = forecast(lengths, reset_every, bindings)
    prices = {}
    for arm in ARMS:
        qualify = {"A": 0, "A+": history["full"], "B": history["qualify"]}[arm]
        keys = {"none": 0, "constant": history["epochs"],
                "ordered": history["full"] if arm == "A+" else history["ordered"]}
        prices[arm] = [
            row["hot"] * (history["calls"] + qualify)
            + (0 if arm == "A" else keys[row["key"]] * row["setup"])
            for row in variants
        ]
    return blocks, history, prices


def _best(n, blocks, costs):
    @lru_cache(None)
    def visit(done):
        if done == (1 << n) - 1:
            return 0, (), 1
        best, count = None, 0
        for i, (mask, needs) in enumerate(blocks):
            if done & mask or needs & ~done:
                continue
            suffix = visit(done | mask)
            if suffix is None:
                continue
            cost, ids, ways = suffix
            score = costs[i] + cost
            if best is None or score < best[0]:
                best, count = (score, (i,) + ids), ways
            elif score == best[0]:
                count += ways
        return None if best is None else (*best, count)

    optimum = visit(0)
    if optimum is None:
        raise ValueError("no executable cover")
    return optimum


def _report(deps, variants, history, prices, choices):
    plans = {}
    for arm, (cost, ids, count) in choices.items():
        steps = [variants[i] for i in ids]
        identity = [deps, [[sorted(v["nodes"]), v["key"], i] for v, i in zip(steps, ids)]]
        plans[arm] = dict(ids=list(ids), cost=cost, count=count,
                          fingerprint=sha256(_canonical(identity).encode()).hexdigest(),
                          common_cost=sum(prices["B"][i] for i in ids))
    return dict(forecast=history, plans=plans, prices=prices,
                can_dispatch=False, authorizes_speed_claim=False)


def propose(deps, variants, lengths, reset_every, bindings=None):
    """Minimize total modeled cost, breaking ties by the ordered variant IDs."""
    blocks, history, prices = _problem(deps, variants, lengths, reset_every, bindings)
    choices = {a: _best(len(deps), blocks, prices[a]) for a in ARMS}
    return _report(deps, variants, history, prices, choices)


def verify(result, deps, variants, lengths, reset_every, bindings=None):
    """Enumerate all legal variant sequences without the subset optimizer."""
    _, history, prices = _problem(deps, variants, lengths, reset_every, bindings)

    def orders(done, ids):
        if len(done) == len(deps):
            yield ids
            return
        for i, row in enumerate(variants):
            group = set(row["nodes"])
            if group.isdisjoint(done) and all(set(deps[j]) <= done | group for j in group):
                yield from orders(done | group, ids + (i,))

    best = {}
    for ids in orders(set(), ()):
        for arm in ARMS:
            score = sum(prices[arm][i] for i in ids)
            if arm not in best or score < best[arm][0]:
                best[arm] = (score, ids, 1)
            elif score == best[arm][0]:
                _, prev, count = best[arm]
                best[arm] = (score, min(prev, ids), count + 1)
    if not best or _canonical(_report(deps, variants, history, prices, best)) != _canonical(result):
        raise ValueError("cover or price differs from enumeration")
    return True


def example():
    """All prices and requests are synthetic."""
    return dict(deps=[[], [0]], lengths=[3, 3, 1, 1], reset_every=2, variants=[
        dict(nodes=[0], key="none", hot=2, setup=0),
        dict(nodes=[1], key="none", hot=2, setup=0),
        dict(nodes=[0, 1], key="ordered", hot=1, setup=20),
        dict(nodes=[0, 1], key="constant", hot=3, setup=6),
        dict(nodes=[0, 1], key="ordered", hot=2, setup=5),
    ])
