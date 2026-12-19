"""Delay pure work until the next live barrier needs it. CPU-only 1214 controls."""

import json
from fractions import Fraction
from itertools import chain
from statistics import median


def _indices(items, stop):
    if not isinstance(items, (list, tuple)) or any(type(i) is not int for i in items):
        raise TypeError("expected a sequence of integer node indices")
    if any(not 0 <= i < stop for i in items):
        raise ValueError("node index out of range or dependency not earlier")


def _components(nodes, neighbors):
    unseen = set(nodes)
    for start in sorted(nodes):
        if start not in unseen:
            continue
        unseen.remove(start)
        stack = [start]
        group = []
        while stack:
            node = stack.pop()
            group.append(node)
            for other in neighbors[node]:
                if other in unseen:
                    unseen.remove(other)
                    stack.append(other)
        yield sorted(group)


def partition(deps, outputs, barriers, *, isolate=()):
    """Return ordered blocks for a topologically numbered pure DAG, without prices.

    As in discover(), only ancestors of outputs (including outputs) are live.
    All effects must be explicit. Live barriers and optional isolated operations
    execute singly, in increasing node order. Isolated operations still cost work.

    Before each such step, every feasible schedule with that order must have
    completed the ancestors of this and previous steps. Pull exactly that prefix.
    The difference of nested predecessor-closed prefixes is order-convex.
    Its weak components have no edges between them and can execute in any order.
    Minimal prefixes do not imply minimum time or storage.
    """
    if not isinstance(deps, (tuple, list)):
        raise TypeError("expected a sequence of parent lists")
    for items in (outputs, barriers, isolate):
        _indices(items, len(deps))
    neighbors = [[] for _ in deps]
    for node, parents in enumerate(deps):
        _indices(parents, node)
        for p in parents:
            neighbors[node].append(p)
            neighbors[p].append(node)

    live = set(outputs)
    for node in reversed(range(len(deps))):
        if node in live:
            live.update(deps[node])

    done = set()
    steps = []

    def pull(targets):
        pending = list(targets)
        needed = set()
        while pending:
            node = pending.pop()
            if node not in done:
                done.add(node)
                needed.add(node)
                pending.extend(deps[node])
        steps.extend(_components(needed, neighbors))

    for stop in sorted(live.intersection(set(barriers).union(isolate))):
        pull(deps[stop])
        steps.append([stop])
        done.add(stop)
    pull(outputs)
    return steps


def replay():
    """Reprice controls post hoc using one immutable calibration, without device work."""
    # Keep region enumeration out of the graph-only partition() entry point.
    from ascend.p03.forecast.model import LIMITS
    from service_model.graph import check
    from .audit import BASE, calibration, digest, enumerate_orders
    from .layer import BARRIERS, DEPS, NAMES, OUTPUTS, PROBES, candidates

    routed = NAMES.index("routed")
    demand = tuple(map(tuple, partition(DEPS, OUTPUTS, BARRIERS)))
    isolated = tuple(map(tuple, partition(DEPS, OUTPUTS, BARRIERS, isolate=[routed])))
    records = json.loads((BASE / "measurements.json").read_bytes())["calibration"]
    # Non-winning rows matter under new constraints, so pin more than the winner.
    check(digest(records) == "2d244e6cac5befa963b0ff465f26dcef1f65ab2be5ceb21f636c96fc2fd71bf4",
          "calibration changed")
    reference = calibration(records)
    denominator = reference["plan"]["denominator"]
    historical = tuple(map(tuple, reference["restricted"]))
    orders = list(enumerate_orders())
    check(all(o in orders for o in (demand, isolated, historical)), "infeasible control")
    source = [o for o in orders if list(chain.from_iterable(o)) == list(range(len(DEPS)))]
    trials = list(zip(candidates(), records[1+len(PROBES):-1], strict=True))

    def price(schedules, *, block_capture=False, fixed_ids=None):
        eligible = {b for order in schedules for b in order if b[0] not in BARRIERS}
        best = {}
        variants = 0
        for spec, row in trials:
            block = tuple(spec["nodes"])
            if block not in eligible or not row["matched"]:
                continue
            if block_capture and routed in block and spec["capture"]:
                continue
            if fixed_ids is not None and row["id"] not in fixed_ids:
                continue
            variants += 1
            offer = sum(median(s) for s in row["samples"]), row["id"]
            if block not in best or offer < best[block]:
                best[block] = offer
        check(best.keys() == eligible, "missing price for a control region")
        score, order = min((sum(best[b][0] for b in o if b in best), o) for o in schedules)
        return dict(steps=list(map(list, order)), ids=[best[b][1] for b in order if b in best],
                    variants=variants, proxy_ns=str(Fraction(score, denominator)))

    # The original hand plan captured only the joint residual, mix and router.
    manual = price([historical], fixed_ids={0, 4, 95, 120, 122, 232, 240})
    full = price(orders)
    check(full["ids"] == reference["plan"]["ids"] and
          Fraction(full["proxy_ns"]) * denominator == reference["plan"]["cost"],
          "full search disagrees with frozen solver")
    check(200 * (Fraction(manual["proxy_ns"]) - Fraction(full["proxy_ns"])) ==
          Fraction(reference["predicted_savings_ns"]["manual"]), "manual control changed")
    return dict(scope="post hoc additive ns/layer, excluding barriers and setup, no request timing",
                orders=len(orders), contiguous_orders=len(source),
                normal=dict(manual=manual, retuned=price([historical]), contiguous=price(source),
                            demand=price([demand]), full=full),
                no_route_capture=dict(demand=price([demand], block_capture=True),
                                      isolated=price([isolated], block_capture=True),
                                      full=price(orders, block_capture=True)),
                **LIMITS)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
