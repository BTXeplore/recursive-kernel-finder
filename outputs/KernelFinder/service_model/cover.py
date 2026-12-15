"""Exact additive scheduling of measured regions on a small operation DAG."""

from functools import cache

if __package__:
    from .discover import discover
else:
    from discover import discover


_MAX_LIVE = 18


def optimize(
    deps: list[list[int]],
    outputs: list[int],
    barriers: list[int],
    costs: list[int | None],
) -> dict:
    """Return an optimal executable cover, its additive cost and its multiplicity.

    Supply one positive integer cost in ns per discover(deps, outputs, barriers)
    result, in that order. None makes a region unavailable. Each live barrier
    runs exactly once as a separate zero-cost step. At most 18 live nodes and
    16 live non-barriers are supported. An infeasible cover raises ValueError.

    The returned steps are the lexicographically first minimum-cost sequence
    of sorted node lists. Count includes every optimal order, including ties
    due to independent barriers. An empty workload has one empty schedule.
    The optimum concerns the sum of supplied costs only.
    """
    regions = discover(deps, outputs, barriers)
    if not isinstance(costs, (list, tuple)):
        raise TypeError("costs must be a sequence")
    if len(costs) != len(regions):
        raise ValueError("expected one cost per discovered region")

    live = set(outputs)
    for node in reversed(range(len(deps))):
        if node in live:
            live.update(deps[node])
    if len(live) > _MAX_LIVE:
        raise ValueError(f"at most {_MAX_LIVE} live nodes supported")

    steps = []
    for region, cost in zip(regions, costs):
        if cost is None:
            continue
        if type(cost) is not int:
            raise TypeError("each available cost must be an integer")
        if cost <= 0:
            raise ValueError("each available cost must be positive")
        steps.append((region["nodes"], region["inputs"], cost))
    for node in live.intersection(barriers):
        steps.append(([node], sorted(set(deps[node])), 0))
    steps.sort(key=lambda step: step[0])

    # Node masks describe completed work. A separate bit per candidate step
    # lets us intersect all readiness constraints without scanning the entire
    # region list at each state.
    node_bits = {node: 1 << i for i, node in enumerate(sorted(live))}
    complete = (1 << len(live)) - 1
    all_steps = (1 << len(steps)) - 1
    if_done = dict.fromkeys(live, all_steps)
    if_pending = dict.fromkeys(live, all_steps)
    members = []
    for index, (nodes, inputs, _) in enumerate(steps):
        flag = 1 << index
        members.append(sum(node_bits[i] for i in nodes))
        for node in nodes:
            if_done[node] ^= flag
        for node in inputs:
            if_pending[node] ^= flag
    checks = [(bit, if_done[i], if_pending[i]) for i, bit in node_bits.items()]

    @cache
    def solve(done: int) -> tuple[int, int, int | None]:
        if done == complete:
            return 0, 1, None

        # A step may use only unfinished nodes with all external inputs done.
        # Thus done remains closed under dependencies. No cyclic quotient can
        # execute, and every topological order of any valid cover is visited.
        ready = all_steps
        for bit, yes, no in checks:
            ready &= yes if done & bit else no
        best = count = 0
        first = None
        while ready:
            flag = ready & -ready
            ready ^= flag
            index = flag.bit_length() - 1
            suffix, ways, _ = solve(done | members[index])
            if not ways:
                continue
            total = steps[index][2] + suffix
            # First steps distinguish disjoint sets of ordered schedules.
            # Equal totals add their suffix counts, keeping the first witness.
            if first is None or total < best:
                best, count, first = total, ways, index
            elif total == best:
                count += ways
        return best, count, first

    cost, count, _ = solve(0)
    if not count:
        solve.cache_clear()
        raise ValueError("no executable cover with the available costs")
    order = []
    done = 0
    while done != complete:
        _, _, index = solve(done)
        order.append(steps[index][0])
        done |= members[index]
    solve.cache_clear()
    return {"steps": order, "cost": cost, "count": count}
