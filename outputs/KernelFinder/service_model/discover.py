"""Exhaustive region discovery on a pure, topologically ordered operation DAG."""

from collections.abc import Iterator


_MAX_SELECTABLE = 16


def _mask(indices: list[int], stop: int, name: str) -> int:
    if not isinstance(indices, (list, tuple)):
        raise TypeError(f"{name} must be a sequence of node indices")
    bits = 0
    for index in indices:
        if type(index) is not int:
            raise TypeError(f"{name} must contain integer node indices")
        if not 0 <= index < stop:
            raise ValueError(f"{name} index {index} must be in [0, {stop})")
        bits |= 1 << index
    return bits


def _indices(bits: int) -> Iterator[int]:
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


def _connected(region: int, neighbors: list[int]) -> bool:
    pending = region & -region
    seen = pending
    while pending:
        bit = pending & -pending
        pending ^= bit
        new = neighbors[bit.bit_length() - 1] & region & ~seen
        pending |= new
        seen |= new
    return seen == region


def discover(
    deps: list[list[int]], outputs: list[int], barriers: list[int]
) -> list[dict[str, list[int]]]:
    """Find every connected, order-convex region needed to compute the outputs.

    Each deps[i] lists the direct parents of operation i, all with indices < i.
    Roots have no parents and may be selected. Opaque barriers stay in the live
    graph but cannot be selected. Repeated indices denote the same dependency.

    Each result lists the selected nodes, their external direct inputs and the
    selected values to export (observables or values used by other live nodes).
    All lists are ascending. Regions are ordered by increasing integer mask,
    with bit i representing node i. No outputs means no live regions.

    Raises TypeError for invalid index types (including bool), ValueError for
    invalid references or more than 16 live, non-barrier nodes. The search is
    exponential and never silently truncates its results.
    """
    if not isinstance(deps, (list, tuple)):
        raise TypeError("deps must be a sequence of parent lists")
    n = len(deps)
    required = _mask(outputs, n, "outputs")
    opaque = _mask(barriers, n, "barriers")
    parents = [_mask(row, i, f"deps[{i}]") for i, row in enumerate(deps)]
    children = [0] * n
    ancestors = parents.copy()
    for node, direct in enumerate(parents):
        for parent in _indices(direct):
            children[parent] |= 1 << node
            ancestors[node] |= ancestors[parent]

    # Walk backwards through all live consumers, including opaque operations.
    live = required
    for node in reversed(range(n)):
        if live & (1 << node):
            live |= parents[node]
    selectable = live & ~opaque
    if selectable.bit_count() > _MAX_SELECTABLE:
        raise ValueError(f"at most {_MAX_SELECTABLE} live non-barrier nodes supported")
    neighbors = [p | c for p, c in zip(parents, children)]
    results = []

    def visit(remaining: int, region: int, inputs: int, exports: int) -> None:
        if not remaining:
            if region and _connected(region, neighbors):
                results.append({
                    "nodes": list(_indices(region)),
                    "inputs": list(_indices(inputs)),
                    "exports": list(_indices(exports)),
                })
            return

        # Deciding each node once, highest index first, enumerates every
        # subset exactly once. Lower ancestors can still join separate parts,
        # so connectivity is checked only after every decision.
        node = remaining.bit_length() - 1
        bit = 1 << node
        remaining ^= bit
        visit(remaining, region, inputs, exports)

        # A contraction cycle exists exactly when a selected node reaches an
        # external direct input of the region. A new path of this form can
        # only start at the new node, since all its own inputs are earlier.
        # Any reachable input is later and has already been excluded forever.
        # Thus rejecting this branch cannot discard a convex completion.
        if any(ancestors[i] & bit for i in _indices(inputs)):
            return
        # All consumers of this node have already been decided too.
        if required & bit or children[node] & live & ~region:
            exports |= bit
        visit(remaining, region | bit, (inputs & ~bit) | parents[node], exports)

    visit(selectable, 0, 0, 0)
    return results
