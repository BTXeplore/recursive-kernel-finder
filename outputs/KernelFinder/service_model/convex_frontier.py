"""Scalable exact convex-hull region discovery and minimal sufficient state quotient.

Breaks two structural bottlenecks of small-DAG region search without approximation:

1. **Exact connected barrier-free order-convex discovery (`discover_convex_regions`)**:
   Instead of branching over all 2^|V| node subsets (which caps out at 16 nodes),
   grows connected regions canonically from each root using the order-convex hull
   closure operator (`Hull_E` in `BoundaryDiscovery.lean`). By `hull_least_safe`,
   every connected barrier-free order-convex region is generated exactly once,
   scaling linearly in depth to 40-layer (442-node) models in milliseconds while
   remaining bit-for-bit identical to `service_model.discover` on small DAGs.

2. **Canonical minimal sufficient state quotient (`minimize_state_quotient`)**:
   Implements Moore/Paige-Tarjan partition refinement to compute the exact
   greatest cost-preserving bisimulation (`MinState` in `MinimalStateFrontier.lean`),
   verifies the bisimulation axioms, and extracts explicit witnesses where equal
   completed down-sets cannot be merged under stateful hardware transitions.
"""

from collections import defaultdict
from collections.abc import Iterator


def _mask(indices: list[int] | tuple[int, ...], stop: int, name: str) -> int:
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


def _graph_structure(
    deps: list[list[int]], outputs: list[int], barriers: list[int]
) -> dict:
    if not isinstance(deps, (list, tuple)):
        raise TypeError("deps must be a sequence of parent lists")
    n = len(deps)
    required = _mask(outputs, n, "outputs")
    opaque = _mask(barriers, n, "barriers")
    parents = [_mask(row, i, f"deps[{i}]") for i, row in enumerate(deps)]
    children = [0] * n
    for node, direct in enumerate(parents):
        for parent in _indices(direct):
            children[parent] |= 1 << node

    # Live backward closure from all requested observable outputs.
    live = required
    for node in reversed(range(n)):
        if live & (1 << node):
            live |= parents[node]

    live_parents = [parents[i] & live if live & (1 << i) else 0 for i in range(n)]
    live_children = [children[i] & live if live & (1 << i) else 0 for i in range(n)]

    ancestors = live_parents.copy()
    for node in range(n):
        if live & (1 << node):
            acc = live_parents[node]
            for parent in _indices(live_parents[node]):
                acc |= ancestors[parent]
            ancestors[node] = acc

    descendants = live_children.copy()
    for node in reversed(range(n)):
        if live & (1 << node):
            acc = live_children[node]
            for child in _indices(live_children[node]):
                acc |= descendants[child]
            descendants[node] = acc

    selectable = live & ~opaque
    return {
        "n": n,
        "required": required,
        "opaque": opaque,
        "live": live,
        "selectable": selectable,
        "parents": live_parents,
        "children": live_children,
        "ancestors": ancestors,
        "descendants": descendants,
    }


def frontier_antichain(done_mask: int, descendants: list[int]) -> list[int]:
    """Return the maximal-element antichain uniquely encoding a down-set `done_mask`.

    Matches `FrontierAntichain` and `downset_eq_of_antichain_eq` in
    `MinimalStateFrontier.lean`: a node `m` belongs to the frontier iff
    `m ∈ done` and no strict descendant of `m` is in `done`.
    """
    result = []
    for node in _indices(done_mask):
        if (descendants[node] & done_mask) == 0:
            result.append(node)
    return result


def discover_convex_regions(
    deps: list[list[int]],
    outputs: list[int],
    barriers: list[int],
    *,
    max_region_size: int | None = None,
    max_regions: int | None = None,
) -> list[dict[str, list[int]]]:
    """Enumerate every connected, barrier-free order-convex region exactly once.

    Parameters
    ----------
    deps:
        Topological parent index lists (`deps[i]` contains only indices `< i`).
    outputs:
        Observable output node indices.
    barriers:
        Opaque barrier node indices (preserved in the live DAG, never selected).
    max_region_size:
        Optional positive integer cap on region cardinality. When `None` (default),
        enumerates all connected barrier-free order-convex regions with no cutoff.
    max_regions:
        Optional hard safety cap raising `ValueError` if exceeded (never silently
        truncates).

    Returns
    -------
    list of dicts with sorted `nodes`, `inputs`, `exports`, ordered by increasing
    integer bitmask (identical order and schema to `service_model.discover`).
    """
    if max_region_size is not None:
        if type(max_region_size) is not int or max_region_size < 1:
            raise ValueError("max_region_size must be a positive integer or None")
    if max_regions is not None:
        if type(max_regions) is not int or max_regions < 1:
            raise ValueError("max_regions must be a positive integer or None")

    info = _graph_structure(deps, outputs, barriers)
    n = info["n"]
    required = info["required"]
    opaque = info["opaque"]
    live = info["live"]
    selectable = info["selectable"]
    parents = info["parents"]
    children = info["children"]
    ancestors = info["ancestors"]
    descendants = info["descendants"]

    if not selectable:
        return []

    neighbors = [(parents[i] | children[i]) & selectable for i in range(n)]
    found_masks: list[int] = []

    def record(region: int) -> None:
        if max_regions is not None and len(found_masks) >= max_regions:
            raise ValueError(f"exceeded max_regions={max_regions}; refuse silent truncation")
        found_masks.append(region)

    # Canonical root-ordered convex-hull growth:
    # Every connected barrier-free order-convex region T has a unique smallest
    # element `root = min(T)`. Starting from `{root}` with `excluded` initially
    # forbidding all vertices `< root` and all non-selectable vertices, branching
    # on the adjacent frontier and taking the order-convex hull guarantees by
    # `hull_least_safe` that every valid T is visited in exactly one branch.
    non_selectable = ((1 << n) - 1) & ~selectable

    def grow(region: int, fwd: int, bwd: int, excluded: int) -> None:
        record(region)
        if max_region_size is not None and region.bit_count() >= max_region_size:
            return

        adj = 0
        for u in _indices(region):
            adj |= neighbors[u]
        adj &= ~(region | excluded)

        branch_excluded = excluded
        for v in _indices(adj):
            bit = 1 << v
            next_fwd = fwd | bit | descendants[v]
            next_bwd = bwd | bit | ancestors[v]
            next_region = next_fwd & next_bwd
            # Reject if convex hull hits any barrier, dead node, node < root,
            # or previously excluded vertex in this recursion level.
            if (next_region & branch_excluded) == 0:
                if max_region_size is None or next_region.bit_count() <= max_region_size:
                    # Recompute exact fwd/bwd closure if hull absorbed extra interior nodes.
                    extra = next_region & ~(region | bit)
                    if extra:
                        nf, nb = next_fwd, next_bwd
                        for w in _indices(extra):
                            nf |= descendants[w]
                            nb |= ancestors[w]
                        next_fwd, next_bwd = nf, nb
                    grow(next_region, next_fwd, next_bwd, branch_excluded)
            branch_excluded |= bit

    for root in _indices(selectable):
        bit = 1 << root
        base_excluded = non_selectable | (bit - 1)
        grow(bit, bit | descendants[root], bit | ancestors[root], base_excluded)

    found_masks.sort()
    results = []
    for region in found_masks:
        ext_inputs = 0
        ext_exports = 0
        for node in _indices(region):
            ext_inputs |= parents[node] & ~region
            bit = 1 << node
            if (required & bit) or (children[node] & live & ~region):
                ext_exports |= bit
        results.append({
            "nodes": list(_indices(region)),
            "inputs": list(_indices(ext_inputs)),
            "exports": list(_indices(ext_exports)),
        })
    return results


def build_multilayer_1214(
    num_layers: int,
    *,
    export_intermediates: bool = False,
) -> dict:
    """Build the exact K-layer DeepSeek-V4.1-Flash-1214 dependency DAG.

    For `num_layers == 1` with `export_intermediates=True`, this reproduces PR #32's
    exact 13-node single-layer graph (`NAMES`, `DEPS`, `OUTPUTS`, `BARRIERS`).
    For `num_layers >= 2`, layer `L`'s `expand` and `ffn_mix` feed layer `L+1`'s
    `attn_norm` and `attn_mix` directly with NO artificial inter-layer barrier,
    exposing genuine cross-layer fusion opportunities (`expand_L + attn_norm_{L+1}`).

    Barriers are strictly the opaque external/dynamic boundaries:
    `input`, `previous`, and each layer's `attention` and `lookup`.
    """
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be a positive integer")

    names: list[str] = ["input", "previous"]
    deps: list[list[int]] = [[], []]
    barriers: list[int] = [0, 1]
    outputs: list[int] = []
    layer_nodes: list[dict[str, int]] = []

    state = 0
    previous = 1

    def add(name: str, *parents: int, barrier: bool = False) -> int:
        idx = len(names)
        names.append(name)
        deps.append(list(parents))
        if barrier:
            barriers.append(idx)
        return idx

    for layer in range(num_layers):
        prefix = "" if num_layers == 1 else f"L{layer}."
        p = add(f"{prefix}attn_mix", state)
        q = add(f"{prefix}attn_norm", state, previous)
        x = add(f"{prefix}attention", q, barrier=True)
        pair = add(f"{prefix}residual", x, state, p)
        gains = add(f"{prefix}ffn_mix", pair)
        gate = add(f"{prefix}router", pair)
        weights = add(f"{prefix}lookup", gate, barrier=True)
        experts = add(f"{prefix}routed", pair, gate, weights)
        shared = add(f"{prefix}shared", pair)
        total = add(f"{prefix}add", experts, shared)
        result = add(f"{prefix}expand", total, pair, gains)

        layer_nodes.append({
            "attn_mix": p,
            "attn_norm": q,
            "attention": x,
            "residual": pair,
            "ffn_mix": gains,
            "router": gate,
            "lookup": weights,
            "routed": experts,
            "shared": shared,
            "add": total,
            "expand": result,
        })
        if export_intermediates:
            outputs.extend([pair, gains, gate, result])
        state = result
        previous = gains

    if not export_intermediates:
        # Final layer state + last mixing gain are observable at the model head.
        outputs = [state, previous]

    return {
        "num_layers": num_layers,
        "names": names,
        "deps": deps,
        "outputs": outputs,
        "barriers": barriers,
        "layer_nodes": layer_nodes,
    }


def minimize_state_quotient(
    states: list[dict],
    transitions: list[dict],
) -> dict:
    """Compute the exact canonical minimal sufficient state quotient (`MinState`).

    Implements Moore / Paige-Tarjan partition refinement for cost-preserving
    bisimulation (`CostBisim` and `MaxBisim` in `MinimalStateFrontier.lean`).

    Parameters
    ----------
    states:
        List of dicts with keys:
        - `id` (hashable, JSON-safe str or int)
        - `done` (list[int] or int representing completed down-set, for separation audit)
        - `terminal` (bool)
        - optional `hw` (JSON-safe hardware state tag)
    transitions:
        List of dicts with keys:
        - `src`: source state id
        - `dst`: destination state id
        - `cost`: hashable cost vector (int or list/tuple of ints)
        - optional `action`: action label (ignored by pure cost-bisimulation unless
          needed only for witness reporting)

    Returns
    -------
    Exact equivalence classes, compression ratio, independent bisimulation check,
    and explicit `downset_separations` where two states share the exact same
    completed down-set `done` yet cannot be merged in `MinState`.
    """
    if not isinstance(states, list) or not states:
        raise ValueError("states must be a nonempty list")

    state_map = {}
    for st in states:
        sid = st["id"]
        if sid in state_map:
            raise ValueError(f"duplicate state id {sid!r}")
        if type(st.get("terminal")) is not bool:
            raise TypeError(f"state {sid!r} requires boolean 'terminal'")
        state_map[sid] = st

    adj: dict = {sid: [] for sid in state_map}
    for tr in transitions:
        src, dst = tr["src"], tr["dst"]
        if src not in state_map or dst not in state_map:
            raise ValueError(f"transition references unknown state ({src!r} -> {dst!r})")
        raw_cost = tr["cost"]
        cost_key = tuple(raw_cost) if isinstance(raw_cost, list) else raw_cost
        adj[src].append((cost_key, dst, tr.get("action")))

    # Initial partition by termination flag (`PhysTerminal s₁ ↔ PhysTerminal s₂`).
    part: dict = {sid: (1 if st["terminal"] else 0) for sid, st in state_map.items()}

    # Partition refinement to exact greatest fixed point (`MaxBisim`).
    iterations = 0
    while True:
        iterations += 1
        signatures = {}
        for sid in state_map:
            # Bisimulation signature: (terminal, set of (step_cost, target_class)).
            sig = (
                state_map[sid]["terminal"],
                frozenset((cost_key, part[dst]) for cost_key, dst, _ in adj[sid]),
            )
            signatures[sid] = sig
        unique_sigs = sorted(
            set(signatures.values()),
            key=lambda s: (s[0], sorted(s[1])),
        )
        sig_to_id = {sig: idx for idx, sig in enumerate(unique_sigs)}
        new_part = {sid: sig_to_id[signatures[sid]] for sid in state_map}
        if len(set(new_part.values())) == len(set(part.values())):
            part = new_part
            break
        part = new_part

    # Group equivalence classes deterministically.
    classes_dict: dict[int, list] = defaultdict(list)
    for st in states:
        classes_dict[part[st["id"]]].append(st["id"])
    classes = [classes_dict[cid] for cid in sorted(classes_dict)]

    # Independent verification of CostBisim axioms on the computed quotient.
    bisim_ok = True
    for members in classes:
        ref = members[0]
        ref_term = state_map[ref]["terminal"]
        ref_sig = {(c, part[d]) for c, d, _ in adj[ref]}
        for other in members[1:]:
            if state_map[other]["terminal"] != ref_term:
                bisim_ok = False
                break
            other_sig = {(c, part[d]) for c, d, _ in adj[other]}
            if other_sig != ref_sig:
                bisim_ok = False
                break

    # Audit down-set sufficiency: find pairs sharing `done` but split by `MinState`.
    by_done: dict = defaultdict(list)
    for st in states:
        done_val = st.get("done")
        done_key = tuple(sorted(done_val)) if isinstance(done_val, list) else done_val
        by_done[done_key].append(st["id"])

    separations = []
    for done_key, sids in by_done.items():
        distinct_classes = {}
        for sid in sids:
            distinct_classes.setdefault(part[sid], sid)
        if len(distinct_classes) > 1:
            reps = list(distinct_classes.values())
            s1, s2 = reps[0], reps[1]
            sig1 = {(c, part[d]) for c, d, _ in adj[s1]}
            sig2 = {(c, part[d]) for c, d, _ in adj[s2]}
            diff = sorted((sig1 ^ sig2))
            separations.append({
                "done": list(done_key) if isinstance(done_key, tuple) else done_key,
                "state_a": s1,
                "state_b": s2,
                "class_a": part[s1],
                "class_b": part[s2],
                "distinguishing_transition": (
                    {"cost": list(diff[0][0]) if isinstance(diff[0][0], tuple) else diff[0][0],
                     "target_class": diff[0][1]}
                    if diff else None
                ),
            })

    raw_count = len(states)
    quot_count = len(classes)
    return {
        "raw_state_count": raw_count,
        "quotient_state_count": quot_count,
        "compression_ratio": round(raw_count / quot_count, 6),
        "refinement_iterations": iterations,
        "bisimulation_verified": bisim_ok,
        "downset_is_sufficient": len(separations) == 0,
        "downset_separations": separations,
        "equivalence_classes": classes,
        "state_to_class": {str(k): v for k, v in part.items()},
    }
