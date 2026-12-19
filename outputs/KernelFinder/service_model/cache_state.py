"""What must a two-slot cache remember about the five archived routes per layer?"""
from itertools import permutations
import json
from math import comb, perm
from pathlib import Path

from .graph import check, natural
from .sufficient import analyze
from .transcript import identity_digest


def lru_key(cache, readers, capacity):
    """Exact initial-state statistic for hit/miss words on a fixed alphabet.

    Both sequences contain distinct hashable keys. The most recent key is
    first. Each access promotes its key and a miss inserts it (evict LRU).
    Record keys guaranteed to hit on their first use as an unordered set.
    For every other present reader also retain the initial zero-based rank.
    """
    natural(capacity, 1)
    live = frozenset(readers)
    check(len(readers) == len(live) and len(cache) == len(set(cache)) <= capacity,
          "duplicate key or overfull cache")
    stable, vulnerable = set(), []
    inactive = 0
    for pos, key in enumerate(cache):
        if key not in live:
            inactive += 1
        elif inactive + len(live) <= capacity:
            # Even moving every possible rival ahead leaves room for this key.
            stable.add(key)
        else:
            vulnerable.append((key, pos))
    return frozenset(stable), tuple(vulnerable)


def lru_count(total, readers, capacity):
    """Exact number of hit/miss classes, all orders of length 0 through C.

    Among N possible keys, k are legal future requests. Put s guaranteed
    keys first in any order. The t vulnerable keys must come after at least
    q inactive keys. Their ranks must fit in C slots using at most N-k
    inactive keys. Every such placement is realized by filling the gaps.
    """
    natural(total)
    natural(readers, 0, total)
    natural(capacity, 1)
    k = readers
    if capacity >= total:
        return 1 << k
    q = max(0, capacity-k+1)
    count = 0
    for s in range(1+min(k, capacity) if q else 1):
        for t in range(1+min(k-s, capacity-s)):
            slots = max(0, min(capacity-s, t+total-k)-q)
            count += comb(k, s)*perm(k-s, t)*comb(slots, t)
    return count


def _machine(keys, readers, capacity, frozen):
    # Enumerate all initial orders, including underfilled caches. In a frozen
    # cache the only legal action is a hit and the cache never changes.
    states = [s for length in range(capacity+1) for s in permutations(keys, length)]
    index = {s: i for i, s in enumerate(states)}
    rows = []
    for cache in states:
        row = {}
        for i, key in enumerate(readers):
            if frozen:
                if key in cache:
                    row[f"r{i}"] = [index[cache], 0]
            else:
                after = (key,) + tuple(k for k in cache if k != key)[:capacity-1]
                row[f"r{i}"] = [index[after], int(key not in cache)]
        rows.append(row)
    return states, rows


def _number(labels):
    table = {}
    return [table.setdefault(x, len(table)) for x in labels]


def study(keys, readers, capacity=2):
    """Small finite control. Compare general refinement with two analytic keys."""
    natural(capacity, 1, 4)
    check(1 <= len(keys) <= 5 and len(keys) == len(set(keys)), "expected 1..5 unique keys")
    check(len(set(readers)) == len(readers) and set(readers) <= set(keys), "invalid future keys")
    states, lru = _machine(keys, readers, capacity, False)
    _, frozen = _machine(keys, readers, capacity, True)
    obs = [0]*len(states)
    membership = _number(frozenset(s).intersection(readers) for s in states)
    fixed = analyze(obs, frozen, [0]*len(states))["semantic"]
    movable = analyze(obs, lru, membership)
    price = movable["decision"]
    check(fixed["class_ids"] == membership, "frozen membership mismatch")
    check(price["class_ids"] == _number(lru_key(s, readers, capacity) for s in states),
          "LRU formula disagrees with refinement")
    check(price["class_count"] == lru_count(len(keys), len(readers), capacity),
          "LRU combinatorial count mismatch")
    witness = price["counterexample"]
    if witness:
        witness = dict(witness, left_cache=list(states[witness["left"]]),
                       right_cache=list(states[witness["right"]]))
    return dict(histories=len(states), frozen_classes=fixed["class_count"],
                lru_semantic=movable["semantic"]["class_count"],
                lru_priced=price["class_count"], lru_depths=price["counts_by_depth"],
                membership_failure=witness)


def replay():
    """Use actual ordered expert keys, not unrecorded device times or cache states."""
    base = Path(__file__).parent
    signature = json.loads((base/"joint1214.json").read_bytes())["events"][1]["reference"]
    trace = json.loads((base/"traces1214.json").read_bytes())[signature]
    check(identity_digest(trace) == signature and len(trace["details"]) == 5, "unexpected 1214 trace")
    layers = [[tuple(step[i][0]) for step in trace["details"]] for i in range(40)]
    check(all(len(set(row)) == 5 for row in layers), "expected five distinct routes per layer")
    # Layers are independent, isomorphic by key renaming. The first k routes
    # define the allowed future alphabet, not a forecast of the next prompt.
    table = []
    for k in range(1, 6):
        runs = [study(row, row[:k]) for row in layers]
        counts = [{a: b for a, b in r.items() if a != "membership_failure"} for r in runs]
        check(all(c == counts[0] for c in counts), "inconsistent renaming")
        table.append(dict(readers=k, **counts[0]))
    return dict(trace=signature, layers=40, capacity=2, classes_per_layer=table,
                first_layer_routes=layers[0], example=runs[0]["membership_failure"],
                scope="archived keys; hypothetical initial contents, frozen legality or LRU miss units",
                can_dispatch=False, can_prune=False, authorizes_speed_claim=False)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))

