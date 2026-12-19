"""Coarsest exact summaries of finite deterministic continuation models.

A state exposes an integer observation. An action either refuses (and stops)
or incurs an integer cost and moves to another state. We preserve *all* finite
action words, including the empty word. No reachability or sampling assumption.
"""
from .graph import check, natural, symbol


def _validate(observations, transitions, summary):
    check(type(observations) is list and 1 <= len(observations) <= 256, "expected 1..256 states")
    n = len(observations)
    for labels in [observations] + ([] if summary is None else [summary]):
        check(type(labels) is list and len(labels) == n, "one label per state")
        for value in labels:
            natural(value)
    check(type(transitions) is list and len(transitions) == n, "one action table per state")
    actions = set()
    size = 0
    for row in transitions:
        check(type(row) is dict and len(row) <= 128, "expected a state action table")
        size += len(row)
        check(size <= 16384, "too many transitions")
        for action, edge in row.items():
            actions.add(symbol(action))
            check(len(actions) <= 128, "too many distinct actions")
            check(type(edge) is list and len(edge) == 2, "expected [next_state, cost]")
            natural(edge[0], 0, n-1)
            natural(edge[1])


def _ids(signatures):
    """Number classes by first occurrence, independent of hash iteration order."""
    seen = {}
    return [seen.setdefault(key, len(seen)) for key in signatures]


def _layers(seed, edges):
    # At depth d, two states agree iff all words of length <= d agree.
    layers = [_ids(seed)]
    while True:
        old = layers[-1]
        new = _ids((old[i], tuple((a, c, old[j]) for a, j, c in row))
                   for i, row in enumerate(edges))
        if old == new:
            return layers
        layers.append(new)


def _collision(summary, layers):
    # The first split within any proposed class gives a globally shortest test.
    for depth, labels in enumerate(layers):
        seen = {}
        for right, group in enumerate(summary):
            left = seen.setdefault(group, right)
            if labels[left] != labels[right]:
                return left, right, depth
    return None


def _explain(observations, transitions, priced, layers, pair):
    left, right, depth = pair
    i, j = left, right
    actions = []
    while depth:
        a, b = transitions[i], transitions[j]
        for name in sorted(a.keys() | b.keys()):
            if name not in a or name not in b:
                return dict(left=left, right=right, actions=actions+[name], reason="availability",
                            values=[name in a, name in b])
            x, c = a[name]
            y, d = b[name]
            if priced and c != d:
                return dict(left=left, right=right, actions=actions+[name], reason="cost", values=[c, d])
            if layers[depth-1][x] != layers[depth-1][y]:
                i, j = x, y
                actions.append(name)
                depth -= 1
                break
        else:
            raise AssertionError("split without a distinguishing transition")
    return dict(left=left, right=right, actions=actions, reason="observation",
                values=[observations[i], observations[j]])


def _solve(observations, transitions, summary, priced):
    edges = [[(a, j, c if priced else 0) for a, (j, c) in sorted(row.items())]
             for row in transitions]
    layers = _layers(observations, edges)
    labels = layers[-1]
    count = max(labels)+1
    result = dict(class_ids=labels, class_count=count, fixed_bits=(count-1).bit_length(),
                  counts_by_depth=[max(level)+1 for level in layers],
                  sufficient=None, updateable=None, counterexample=None, repair_ids=None,
                  update_conflict=None)
    if summary is not None:
        pair = _collision(summary, layers)
        # The smallest split-only, recursively updateable repair. An overly
        # detailed summary may predict every trace but fail its own update.
        repair = _layers(zip(observations, summary), edges)[-1]
        result.update(sufficient=pair is None, updateable=repair == _ids(summary), repair_ids=repair)
        if pair is not None:
            result["counterexample"] = _explain(observations, transitions, priced, layers, pair)
        elif not result["updateable"]:
            # Prediction succeeds. Show a one-step disagreement of the proposed
            # successor labels, not a spurious difference in external behavior.
            seen = {}
            for i, row in enumerate(edges):
                j = seen.setdefault(summary[i], i)
                for a, target, _ in row:
                    other = transitions[j][a][0]
                    if summary[target] != summary[other]:
                        result["update_conflict"] = dict(left=j, right=i, action=a,
                                                         next_labels=[summary[other], summary[target]])
                        return result
    return result


def analyze(observations: list[int], transitions: list[dict[str, list[int]]],
            summary: list[int] | None = None) -> dict:
    """Minimize the declared machine, optionally checking a proposed label per state.

    Row i maps each enabled action name to [next_state, nonnegative_cost].
    Both reports observe refusal and state labels. Only decision observes costs.
    The candidate does not constrain class_ids. repair_ids also preserves every
    proposed distinction. See SUFFICIENT.md for limits and interpretation.
    """
    _validate(observations, transitions, summary)
    return dict(semantic=_solve(observations, transitions, summary, False),
                decision=_solve(observations, transitions, summary, True),
                can_dispatch=False, can_prune=False, authorizes_speed_claim=False)

