"""Exact Top-1 summaries for two different sharding contracts.

Rows append disjoint, fully scored IDs. Features add one nonnegative integer
per existing ID. In both cases smaller IDs win ties, and every future vector
in [0, B]^n is legal. The consumer observes the winning ID, optionally its
score. These finite comparisons make no floating point or timing claim.
"""

from itertools import product

from ascend.p03.forecast.model import LIMITS
from .graph import check
from .sufficient import analyze


def _winner(x):
    return max(range(len(x)), key=x.__getitem__)


def thresholds(scores, bound):
    """Coarsest ID-only summary for a feature shard, with ties by ascending ID.

    Entry i is the first increment that makes i win when only i is raised.
    B+1 means impossible, even if other IDs receive nothing. The unique zero
    identifies the current winner w. Every possible winner's gap below the
    maximum is recovered by subtracting [i > w] from its entry. Conversely,
    two distinct profiles are separated by raising a differing coordinate to
    the smaller threshold. Thus zero and the n*B single-coordinate probes
    distinguish exactly what all (B+1)^n completions distinguish.

    A score reader also needs the current maximum (take the all-zero future).
    For scores in [0,L]^n, L>B, there are n*(B+1)^(n-1) ID profiles: set
    the peak to L and each nonwinner threshold is freely chosen in [1,B+1].
    With scores observed, peaks <= B recover the full input, while each
    higher peak allows all profiles, giving (B+1)^n + (L-B)*n*(B+1)^(n-1).
    """
    check(type(bound) is int and bound >= 0, "nonnegative integer bound")
    check(type(scores) in (list, tuple) and scores and
          all(type(x) is int and x >= 0 for x in scores), "nonnegative integer scores")
    w = _winner(scores)
    return tuple(min(bound+1, scores[w]-x+(i > w)) for i, x in enumerate(scores))


def decode(profile, future, bound):
    """Recover the winning ID and gain over the original peak from thresholds."""
    check(type(bound) is int and bound >= 0, "nonnegative integer bound")
    check(type(profile) in (list, tuple) and profile.count(0) == 1 and
          all(type(t) is int and 0 <= t <= bound+1 for t in profile), "invalid thresholds")
    check(type(future) in (list, tuple) and len(future) == len(profile) and
          all(type(x) is int and 0 <= x <= bound for x in future), "invalid future")
    w = profile.index(0)
    gain, neg_id = max((future[i]-t+(i > w), -i) for i, t in enumerate(profile) if t <= bound)
    return -neg_id, gain


def advance(profile, piece, bound, piece_bound):
    """Consume one feature shard, returning the next profile and peak gain.

    B is the sum of the remaining per-shard bounds, including this one.
    Each shard allows every vector in its integer box, so every vector up
    to B is reachable by distributing each coordinate across the shards.
    Hence the single-addition minimality argument applies at every step.
    An old impossible winner stays impossible. For other IDs, update the
    gap by the change in peak minus the local increment, then retie.
    """
    v, gain = decode(profile, piece, bound)
    check(type(piece_bound) is int and max(piece) <= piece_bound <= bound, "invalid shard bound")
    w = profile.index(0)
    cap = bound-piece_bound+1
    updated = tuple(cap if t > bound else min(cap, gain+t-(i > w)-piece[i]+(i > v))
                    for i, t in enumerate(profile))
    return updated, gain


def _read(x, z, features, score):
    values = tuple(a+b for a, b in zip(x, z, strict=True)) if features else x+z
    i = _winner(values)
    return (i, values[i]) if score else (i,)


def _labels(keys):
    ids = {}
    return [ids.setdefault(k, len(ids)) for k in keys]


def _machine(xs, actions, features, score):
    # Histories have a pending observation. Each action ends at one observed
    # output. Keep terminals separate when testing local (winner, peak).
    terminals = {}
    edges = []
    for x in xs:
        row = {}
        for name, z in actions.items():
            output = _read(x, z, features, score)
            row[name] = [len(xs)+terminals.setdefault(output, len(terminals)), 0]
        edges.append(row)
    labels = _labels((_winner(x), max(x)) for x in xs)
    terminal_ids = list(range(1, len(terminals)+1))
    return analyze([0]*len(xs)+terminal_ids, edges+[{} for _ in terminals],
                   labels+[len(xs)+t for t in terminal_ids])["semantic"]


def _probe_lower_bound(width, bound, actions, score):
    """Disjoint separating sets for fixed, nonadaptive feature probes.

    Assume n >= 2, L > B >= 1. Given z, let j be its best rival to i.
    D_i = z_i-z_j-[j<i] is nonnegative only for z's winner. Its maximum
    is B-[i>0]. Lowering coordinate i of a flat history by d vs d+1
    changes the final ID exactly when D_i=d. These sets are disjoint.
    For a score reader keep only maximal d, so i cannot win in both
    histories and the score cannot distinguish them anywhere else.
    """
    used = set()
    count = 0
    for i in range(width):
        high = bound-(i > 0)
        for d in range(high if score else 0, high+1):
            x = tuple(bound+1-d*(j == i) for j in range(width))
            y = tuple(a-(j == i) for j, a in enumerate(x))
            separates = {name for name, z in actions.items()
                         if _read(x, z, True, score) != _read(y, z, True, score)}
            check(separates and used.isdisjoint(separates), "invalid probe lower bound")
            used.update(separates)
            count += 1
    return count


def _case(xs, actions, probes, bound, features, score):
    full = _machine(xs, actions, features, score)
    small = _machine(xs, probes, features, score)
    # For complete rows all appended IDs lose ties. For an ID-only reader,
    # all peaks >= B force the local winner. Smaller peaks can be separated
    # by appending a score one higher than the smaller peak.
    keys = []
    for x in xs:
        key = thresholds(x, bound) if features else (_winner(x), min(max(x), bound))
        keys.append(key+(max(x),) if score else key)
    ids = _labels(full["class_ids"][:len(xs)])
    check(ids == _labels(small["class_ids"][:len(xs)]) == _labels(keys), "Top-1 partition mismatch")
    collision = None
    witness = full["counterexample"]
    if witness is not None:
        x, y = xs[witness["left"]], xs[witness["right"]]
        action, = witness["actions"]
        z = actions[action]
        a, b = (_read(v, z, features, score) for v in (x, y))
        check((_winner(x), max(x)) == (_winner(y), max(y)) and a != b, "invalid Top-1 collision")
        collision = dict(left=list(x), right=list(y), future=list(z), outputs=[list(a), list(b)])
    # A split-only repair still has to remember the old peak. Comparing its
    # size with the unconstrained minimum exposes the cost of that commitment.
    repair = _labels(full["repair_ids"][:len(xs)])
    check(repair == _labels((key, max(x)) for key, x in zip(keys, xs, strict=True)),
          "local winner repair mismatch")
    count = len(set(ids))
    result = dict(classes=count, bits=(count-1).bit_length(), repair_classes=len(set(repair)),
                  local_counterexample=collision)
    if features:
        # With scores, B*e_i exposes x_i for each possible winner i.
        # The largest returned score minus B recovers the original peak.
        if score:
            probes = {name: z for name, z in probes.items() if max(z) == bound}
            peaks = _machine(xs, probes, features, score)
            check(ids == _labels(peaks["class_ids"][:len(xs)]), "peak probes insufficient")
        lower = _probe_lower_bound(len(xs[0]), bound, actions, score)
        check(lower == len(probes), "probe bounds did not meet")
        result["minimum_probes"] = lower
    return result


def replay():
    """Compare the full future language, a probe basis and closed-form keys."""
    width, high, bound = 3, 4, 2
    xs = list(product(range(high+1), repeat=width))
    actions = {f"z{i}": z for i, z in enumerate(product(range(bound+1), repeat=width))}
    probes = {name: z for name, z in actions.items() if sum(t > 0 for t in z) <= 1}
    result = dict(width=width, score_max=high, future_max=bound, histories=len(xs),
                  futures=len(actions), probes=len(probes), **LIMITS)
    for mode in ("rows", "features"):
        result[mode] = {reader: _case(xs, actions, probes, bound, mode == "features", reader == "id_score")
                        for reader in ("id", "id_score")}
    return result
