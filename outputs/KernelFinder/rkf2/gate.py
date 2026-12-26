"""Optimal sequential paid calibration for a finite empirical distribution.

A row describes one latent scenario. All gains and fees are integer nanoseconds.
The pending workload is never used as free calibration. A query has a separate
fee and generates a signal. A new decision may depend only on signals received.
"""
from collections import defaultdict
from fractions import Fraction

_PRIORITY = {"stay": 0, "switch": 1, "probe": 2}


def _hull(lines):
    """Upper envelope for integer horizons. Prefer stopping when values tie."""
    best = {}
    for m, b, a in lines:
        old = best.get(m)
        if old is None or (b, -_PRIORITY[a]) > (old[0], -_PRIORITY[old[1]]):
            best[m] = (b, a)
    hull = []
    for m, (b, a) in sorted(best.items()):
        start = 0
        while hull:
            s, q, c, act = hull[-1]
            # First nonnegative integer where the new line strictly wins,
            # except when its action has better tie priority.
            strict = int(_PRIORITY[a] >= _PRIORITY[act])
            start = max(0, -((b-c-strict)//(m-q)))
            if start > s:
                break
            hull.pop()
        hull.append([start if hull else 0, m, b, a])
    return hull


def _at(lines, n):
    lo, hi = 0, len(lines)
    while hi-lo > 1:
        mid = (hi+lo)//2
        if lines[mid][0] <= n:
            lo = mid
        else:
            hi = mid
    return lines[lo]


def _compile(rows, depth, unlock, stages):
    mass = sum(w for w, d, signals, fees in rows)
    choices = [(0, 0, "stay")]
    if depth >= unlock:
        choices.append((sum(w*d for w, d, signals, fees in rows), 0, "switch"))
    children = {}
    fee = 0
    if depth < stages:
        bins = defaultdict(list)
        for row in rows:
            w, d, signals, fees = row
            bins[signals[depth]].append(row)
            fee += w*fees[depth]
        children = {k: _compile(g, depth+1, unlock, stages)
                    for k, g in sorted(bins.items())}
        # The maximum of the sum is achieved by independently optimal child
        # actions. Only a union of child breakpoints, never a Cartesian product.
        cuts = {x[0] for child in children.values() for x in child["lines"]}
        for begin in sorted(cuts):
            active = [_at(c["lines"], begin) for c in children.values()]
            choices.append((sum(x[1] for x in active), sum(x[2] for x in active)-fee, "probe"))
    return dict(mass=mass, weighted_fee=fee, lines=_hull(choices), children=children)


def compile_gate(rows, unlock=None):
    """Rows contain gain, fees, signals and optional positive weight.

    The incumbent is already available. The challenger becomes usable after
    'unlock' probes. By default it requires all the probes. Later observations
    may refine a choice between implementations that are already available.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty scenario list")
    normalized = []
    stages = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("scenario must be a mapping")
        d, w = row.get("gain"), row.get("weight", 1)
        fees, signals = row.get("fees"), row.get("signals")
        if type(d) is not int or type(w) is not int or w < 1:
            raise ValueError("integer gain and positive integer weight required")
        if not isinstance(fees, list) or not isinstance(signals, list):
            raise ValueError("expected lists of fees and signals")
        if stages is None:
            stages = len(fees)
        if len(fees) != stages or len(signals) != stages or stages > 32:
            raise ValueError("all paths must have equal length, at most 32")
        if any(type(v) is not int or v < 0 for v in fees):
            raise ValueError("query fees must be nonnegative integer nanoseconds")
        if any(not isinstance(s, str) or not s for s in signals):
            raise ValueError("use nonempty string signals")
        normalized.append((w, d, tuple(signals), tuple(fees)))
    if unlock is None:
        unlock = stages
    if type(unlock) is not int or not 0 <= unlock <= stages:
        raise ValueError("invalid unlock stage")
    return _compile(normalized, 0, unlock, stages)


def decision(tree, remaining, observed=()):
    """Replay a valid prefix. Unknown signals cause fallback, not extrapolation."""
    if type(remaining) is not int or remaining < 0:
        raise ValueError("nonnegative integer horizon required")
    node = tree
    for signal in observed:
        if _at(node["lines"], remaining)[3] != "probe":
            raise ValueError("observation after policy stopped")
        if signal not in node["children"]:
            return dict(action="stay", known=False, benefit_ns=None)
        node = node["children"][signal]
    _, m, b, a = _at(node["lines"], remaining)
    v = Fraction(remaining*m+b, node["mass"])
    return dict(action=a, known=True, benefit_ns=[v.numerator, v.denominator])


def signature(node, actions=False):
    """Canonical value differences on integers, optionally also first actions.

    Every node has value zero at horizon zero. Differences are stored as
    [h, numerator, denominator] for maximal runs of V(h)-V(h-1), h >= 1.
    """
    lines = node["lines"]
    cuts = {1}
    for s, m, b, a in lines:
        if s:
            cuts.update((s, s+1))

    def value(h):
        _, m, b, _ = _at(lines, h)
        return m*h+b

    delta = []
    for h in sorted(cuts):
        z = Fraction(value(h)-value(h-1), node["mass"])
        if not delta or delta[-1][1:] != [z.numerator, z.denominator]:
            delta.append([h, z.numerator, z.denominator])
    out = dict(differences=delta)
    if actions:
        changes = []
        for s, m, b, a in lines:
            if not changes or changes[-1][1] != a:
                changes.append([s, a])
        out["first_actions"] = changes
    return out


def compile_report(rows, remaining, unlock=None, observed=()):
    tree = compile_gate(rows, unlock)
    return dict(root=signature(tree, True),
                decision=decision(tree, remaining, observed),
                tree=tree)
