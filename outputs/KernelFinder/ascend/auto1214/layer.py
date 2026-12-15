"""Trace one text layer in the original evaluation order. Only functional dependencies here."""
from itertools import product
from statistics import median

from service_model.discover import discover
from service_model.cover import optimize


def program(call):
    state = call("input")
    previous = call("previous")
    p = call("attn_mix", state)
    q = call("attn_norm", state, previous)
    x = call("attention", q)
    pair = call("residual", x, state, p)
    gains = call("ffn_mix", pair)
    gate = call("router", pair)
    weights = call("lookup", gate)
    experts = call("routed", pair, gate, weights)
    shared = call("shared", pair)
    total = call("add", experts, shared)
    result = call("expand", total, pair, gains)
    # In addition to the next state and mixing coefficient, keep instrumentation outputs.
    return pair, gains, gate, result


def trace():
    names, deps, barriers = [], [], []

    def record(op, *dependencies):
        i = len(names)
        names.append(op)
        deps.append(list(dependencies))
        if op in ("input", "previous", "attention", "lookup"):
            barriers.append(i)
        return i

    return names, deps, list(program(record)), barriers


NAMES, DEPS, OUTPUTS, BARRIERS = trace()
BLOCKS = discover(DEPS, OUTPUTS, BARRIERS)
BY_NODES = {tuple(block["nodes"]): block for block in BLOCKS}
PROBES = (7, 15)
SAMPLES = 9
BATCH = 3


def variants(block):
    options = {"residual": ("original", "plain", "guided"),
               "attn_mix": ("native", "single"), "ffn_mix": ("native", "single")}
    names = [NAMES[i] for i in block["nodes"] if NAMES[i] in options]
    for choice in product(*(options[name] for name in names)):
        for captured in (False, True):
            yield dict(capture=captured, modes=dict(zip(names, choice)))


def candidates():
    return [dict(nodes=b["nodes"], **v) for b in BLOCKS for v in variants(b)]


def select(rows):
    """Fixed timing statistic. A missing or failed variant cannot win."""
    choices = candidates()
    if len(rows) != len(choices):
        raise ValueError("missing trials")
    best = {}
    for i, (spec, r) in enumerate(zip(choices, rows, strict=True)):
        if r["id"] != i or type(r["id"]) is not int or type(r["matched"]) is not bool:
            raise ValueError("invalid trial identity")
        if not r["matched"]:
            if r["samples"]:
                raise ValueError("rejected variant cannot score")
            continue
        parts = r["samples"]
        if len(parts) != len(PROBES) or any(
            not isinstance(p, list) or len(p) != SAMPLES or
            any(type(t) is not int or t <= 0 for t in p) for p in parts
        ):
            raise ValueError("incomplete training data")
        score = sum(median(p) for p in parts)
        key = tuple(spec["nodes"])
        if key not in best or score < best[key][0]:
            best[key] = (score, i)
    costs = [best.get(tuple(b["nodes"]), (None,))[0] for b in BLOCKS]
    result = optimize(DEPS, OUTPUTS, BARRIERS, costs)
    selected = [best[tuple(step)][1] for step in result["steps"] if step[0] not in BARRIERS]
    return dict(result, ids=selected, denominator=len(PROBES)*BATCH,
                prices=costs, selected=[choices[i] for i in selected])
