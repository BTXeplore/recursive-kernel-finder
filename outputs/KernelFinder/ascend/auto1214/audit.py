"""Replay the blind study on CPU. The holdout and the historical plan enter only here."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from statistics import median

from ascend.p03.forecast.model import LIMITS
from service_model.graph import check, natural
from service_model.paired import grade
from service_model.transcript import ORDER, identity_digest
from .layer import BARRIERS, BLOCKS, DEPS, NAMES, OUTPUTS, PROBES, candidates, select


BASE = Path(__file__).resolve().parent
SERVICE = BASE.parents[1] / "service_model"
FROZEN = "d390700f5c2d13f9d0d4c42e3bb015c41d5ded8f3d54aedabeae9feebb46dc53"
STUDIES = (("primary", "manual", "auto"), ("system", "plain", "auto"), ("noise", "manual", "manual"))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def enumerate_orders():
    """Exhaust every ordered cover directly from the original edges, including barrier positions."""
    blocks = [tuple(b["nodes"]) for b in BLOCKS] + [(j,) for j in BARRIERS]

    def visit(seen, steps):
        if len(seen) == len(DEPS):
            yield steps
            return
        for block in blocks:
            if seen.intersection(block):
                continue
            end = seen.union(block)
            if all(end.issuperset(DEPS[i]) for i in block):
                yield from visit(end, steps + (block,))

    yield from visit(set(), ())


def alternative(rows, plan):
    """Cross-check DP, count schedules, and find the closest different partition."""
    specs = candidates()
    prices = defaultdict(list)
    for spec, row in zip(specs, rows, strict=True):
        if row["matched"]:
            prices[tuple(spec["nodes"])].append(sum(median(t) for t in row["samples"]))
    for i in BARRIERS:
        prices[(i,)].append(0)
    best = {k: min(v) for k, v in prices.items()}
    orders = [(sum(best[b] for b in steps), steps) for steps in enumerate_orders()
              if all(b in best for b in steps)]
    orders.sort()
    cost, first = orders[0]
    chosen = tuple(map(tuple, plan["steps"]))
    check(cost == plan["cost"] and first == chosen, "optimality mismatch")
    check(sum(v == cost for v, _ in orders) == plan["count"], "optimal ties")
    second, witness = next((v, s) for v, s in orders if set(s) != set(first))
    return dict(orders=len(orders), partitions=len({frozenset(s) for _, s in orders}),
                orders_with_variants=sum(prod(len(prices[b]) for b in s) for _, s in orders),
                next_partition=[list(x) for x in witness],
                gap_ns=str(Fraction(second-cost, plan["denominator"])))


def calibration(records):
    meta = records[0]
    check(meta["deps"] == DEPS and meta["outputs"] == OUTPUTS and meta["barriers"] == BARRIERS,
          "another workload")
    check(meta["variants"] == len(candidates()), "variant coverage")
    for i, layer in enumerate(PROBES, 1):
        r = records[i]
        check(r["layer"] == layer and len(set(r["weights"])) == 6 and len(r["observables"]) == 64,
              "probe inputs")
    rows = records[1+len(PROBES):-1]
    plan = select(rows)
    check(records[-1] == dict(completed=True, plan=plan) and digest(plan) == FROZEN, "plan changed")
    independent = []
    for j in range(len(PROBES)):
        single = [dict(r, samples=[r["samples"][j]]*len(PROBES)) if r["matched"] else r for r in rows]
        independent.append(select(single)["ids"])
    # Post-freeze ablation. Only allow internal combinations of the three historical operations.
    narrow = {"residual", "ffn_mix", "router"}
    specs = candidates()
    limited = [r if len(c["nodes"]) == 1 or {NAMES[i] for i in c["nodes"]} <= narrow
               else dict(id=j, matched=False, samples=[])
               for j, (c, r) in enumerate(zip(specs, rows, strict=True))]
    restricted = select(limited)
    # Price the two old execution plans *after* selecting the blind plan.
    predicted = {}
    for name in ("manual", "plain"):
        old = name == "manual"
        historical = [i for i, op in enumerate(NAMES) if op in narrow]
        blocks = [dict(nodes=historical, capture=True, modes={"residual": "guided", "ffn_mix": "single"})] if old else []
        singles = {"attn_mix": "native", "residual": "plain", "ffn_mix": "native"}
        for i, op in enumerate(NAMES):
            if i in BARRIERS or (old and op in narrow):
                continue
            blocks.append(dict(nodes=[i], capture=False, modes={op: singles[op]} if op in singles else {}))
        ids = [specs.index(b) for b in blocks]
        check(all(rows[j]["matched"] for j in ids), "historical variant failed calibration")
        check(sorted(j for b in blocks for j in b["nodes"]) == sorted(set(range(len(DEPS)))-set(BARRIERS)),
              "incomplete old plan")
        check([b["nodes"] for b in blocks if b["capture"]] == ([[5, 6, 7]] if name == "manual" else []),
              "old graph changed")
        score = sum(sum(median(t) for t in rows[i]["samples"]) for i in ids)
        predicted[name] = str(Fraction((score-plan["cost"])*200, plan["denominator"]))
    return dict(plan=plan, block_count=len(BLOCKS), variant_count=len(rows), passed=sum(r["matched"] for r in rows),
                ordered_search=alternative(rows, plan), per_layer_ids=independent, restricted=restricted["steps"],
                predicted_savings_ns=predicted, predicted_bound=False, names=NAMES)

def review(events, trace, boundary, meta, prediction):
    """Read every event in protocol order. Do not accept a fallback or recapture."""
    check(type(events) is list, "event stream")
    it = iter(events)

    def take(extra=(), **required):
        row = next(it, None)
        check(isinstance(row, dict) and set(row) == set(required).union(extra)
              and all(type(row[k]) is type(v) and row[k] == v for k, v in required.items()),
              "inconsistent measurement receipt")
        return row

    start = take(("programs", "runtime"), start=True, frozen=FROZEN, chips=4, length=5, seed=121415,
                 device=meta["device"], pt=meta["stack"])
    for name, h in meta["programs"].items():
        if name.endswith(".py") and name != "calibrate.py":
            check(start["programs"].get(name[:-3]) == h, "program drift")
    sig = identity_digest(trace)
    tokens = trace["tokens"]
    check(len(tokens) == 5, "five-token holdout")
    distinct = sum(len({tuple(s[i][0]) for s in trace["details"]}) for i in range(40))
    common = dict(consumers=boundary, reads=258, layers=200)
    take(reference=sig, tokens=tokens, spans=2641, **common)
    setup = {}
    for arm in ("manual", "auto"):
        take(phase="qualify", arm=arm, signature=sig, **common)
        setup[arm] = natural(take(("ns",), setup=arm)["ns"], 1)
    graphs = 120+distinct
    allocated = take(("resident",), selection="frozen", graphs=graphs, distinct=distinct, offload=False)
    check(len(allocated["resident"]) == 4 and all(natural(v, 1) for v in allocated["resident"]), "allocations")
    studies = {}
    for label, a, b in STUDIES:
        take(study=label, arms=[a, b])
        for arm in (a, b):
            take(phase="before", arm=arm, signature=sig, **common)
        take(ready=True, reads=258, graphs=graphs, warmups=2, synchronized=True)
        pairs = []
        for j, order in enumerate(ORDER):
            data = take(("results",), pair=j, order=order)["results"]
            check(list(data) == list(order), "actual order")
            pair = dict(order=order)
            for letter, alias, arm in (("A", "plain", a), ("B", "guided", b)):
                r = data[letter]
                check(set(r) == {"wall_ns", "first_ns", "steps_ns", "tokens", "replays"}, "row fields")
                check(natural(r["replays"]) == {"plain": 0, "manual": 200, "auto": 600}[arm], "wrong path")
                steps = r["steps_ns"]
                check(r["tokens"] == tokens and len(steps) == 5 and steps[0] == r["first_ns"]
                      and sum(natural(v, 1) for v in steps) <= natural(r["wall_ns"], 1), "step timing")
                pair[alias] = {k: r[k] for k in ("tokens", "first_ns", "wall_ns")}
            pairs.append(pair)
        for arm in (b, a):
            take(phase="after", arm=arm, signature=sig, **common)
        take(closed=label, reads=258, graphs=graphs)
        result = grade(pairs, dict(precheck=True, postcheck=True, sealed=True, synchronized=True))
        estimated = Fraction(0 if a == b else prediction[a])
        actual = Fraction(sum(r["plain"]["wall_ns"]-r["guided"]["wall_ns"] for r in pairs), len(pairs))
        studies[label] = dict(arms=[a, b], result=result, estimated_ns=str(estimated), saved_ns=str(actual),
                              residual_ns=str(estimated-actual))
    take(completed=True, signature=sig, consumers=boundary, reads=258, released=graphs)
    check(next(it, None) is None, "unexpected events")
    return dict(studies=studies, graphs=graphs, distinct_routes=distinct, setup_with_verification_ns=setup,
                tokens=tokens, device=start["device"], stack=start["pt"], signature=sig, boundary=boundary)


def replay():
    data = json.loads((BASE/"measurements.json").read_bytes())
    records = data["calibration"]
    search = calibration(records)
    prior = json.loads((SERVICE/"joint1214.json").read_bytes())
    receipt = prior["events"][1]
    trace = json.loads((SERVICE/"traces1214.json").read_bytes())[receipt["reference"]]
    programs = data["repeat"][0]["programs"]
    first = data["events"][0]["programs"]
    check(set(first) == set(programs) and [k for k in first if first[k] != programs[k]] == ["auto1214/executor"],
          "only the plan cache wrapper may differ")
    check(data["exits"] == [dict(code=0, device_errors=0)]*2, "failed run")
    for name in ("joint1214/joint", "joint1214/sink", "joint1214/release",
                 "plain", "guided", "hashrows", "ranges", "weights"):
        check(programs[name] == prior["repeat"][0]["programs"][name], "comparison changed")
    for name in ("service_model/discover", "service_model/cover", "auto1214/runtime", "auto1214/layer",
                 "auto1214/executor", "auto1214/sink", "auto1214/release"):
        directory = SERVICE if name.startswith("service_model/") else BASE
        if name in ("auto1214/sink", "auto1214/release"):
            directory = BASE.parent/"joint1214"
        raw = (directory/(name.split("/")[1]+".py")).read_bytes().replace(b"\r\n", b"\n")
        # The two isolated planner files had CRLF on the final line only when measured.
        if directory == SERVICE:
            check(raw.endswith(b"\n"), "planner source ended early")
            raw = raw[:-1] + b"\r\n"
        check(sha256(raw).hexdigest() == programs[name], "archive source mismatch")
    holdout = review(data["events"], trace, receipt["consumers"], records[0], search["predicted_savings_ns"])
    repeat = review(data["repeat"], trace, receipt["consumers"], records[0], search["predicted_savings_ns"])
    return dict(search=search, holdout=holdout, repeat=repeat, scope="one warm five-token route trace", **LIMITS)
