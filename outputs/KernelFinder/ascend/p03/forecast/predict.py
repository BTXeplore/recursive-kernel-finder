"""Separate pre-run predictions from outcome scoring. No clock or network inputs."""
from fractions import Fraction as Q
from random import Random
from statistics import median

from .graph import check
from .model import LIMITS, pool, predict, rational
from .study import FIRST, ROOT, TOKENS, checksum, device, model_rows, outputs, read, study, sweep


def proxy(chain, tags, graph):
    fields = graph["topology"]
    sides = fields["sides"]
    check(sides == "AB"*40 + "ACACA" and fields["aux_indices"] == [81, 83], "graph readers")
    check(chain["boundary"] == "projection_proxy_85" and chain["m"] == 96
          and chain["sides"] == sides and chain["seed"] == 9317, "proxy protocol")
    check(list(chain["deltas"]) == list(tags), "arm order")
    for record in chain["deltas"].values():
        for row, side in zip(record, sides, strict=True):
            outputs(row, side)
    order = ["gold", *tags]
    rng = Random(9317)
    check(len(chain["samples"]) == 51, "missing replay")
    savings = {k: [] for k in tags}
    for i in range(-10, 51):
        rng.shuffle(order)
        if i < 0:
            continue
        sample = chain["samples"][i]
        times = sample["us"]
        check(order == sample["order"] and set(times) == set(order), "paired order")
        check(all(rational(v) > 0 for v in times.values()), "bad event")
        for k in tags:
            savings[k].append(rational(times["gold"])-rational(times[k]))
    return savings


def repeated_saving(records, tag):
    """Naive full-transfer comparator. Normalize bursts, weight exact A/B/C counts."""
    savings = {}
    for r in records:
        if r["m"] == 96:
            t = r["group_cold"]
            savings[r["side"]] = median((rational(g)-rational(x))/16
                                        for g, x in zip(t["gold"], t[tag], strict=True))
    return 43*savings["A"] + 40*savings["B"] + 2*savings["C"]


def calibrate(archive=FIRST):
    rows, *_ = model_rows(archive)
    base = pool(rows["g"], TOKENS)
    pairs = [(pool([g], TOKENS), pool([x], TOKENS))
             for arm in "ab" for g, x in zip(rows["g"], rows[arm], strict=True)]
    return base, pairs


def seal(root, archive=FIRST):
    """Only access new metadata and device files. Never read new server summaries."""
    meta = study(root)
    check(meta["control_sha256"] == study(archive)["control_sha256"], "control change")
    check(meta["source_sha256"] == study(archive)["source_sha256"], "v21 change")
    e = root/"evidence"
    graph = ROOT/"graph.json"
    tags = list(meta["arms"].values())
    evidence = device(root)
    base, pairs = calibrate(archive)
    savings = proxy(read(e/"chain.json"), tags, read(graph))
    bursts = sweep(e, tags, "burst")
    predictions = {}
    for k, tag in meta["arms"].items():
        p = predict(base, savings[tag], pairs)
        naive = repeated_saving(bursts, tag)
        check(naive < base.wall, "invalid burst estimate")
        p["burst_tok_s"] = str(base.rate*base.wall/(base.wall-naive))
        p["device"] = evidence[k]
        predictions[k] = p
    # The manifest is pre-run. Log hashes and scores are separate outputs.
    inputs = {str(p.relative_to(root).as_posix()): checksum(p)
              for p in [root/"experiment.json", root/"PROTOCOL.md", e/"chain.json", *sorted(e.glob("*/*.jsonl"))]}
    training = {str(p.relative_to(archive).as_posix()): checksum(p)
                for p in sorted(archive.rglob("*")) if p.is_file()}
    return dict(predictions=predictions, inputs=inputs, archive=training,
                graph_sha256=checksum(graph), method="conditional-v1", **LIMITS)


def score(root, frozen):
    check(seal(root) == frozen, "prediction or inputs changed")
    rows, *_ = model_rows(root)
    result = {}
    for arm, prediction in frozen["predictions"].items():
        candidate = rows[arm.lower()]
        g = pool(rows["g"], TOKENS)
        c = pool(candidate, TOKENS)
        lo, hi = map(Q, prediction["tok_s"])
        estimate = Q(prediction["point_tok_s"])
        gain = Q(prediction["point_gain"])
        boots = []
        for i in (0, 2):
            x = pool(rows["g"][i:i+2], TOKENS)
            y = pool(candidate[i:i+2], TOKENS)
            boots.append(dict(tok_s=float(y.rate), gain=float(y.rate/x.rate-1),
                              inside=lo <= y.rate <= hi, abs_error=float(abs(estimate-y.rate))))
        result[arm] = dict(boots=boots, tok_s=float(c.rate), gain=float(c.rate/g.rate-1),
                           gain_error_pp=float(100*(gain-(c.rate/g.rate-1))),
                           inside=lo <= c.rate <= hi,
                           abs_error={k: float(abs(Q(prediction[k+"_tok_s"])-c.rate))
                                      for k in ("point", "burst", "neutral")})
    return result
