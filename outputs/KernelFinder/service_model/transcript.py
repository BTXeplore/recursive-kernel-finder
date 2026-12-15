"""1214 harness receipts. Archive validation cannot by itself attest a remote run."""
from fractions import Fraction
import re

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural
from .paired import grade


ORDER = "AB AB BA BA BA AB AB BA BA BA AB AB".split()


def _hash(v):
    check(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v), "SHA-256 digest")
    return v


def score(events, programs):
    """Consume the harness output in order. Ignore no failures or skipped pairs."""
    check(type(events) is list and all(type(e) is dict for e in events), "invalid event list")
    seq = iter(events)

    def take(**required):
        event = next(seq, None)
        check(event is not None and all(type(event.get(key)) is type(value) and event[key] == value
                                        for key, value in required.items()), "unexpected or missing event")
        return event

    start = take(start=True, chips=4, length=5, seed=121415, device="Ascend910_9382", programs=programs)
    for name in ("plain", "guided", "decode", "bench", "weights", "ranges", "hashrows", "pipebench"):
        _hash(programs.get(name))
    tokens, logits = [], []
    for i in range(5):
        t = take(forward="ref", step=i)
        tokens.append(natural(t.get("token"), 0, 129279))
        logits.append(_hash(t.get("scores")))
        if tokens[-1] == 1:
            break
    check(len(tokens) >= 3, "not a multi-token run")

    def match(arm):
        for i, (token, h) in enumerate(zip(tokens, logits, strict=True)):
            take(forward=arm, step=i, token=token, scores=h)

    match("plain")
    pre = take(verified="plain")
    tag = dict(signature=_hash(pre.get("signature")), reads=natural(pre.get("reads"), 1))
    match("guided")
    take(verified="guided", **tag)
    ready = take(ready=True, offload=False, requests=24, parameters="BF16-expanded", **tag)
    memory = ready.get("allocated")
    check(type(memory) is list and len(memory) == 4, "expected four resident partitions")
    for v in memory:
        natural(v, 1)
    rows = []
    for i, order in enumerate(ORDER):
        row = take(pair=i, order=order)
        pair = row.get("results")
        check(type(pair) is dict and set(pair) == {"plain", "guided"}, "missing arm")
        measured = {"order": order}
        for key, x in pair.items():
            check(type(x) is dict and set(x) == {"wall_ns", "first_ns", "steps_ns", "tokens"},
                  "missing request timing")
            steps = x["steps_ns"]
            check(x["tokens"] == tokens and type(steps) is list and len(steps) == len(tokens),
                  "output sequence changed")
            check(sum(natural(v, 1) for v in steps) <= natural(x["wall_ns"], 1)
                  and steps[0] == x["first_ns"], "timing partition")
            measured[key] = {k: x[k] for k in ("first_ns", "wall_ns", "tokens")}
        rows.append(measured)
    for key in ("guided", "plain"):
        match(key)
        take(postcheck=key, **tag)
    take(completed=True, **tag)
    check(next(seq, None) is None, "unexpected trailing events")
    result = grade(rows, dict(precheck=True, postcheck=True, sealed=True, synchronized=True))
    sums = [sum(r[key]["wall_ns"] for r in rows) for key in ("plain", "guided")]
    return dict(device=start["device"], software=[start["runtime"], start["pt"]], tokens=tokens,
                logits=logits, signature=tag["signature"], reads=tag["reads"], wall_ns=sums,
                result=result, measured_service=False, **LIMITS)


def predict_total(reference_ns, token_count, repeated, consumers, radius_ns):
    """Freeze three forecasts before reading B. Each is an extrapolation across boundaries."""
    a = natural(reference_ns, 1)
    n = natural(token_count, 1)
    radius = n*natural(radius_ns)
    for pair in (repeated, consumers):
        check(type(pair) is list and len(pair) == 2, "pair required")
        for value in pair:
            natural(value, 1)
    delta = n*(consumers[0]-consumers[1])
    estimate = a-delta
    check(estimate > radius, "nonpositive predicted wall time")
    return dict(
        predicted_ns=dict(repeat_rate=str(Fraction(a*repeated[1], repeated[0])),
                          consumer_rate=str(Fraction(a*consumers[1], consumers[0])),
                          absolute=str(estimate)),
        stress_ns=[estimate-radius, estimate+radius],
        conditional_speedup=[str(Fraction(a, estimate+radius)), str(Fraction(a, estimate-radius))],
        break_even_penalty_ns=delta, error_bound_proved=False, **LIMITS,
    )


def audit(forecast, observed_ns):
    """Score a frozen forecast. Do not feed the residual back into this run."""
    b = natural(observed_ns, 1)
    predicted = forecast["predicted_ns"]
    errors = {key: str(abs(b-Fraction(v))) for key, v in predicted.items()}
    low, high = forecast["stress_ns"]
    return dict(absolute_errors_ns=errors, signed_residual_ns=b-int(predicted["absolute"]),
                inside_stress=low <= b <= high, **LIMITS)
