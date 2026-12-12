"""Order-only scheduling. Freeze training before unlocking any test measurements."""
from hashlib import sha256
import json
import math
from statistics import median
from pathlib import Path
from random import Random
import re

from .algebra import character, project, plan
from .cuda import schedules, emit


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(data).hexdigest()


def readers(masks, phase):
    return [[character(phase, i)*int(project(i, masks) == j) for i in range(32)]
            for j in range(1 << len(masks))]


# Three different physical placements of the same eight observable sums.
CASES = {"low": readers((1, 2, 4), 16), "high": readers((4, 8, 16), 2),
         "mixed": readers((9, 18, 4), 8)}
TRAIN = ((16384, 1009), (65536, 1013), (131072, 1019))
TEST = ((32771, 3011), (32771, 5011), (98321, 3011), (98321, 5011))
ROUNDS, REPEATS, WARM = 31, 8, 10
FRESH = ((2053, 7013), (49157, 7019), (114689, 7027))
ARCHIVE = Path(__file__).with_name("evidence")


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def protocol(rows, device):
    p = plan(rows)
    variants = schedules(p)
    bank = {s.key: dict(lanes=s.lanes(p), block=s.block,
                        source=digest(emit(p, s).encode())) for s in variants}
    return dict(schema="rkf.spectral.v1", device=device, readers=rows, dtype="uint32",
                boundary="warm CUDA graph per launch, same contiguous buffers",
                warm=WARM, repeats=REPEATS, rounds=ROUNDS, bank=bank,
                cold=next(s.key for s in variants if s.placement == "early" and s.method == "walsh"))


def compare(samples, option, base):
    ratios = [x/y for x, y in zip(samples[option], samples[base], strict=True)]
    gain = 100*(1-median(ratios))
    wins = sum(r < 1 for r in ratios)/len(ratios)
    return dict(gain_pct=gain, win_fraction=wins, passed=gain >= 5 and wins >= .8)


def check_samples(row, keys, task):
    if (row["batch"], row["seed"]) != task or row.get("checked") is not True:
        raise ValueError("incorrect split or unchecked outputs")
    if set(row["us"]) != set(keys):
        raise ValueError("incomplete candidate set")
    ids = list(range(len(keys)))
    rng = Random(task[1])
    order = []
    for _ in range(ROUNDS):
        rng.shuffle(ids)
        order.append(ids[:])
    if row["order"] != order:
        raise ValueError("incomplete or mismatched interleaved rounds")
    if (len(row["input_sha256"]) != 2 or not all(map(is_hash, row["input_sha256"])) or
            not is_hash(row["output_sha256"])):
        raise ValueError("missing fixture fingerprints")
    for values in row["us"].values():
        if len(values) != ROUNDS or any(type(x) not in (float, int) or not math.isfinite(x)
                                        or x <= 0 for x in values):
            raise ValueError("invalid event observations")


def learn(scope, trials):
    """Use training setbacks only to reorder, never to remove a schedule."""
    keys = list(scope["bank"])
    if len(trials) != len(TRAIN):
        raise ValueError("incomplete training")
    scores = {k: [] for k in keys}
    losses = {k: [] for k in keys}
    for row, task in zip(trials, TRAIN):
        check_samples(row, keys, task)
        times = row["us"]
        best = min(keys, key=lambda k: median(times[k]))
        for name in keys:
            scores[name].append(median(x/y for x, y in zip(times[name], times[best])))
            if compare(times, best, name)["passed"]:
                losses[name].append(row["batch"])
    priority = sorted(keys, key=lambda k: (len(losses[k]), median(scores[k])))
    return dict(scope=digest(scope), training=digest(trials), order=priority, lost_on=losses,
                first=next(k for k in priority if k.startswith("early_")),
                control=next(k for k in priority if k.startswith("late_")))


def recommend(scope, decision):
    keys = list(scope["bank"])
    if not isinstance(decision, dict) or decision.get("scope") != digest(scope):
        return keys
    order = decision.get("order")
    if not isinstance(order, list) or not all(isinstance(k, str) for k in order) or sorted(order) != sorted(keys):
        return keys
    return order.copy()


def report(record):
    scope = record["scope"]
    expected = protocol(scope["readers"], scope["device"])
    if scope != expected or scope["device"]["arch"] != "sm_89":
        raise ValueError("different sources, contract or device")
    objects = scope["device"]["objects"]
    if set(objects) != {v["source"] for v in expected["bank"].values()}:
        raise ValueError("missing device object")
    for obj in objects.values():
        if (not is_hash(obj["cubin"]) or not is_hash(obj["assembly"]) or
                obj["instructions"] <= 0 or obj["registers"] <= 0 or obj["local_ops"] < 0):
            raise ValueError("invalid static receipt")
    lock = learn(expected, record["train"])
    if lock != record["lock"] or len(record["test"]) != len(TEST):
        raise ValueError("changed feedback or incomplete holdout")
    keys = list(expected["bank"])
    cold, selected, control = scope["cold"], lock["first"], lock["control"]
    rows = evaluate(keys, record["test"], TEST, cold, selected, control)
    # Compare the loss-aware order with ordinary timing-based sorting.
    def time_only(k):
        ratios = []
        for rec in record["train"]:
            us = rec["us"]
            fastest = min(keys, key=lambda v: median(us[v]))
            ratios.append(median(x/y for x, y in zip(us[k], us[fastest])))
        return median(ratios)
    ranked = sorted(keys, key=time_only)
    static = max((s for s in schedules(plan(scope["readers"])) if s.placement == "early"
                  and s.method == "walsh" and s.parts == 1 and s.block == 128), key=lambda s: s.pack)
    return dict(schedules=len(keys), first=selected, control=control, cold=cold,
                time_only_first=next(k for k in ranked if k.startswith("early_")),
                changed_positions=sum(x != y for x, y in zip(ranked, lock["order"])),
                widest_aligned_walsh=static.key,
                cold_setbacks=lock["lost_on"][cold], holdout=rows, scope_sha256=lock["scope"],
                clears_late=all(r["vs_strongest_late"]["passed"] for r in rows),
                clears_cold=all(r["vs_cold"]["passed"] for r in rows),
                can_prune=False, can_dispatch=False)


def evaluate(keys, measurements, tasks, cold, selected, control):
    rows = []
    for row, task in zip(measurements, tasks, strict=True):
        check_samples(row, keys, task)
        times = row["us"]
        ranking = sorted(keys, key=lambda k: median(times[k]))
        strongest = next(k for k in ranking if k.startswith("late_"))
        rows.append(dict(batch=task[0], seed=task[1], winner=ranking[0], strongest_late=strongest,
                         rank=1+sum(median(times[k]) < median(times[selected]) for k in keys),
                         ties=sum(median(times[k]) == median(times[selected]) for k in keys)-1,
                         cold_rank=1+sum(median(times[k]) < median(times[cold]) for k in keys),
                         winner_us=median(times[ranking[0]]), first_us=median(times[selected]),
                         vs_locked=compare(times, selected, control),
                         vs_strongest_late=compare(times, selected, strongest),
                         vs_cold=compare(times, selected, cold)))
    return rows


def replay(name, *, fresh=True):
    if name not in CASES:
        raise ValueError("unknown placement")
    record = json.loads((ARCHIVE/(name+".json")).read_bytes())
    if record["scope"]["readers"] != CASES[name]:
        raise ValueError("archive is for different consumers")
    result = report(record)
    result["record_sha256"] = digest(record)
    if fresh:
        repeat = json.loads((ARCHIVE/(name+"-repeat.json")).read_bytes())
        if repeat["lock_sha256"] != digest(record["lock"]):
            raise ValueError("new session used a different lock")
        result["repeat"] = evaluate(record["lock"]["order"], repeat["trials"], FRESH, result["cold"],
                                    result["first"], result["control"])
        result["repeat_sha256"] = digest(repeat)
    return result
