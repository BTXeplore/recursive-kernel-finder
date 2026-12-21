"""Verify a v21 neighborhood. Keep the development nominee fixed on held-out runs."""
from fractions import Fraction as Q
import math
import random
from statistics import median

from compat_0731 import CANDIDATES

TAGS = ("mirror", *CANDIDATES)

SEEDS = (91731, 92819, 93907)
ORDER = ("gold", "plaina", "swift", *TAGS)
SIDES = "AB"*40+"ACACA"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def score(record, seed, order_tags=ORDER):
    check(record["seed"] == seed and record["m"] == 96 and record["sides"] == SIDES and
          record["boundary"] == "projection_proxy_85", "wrong proxy")
    check(set(record["deltas"]) == set(order_tags[1:]), "incomplete comparisons")
    for outputs in record["deltas"].values():
        for row, flag in zip(outputs, SIDES, strict=True):
            expected = [0]*4 + [0 if flag == "A" else None, 0 if flag == "C" else None]
            check(row == expected and all(x is None or type(x) in (float, int) for x in row),
                  "output mismatch")
    rows = record["samples"]
    check(len(rows) == 51, "wrong number of timings")
    rng = random.Random(seed)
    order = list(order_tags)
    for _ in range(10):
        rng.shuffle(order)
    times = []
    for row in rows:
        rng.shuffle(order)
        check(row["order"] == order and set(row["us"]) == set(order_tags), "wrong timing order")
        check(all(type(v) in (int, float) and 0 < v < math.inf for v in row["us"].values()),
              "invalid timing")
        times.append({k: Q(str(v)) for k, v in row["us"].items()})
    return {tag: dict(ratio=str(median(t[tag]/t["gold"] for t in times)),
                      over_mirror=str(median(t[tag]/t["mirror"] for t in times)),
                      wins=sum(t[tag] < t["gold"] for t in times))
            for tag in order_tags}


def review(records):
    scores = [score(row, seed) for row, seed in zip(records, SEEDS, strict=True)]
    eligible = tuple(k for k in TAGS if k != "mirror")
    nominee = min(eligible, key=lambda k: Q(scores[0][k]["ratio"]))
    passed = all(Q(r[nominee]["ratio"]) < min(1, Q(r["mirror"]["ratio"])) for r in scores[1:])
    return dict(nominee=nominee, proxy_confirmed=passed, scores=scores, seeds=list(SEEDS),
                can_dispatch=False, can_prune=False, authorizes_speed_claim=False)


def fuzz(seed):
    rng = random.Random(seed)
    sizes = [0, 1, 15, 16, 17, 23, 24, 25, 47, 48, 49, 256, 257, 383, 384, 385,
             1535, 1536, 1537, 3071, 3072, 3073, 16383, 16384, 16385]
    for lo, hi, n in [(1, 24, 10), (25, 384, 18), (385, 1536, 16), (1537, 3072, 14),
                      (3073, 16384, 18), (16385, 51200, 8)]:
        sizes.extend(rng.sample(range(lo, hi + 1), n))
    rng.shuffle(sizes)
    for m in sizes:
        yield m, rng.choice("ABCD"), rng.choice(["normal", "outlier", "near_zero"]), bool(rng.getrandbits(1))
