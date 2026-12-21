"""Replay the fixed nomination. Every missing or malformed record blocks replay."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "global-compatibility"
sys.path.insert(0, str(PREV / "search"))
from compat_0731 import bytecases, load, rows, require
from global_check import cases, fixed, invariants
from rules import score
sys.path.pop(0)

TAGS = ("mirror", "row2", "r2pair", "r2sub")
ARMS = ("gold", *TAGS)
SEEDS = (96517, 97673, 98257)


def select():
    folder = HERE / "screen"
    path = folder / "controls.json"
    c = load(path.read_bytes())
    old = load((PREV / "screen/controls.json").read_bytes())
    require(c["protocol_sha256"] == sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest(), "protocol")
    for key in ("control_sha256", "entry", "parser"):
        require(c[key] == old[key], key)
    for key in ("sources", "binaries"):
        require(set(c[key]) == set(ARMS) and all(c[key][t] == old[key][t] for t in ARMS[:3]), key)
    tests = {"build-" + t for t in ARMS} | {p + t + "3" for p in ("fixed", "invariant") for t in TAGS}
    tests.update(name + "3" for name in ("bytes", "cover", "direct", "dirty", "edge", "fuzz"))
    require(set(c["tests"]) == tests and all(type(x) is int and x == 0 for x in c["tests"].values()),
            "qualification")
    suites = cases(folder, TAGS)
    bits = bytecases(rows(folder / "bytes3/bytes.jsonl"), ARMS)
    checks = {}
    for t in TAGS:
        a = fixed(rows(folder / f"fixed{t}3/frozen.jsonl"), t)
        b = invariants(rows(folder / f"invariant{t}3/inv.jsonl"))
        require(b["normal_failures"] == 0 and b["extreme_failures"] == 6, "ideal residuals")
        checks[t] = dict(fixed=a, invariants=b)
    scores = []
    for seed in SEEDS:
        raw = load((folder / f"direct3/p{seed}.json").read_bytes())
        result = score(raw, seed, ARMS)
        for t in ARMS:
            result[t]["over_row2"] = str(median(Fraction(str(s["us"][t])) / Fraction(str(s["us"]["row2"]))
                                                 for s in raw["samples"]))
        scores.append(result)
    nominee = min(("r2pair", "r2sub"), key=lambda t: Fraction(scores[0][t]["ratio"]))
    confirmed = all(Fraction(s[nominee][k]) < 1 for s in scores[1:] for k in ("ratio", "over_mirror", "over_row2"))
    return dict(protocol_sha256=c["protocol_sha256"], controls_sha256=sha256(path.read_bytes()).hexdigest(),
                checks=checks, suites=suites, bits=bits, scores=scores, seeds=list(SEEDS),
                nominee=nominee, proxy_confirmed=confirmed, order=["gold", nominee, nominee, "gold"])


if __name__ == "__main__":
    print(json.dumps(select(), sort_keys=True, indent=2))
