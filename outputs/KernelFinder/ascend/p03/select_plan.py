"""Screen the bridge schedules, then audit the nominated schedule on fresh inputs."""
import json
import math
from pathlib import Path
from statistics import median

DEV = (96, 8, 64, 240, 384, 385, 512, 1035, 1536, 3073, 8192, 16384)
ARMS = ("native", "gold", "cube", "combo", "decode", "pair")
SWEEP = (1, 8, 12, 16, 24, 64, 96, 240, 384, 385, 512, 1035, 1536, 1537, 1711,
         3072, 3073, 4179, 8192, 12545, 16378, 16384, 20000, 32768)


def checked(path, rows, methods, seed, repeat=1, rounds=31):
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (r["m"], r["side"])
        if key in seen or key[0] not in rows or key[1] not in ("A", "B", "C"):
            raise ValueError("duplicate or unknown case")
        seen.add(key)
        if (r["seed"] != seed+3*rows.index(key[0])+"ABC".index(key[1]) or
                r["profile"] != "normal" or r["graph"] is not True or r["repeat"] != repeat):
            raise ValueError("wrong protocol")
        if set(r["errors"]) != set(methods)-{"gold"}:
            raise ValueError("missing outputs")
        for k, errs in r["errors"].items():
            if len(errs) != 6 or [i for i, v in enumerate(errs) if v is None] != {
                    "A": [5], "B": [4, 5], "C": [4]}[key[1]]:
                raise ValueError("incorrect output contract")
            for d in errs:
                if d is not None and (type(d) not in (float, int) or not math.isfinite(d) or
                                      d < 0 or (k != "native" and d != 0)):
                    raise ValueError("candidate disagrees with v21")
        for protocol in ("cold", "hot"):
            data = r[("group_" if repeat > 1 else "") + protocol]
            if set(data) != set(methods):
                raise ValueError("unexpected arms")
            for values in data.values():
                if len(values) != rounds or any(type(x) not in (float, int) or x <= 0 or not math.isfinite(x)
                                                for x in values):
                    raise ValueError("invalid event data")
        yield r
    if len(seen) != len(rows)*3:
        raise ValueError("incomplete shape sweep")


def gain(t, base):
    return 100*median(1-x/y for x, y in zip(t, base, strict=True))


def nominate(root):
    # Every size and side gets one vote. A repeated graph is a diagnostic
    # for dispatch overhead and is never substituted for a single replay.
    result = {k: {} for k in ARMS[2:]}
    for path, rows, seed, n, prefix in (("scout", DEV, 2207, 1, ""), ("inner", DEV[:9], 3037, 16, "group_")):
        records = list(checked(root / (path+".jsonl"), rows, ARMS, seed, n))
        for k, obj in result.items():
            for protocol in ("cold", "hot"):
                label = prefix + protocol
                v = [gain(r[label][k], r[label]["gold"]) for r in records]
                obj[label] = round(median(v), 4)
                obj[label+"_96"] = round(median(x for r, x in zip(records, v, strict=True)
                                               if r["m"] == 96 and r["side"] in ("A", "B")), 4)
    for obj in result.values():
        obj["score"] = round(.4*obj["cold"] + .3*obj["cold_96"] +
                             .15*obj["group_cold"] + .15*obj["group_cold_96"], 4)
    return {"nomination": max(result, key=lambda k: result[k]["score"]), "development": result}


if __name__ == "__main__":
    print(json.dumps(nominate(Path(__file__).parent / "evidence"), indent=2))
