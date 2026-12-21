"""Only the nomination, earlier pairs and G1 are inputs to the prospective file."""
from hashlib import sha256
import json
import re
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "outputs/KernelFinder"))
from ascend.p03.forecast.model import pool
from ascend.p03.forecast.reversal import forecast_reversal, global_history


LOCK_SHA = "2d386d8555728735c6ffd4966abec9f677bc29c0eee1e77ca9cb79549184f2ed"


def project(rows):
    if len(rows) != 2:
        raise ValueError("expected two baseline rounds")
    for i, row in enumerate(rows, 1):
        if (row["run"] != f"r{i}" or not all(row[k] is True for k in ("complete", "per_id_exact", "hit_matches"))
                or type(row["preemptions"]) is not int or row["preemptions"] != 0
                or not re.fullmatch("[0-9a-f]{64}", row["detail_sha256"])):
            raise ValueError("invalid control round")
    if rows[0]["detail_sha256"] == rows[1]["detail_sha256"]:
        raise ValueError("repeated round")
    history = global_history()
    projections = []
    for row in rows:
        baseline = vars(pool([row], 49152))
        projections.append(dict(baseline=baseline, forecast=forecast_reversal(baseline, history=history)))
    return dict(history=history, projections=projections)


def unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate input key")
    return data


def freeze(folder=HERE):
    lock = (folder / "LOCK.json").read_bytes()
    if sha256(lock).hexdigest() != LOCK_SHA:
        raise ValueError("nomination changed")
    raw = (folder / "evidence/g1/summary.json").read_bytes()
    # Preserve decimal duration tokens exactly until the integer-microsecond check.
    control = json.loads(raw, object_pairs_hook=unique, parse_float=str)
    if control["tag"] != "gold" or control["registered"] != 8:
        raise ValueError("bad control")
    return dict(lock_sha256=LOCK_SHA, candidate=json.loads(lock)["nominee"],
                g1_sha256=sha256(raw).hexdigest(), **project(control["rounds"]))


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    data = encoded(freeze())
    path = HERE / "FORECAST.json"
    if not path.exists():
        with path.open("xb") as target:
            target.write(data)
    if data != path.read_bytes():
        raise ValueError("forecast changed")
    print(sha256(data).hexdigest())
