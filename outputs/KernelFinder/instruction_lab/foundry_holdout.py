"""Split a pinned catalogue into unlabeled features, a training file and a separate answer key."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .foundry_layout import catalog

HOLDOUT = {*(f"H{i:02}" for i in range(1, 8)), "F24", "F25", "F27", "F28", "F29", "F30"}
DISCLOSED = {
    "F01",
    "F03",
    "F09",
    "F10",
    "F11",
    "F12",
    "F16",
    "F20",
    "F21",
    "F23",
    "F32",
}
WIDTH = 5


def write_new(path, data):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(data, sort_keys=True, indent=2) + "\n")


def outcome(c):
    status = c["performance_status"]
    if status.startswith("MEASURED") and c["measured_speedup"] is True:
        return True
    if status in ("MEASURED_NO_GAIN", "MEASURED_NO_ESTABLISHED_GAIN"):
        return False
    return None


def split(root, dest):
    graphs = catalog(root)["graphs"]
    rows = {
        c["id"]: c
        for c in json.loads((root / "progress/candidates.json").read_bytes())[
            "candidates"
        ]
    }
    held_atoms = set().union(*(g["source_atoms"] for g in graphs if g["id"] in HOLDOUT))
    training, features, answer = [], {}, {}
    for g in graphs:
        key = g["id"]
        if key in DISCLOSED:
            continue
        raw = json.loads((root / g["source_file"]).read_bytes())
        x = [
            len(g["ports"]),
            len(g["edges"]),
            len(g["source_atoms"]),
            len(raw["original_node_mapping"]),
            max(Counter(e["producer"] for e in g["edges"]).values(), default=0),
        ]
        label = outcome(rows[key])
        if key in HOLDOUT:
            anon = hashlib.sha256(("catalog-v1/" + key).encode()).hexdigest()[:20]
            features[anon] = x
            answer[anon] = {"id": key, "measured": label}
        elif label is not None and held_atoms.isdisjoint(g["source_atoms"]):
            training.append({"x": x, "label": label})
    dest.mkdir(exist_ok=False)
    write_new(dest / "training.json", training)
    write_new(dest / "features.json", features)
    write_new(dest / "answer-key.json", answer)


def predict(training, features):
    def check(x):
        if (
            not isinstance(x, list)
            or len(x) != WIDTH
            or any(type(v) is not int or v < 0 for v in x)
        ):
            raise ValueError("only the five structural counts are accepted")

    for row in training:
        if set(row) != {"x", "label"} or type(row["label"]) is not bool:
            raise ValueError("invalid training schema")
        check(row["x"])
    bounds = list(zip(*(r["x"] for r in training), strict=True))
    result = {}
    for key, x in features.items():
        check(x)
        if not training or any(
            z < min(c) or z > max(c) for z, c in zip(x, bounds, strict=True)
        ):
            result[key] = None
            continue
        distances = [
            sum(
                abs(z - y) / max(1, max(c) - min(c))
                for z, y, c in zip(x, r["x"], bounds, strict=True)
            )
            for r in training
        ]
        labels = {
            r["label"]
            for d, r in zip(distances, training, strict=True)
            if d == min(distances)
        }
        result[key] = labels.pop() if len(labels) == 1 else None
    return result


def score(predictions, answers):
    if predictions.keys() != answers.keys():
        raise ValueError("incomplete predictions or answer key")
    cm = Counter()
    for k, p in predictions.items():
        y = answers[k]["measured"]
        if (p is not None and type(p) is not bool) or (
            y is not None and type(y) is not bool
        ):
            raise ValueError("expected binary outcomes or explicit missing values")
        if y is None:
            cm["unlabeled"] += 1
        elif p is None:
            cm["abstained_on_labeled"] += 1
        else:
            cm[("T" if p == y else "F") + ("P" if p else "N")] += 1
    return dict(cm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for action, names in (
        ("split", ("root", "dest")),
        ("predict", ("training", "features", "out")),
        ("score", ("predictions", "answers")),
    ):
        cmd = sub.add_parser(action)
        for name in names:
            cmd.add_argument(name, type=Path)
    a = ap.parse_args()
    read = lambda p: json.loads(p.read_bytes())
    if a.action == "split":
        split(a.root, a.dest)
    elif a.action == "predict":
        write_new(a.out, predict(read(a.training), read(a.features)))
    else:
        print(json.dumps(score(read(a.predictions), read(a.answers))))
