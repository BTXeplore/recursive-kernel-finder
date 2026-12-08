"""Choose a small hardware test portfolio on other shapes, then open a separate acquisition."""

import argparse
import hashlib
import json
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median

from .gemm_candidates import plans


def seal(primary, budget=4):
    options = plans()
    rows = primary["shapes"]
    frozen = []
    for target in rows:
        train = [r for r in rows if r["mnk"] != target["mnk"]]
        for bits, layout in product((32, 64), ("row", "bt")):
            names = [
                p.name
                for p in options
                if p.formula != "ordinary" and (p.bits, p.layout) == (bits, layout)
            ]
            ratios = []
            for r in train:
                med = {n: median(r["calibration_ns"][n]) for n in names}
                minimum = min(med.values())
                ratios.append(
                    {n: Fraction(int(v), int(minimum)) for n, v in med.items()}
                )

            def score(group, ratios=ratios):
                return sum(min(r[n] for n in group) for r in ratios)

            exploit = sorted(names, key=lambda n: (score([n]), n))[:budget]
            group = []
            for _ in range(budget):
                group.append(
                    min(
                        (n for n in names if n not in group),
                        key=lambda n: (score([*group, n]), n),
                    )
                )
            frozen.append(
                {
                    "shape": target["mnk"],
                    "bits": bits,
                    "layout": layout,
                    "training_shapes": [r["mnk"] for r in train],
                    "names": {
                        "ordinary_order": names[:budget],
                        "feedback": exploit,
                        "coverage": group,
                    },
                }
            )
    return frozen


def score(receipt, repeat):
    available = plans()
    rows = []
    retests = []
    for f in receipt["forecasts"]:
        (shape,) = [r for r in repeat["shapes"] if r["mnk"] == f["shape"]]
        samples = shape["calibration_ns"]
        arms = [p for p in available if (p.bits, p.layout) == (f["bits"], f["layout"])]
        med = {p.name: median(samples[p.name]) for p in arms}
        ordinary = min(med[p.name] for p in arms if p.formula == "ordinary")
        alternative = min(med[p.name] for p in arms if p.formula != "ordinary")
        baselines = sorted(
            p.name for p in arms if p.formula == "ordinary" and med[p.name] == ordinary
        )
        searches = {}
        for n, options in f["names"].items():
            best = min(options, key=med.__getitem__)
            searches[n] = {
                "candidate": best,
                "ns": med[best],
                "win": 100 * med[best] <= 95 * ordinary,
                "regret_vs_best_seven_pct": 100 * (med[best] / alternative - 1),
            }
        if searches["coverage"]["win"]:
            chosen = searches["coverage"]["candidate"]
            exact = [
                b
                for b in shape["holdout"]
                if b["seven"] == chosen and b["ordinary"] == baselines[0]
            ]
            retests.append(
                {
                    "shape": f["shape"],
                    "bits": f["bits"],
                    "layout": f["layout"],
                    "gpu": repeat["gpu"],
                    "arch": repeat["arch"],
                    "ordinary": baselines[0],
                    "alternative": chosen,
                    "reference_tie_count": len(baselines),
                    "selection": "independent paired retest required"
                    if not exact
                    else "paired record exists",
                    "matching_pair_count": len(exact),
                    "automatic_deployment": False,
                }
            )
        rows.append(
            {
                **{s: f[s] for s in ("shape", "bits", "layout")},
                "oracle_ordinary_ns": ordinary,
                "oracle_seven_ns": alternative,
                "positive": 100 * alternative <= 95 * ordinary,
                "searches": searches,
            }
        )
    return {
        "scope": "Archived RTX 4060 integer-GEMM region. Across-shape retrospective test on independent acquisition. Five tune samples per kernel. No service-latency or paired significance claim.",
        "positive_cells": sum(c["positive"] for c in rows),
        "total_cells": len(rows),
        "recalled": {
            n: sum(c["positive"] and c["searches"][n]["win"] for c in rows)
            for n in receipt["forecasts"][0]["names"]
        },
        "rows": rows,
        "retest_queue": retests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "score"))
    parser.add_argument("data", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = args.data.read_bytes()
    if args.action == "seal":
        value = {
            "primary_sha256": hashlib.sha256(data).hexdigest(),
            "budget": 4,
            "threshold_pct": 5,
            "forecasts": seal(json.loads(data)),
        }
        with args.receipt.open("x", encoding="utf8") as f:
            json.dump(value, f, indent=2)
    else:
        raw = args.receipt.read_bytes()
        receipt = json.loads(raw)
        repeat = json.loads(data)
        if repeat.get("confirmation_of") != receipt["primary_sha256"]:
            raise ValueError("mismatched independent acquisition")
        value = score(receipt, repeat)
        value.update(
            prediction_sha256=hashlib.sha256(raw).hexdigest(),
            repeat_sha256=hashlib.sha256(data).hexdigest(),
        )
        with args.out.open("x", encoding="utf8") as f:
            json.dump(value, f, indent=2)
        print(value["positive_cells"], value["total_cells"], value["recalled"])


if __name__ == "__main__":
    main()
