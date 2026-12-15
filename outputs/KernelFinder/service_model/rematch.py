"""Blind graph and eager rematch. Aggregate by chip before pooling devices."""

from collections import Counter
from fractions import Fraction
import json
from math import prod
from pathlib import Path
from statistics import median

from ascend.p03.forecast.model import LIMITS
from .flash1214 import replay as previous_round, transfer
from .graph import check, natural
from .launch import grouping


def paired(cubes, numerator, denominator, count):
    """Each chip holds 8 independent shape medians. Only the displayed roots round."""
    check(type(cubes) is list and cubes, "missing chips")
    ratios, products = [], []
    for chip in cubes:
        check(type(chip) is list and len(chip) == count, "incomplete chip")
        points = []
        for times in chip:
            check(type(times) is list and len(times) > max(numerator, denominator), "timing pair")
            points.append(Fraction(natural(times[numerator], 1), natural(times[denominator], 1)))
        ratios.extend(points)
        products.append(prod(points))
    roots = [float(p)**(1/count) for p in products]
    return dict(chips=len(cubes), points=len(ratios), faster=sum(q > 1 for q in ratios),
                tied=ratios.count(1), median_x=round(median(roots), 6),
                chip_range_x=[round(min(roots), 6), round(max(roots), 6)],
                worst_pair=str(min(ratios)))


def _consumers(windows):
    """The additive prediction reads neither new assisted consumer timing nor residual."""
    check(len(windows) == 40 and all(len(w) == 6 for w in windows), "40 paired windows")
    output = {}
    for key, i, j in [("control", 0, 1), ("assisted", 0, 2), ("control_vs_assisted", 1, 2)]:
        output[key] = transfer([[w[i], w[j], w[i+3], w[j+3]] for w in windows])
    return output


def replay():
    data = json.loads(Path(__file__).with_name("rematch1214.json").read_bytes())
    count = len(data["rows"])

    def results(block):
        cross = block["cross16"]
        return dict(separate_control=paired(block["machineA"], 0, 1, count),
                    separate_assisted=paired(block["machineB"], 0, 1, count),
                    paired_control=paired(cross, 0, 1, count),
                    paired_assisted=paired(cross, 0, 2, count),
                    assisted_over_control=paired(cross, 1, 2, count),
                    retry_other_host=paired(block["crossA"], 1, 2, count),
                    replication=paired(block["replicate"], 1, 2, count),
                    supplementary=paired(block["supplementary"], 1, 2, count))

    failures = Counter((arm, mode) for arm, mode, n, y, h in data["dev_failures"] if y or h)
    # Falsify a plausible error budget using a different implementation pair.
    # Never widen the historical envelope after seeing a new measurement.
    key = "control_vs_assisted"
    radius = abs(previous_round()["calibration"][key]["residual_ns"])
    runs = [_consumers(rows) for rows in [data["windows_ns"], *data["repeat_windows_ns"]]]
    for run in runs:
        trial = run[key]
        trial["exceeds_previous_absolute_residual"] = abs(trial["residual_ns"]) > radius
    return dict(
        scope="1214 mHC bridge, Ascend910_9382, medians of 21 rounds per shape",
        stacks=dict(primary="torch 2.7.1, torch_npu 2.7.1.post8",
                    replication_and_supplementary="torch 2.10.0, torch_npu 2.10.0.post7"),
        rows=data["rows"], graph=results(data["graph_ns"]), eager=results(data["eager_ns"]),
        development_failures={f"{k}/{m}": v for (k, m), v in sorted(failures.items())},
        excluded=data["excluded"], schedule=grouping(393, reserve=5)["certificate"],
        consumer_runs=runs, prior_absolute_residual_ns=radius, proven_error_bound=False,
        forward=data["forward"], source_sha256=data["source_sha256"], programs=data["programs"],
        measured_service=False, universal_equivalence=False, **LIMITS,
    )
