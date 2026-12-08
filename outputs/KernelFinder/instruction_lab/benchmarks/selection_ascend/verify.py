"""Recompute every timed port and the paired statistics off-device from an exported run."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from prepare import FIXTURE_SHA, ORDER, port_bytes


def read_table(path):
    with path.open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def quantile(data, f):
    ordered = sorted(data)
    index = f * (len(ordered) - 1)
    low = math.floor(index)
    fraction = index - low
    return ordered[low] * (1 - fraction) + ordered[math.ceil(index)] * fraction


def verify(fixture, result):
    raw_fixture = fixture.read_bytes()
    if hashlib.sha256(raw_fixture).hexdigest() != FIXTURE_SHA:
        raise ValueError("unexpected fixture")
    data = json.loads(raw_fixture)
    samples = data["inputs"]
    timings = read_table(result / "timings.tsv")
    blocks = len(timings) // len(samples)
    if not timings or blocks % 2 or len(timings) != blocks * len(samples):
        raise ValueError("incomplete counterbalanced run")
    counts = read_table(result / "counts.tsv")
    if [row["arm"] for row in counts] != list(ORDER):
        raise ValueError("unexpected arms")
    for row in counts:
        arm = row["arm"]
        expected = dict(data["expected_payload"][arm])
        expected["bytes"] = expected.pop("wire")
        expected["select_inputs"] = sum(g["cost"][2] for g in data["groups"][arm])
        if expected != {k: int(v) for k, v in row.items() if k != "arm"}:
            raise ValueError(f"materialization differs for {arm}")
    binary = result / "ports.bin.gz"
    raw = gzip.decompress(binary.read_bytes()) if binary.exists() else (result / "ports.bin").read_bytes()
    cursor = 0
    matches = Counter()
    for sample in samples:
        refs = [port_bytes(sample, reader) for reader in data["domain"]["readers"]]
        for idx, ref in enumerate(refs):
            if hashlib.sha256(ref).hexdigest() != sample["reader_sha256"][idx]:
                raise ValueError("fixture hash disagrees with independent full sort")
        for block in range(blocks):
            for arm in ORDER:
                for idx, ref in enumerate(refs):
                    if raw[cursor:cursor + len(ref)] != ref:
                        raise ValueError(f"port mismatch {sample['id']}/{block}/{arm}/{idx}")
                    matches[arm] += 1
                    cursor += len(ref)
    if cursor != len(raw):
        raise ValueError("trailing port bytes")

    seen, first, savings, by_seed, by_order = set(), Counter(), [], defaultdict(list), defaultdict(list)
    times = {arm: [] for arm in ORDER}
    for i, row in enumerate(timings):
        block, pos = divmod(i, len(samples))
        epoch, seed = int(row["epoch"]), int(row["seed"])
        arm = row["first"]
        if (int(row["block"]) != block or int(row["position"]) != pos
                or not 0 <= epoch < len(samples) or samples[epoch]["seed"] != seed
                or int(row["verified_ports_each_arm"]) != len(data["domain"]["readers"])
                or (block, epoch) in seen or arm != ORDER[(block + epoch) % 2]):
            raise ValueError("pair order, seed or verification count differs")
        a, b = (int(row[name + "_ns"]) for name in ORDER)
        if min(a, b) <= 0:
            raise ValueError("nonpositive time")
        times["balanced"].append(a)
        times["generated"].append(b)
        saving = 100 * (a - b) / a
        savings.append(saving)
        by_seed[epoch].append(saving)
        by_order[arm].append(saving)
        seen.add((block, epoch))
        first[arm] += 1
    rng = random.Random(224351)
    boot = []
    for _ in range(5000):
        draw = rng.choices(list(by_seed), k=len(by_seed))
        boot.append(statistics.median(x for e in draw for x in by_seed[e]))
    return {
        "pairs": len(timings), "input_seeds": len(samples), "blocks": blocks,
        "first": dict(first), "exact_port_comparisons": dict(matches), "port_bytes_verified": len(raw),
        "median_us": {arm: statistics.median(t) / 1000 for arm, t in times.items()},
        "p95_us": {arm: quantile(t, .95) / 1000 for arm, t in times.items()},
        "paired_saving_median_pct": statistics.median(savings),
        "paired_saving_seed_cluster_bootstrap_95pct": [quantile(boot, .025), quantile(boot, .975)],
        "paired_saving_median_pct_by_first": {arm: statistics.median(v) for arm, v in by_order.items()},
        "generated_faster_pairs": sum(x > 0 for x in savings),
        "generated_faster_seed_medians": sum(statistics.median(v) > 0 for v in by_seed.values()),
        "marshaled_payload": data["expected_payload"], "fixture_sha256": FIXTURE_SHA,
        "uncompressed_output_sha256": hashlib.sha256(raw).hexdigest(),
    }


def verify_copy(result):
    timings = read_table(result / "copy-timings.tsv")
    first = Counter()
    small, large, by_order = [], [], defaultdict(list)
    for i, row in enumerate(timings):
        a, b = int(row["bytes2304_ns"]), int(row["bytes4352_ns"])
        n = int(row["first"])
        if i != int(row["pair"]) or n not in (2304, 4352) or min(a, b) <= 0:
            raise ValueError("incomplete or invalid copy pair")
        first[n] += 1
        small.append(a)
        large.append(b)
        by_order[n].append(b - a)
    if first != {2304: 128, 4352: 128}:
        raise ValueError("incomplete copy control")
    delta = [b - a for a, b in zip(small, large)]
    rng = random.Random(224351)
    boot = [statistics.median(rng.choices(by_order[2304], k=128)
                              + rng.choices(by_order[4352], k=128)) for _ in range(10000)]
    return {
        "pairs": len(timings), "copies_per_arm": 5, "first": dict(first),
        "median_us": {"2304": statistics.median(small)/1000, "4352": statistics.median(large)/1000},
        "small_faster_pairs": sum(x > 0 for x in delta), "ties": delta.count(0),
        "paired_large_minus_small_median_us": statistics.median(delta)/1000,
        "paired_delta_us_bootstrap_95pct_stratified_by_order": [
            quantile(boot, .025)/1000, quantile(boot, .975)/1000],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    result = (verify_copy(args.results) if (args.results / "copy-timings.tsv").exists()
              else verify(args.fixture, args.results))
    print(json.dumps(result, indent=2))
