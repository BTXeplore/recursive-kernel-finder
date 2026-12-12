"""Derive publishable, prompt-free summaries from local profiler and hot32 output."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path


def profiler(csv_path):
    data = {"gold": [], "combo": []}
    kernels = {"mk_p0_3_mhc_bridge_kernel": "gold", "rkf_combo_mhc_bridge_kernel": "combo"}
    with csv_path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["Op Name"] in kernels:
                data[kernels[r["Op Name"]]].append(float(r["Task Duration(us)"]))
    if any(len(v) != 5102 for v in data.values()):
        raise ValueError("unexpected number of kernel launches")
    return data


def model(path, cache, tag):
    def read(name):
        return json.loads((path / name).read_text(encoding="utf-8"))
    allowed = ("id", "sha256", "len", "exact_match", "first_diff_char", "latency_ms")
    snaps = [{k: row[k] for k in allowed} for row in read("snapshot.json")["results"]]
    reports = []
    for folder in ("r1", "r2"):
        r = read(folder + "/report.json")
        detail, = (path / folder).rglob("gsm8k_details.jsonl")
        r["detail_sha256"] = sha256(detail.read_bytes()).hexdigest()
        reports.append(r)
    pattern = "torch.ops." + ("mk_p0_3" if tag == "gold" else "rkf_" + tag) + ".mhc_bridge("
    calls = Counter(p.read_text(encoding="utf-8").count(pattern) for p in cache.rglob("computation_graph.py"))
    if calls != {3: 8, 85: 8}:
        raise ValueError("bridge call sites changed: " + str(calls))
    repeats = []
    for f in sorted(path.glob("repeat*.json")):
        repeats.append({row["id"]: row["sha256"] for row in read(f.name)["results"]})
    return dict(tag=tag, registered=int((path / "registered.txt").read_text()),
                kv_pages=int((path / "kv.txt").read_text().split('"')[1]),
                compiled_calls=dict(calls), snapshots=snaps, rounds=reports, repeat_hashes=repeats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--tag", choices=("gold", "combo", "braid", "weave"))
    a = p.parse_args()
    if bool(a.cache) != bool(a.tag):
        p.error("set --cache and --tag together")
    result = model(a.source, a.cache, a.tag) if a.tag else profiler(a.source)
    print(json.dumps(result, indent=2, allow_nan=False))
