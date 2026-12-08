"""Freeze a prefix selector using calibration timings, then score independent dispatches."""

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from statistics import median


CONTROLS = ("dense_shared", "local_shared", "root_shared")
ARMS = (*CONTROLS, "rkf_tree")
PRICES = {"cross_extra": 7, "per_entry": 1}
METRIC = "max-rank synchronized host us, scores ready to four decoded reader ports"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def read_policy(path, expected_sha256):
    lock = json.loads(path.read_bytes())
    require(isinstance(lock, dict) and isinstance(lock.get("policy"), dict)
            and lock["policy"].get("schema") == "rkf-frozen-prefix-v1", "invalid frozen policy file")
    require(expected_sha256 == fingerprint(lock["policy"]) == lock.get("sha256"),
            "supply the previously recorded policy SHA-256")
    return lock


def source_hashes():
    names = ("prefix_bench.py", "distributed_prefix.py", "prefix_graph.py",
             "summary_search.py", "layout_search.py", "collective_handoff.py", "frozen_prefix.py")
    return {n: hashlib.sha256(Path(__file__).with_name(n).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for n in names}


def deployment(report):
    return {key: report[key] for key in ("backend", "world_size", "ranks", "clock", "sources_sha256")}


def target(rows_per_rank, world):
    from .prefix_bench import build_case
    module, (domain, tree, region, graph_hash) = build_case("scores", world, rows_per_rank, {"prices": PRICES})
    contract = {"graph_sha256": graph_hash, "region": asdict(region), "domain": asdict(domain),
                "tree": [g._asdict() for g in tree.groups], "prices": PRICES,
                "metric": METRIC, "arms": ARMS}
    return module, domain, tree, fingerprint(contract)


def checked_inputs(dataset, world):
    require(isinstance(dataset.get("source"), str) and dataset["source"].strip(), "missing workload source")
    items = dataset["inputs"]
    require(len(items) >= 2, "at least two independent requests are required")
    n = len(items[0]["scores"])
    require(n % world == 0 and n >= 128 and 127*n <= 2**24, "unsupported shard size or order key")
    ids = set()
    for packet in items:
        qid = packet["request_id"]
        require(isinstance(qid, str) and qid.strip() and qid not in ids, "missing or duplicate request ID")
        ids.add(qid)
        scores, values = packet["scores"], packet["values"]
        require(len(scores) == len(values) == n, "all score/value vectors must have the same shape")
        require(all(type(x) is int and -63 <= x <= 63 for x in scores), "bounded integer scores required")
        require(all(type(x) is int and 0 <= x <= 255 for x in values), "one byte per value required")
    return n // world


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def samples(measurements, arms, world, rounds):
    require(type(rounds) is int and rounds >= 10, "require at least ten interleaved rounds")
    require(len(measurements) == rounds, "incomplete request")
    times = {a: [] for a in arms}
    for row in measurements:
        require(set(row) == set(arms), "missing or unexpected arm in timed comparison")
        for a in arms:
            rank_us = row[a]
            require(len(rank_us) == world and all(type(t) in (int,float) and math.isfinite(t)
                    and t > 0 for t in rank_us), "invalid per-rank time")
            times[a].append(max(rank_us))
    return times


def paired(times, candidate, control):
    t, b = times[candidate], times[control]
    return {"candidate_p50_us": median(t), "control_p50_us": median(b),
            "candidate_p95_us": p95(t), "control_p95_us": p95(b),
            "median_paired_reduction": median((x-y)/x for x,y in zip(b,t,strict=True)),
            "wins": sum(y < x for x,y in zip(b,t,strict=True)), "pairs": len(t)}


def locked_choice(time_sets):
    # Equal request weights, independent of how costly SHA or output verification is.
    totals = {arm: sum(median(t[arm]) for t in time_sets) for arm in ARMS}
    control = min(CONTROLS, key=totals.get)
    comparisons = [paired(t, "rkf_tree", c) for t in time_sets for c in CONTROLS]
    supported = all(s["median_paired_reduction"] >= .05 and s["wins"] >= .8*s["pairs"]
                    and s["candidate_p95_us"] <= s["control_p95_us"] for s in comparisons)
    return "rkf_tree" if supported else control, control


def freeze(report, rows_per_rank):
    require(report["status"] == "complete" and report["schema"] == 1, "incomplete calibration")
    require(report["sources_sha256"] == source_hashes(), "calibration source mismatch")
    case = report["cases"]["scores"]
    require(case["mode"] == "calibration" and case["metric"] == METRIC and case["prices"] == PRICES,
            "expected a calibration receipt for this score/decode region")
    world = report["world_size"]
    require(rows_per_rank != case["rows_per_rank"], "reserve a new row shape for holdout")
    _, _, _, calibration_contract = target(case["rows_per_rank"], world)
    require(calibration_contract == case["target_sha256"], "calibration graph/program changed")
    ids = [r["request_id"] for r in case["requests"]]
    require(len(ids) >= 2 and len(ids) == len(set(ids)), "calibration requires distinct requests")
    time_sets = []
    for r in case["requests"]:
        require(len(r["reader_sha256"]) == 4 and all(len(h) == 64 for h in r["reader_sha256"]),
                "incomplete reader verification")
        time_sets.append(samples(r["rounds_rank_us"], ARMS, world, report["rounds_per_phase"]))
    choice, baseline = locked_choice(time_sets)
    _, _, _, target_hash = target(rows_per_rank, world)
    policy = {"schema": "rkf-frozen-prefix-v1", "calibration_sha256": fingerprint(report),
              "calibration_requests": sorted(ids), "calibration_rows_per_rank": case["rows_per_rank"],
              "calibration_data_sha256": case["dataset_sha256"], "source": case["source"],
              "deployment": deployment(report), "target_sha256": target_hash,
              "rows_per_rank": rows_per_rank, "metric": METRIC, "controls": list(CONTROLS),
              "selected": choice, "baseline": baseline, "rounds": report["rounds_per_phase"]}
    return {"sha256": fingerprint(policy), "policy": policy}


def check_policy(lock, report, dataset, rows_per_rank, target_hash):
    policy = lock["policy"]
    require(fingerprint(policy) == lock["sha256"], "policy fingerprint mismatch")
    require(policy["schema"] == "rkf-frozen-prefix-v1" and policy["metric"] == METRIC
            and policy["controls"] == list(CONTROLS), "unsupported measurement contract")
    require(policy["selected"] in ARMS and policy["baseline"] in CONTROLS, "unknown implementation")
    require(policy["deployment"] == deployment(report) and policy["source"] == dataset["source"]
            and policy["rounds"] == report["rounds_per_phase"], "source, device or trial count changed")
    require(policy["rows_per_rank"] == rows_per_rank != policy["calibration_rows_per_rank"]
            and policy["target_sha256"] == target_hash, "held-out shape, graph or physical plan changed")
    require(set(policy["calibration_requests"]).isdisjoint(r["request_id"] for r in dataset["inputs"]),
            "request reused across the calibration/holdout boundary")


def run_external(args, report, device, sync, save):
    import torch
    import torch.distributed as dist
    from .distributed_prefix import DistributedPrefix
    from .prefix_bench import digest, oracle, sample

    # The policy has already been published before this process opens the held-out data.
    lock = read_policy(args.policy, args.policy_sha256) if args.policy is not None else None
    data = args.dataset.read_bytes()
    dataset = json.loads(data)
    world = report["world_size"]
    rows = checked_inputs(dataset, world)
    module, domain, tree, target_hash = target(rows, world)
    if lock:
        check_policy(lock, report, dataset, rows, target_hash)
    manifest = {"case": "scores", "mode": "prospective_holdout" if lock else "calibration",
                "metric": METRIC, "source": dataset["source"], "rows_per_rank": rows, "prices": PRICES,
                "dataset_sha256": hashlib.sha256(data).hexdigest(), "target_sha256": target_hash,
                "policy_sha256": lock["sha256"] if lock else None, "requests": [],
                "domain": asdict(domain), "tree": [g._asdict() for g in tree.groups]}
    identities = [None] * world
    dist.all_gather_object(identities, fingerprint(manifest))
    require(len(set(identities)) == 1, "ranks disagree on plan, input or policy")
    save(manifest)
    runtime = DistributedPrefix(domain, tree, device)
    sizes = [r.k for r in domain.readers]
    rank = dist.get_rank()
    labels = (*ARMS, "selected") if lock else ARMS
    for item in dataset["inputs"]:
        raw_scores, raw_bytes = item["scores"], item["values"]
        expected = oracle(raw_scores, raw_bytes, sizes)
        cpu_scores = torch.tensor(raw_scores, dtype=torch.float32)
        cpu_table = torch.tensor(raw_bytes, dtype=torch.int32)
        outputs = module(cpu_scores.split(domain.rows), cpu_table)
        require([digest(cols) for cols in outputs] == expected, "exported graph/oracle disagreement")
        scores = cpu_scores.split(domain.rows)[rank].to(device)
        table = cpu_table.to(device)
        for arm in ARMS:
            sample(runtime, arm, lambda: scores, table, expected, sync)
        rounds = []
        rng = random.Random(item["request_id"])
        for _ in range(args.rounds):
            order = list(labels)
            rng.shuffle(order)
            row = {}
            for label in order:
                arm = lock["policy"]["selected"] if label == "selected" else label
                row[label] = sample(runtime, arm, lambda: scores, table, expected, sync)
            rounds.append(row)
        manifest["requests"].append({"request_id": item["request_id"], "reader_sha256": expected,
                                     "rounds_rank_us": rounds})
        save(manifest)
    manifest["decision"] = "calibration_recorded"
    if lock:
        frozen = lock["policy"]
        manifest["decision"] = frozen["selected"]
        per_request = []
        for r in manifest["requests"]:
            t = samples(r["rounds_rank_us"], labels, world, args.rounds)
            per_request.append({"request_id": r["request_id"],
                                "comparisons": {c: paired(t, "selected", c) for c in CONTROLS}})
        baseline = frozen["baseline"]
        summary = [r["comparisons"][baseline] for r in per_request]
        total = sum(r["control_p50_us"] for r in summary)
        selected = sum(r["candidate_p50_us"] for r in summary)
        manifest["heldout"] = {"selected": frozen["selected"], "baseline": baseline,
                               "fallback_requests": len(summary) if frozen["selected"] in CONTROLS else 0,
                               "sum_request_control_p50_us": total, "sum_request_selected_p50_us": selected,
                               "relative_reduction": (total-selected)/total, "per_request": per_request}
    save(manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("calibration", type=Path)
    f.add_argument("--rows-per-rank", required=True, type=int)
    f.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    lock = freeze(json.loads(args.calibration.read_bytes()), args.rows_per_rank)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(lock, f, indent=2, allow_nan=False)
        f.write("\n")
    print(lock["sha256"])


if __name__ == "__main__":
    main()
