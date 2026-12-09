"""Rebuild the output contract and the predeclared paired statistic on CPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import zipfile

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def confidence(values, label, samples):
    rng = np.random.Generator(np.random.PCG64(seed(label, "bootstrap")))
    draws = rng.choice(values, size=(samples, len(values)))
    return np.exp(np.quantile(np.median(draws, axis=1), [0.025, 0.975])).tolist()


def audit(folder):
    # The run package contains the separately implemented CPU sorter from the original study.
    sys.path.insert(0, str((folder/"runtime.zip").resolve()))
    from verify import reconstruct

    policy_bytes = (folder/"protocol.json").read_bytes()
    digest = sha(policy_bytes)
    plan = json.loads(policy_bytes)
    with zipfile.ZipFile(folder/"runtime.zip") as archive:
        require(archive.read("protocol.json") == policy_bytes, "frozen protocol differs from archive")
        for name, source_hash in plan["sources"].items():
            require(sha(archive.read(name)) == source_hash, f"source drift: {name}")
    require(sha((folder/"audit.py").read_bytes()) == plan["sources"]["audit.py"], "audit source drift")
    names = ("direct", "batch")
    seen = set()
    lib_hashes = set()
    results = []
    per_input_us = {n: [] for n in names}
    all_hashes = {}
    for launch, build_order in enumerate(plan["build_order"]):
        file = folder/f"run-{launch}.json"
        payload = file.read_bytes()
        all_hashes[file.name] = sha(payload)
        raw = json.loads(payload)
        case = f"{plan['seed_namespace']}/{launch}"
        require(raw["case"] == case and raw["launch"] == launch and raw["state"] == "complete"
                and raw["protocol_sha256"] == digest and raw["build_order"] == build_order, "run metadata drift")
        lib_hashes.add(raw["libselect_sha256"])
        block_order = {}
        expected = []
        for split, count in (("warmup", plan["warmup_inputs"]), ("heldout", plan["heldout_inputs"])):
            first = set(sorted(range(count), key=lambda i: seed(case, split, "order", i))[:count//2])
            for epoch in range(count):
                expected.append((split, epoch))
                block_order[split,epoch] = names if epoch in first else names[::-1]
        require([(f["split"], f["epoch"]) for f in raw["inputs"]] == expected, "missing/unexpected inputs")
        log_ratios = []
        times_us = {n: [] for n in names}
        held_pairs = wins = warm_calls = 0
        patterns = Counter()
        for f in raw["inputs"]:
            split, epoch = f["split"], f["epoch"]
            require(f["seed"] == seed("inputs", case, split, epoch), "input seed differs")
            require(f["input_sha256"] not in seen, "input repeats")
            seen.add(f["input_sha256"])
            _, scores, ids = reconstruct(plan["shape"], f)
            expected_id, expected_score = sha(ids.tobytes()), sha(scores[ids].tobytes())
            start = block_order[split,epoch]
            order = [start, start[::-1], start[::-1], start] if split == "heldout" else [start, start[::-1]]
            rows = f["observations"]
            require(len(rows) == 2*len(order), "unexpected repetition count")
            pairs = []
            for rep, arms in enumerate(order):
                sample = {}
                for pos, name in enumerate(arms):
                    r, p, actual, ns, id_hash, score_hash = rows[2*rep+pos]
                    require((r,p,actual)==(rep,pos,name) and type(ns) is int and ns>0, "interleaving or timer drift")
                    require((id_hash,score_hash)==(expected_id,expected_score), "output changed")
                    sample[name] = ns
                pairs.append(sample)
            if split == "warmup":
                warm_calls += len(rows)
                continue
            patterns[f["pattern"]] += 1
            ratios = [np.log(p["direct"]/p["batch"]) for p in pairs]
            log_ratios.append(statistics.median(ratios))
            held_pairs += len(pairs)
            wins += sum(p["batch"] < p["direct"] for p in pairs)
            for name in names:
                times_us[name].append(statistics.median(p[name] for p in pairs)/1000)
        require(len(patterns) == 5 and len(set(patterns.values())) == 1, "pattern mix differs")
        md = float(np.exp(statistics.median(log_ratios)))
        ci = confidence(log_ratios, case, plan["bootstrap_resamples"])
        for name in names:
            per_input_us[name].extend(times_us[name])
        results.append(dict(launch=launch, heldout_inputs=len(log_ratios), paired_rounds=held_pairs,
                            warmup_invocations=warm_calls, paired_wins= wins,
                            latency_us={n:dict(p50=statistics.median(times_us[n]),
                                               p95=float(np.quantile(times_us[n], .95))) for n in names},
                            speed_ratio=md, ci95=ci, passed_gate=md>plan["ratio_gate"] and ci[0]>1,
                            input_patterns=dict(patterns)))
    require(len(lib_hashes)==1, "binary changed between launches")
    return dict(protocol_sha256=digest, runtime_zip_sha256=sha((folder/"runtime.zip").read_bytes()),
                device_library_sha256=lib_hashes.pop(), raw_files_sha256=all_hashes,
                independent_input_hashes=len(seen), launches=results, heldout_pairs=sum(r["paired_rounds"] for r in results),
                verified_invocations=sum(2*r["paired_rounds"]+r["warmup_invocations"] for r in results),
                port_mismatches=0, heldout_pooled_p50_us={n:statistics.median(v) for n,v in per_input_us.items()},
                passed_launches=sum(r["passed_gate"] for r in results),
                decision="batch_qualified" if all(r["passed_gate"] for r in results) else "retain_direct")


if __name__=="__main__":
    print(json.dumps(audit(Path(__file__).resolve().parent), indent=2))
