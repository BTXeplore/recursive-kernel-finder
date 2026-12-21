"""Offline audit of 0731 hot32. Python 3.11+, standard library only.

python -B -S verify.py ../evidence --candidate row2 [--prior OLD_EVIDENCE ...]
Reads only sanitized records. Successful verification does not imply a win.
"""
import argparse
from datetime import datetime
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import re


PLAN = ("g1", "t1", "t2", "g2")
HISTORY = F("631.11")
OUTPUTS = 48 * 1024
PROBES = {"det_math", "det_code", "det_fact", "det_long32k"}
COUNTERS = {"calls", "candidate_hits", "delegate_hits", "fallbacks", "extra_copies", "host_syncs"}
# Identities shared by the previous challenge and joint hot32 records.
COMMAND = "bcaea9ea888a56794e523a160d8e7c7ccddca5a89cd656cc8a7afbf49a1758ae"
V21 = {
    "_mk_p0_3_ext.cpython-312-aarch64-linux-gnu.so":
        "7369392ef2aa4869f0254bb2a50cada763922bcd953cfc03c5572f8d7cfaa9d0",
    "libmk_p0_3_kernels.so":
        "8cc2a851ce2a946c09ab5f75c56b4d586c777d4cd3487555e13dab254794c150",
}
TOPOLOGY = "a637511a9a3623c3e8c71dd9e8ef877f532237f8208f78ff56d6ff1289cd7b3d"
BACKBONES = "73362feada3f7b0956469e37a4247b37dff172288d7497d85ff76f8f78d85c96"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON key in " + path.name)
        return obj

    def nonfinite(_):
        raise ValueError("non-finite JSON number in " + path.name)

    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=nonfinite)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def hashes(data, keys):
    return set(data) == set(keys) and all(re.fullmatch("[a-f0-9]{64}", h) for h in data.values())


def integer(x, minimum=0):
    return type(x) is int and x >= minimum


def accept(rows):
    return 1 + F(sum(r["accepted"] for r in rows), sum(r["drafts"] for r in rows))


def duration(rows):
    return sum(F(str(r["duration_s"])) for r in rows)


def stats(rows):
    elapsed = duration(rows)
    steps = sum(r["total_steps"] for r in rows)
    n = OUTPUTS * len(rows)
    return dict(outputs=n, seconds=float(elapsed), tok_s=float(n / elapsed),
                timeline_tok_s=float(F(n * 10**6, sum(r["span_us"] for r in rows))),
                acceptance=float(accept(rows)), preemptions=sum(r["preemptions"] for r in rows),
                steps=steps, wall_ms_per_step=float(elapsed * 1000 / steps), delivered_per_step=n / steps)


def timeline(r, t, label):
    check(r["detail_sha256"] == t["detail_sha256"] and re.fullmatch("[a-f0-9]{64}", t["detail_sha256"]),
          label + " detail hash")
    q = t["records"]
    check(len(q) == 48 and {x["id"] for x in q} == set(range(48)), label + " request IDs")
    for x in q:
        us = x["us"]
        check(integer(x["id"]) and x["out"] == 1024 and integer(x["gaps"]) and len(us) == 3
              and all(integer(v) for v in us) and us[0] <= us[1] <= us[2] and us[0] < us[2],
              label + " request fields")
    points = [x["us"] for x in q]
    events = sorted([(a, 1) for a, _, z in points] + [(z, -1) for a, _, z in points])
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(active, peak)
    check(events[0][0] == active == 0 and peak == 12, label + " concurrency")
    end = events[-1][0]
    last = max(a for a, _, _ in points)
    wait = sum(b-a for a, b, z in points)
    gen = sum(z-b for a, b, z in points)
    before = 12 * last - sum(min(z, last) - a for a, b, z in points)
    after = 12 * (end-last) - sum(max(0, z-last) for a, b, z in points)
    check(min(before, after) >= 0 and wait + gen + before + after == 12 * end, label + " timeline")
    check(abs(wait / 48000 - r["ttft_ms"]["mean"]) < .0051
          and abs((wait + gen) / 48000 - r["e2el_ms"]["mean"]) < .05001
          and abs(gen / (48000 * 1023) - r["tpot_ms"]["mean"]) < .000501
          and sum(x["gaps"] for x in q) == r["step_itl_ms"]["count"], label + " request metrics")
    check(abs(end - duration([r])*10**6) <= 501
          and abs(OUTPUTS * 10**6 / end - r["output_tok_s"]) < .00006, label + " throughput")
    return dict(span_us=end, slot_us=[wait, gen, before, after])


def boot(folder, label, arm):
    s, b, g, o, timings = [read(folder / (name + ".json")) for name in
                            ("summary", "boot", "graph", "observation", "timing")]
    mod = "mk_p0_3" if arm == "gold" else "rkf_" + arm
    check(s["tag"] == arm and s["registered"] == b["registration"] == b["npu_idle_before"] == 8
          and all(b[k] is True for k in ("installed", "patch", "complete"))
          and integer(s["kv_pages"], 1), label + " boot")
    check(b["command_fingerprint"] == COMMAND and re.fullmatch("[a-f0-9]{64}", b["service_log_sha256"]),
          label + " service identity")
    check(hashes(b["bin"], ["_" + mod + "_ext.cpython-312-aarch64-linux-gnu.so", "lib" + mod + "_kernels.so"])
          and (arm != "gold" or b["bin"] == V21), label + " binary identity")
    dates = [datetime.fromisoformat(v) for v in b["dates"]]
    check(len(dates) == 10 and all(v.utcoffset() is not None for v in dates) and sorted(dates) == dates,
          label + " timestamps")
    check(s["compiled_calls"] == {"3": 8, "85": 8} and b["graph_files"] == 16 and g["namespace"] == mod
          and hashes(g["backbone_sha256"], "01234567") and digest(g["topology"]) == TOPOLOGY
          and digest(b["normalized_backbone"]) == BACKBONES, label + " graph")
    counters = o["python_sum"]
    check(o["python_logs"] == 8 and set(counters) == COUNTERS and all(integer(v) for v in counters.values()),
          label + " Python counters")
    first, repeats, sizes = s["snapshots"], s["repeat_hashes"], o["final_characters"]
    check(len(first) == 4 and all(type(x["exact_match"]) is bool for x in first) and len(repeats) == 2
          and all(hashes(row, PROBES) for row in [{x["id"]: x["sha256"] for x in first}, *repeats])
          and len(sizes) == 3 and all(set(row) == PROBES and all(integer(n) for n in row.values()) for row in sizes),
          label + " probes")
    probes = dict(initial_exact=sum(x["exact_match"] for x in first),
                  repeat_matches=sum(row[x["id"]] == x["sha256"] for row in repeats for x in first),
                  empty_finals=sum(n == 0 for row in sizes for n in row.values()))
    check(len(s["rounds"]) == len(timings) == 2, label + " round count")
    for i, (r, t) in enumerate(zip(s["rounds"], timings, strict=True), 1):
        name = label + "/r" + str(i)
        check(r["run"] == "r" + str(i) and all(r[k] is True for k in ("complete", "per_id_exact", "hit_matches")),
              name + " workload")
        check(integer(r["drafts"], 1) and integer(r["accepted"]) and r["accepted"] <= 7 * r["drafts"]
              and integer(r["total_steps"], 1) and integer(r["preemptions"]) and duration([r]) > 0
              and abs(accept([r]) - F(str(r["mean_accept_len"]))) <= F(".00005"), name + " counters")
        r.update(timeline(r, t, name))
        check((dates[2 + 2*i] - dates[1 + 2*i]).total_seconds() + 1 >= r["duration_s"], name + " time window")
    return dict(first=dates[0], end=dates[-1], graph=g, binary=b["bin"], log=b["service_log_sha256"],
                rows=s["rounds"], kv=s["kv_pages"], probes=probes, python_sum=counters)


def pair(label, g, t, kv_g, kv_t):
    def rates(r):
        return F(str(r["output_tok_s"])), OUTPUTS / duration([r]), F(OUTPUTS * 10**6, r["span_us"])

    rg, rt = rates(g), rates(t)
    wins = [x > y for x, y in zip(rt, rg, strict=True)]
    high = [x > HISTORY for x in rt]
    amin = max(F("4.06"), F(".97") * accept([g]))
    return dict(pair=label, G_reported=float(rg[0]), T_reported=float(rt[0]),
                G_tok_s=float(rg[1]), T_tok_s=float(rt[1]), gain_pct=float(100 * (rt[1] / rg[1] - 1)),
                G_accept=float(accept([g])), T_accept=float(accept([t])), min_accept=float(amin),
                acceptance_ok=accept([t]) >= amin, kv_ok=kv_t >= max(37428, kv_g),
                no_preemption=g["preemptions"] == t["preemptions"] == 0,
                rounding_disagreement=len(set(wins)) > 1 or len(set(high)) > 1,
                wins_pair=all(wins), beats_history=all(high), both=all(wins) and all(high))


def collect(evidence, candidate):
    check(re.fullmatch("[a-z][a-z0-9]*", candidate) and candidate not in ("gold", "native"), "candidate tag")
    data = {k: boot(evidence / k, k, "gold" if k.startswith("g") else candidate) for k in PLAN}
    check(all(data[k]["end"] < data[j]["first"] for k, j in zip(PLAN, PLAN[1:])), "boot order or overlap")
    check(len({v["log"] for v in data.values()}) == 4, "duplicate service logs")
    for arm in ("g", "t"):
        for key in ("binary", "graph"):
            check(data[arm+"1"][key] == data[arm+"2"][key], arm + " changed " + key)
    detail = {r["detail_sha256"] for v in data.values() for r in v["rows"]}
    check(len(detail) == 8, "duplicate rounds")
    return data


def verify(evidence, candidate, prior=()):
    data = collect(evidence, candidate)
    old = set()
    for folder in prior:
        previous = {r["detail_sha256"] for f in folder.glob("*/summary.json") for r in read(f)["rounds"]}
        check(previous, "no historical records in " + folder.name)
        old.update(previous)
    return report(data, candidate, old)


def report(data, candidate, old):
    detail = {r["detail_sha256"] for v in data.values() for r in v["rows"]}
    check(not old.intersection(detail), "historical round reused")
    pairs = []
    for i in "12":
        g, t = data["g"+i], data["t"+i]
        for a, b in zip(g["rows"], t["rows"], strict=True):
            pairs.append(pair(i + "/" + a["run"], a, b, g["kv"], t["kv"]))
    arms = {k: data[k+"1"]["rows"] + data[k+"2"]["rows"] for k in "gt"}
    gains = [sum(g["slot_us"][i] - t["slot_us"][i] for g, t in zip(arms["g"], arms["t"], strict=True))
             / 12000000 for i in range(4)]
    return dict(candidate=candidate, history_tok_s=float(HISTORY), order=PLAN, prior_rounds_checked=len(old),
                boots={k: dict(**stats(v["rows"]), kv=v["kv"], probes=v["probes"],
                               python_sum=v["python_sum"]) for k, v in data.items()},
                totals={k: stats(rows) for k, rows in arms.items()},
                gain_pct=float(100 * (duration(arms["g"]) / duration(arms["t"]) - 1)),
                seconds_G_minus_T=dict(zip(("wait", "generation", "early_vacancy", "late_vacancy"), gains)),
                pairs=pairs, both_count=sum(p["both"] for p in pairs),
                stable_throughput=all(p["both"] for p in pairs),
                acceptance_ok=all(p["acceptance_ok"] for p in pairs),
                kv_ok=all(p["kv_ok"] for p in pairs),
                no_preemption=all(p["no_preemption"] for p in pairs),
                unverified=["semantic quality", "device fallback", "device ITL", "Amdahl"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="directory containing g1, t1, t2 and g2")
    parser.add_argument("--candidate", required=True, help="frozen candidate tag without rkf_")
    parser.add_argument("--prior", nargs="+", type=Path, default=[], help="earlier evidence directories")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.evidence, args.candidate, args.prior), indent=2, allow_nan=False))
    except OSError as e:
        parser.error("cannot read " + (Path(e.filename).name if e.filename else "a required record"))
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as e:
        parser.error(str(e))
