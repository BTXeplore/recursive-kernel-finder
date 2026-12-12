"""Rebuild the single-device and model decisions. Never promote from an inner loop."""
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .select_plan import DEV, SWEEP, checked, gain, nominate

ROOT = Path(__file__).parent / "evidence"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def lines(name):
    return [json.loads(s) for s in (ROOT / (name + ".jsonl")).read_text(encoding="utf8").splitlines()]


def require(flag, label):
    if not flag:
        raise ValueError(label)


def timings(values, n):
    require(len(values) == n and all(type(x) in (int, float) and isfinite(x) and x > 0 for x in values),
            "invalid timings")
    return values


def zero(errors):
    return len(errors) == 6 and all(type(x) in (int, float) and x == 0 for x in errors[:4]) and all(
        x is None or (type(x) in (int, float) and x == 0) for x in errors[4:])


def paired(data):
    out = []
    for r in data:
        t = r["cold"]
        obj = {"m": r["m"], "side": r["side"], "median_us": {}, "p95_us": {}}
        for k, values in t.items():
            obj["median_us"][k] = round(median(values), 4)
            obj["p95_us"][k] = sorted(values)[47]
        obj["benefit_pct"] = round(gain(t["combo"], t["gold"]), 4)
        obj["vs_native_pct"] = round(gain(t["combo"], t["native"]), 4)
        obj["wins"] = sum(a < b for a, b in zip(t["combo"], t["gold"], strict=True))
        out.append(obj)
    return {"median_gain_pct": median(x["benefit_pct"] for x in out),
            "worst_gain_pct": min(x["benefit_pct"] for x in out),
            "wins_vs_native": sum(x["vs_native_pct"] > 0 for x in out),
            "cases": out}


def single():
    s = nominate(ROOT)
    tag = s["nomination"]
    require(tag == "combo", "selection drift")
    methods = ("gold", "native", tag)
    for name, seed in (("confirm", 7001), ("audit", 9203)):
        s[name] = paired(checked(ROOT / (name+".jsonl"), SWEEP, methods, seed, 1, 50))
    repeated = list(checked(ROOT / "repeat.jsonl", DEV[:9], methods, 8011, 16, 50))
    s["group_16_gain_pct"] = median(gain(r["group_cold"][tag], r["group_cold"]["gold"])
                                    for r in repeated)
    f = lines("frozen")
    require([r["case"] for r in f] == list(range(32)) and not f[0]["timing"] and
            all(zero(r["delta"]) for r in f), "incomplete or inaccurate frozen cases")
    for r in f[1:]:
        require(set(r["timing"]) == set(methods), "frozen controls")
        for values in r["timing"].values():
            timings([values[k] for k in ("cold_p50_us", "cold_p95_us", "hot_p50_us")], 3)
    frozen = [r["timing"] for r in f[1:]]
    ratios = [r[tag]["cold_p50_us"]/r["gold"]["cold_p50_us"] for r in frozen]
    s["frozen"] = dict(cases=32, timed=len(ratios), wins=sum(x < 1 for x in ratios),
                       max_slowdown_pct=100*(max(ratios)-1),
                       losses_vs_native=sum(r[tag]["cold_p50_us"] > r["native"]["cold_p50_us"] for r in frozen))
    for name, count in (("fuzz", 109), ("dirty", 30)):
        records = lines(name)
        require(len(records) == count and [r["seed"] for r in records] == list(range(2026, 2026+count))
                and all(zero(r["errors"][tag]) for r in records), name)
        if name == "dirty":
            require([r["m"] for r in records] == [20000, 3073, 3072, 1537, 385, 384, 64, 15, 0, 8]*3,
                    "wrong shape sequence")
        s[name] = count
    inv = lines("invariants")
    require(Counter(a[0] for a in inv) == dict(enumerate((12, 6, 4, 7, 1, 10, 2, 8, 8, 12), 1)),
            "missing invariants")
    for extreme in (False, True):
        residuals = [v["residual"] for k, _, v in inv if k == 1 and v["extreme"] is extreme]
        require(len(residuals) == 6 and all(isfinite(x) and x >= 0 for x in residuals), "marginals")
        s["extreme" if extreme else "normal"] = max(residuals)
    s["min_entry_change_for_extreme"] = max(0, s["extreme"]-1e-5)/4
    s["cross_shape_fp32_max_abs"] = max(v["max_abs"][1][4] for k, _, v in inv if k == 2)
    s["pooled_graph_bytes_delta"] = [v["delta"] for k, _, v in inv if k == 7]
    s["fp64_max_rel_l2"] = [max(col) for col in zip(*(v["rel_l2"] for k, _, v in inv if k == 10), strict=True)]
    graph, profile = read("graph85-us"), read("msprof-us")
    for label, v, length, skip in [("graph85", graph, 50, 0), ("kernel", profile, 5102, 852)]:
        # Two eager correctness launches, ten warm graphs, 50 * 85 timed invocations.
        a, b = (timings(v[k], length)[skip:] for k in ("gold", tag))
        s[label] = dict(gold_us=median(a), candidate_us=median(b),
                        ratio_of_medians_gain_pct=100*(1-median(b)/median(a)))
    return s


def model(s):
    gold, candidate = (read(k+"-model") for k in ("gold", s["nomination"]))
    for rec in (gold, candidate):
        require(rec["registered"] == 8 and len(rec["snapshots"]) == 4, "registration or snapshots")
        require(rec.get("compiled_calls") == {"85": 8, "3": 8}, "compiled call sites")
        for r in rec["snapshots"]:
            require(len(r["sha256"]) == 64 and r["len"] > 0, "missing deterministic output")
        require(len(rec["rounds"]) == 2 and rec["kv_pages"] > 0, "missing hot32 round")
        for r in rec["rounds"]:
            require(all(r[k] is True for k in ("complete", "per_id_exact", "hit_matches")), "incomplete run")
            timings([r["output_tok_s"], r["step_itl_ms"]["p50"], r["mean_accept_len"]], 3)
            require(abs((r["accepted"]/r["drafts"] + 1) - r["mean_accept_len"]) < 1e-4, "acceptance metric")
            require(abs(r["duration_s"]*r["output_tok_s"] - 48*1024) < 1, "token accounting")
    repeats = candidate["repeat_hashes"]
    ids = {r["id"]: r["sha256"] for r in candidate["snapshots"]}
    require(len(repeats) == 2 and all(set(h) == set(ids) for h in repeats), "incomplete self comparison")
    a, b = gold["rounds"], candidate["rounds"]
    snapshots = {r["id"]: r["sha256"] for r in gold["snapshots"]}
    require(set(snapshots) == {r["id"] for r in candidate["snapshots"]} and len(snapshots) == 4, "different prompts")
    throughput = [median(r["output_tok_s"] for r in rows) for rows in (a, b)]
    itl = [median(r["step_itl_ms"]["p50"] for r in rows) for rows in (a, b)]
    return dict(throughput=throughput, throughput_gain_pct=100*(throughput[1]/throughput[0]-1),
                itl_p50=itl, itl_gain_pct=100*(1-itl[1]/itl[0]),
                candidate_min_accept=min(r["mean_accept_len"] for r in b),
                accept_ratio=min(c["mean_accept_len"]/g["mean_accept_len"]
                                 for g, c in zip(a, b, strict=True)),
                self_matches=[sum(v == ids[k] for k, v in h.items()) for h in repeats],
                snapshot_historical_matches=sum(r["exact_match"] for r in candidate["snapshots"]),
                preemptions=sum(r["preemptions"] for r in b), kv_pages=candidate["kv_pages"],
                snapshot_matches=sum(r["sha256"] == snapshots[r["id"]] for r in candidate["snapshots"]))


def report():
    s = single()
    s["model"] = model(s)
    gates = {"extreme_sinkhorn": s["extreme"] <= 1e-5,
             "cross_shape_cast": s["cross_shape_fp32_max_abs"] <= 1.3e-6,
             "frozen_native": not s["frozen"]["losses_vs_native"],
             "accept": s["model"]["candidate_min_accept"] >= 4.06 and s["model"]["accept_ratio"] >= .97,
             "coherence_review_verified": None,
             "frozen_within_2pct": s["frozen"]["max_slowdown_pct"] <= 2,
             "same_machine_throughput": s["model"]["throughput_gain_pct"] > 0,
             "kv_pages": s["model"]["kv_pages"] >= 37428,
             "no_preemption": s["model"]["preemptions"] == 0,
             "step_itl": s["model"]["itl_gain_pct"] > 0,
             "exceeds_historical_throughput": s["model"]["throughput"][1] > 631.11,
             "fallback_count_verified": None, "amdahl_realization_verified": None}
    s["checks"] = gates
    s["decision"] = "retain_baseline" if not all(gates.values()) else "review_for_promotion"
    return s


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
