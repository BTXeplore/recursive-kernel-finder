"""Recompute the frozen forecast and evaluate against complete, independent service boots."""
from collections import Counter
from fractions import Fraction as Q
import json
from statistics import mean, median

from ..abba.model import digest
from .graph import check
from .invariant_audit import diagnostics
from .model import LIMITS, pool
from .predict import proxy, score, seal
from .study import FIRST, ORDER, ROOT, TOKENS, checksum, device, events, model_rows, paired_report, read, study

REMATCH = ROOT/"rematch"
FROZEN_SHA256 = "f724a31a1a14888905004ea3c4f4e30c8c8de5eb7e94d093070525af8cb7bd2d"


def frozen_forecast(root=REMATCH):
    path = root/"frozen.json"
    check(checksum(path) == FROZEN_SHA256, "not the pre-run forecast")
    result = read(path)
    check(result == seal(root), "forecast did not replay")
    return result


def verify_topology(root, tags):
    reference = read(ROOT/"graph.json")
    fingerprints = {}
    for name in ORDER:
        rec = read(root/"evidence"/name/"graph.json")
        check(rec["topology"] == reference["topology"], "compiled dependency drift")
        ranks = rec["backbone_sha256"]
        check(set(ranks) == set("01234567") and all(map(digest, ranks.values())), "rank coverage")
        tag = tags[name[0]]
        check(rec.get("namespace") == ("mk_p0_3" if tag == "gold" else "rkf_"+tag), "graph operator")
        fingerprints[name] = ranks
    return dict(rank_exports=sum(map(len, fingerprints.values())),
                same_backbone_as_first=reference["backbone_sha256"] == fingerprints["g1"],
                identical_hashes_between_starts={k: fingerprints[k+"1"] == fingerprints[k+"2"]
                                                  for k in tags},
                side_counts=dict(Counter(reference["topology"]["sides"])),
                conditional_tp_calls=reference["topology"]["order"].count("tp"),
                measured_collectives=None)


def review(root=REMATCH):
    forecast = frozen_forecast(root)
    tags = study(root)["arms"]
    graph = verify_topology(root, {"g": "gold", "a": tags["A"], "b": tags["B"]})
    rows, _, _, _ = model_rows(root)
    training = model_rows(FIRST)[0]
    def details(groups):
        return {r["detail_sha256"] for records in groups.values() for r in records}

    check(details(rows).isdisjoint(details(training)), "calibration data reused")
    report = paired_report(root)
    audit = {}
    evidence = root/"evidence"
    saves = proxy(read(evidence/"chain.json"), list(tags.values()), read(ROOT/"graph.json"))
    for k, tag in tags.items():
        arm = k.lower()
        rec = diagnostics(events(evidence/("invariant"+arm)/"inv.jsonl"))
        obs = report["probes"][arm]
        lengths = obs["empty_answers"]
        checks = report["arms"][arm]
        # Eval tables also retain the original rounded public rates.
        official = [r["output_tok_s"] for r in rows[arm]]
        check(all((p["history"] == (v > 631.11) and p["same_host"] == (v > g["output_tok_s"]))
                  for v, g, p in zip(official, rows["g"], checks["pairs"], strict=True)),
              "rounding affects gate, manual review required")
        audit[arm] = dict(invariants=rec, empty_final_answers=sum(sum(lengths["b"+i]) for i in "12"),
                          baseline_empty_answers=sum(sum(lengths["a"+i]) for i in "12"),
                          proxy_wins=sum(v > 0 for v in saves[tag]),
                          median_step_saving_us=float(median(saves[tag])),
                          stable_throughput_win=checks["stable_throughput_win"],
                          acceptance_kv_no_preemption=checks["acceptance_pass"] and checks["kv_pass"]
                          and not (checks["preemptions"] or report["arms"]["g"]["preemptions"]))
    base = pool(rows["g"], TOKENS)
    scores = score(root, forecast)
    for key, entry in scores.items():
        p = forecast["predictions"][key]
        entry.update(point_tok_s=float(Q(p["point_tok_s"])),
                     naive_burst_tok_s=float(Q(p["burst_tok_s"])),
                     neutral_tok_s=float(Q(p["neutral_tok_s"])),
                     stress_tok_s=list(map(float, map(Q, p["tok_s"]))),
                     prediction=p["decision"])
    methods = {"point": "point_tok_s", "neutral": "neutral_tok_s", "burst": "naive_burst_tok_s"}
    mae = {k: dict(per_candidate=mean(s["abs_error"][k] for s in scores.values()),
                   per_boot=mean(abs(s[field]-boot["tok_s"]) for s in scores.values() for boot in s["boots"]))
           for k, field in methods.items()}
    reversals = {}
    for label in ("a", "b"):
        d = report["arms"][label]["decomposition"]
        reversals[label] = dict(faster_step_longer_accept_slower_run=(
            d["faster_step_slower_run"] and Q(d["length_ratio"]) > 1),
            slower_step_faster_run=Q(d["wall_ratio"]) > 1 and Q(d["rate_ratio"]) > 1)
    return dict(decision="retain_v21", graph=graph, scores=scores, mae_tok_s=mae,
                reversals=reversals,
                service=report, device=device(root), checks=audit,
                reference_tok_s=float(base.rate), graph_fallbacks=None,
                reason="Independent numerical, graph fallback, device ITL and Amdahl gates remain open.",
                **LIMITS)


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
