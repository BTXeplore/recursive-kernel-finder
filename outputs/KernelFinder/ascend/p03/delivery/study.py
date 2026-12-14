"""Audit the instrumented ABBA experiment separately from official uninstrumented runs."""
from datetime import datetime
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from statistics import mean

from ..abba.model import TOKENS, digest, snapshot_report, validate
from ..forecast.graph import check
from ..forecast.model import LIMITS, explain, pool
from ..forecast.study import FIRST, checksum, model_rows, read
from .forecast import REMATCH, freeze
from .model import compare_drafts, step_budget
from .shadow import pack
from .trace import WIDTH, load_boot
from .witness import budget_witness, witness

FROZEN = "110536876125fff13d203b8905564eb39da73de252c07c128bc2332d4432b466"
EVIDENCE = Path(__file__).parent/"evidence"
ORDER = {"g1": "gold", "b1": "optb", "b2": "optb", "g2": "gold"}
COUNTS = ("steps", "output_events", "internal_gaps", "pre_tail_vacancy", "tail_vacancy",
          "drafts", "events_minus_drafts", "accepted", "wall_us")


def history():
    result = {}
    for p in (FIRST, REMATCH):
        rows = model_rows(p)[0]
        result[p.name] = compare_drafts(*(pool(rows[k], TOKENS) for k in "gb"))
    return dict(studies=result, boundary="draft trials and reported iterations only",
                live_slots=None, tail_vacancy=None, non_identifiability=witness(),
                budget_counterexample=budget_witness(), **LIMITS)


def verified_estimate(folder):
    path = folder/"frozen.json"
    check(checksum(path) == FROZEN, "unknown forecast")
    data = read(path)
    check(data == freeze(folder), "prediction inputs changed")
    return data


def validate_boots(folder):
    boots = read(folder/"boots.json")
    previous = read(REMATCH/"evidence/boots.json")
    check(set(boots) == set(ORDER), "incomplete ABBA")
    hashes, traces = set(), set()
    last = None
    for key, tag in ORDER.items():
        b = boots[key]
        dates = [datetime.fromisoformat(v) for v in b["dates"]]
        check(len(dates) >= 8 and dates == sorted(dates) and all(d.tzinfo for d in dates)
              and (last is None or dates[0] >= last), "order or overlap")
        last = dates[-1]
        check(b["registration"] == b["npu_idle_before"] == 8 and b["graph_files"] == 16
              and digest(b["service_log_sha256"]), "boot evidence")
        check(b["command_fingerprint"] == previous[key]["command_fingerprint"] and
              b["bin"] == previous[key]["bin"], "different command or binary")
        check(b["instrumented_sha256"] == "f31056fbf47a6a139d9ad48b08d1ad33e7a3d78dac2563ee66c30b775fbd7347",
              "observer version")
        graphs = b["graphs"]
        check(set(graphs) == {"backbone", "dspark_head"} and
              all(set(g) == set("01234567") and all(map(digest, g.values())) for g in graphs.values()),
              "missing rank exports")
        old = read(REMATCH/"evidence"/key/"graph.json")
        check(graphs["backbone"] == old["backbone_sha256"], "different backbone graph")
        path = folder/key/"counts.json.gz"
        blob = sha256(path.read_bytes()).hexdigest()
        check(blob == b["counts_sha256"], "trace changed")
        traces.add(blob)
        summary = read(folder/key/"summary.json")
        check(checksum(folder/key/"summary.json") == b["summary_sha256"] and summary["tag"] == tag,
              "summary changed")
        check(checksum(folder/key/"observation.json") == b["observation_sha256"], "observation changed")
        hashes.update(r["detail_sha256"] for r in summary["rounds"])
    check(len(hashes) == 8 and len(traces) == 4, "duplicate inputs")
    for old in (FIRST, REMATCH):
        seen = {r["detail_sha256"] for arm in model_rows(old)[0].values() for r in arm}
        check(seen.isdisjoint(hashes), "calibration data reused")
    return dict(backbones_matching_rematch=8*len(boots),
                draft_hashes_match_between_boots={arm: boots[arm+"1"]["graphs"]["dspark_head"] ==
                                                 boots[arm+"2"]["graphs"]["dspark_head"]
                                                 for arm in ("b","g")})


def totals(rows):
    t = {k: sum(r[k] for r in rows) for k in COUNTS}
    slots = t["steps"]*WIDTH
    t["emission_fill"] = t["output_events"]/slots
    t["tail_fraction_of_vacancy"] = (t["tail_vacancy"]/(slots-t["output_events"])
                                      if slots > t["output_events"] else None)
    t["tokens_per_emission"] = len(rows)*TOKENS/t["output_events"]
    t["tok_s"] = len(rows)*TOKENS*1e6/t["wall_us"]
    return t


def compare(g, b):
    x, y = totals(g), totals(b)
    delta = {k: y[k]-x[k] for k in COUNTS}
    check(sum(delta[k] for k in COUNTS[1:5]) == WIDTH*delta["steps"], "slot difference")
    w1, w2 = (Q(r["wall_us"], r["steps"]) for r in (x, y))
    effects = {"step_cost": (w2-w1)*(x["steps"]+y["steps"])/2}
    for k in COUNTS[1:5]:
        effects[k] = (w1+w2)*delta[k]/(2*WIDTH)
    check(sum(effects.values()) == delta["wall_us"], "wall accounting")
    return dict(gold=x, candidate=y, delta=delta,
                symmetric_wall_us={k: str(v) for k,v in effects.items()})


def make_shadow(row):
    witness = pack(row["lifetimes"], WIDTH)
    fit = witness["balanced"]
    return dict(first_observed=witness["first_observed"], longest_first=witness["longest_first"],
                lower=fit["lower"], feasible=fit["achievable"], proven_optimal=fit["optimal"],
                offline_only=True)


def score_tail(rows):
    result = {}
    for method in ("aggregate", "common_rate", "per_request", "adaptive"):
        samples = [r["tail"] for r in rows]
        if any(t[method+"_steps"] is None or t[method+"_ns"] is None for t in samples):
            result[method] = None
            continue
        result[method] = dict(mae_steps=mean(abs(t[method+"_steps"]-t["actual_steps"]) for t in samples),
                              mae_ms=mean(abs(t[method+"_ns"]-t["api_remaining_ns"]) for t in samples)/1e6)
    return result


def summarize(records):
    rounds = {}
    for key, rows in records.items():
        for i, r in enumerate(rows, 1):
            rounds[f"{key}/r{i}"] = dict(**totals([r]), shadow=make_shadow(r), tail=r["tail"],
                                        draft_checks=r["draft_checks"])
    return rounds


def pilot(folder=EVIDENCE):
    prediction = verified_estimate(folder)
    rows = load_boot(folder, "g1", "gold")
    return dict(boundary="G1 calibration only", rounds=summarize({"g1": rows}),
                projection_tok_s={k:float(Q(v)) for k,v in prediction["tok_s"].items()},
                held_out_count=0, held_out_tail=None, paired=None, **LIMITS)


def gates(folder):
    """Apply prior per-round performance criteria descriptively, without promoting a kernel."""
    records = {k: read(folder/k/"summary.json") for k in ORDER}
    repeats = {k: validate(v, ORDER[k]) for k, v in records.items()}
    observations = {k.replace("g", "a"): read(folder/k/"observation.json") for k in ORDER}
    probes = snapshot_report(observations)
    empty = {arm: sum(sum(probes["empty_answers"][key+i]) for i in "12")
             for arm, key in (("gold", "a"), ("candidate", "b"))}
    pairs = []
    for i in "12":
        for g, b in zip(records["g"+i]["rounds"], records["b"+i]["rounds"], strict=True):
            x, y = pool([g], TOKENS), pool([b], TOKENS)
            comparison = explain(x, y)
            budget = step_budget(x, y.wall)
            passed = comparison["history"] and comparison["same_host"]
            check(passed == (y.steps <= budget["max_steps_both"]), "threshold disagreement")
            check(comparison["history"] == (b["output_tok_s"] > 631.11) and
                  comparison["same_host"] == (b["output_tok_s"] > g["output_tok_s"]),
                  "rounding changed gate")
            pairs.append(dict(boot=i, run=b["run"], gold_tok_s=g["output_tok_s"],
                              candidate_tok_s=b["output_tok_s"], steps=y.steps,
                              max_steps_at_observed_cost=budget["max_steps_both"], **comparison))
    kv_floor = max(37428, *(records["g"+i]["kv_pages"] for i in "12"))
    return dict(pairs=pairs, paired_wins=sum(p["same_host"] for p in pairs),
                above_631_11=sum(p["history"] for p in pairs),
                all_four_above_both=all(p["same_host"] and p["history"] for p in pairs),
                acceptance_passed=all(p["acceptance"] for p in pairs),
                kv_passed=min(records["b"+i]["kv_pages"] for i in "12") >= kv_floor,
                preemptions=sum(r["preemptions"] for v in records.values() for r in v["rounds"]),
                empty_final_answers=empty, out_of_each=probes["total_per_arm"],
                self_matches=repeats, graph_fallbacks=probes["graph_fallbacks"],
                qualifies_as_uninstrumented_run=False)


def score_throughput(predictions, launches):
    """Two held-out boots. Every constant prediction between them minimizes MAE."""
    lower, upper = sorted(launches)
    optimum = (upper-lower)/2
    result = {}
    for method, value in predictions.items():
        estimate = Q(value)
        errors = [estimate-observed for observed in launches]
        mae = sum(map(abs, errors))/2
        check(mae >= optimum and (mae == optimum) == (lower <= estimate <= upper), "L1 interval")
        result[method] = dict(estimate_tok_s=float(estimate), mae_tok_s=float(mae),
                              signed_errors_tok_s=list(map(float, errors)),
                              within_minimizer_interval=mae == optimum)
    return dict(forecasts=result, observed_tok_s=list(map(float, launches)),
                minimizer_interval_tok_s=[float(lower),float(upper)],
                min_constant_mae_tok_s=float(optimum))


def review(folder=EVIDENCE):
    prediction = verified_estimate(folder)
    graph_checks = validate_boots(folder)
    records = {k: load_boot(folder, k, tag) for k, tag in ORDER.items()}
    groups = {k: records[k+"1"]+records[k+"2"] for k in "gb"}
    stats = {k: read(folder/k/"summary.json")["rounds"] for k in ORDER}
    by_arm = [pool(stats[k+"1"]+stats[k+"2"], TOKENS) for k in "gb"]
    errors = score_throughput(prediction["tok_s"], [pool(stats[k], TOKENS).rate for k in ("b1","b2")])
    forecasts = errors.pop("forecasts")
    rounds = summarize(records)
    held_out = [row for key in ("b1", "b2", "g2") for row in records[key]]
    return dict(boundary="instrumented vLLM output iterations", historical=history(),
                gates=gates(folder), graphs=graph_checks, paired=compare(groups["g"], groups["b"]),
                by_boot=[compare(records["g"+i], records["b"+i]) for i in "12"],
                ratios=explain(*by_arm), rounds=rounds, throughput_forecasts=forecasts, throughput_scoring=errors,
                held_out_tail=score_tail(held_out), held_out_count=len(held_out),
                g2_drift=float(pool(stats["g2"], TOKENS).rate/pool(stats["g1"], TOKENS).rate-1),
                **LIMITS)


if __name__ == "__main__":
    import json
    print(json.dumps(review(), indent=2, allow_nan=False))
