"""Audit the instrumented ABBA experiment separately from official uninstrumented runs."""
from datetime import datetime
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from statistics import mean

from ..abba.model import TOKENS, digest
from ..forecast.graph import check
from ..forecast.model import LIMITS, explain, pool
from ..forecast.study import FIRST, checksum, model_rows, read
from .forecast import REMATCH, freeze
from .model import compare_drafts
from .shadow import pack
from .trace import WIDTH, load_boot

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
                live_slots=None, tail_vacancy=None, **LIMITS)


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
        path = folder/key/"counts.json.gz"
        blob = sha256(path.read_bytes()).hexdigest()
        check(blob == b["counts_sha256"], "trace changed")
        traces.add(blob)
        summary = read(folder/key/"summary.json")
        check(checksum(folder/key/"summary.json") == b["summary_sha256"] and summary["tag"] == tag,
              "summary changed")
        hashes.update(r["detail_sha256"] for r in summary["rounds"])
    check(len(hashes) == 8 and len(traces) == 4, "duplicate inputs")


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
    return dict(gold=x, candidate=y, delta=delta)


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


def review(folder=EVIDENCE):
    prediction = verified_estimate(folder)
    validate_boots(folder)
    records = {k: load_boot(folder, k, tag) for k, tag in ORDER.items()}
    groups = {k: records[k+"1"]+records[k+"2"] for k in "gb"}
    stats = {k: read(folder/k/"summary.json")["rounds"] for k in ORDER}
    by_arm = [pool(stats[k+"1"]+stats[k+"2"], TOKENS) for k in "gb"]
    errors = {}
    for kind, value in prediction["tok_s"].items():
        estimate = Q(value)
        errors[kind] = dict(estimate_tok_s=float(estimate),
                            mae_tok_s=mean(float(abs(estimate-pool(stats[k], TOKENS).rate))
                                           for k in ("b1", "b2")))
    rounds = {}
    for key, rows in records.items():
        for i, r in enumerate(rows, 1):
            rounds[f"{key}/r{i}"] = dict(**totals([r]), shadow=make_shadow(r), tail=r["tail"],
                                        draft_checks=r["draft_checks"])
    held_out = [row for key in ("b1", "b2", "g2") for row in records[key]]
    return dict(boundary="instrumented vLLM output iterations", historical=history(),
                paired=compare(groups["g"], groups["b"]),
                by_boot=[compare(records["g"+i], records["b"+i]) for i in "12"],
                ratios=explain(*by_arm), rounds=rounds, throughput_forecasts=errors,
                held_out_tail=score_tail(held_out), held_out_count=len(held_out),
                g2_drift=float(pool(stats["g2"], TOKENS).rate/pool(stats["g1"], TOKENS).rate-1),
                **LIMITS)
