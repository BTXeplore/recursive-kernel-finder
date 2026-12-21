"""Deterministic, CPU-only audit. No model code or device log is executed."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from freeze import encoded, freeze, project
from select_trial import PREV, TAGS, load, require, select
from cert import post_cert
from ascend.p03.forecast.reversal import forecast_reversal, pool
from ascend.p03.forecast.lattice import assess
from ascend.p03.delivery.model import step_budget
from ascend.p03.forecast.model import Work
from ascend.p03.representation.post import price_0731
from ascend.p03.representation.ports import describe
sys.path.insert(0, str(PREV / "protocol"))
import replay as prior
import verify as audit

FORECAST = "8ff408c4186831bd94898927fd8d0063cd2fac33fcbbf58fb0776f1f7bca9885"
COMMIT_DATE = datetime.fromisoformat("2026-12-21T07:14:00+00:00")


def validate_screen():
    nomination = select()
    require(encoded(nomination) == (HERE / "LOCK.json").read_bytes(), "lock mismatch")
    control = load((HERE / "screen/controls.json").read_bytes())
    direct = load((HERE / "screen/direct.json").read_bytes())
    expected = dict(control)
    for k in ("sources", "binaries"):
        expected[k] = {tag: control[k][tag] for tag in TAGS}
    require(audit.digest(direct) == audit.digest(expected), "direct build and control mismatch")
    record = load((HERE / "cert/post.json").read_bytes())
    post_cert.validate(record)
    for tag, observed in record["observed"]["arms"].items():
        src = control["sources"][tag]
        prefix = "mk_p0_3" if tag == "gold" else "rkf_" + tag
        require(observed["sha256"] == dict(build=src["CMakeLists.txt"], binding=src[prefix+"_binding.cpp"],
                                           kernel=src[prefix+"_kernel.cpp"]), "wrong post source")
    return nomination, control


def sealed():
    sealed_data = (HERE / "FORECAST.json").read_bytes()
    require(sha256(sealed_data).hexdigest() == FORECAST and encoded(freeze()) == sealed_data,
            "forecast identity")
    return load(sealed_data)


def score_pair(projection, history, candidate):
    baseline = projection["baseline"]
    measured = vars(pool([candidate], audit.OUTPUTS))
    grid = assess(baseline, history)
    result = forecast_reversal(baseline, history=history, candidate=measured,
                               frozen_sha256=projection["forecast"]["frozen_sha256"])
    obs = result.pop("observed")
    require(result == projection["forecast"], "projection drift")
    conditional = step_budget(Work(**baseline), Work(**measured).wall)
    headroom = conditional["max_steps_both"] - measured["steps"]
    require((headroom >= 0) == (obs["same_host"] and obs["history"]), "strict step budget")
    return dict(observed=obs, grid=grid, forecast=result, baseline=baseline, candidate=measured,
                post_run_budget=conditional, step_headroom=headroom,
                joint_hit=obs["in_joint_set"] if grid["joint_scorable"] else None,
                rate_hit=obs["in_rate_union"] if grid["rate_scorable"] else None)


def paired(data, i, before):
    # T2 is scored two ways. Project G1 to T2 without seeing G2, then use
    # its matched G2 to account for time differences after both trials.
    scores = {}
    for j, (p, row) in enumerate(zip(before["projections"], data[f"t{i}"]["rows"], strict=True), 1):
        scores[f"{i}/r{j}"] = score_pair(p, before["history"], row)
    return scores


def verify_slot():
    from device.slot0 import PLAN
    script = (HERE / "device/slot0.py").read_bytes()
    require(sha256(script).hexdigest() == "9798fc8406320ed1d0df5e636569a9408d414061fc7e593c0b2503d2de1edbad",
            "device experiment source")
    raw = load((HERE / "device/slot0.json").read_bytes())
    n = 4096
    arm = dict(elements=sum(m for _, m, _ in PLAN)*4*n,
               wrong_direction_mismatches=2*n, violations_even_s0=[n//2, n//2],
               bf16_mismatches_per_call=[0]*len(PLAN),
               branch={k: dict(bf16_mismatches=0, sum_mismatches=0) for k in ("full", "fixed")})
    expected = dict(ok=True, mode="npu_eager", slot=0, dtype="bf16", n=n, calls=PLAN,
                    arms={"v21": arm, "r2sub": arm})
    require(encoded(raw) == encoded(expected), "slot 0 witness failed")
    return dict(elements_per_arm=arm["elements"], bf16_mismatches=0, tested_arms=list(raw["arms"]),
                wrong_direction_mismatches=2*n, violations_even_s0=arm["violations_even_s0"],
                mode=raw["mode"], can_dispatch=False)


def collect():
    prior.inputs(PREV)
    old = audit.collect(PREV / "evidence", "row2")
    previous = {r["detail_sha256"] for v in old.values() for r in v["rows"]} | prior.HISTORY
    require(len(previous) == 22, "invalid previous history")
    lock, control = validate_screen()
    name = lock["nominee"]
    data = audit.collect(HERE / "evidence", name)
    require(data["g1"]["first"] > old["g2"]["end"], "reused history")
    # Compare to the first READY timestamp. The service may be loading during sealing.
    ready = audit.read(HERE / "evidence/t1/boot.json")["dates"][1]
    require(data["g1"]["end"] < COMMIT_DATE < datetime.fromisoformat(ready), "forecast not before T1 ready")
    graph_reports = {}
    for label, boot in data.items():
        tag = "gold" if label.startswith("g") else name
        require(control["binaries"][tag] == boot["binary"], "binary drift")
        graph = boot["graph"]
        ports = describe(graph)
        require(ports["archive_match"], "unknown graph")
        graph_reports[label] = price_0731(bridge=84, graph=graph)
    require(len({r["graph"]["ports_sha256"] for r in graph_reports.values()}) == 1, "port drift")
    report = audit.report(data, name, previous)
    frozen = sealed()
    prospective = {**paired(data, 1, frozen), **paired(data, 2, frozen)}
    matched = {**paired(data, 1, frozen), **paired(data, 2, project(data["g2"]["rows"]))}
    for p in report["pairs"]:
        obs = matched[p["pair"]]["observed"]
        require(not p["rounding_disagreement"] and (obs["same_host"], obs["history"], obs["acceptance"]) ==
                (p["wins_pair"], p["beats_history"], p["acceptance_ok"]), "clock or label mismatch")
    base, trial = (pool([r for i in "12" for r in data[k+i]["rows"]], audit.OUTPUTS) for k in "gt")
    delta = base.wall - trial.wall
    saved = delta*(base.steps+trial.steps)/2
    count = (base.steps-trial.steps)*(base.wall+trial.wall)/2
    require(saved+count == base.elapsed_us-trial.elapsed_us, "accounting")
    report.update(slot_zero=verify_slot(), windows={k: [v["first"].isoformat(), v["end"].isoformat()] for k, v in data.items()},
                  proxy_confirmed=lock["proxy_confirmed"], ports=graph_reports,
                  reversal_count=sum(r["observed"]["reversal"] is not None for r in matched.values()),
                  blinded_g1=prospective, matched_g1_g2=matched,
                  elapsed_saved_us=dict(price=str(saved), count=str(count), total=str(saved+count)),
                  throughput_and_counters_pass=all(report[k] for k in
                      ("stable_throughput", "acceptance_ok", "kv_ok", "no_preemption")),
                  quality_equivalence=None, can_dispatch=False, authorizes_speed_claim=False)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emit", action="store_true")
    args = p.parse_args()
    result = collect()
    if args.emit:
        print(encoded(result).decode(), end="")
    else:
        require(encoded(result) == (HERE / "grade.json").read_bytes(), "grade changed")
        print(json.dumps({k: result[k] for k in ("candidate", "gain_pct", "both_count", "reversal_count",
                         "throughput_and_counters_pass", "quality_equivalence", "can_dispatch")}))
