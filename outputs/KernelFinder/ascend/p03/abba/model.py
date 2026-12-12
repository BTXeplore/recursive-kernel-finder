"""Gate a complete, pre-specified A1/B1/B2/A2 study. Never impute missing arms."""
from itertools import chain
import json
import re
from statistics import median

from .device import ROOT, device
from .observe import COUNTERS, IDS
from ..report import require, timings

ORDER = ("a1","b1","b2","a2")
TOKENS = 48*1024
HISTORICAL = 631.11


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}",value) is not None


def validate(data, tag):
    require(data["tag"]==tag and data["registered"]==8, "wrong service or rank count")
    require(data["compiled_calls"]=={"3":8,"85":8}, "wrong graph coverage")
    require(type(data["kv_pages"]) is int and data["kv_pages"]>0, "no KV evidence")
    snapshots = {r["id"]:r["sha256"] for r in data["snapshots"]}
    require(len(data["snapshots"])==4 and set(snapshots)==IDS
            and all(map(digest,snapshots.values())), "missing snapshot")
    repeats = data["repeat_hashes"]
    require(len(repeats)==2 and all(set(r)==set(snapshots) and all(map(digest,r.values())) for r in repeats),
            "missing repeats")
    require([row["run"] for row in data["rounds"]]==["r1","r2"], "wrong round order")
    for r in data["rounds"]:
        require(all(r[key] is True for key in ("complete","per_id_exact","hit_matches")), "workload drift")
        timings([r["output_tok_s"],r["step_itl_ms"]["p50"],r["duration_s"],r["mean_accept_len"]],4)
        require(all(type(r[k]) is int and r[k]>=0 for k in ("drafts","accepted","preemptions"))
                and r["drafts"]>0 and r["accepted"]<=7*r["drafts"], "invalid counters")
        require(abs(1+r["accepted"]/r["drafts"]-r["mean_accept_len"]) < 1e-4, "accept length mismatch")
        require(abs(r["duration_s"]*r["output_tok_s"]-TOKENS)<1, "token count mismatch")
        require(type(r["total_steps"]) is int and r["total_steps"]>0,"bad step count")
        require(digest(r["detail_sha256"]), "missing details")
    return [sum(h[k]==v for k,v in snapshots.items()) for h in repeats]


def step_breakdown(a,b):
    """Separate work per reported step from wall time per step. No attribution to a kernel."""
    def stats(rows):
        steps = sum(row["total_steps"] for row in rows)
        return dict(steps=steps, tokens_per_step=TOKENS*len(rows)/steps,
                    ms_per_step=1000*sum(row["duration_s"] for row in rows)/steps)

    x,y = stats(a),stats(b)
    return dict(gold=x,weave=y, work_ratio=y["tokens_per_step"]/x["tokens_per_step"],
                wall_time_ratio=y["ms_per_step"]/x["ms_per_step"])


def snapshot_report(info):
    """These observations can identify missing answers but cannot prove coherence."""
    require(set(info)==set(ORDER),"incomplete observations")
    empty = {}
    for k,s in info.items():
        counts = s["python_sum"]
        require(s["python_logs"]==8 and set(counts)==set(COUNTERS)
                and all(type(v) is int and v>=0 for v in counts.values()),"invalid Python counters")
        rows = s["final_characters"]
        require(len(rows)==3 and all(set(r)==IDS and all(type(n) is int and n>=0 for n in r.values())
                                     for r in rows),"invalid snapshot lengths")
        empty[k] = [sum(n==0 for n in r.values()) for r in rows]
    return dict(empty_answers=empty, total_per_arm=24,
                python_calls=sum(s["python_sum"]["calls"] for s in info.values()),
                graph_fallbacks=None)


def compare(records):
    require(tuple(records)==ORDER,"missing or reordered boots")
    matches = {name:validate(rec,"gold" if name.startswith("a") else "weave")
               for name,rec in records.items()}
    digests = [r["detail_sha256"] for data in records.values() for r in data["rounds"]]
    require(len(set(digests))==8, "reused request details")
    def samples(arm):
        return list(chain.from_iterable(records[arm+i]["rounds"] for i in ("1","2")))
    a,b = samples("a"),samples("b")
    throughput = [TOKENS*len(rows)/sum(r["duration_s"] for r in rows) for rows in (a,b)]
    wins = [100*(y["output_tok_s"]/x["output_tok_s"]-1) for x,y in zip(a,b,strict=True)]
    accept = min(y["mean_accept_len"]/x["mean_accept_len"] for x,y in zip(a,b,strict=True))
    itl = [median(r["step_itl_ms"]["p50"] for r in rows) for rows in (a,b)]
    same_host = all(w>0 for w in wins)
    history = all(r["output_tok_s"]>HISTORICAL for r in b)
    kv_floor = max(37428,records["a1"]["kv_pages"],records["a2"]["kv_pages"])
    return dict(throughput=throughput, net_gain_pct=100*(throughput[1]/throughput[0]-1),
                paired_gain_pct=wins, clears_same_host=same_host, clears_history=history,
                stable_throughput_win=same_host and history, client_step_itl_p50=itl,
                acceptance_ratio_min=accept, min_accept_length=min(r["mean_accept_len"] for r in b),
                acceptance_passed=accept>=.97 and all(r["mean_accept_len"]>=4.06 for r in b),
                client_steps=step_breakdown(a,b),
                paired_steps=[step_breakdown([x],[y]) for x,y in zip(a,b,strict=True)],
                min_kv_pages=min(rec["kv_pages"] for rec in records.values()),
                kv_passed=min(records[k]["kv_pages"] for k in ("b1","b2"))>=kv_floor,
                preemptions=sum(r["preemptions"] for r in a+b), self_matches=matches)


def report(root=ROOT):
    single = device(root)
    missing = [name for name in ORDER if not (root/(name+".json")).is_file()]
    study = compare({name:json.loads((root/(name+".json")).read_text(encoding="utf-8"))
                     for name in ORDER}) if not missing else None
    path = root/"observations.json"
    snapshots = snapshot_report(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None
    # Hard checks still fail on the pinned benchmark. Success on throughput
    # can never automatically clear an unknown accuracy or timing requirement.
    return dict(device=single, model=study, snapshots=snapshots, missing=missing, decision="retain_v21",
                native_floor=single["frozen"]["losses_vs_native"]==0,
                extreme_passed=single["invariants"]["extreme"]<=1e-5,
                require_external_review=["coherence","fallbacks_in_graph","hardware_ITL","Amdahl"])


if __name__=="__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
