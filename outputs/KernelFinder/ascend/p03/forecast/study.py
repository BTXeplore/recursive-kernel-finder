"""Replay frozen v21/A/B experiments. Device timing and whole-model votes stay separate."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from ..abba.model import TOKENS, digest, snapshot_report, validate
from ..cases import fuzz
from ..select_plan import DEV, SWEEP, checked, gain
from .graph import check
from .model import LIMITS, explain, pool, rational

ROOT = Path(__file__).resolve().parent
FIRST = ROOT / "first"
ORDER = ("g1", "a1", "b1", "b2", "a2", "g2")


def read(p):
    return json.loads(p.read_bytes())


def events(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def checksum(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def study(root):
    meta = read(root/"experiment.json")
    check(checksum(root/"PROTOCOL.md") == meta["protocol_sha256"], "protocol drift")
    check(tuple(meta["service_order"]) == ORDER and meta["baseline"] == "v21", "study order")
    check(meta["workload"] == dict(model="DeepSeek-V4-Flash-0731 W4A8", hardware="8x Ascend 910B1",
          tp=8, ep=8, spec="DSpark7", batch=12, run="hot32", tokens=TOKENS, rounds=2), "workload")
    check(set(meta["arms"]) == {"A", "B"} and len(set(meta["arms"].values()) | {"gold"}) == 3,
          "arm identity")
    return meta


def model_rows(root):
    meta = study(root)
    tags = {"g": "gold", "a": meta["arms"]["A"], "b": meta["arms"]["B"]}
    e = root/"evidence"
    boots = read(e/"boots.json")
    check(set(boots) == set(ORDER) and len({b["command_fingerprint"] for b in boots.values()}) == 1,
          "different client or launch configuration")
    previous = None
    launches, repeats = {}, {}
    for name in ORDER:
        tag = tags[name[0]]
        b = boots[name]
        times = [datetime.fromisoformat(s) for s in b["dates"]]
        check(len(times) >= 8 and times == sorted(times) and all(d.tzinfo for d in times)
              and (previous is None or times[0] >= previous), "overlap or boot order")
        previous = times[-1]
        lib = "mk_p0_3" if tag == "gold" else "rkf_"+tag
        check(len(b["bin"]) == 2 and b["bin"].get("lib"+lib+"_kernels.so") == meta["device_binaries"][tag]
              and all(map(digest, b["bin"].values())) and b["bin"] == boots[name[0]+"1"]["bin"],
              "different executable")
        check(b["registration"] == b["npu_idle_before"] == 8 and b["graph_files"] == 16
              and digest(b["service_log_sha256"]) and digest(b["command_fingerprint"]), "boot")
        launches[name] = read(e/name/"summary.json")
        repeats[name] = validate(launches[name], tag)
    rows = {k: [r for i in "12" for r in launches[k+i]["rounds"]] for k in tags}
    check(len({r["detail_sha256"] for group in rows.values() for r in group}) == 12, "reused round")
    observations = {k: snapshot_report({arm+i: read(e/i0/"observation.json")
                    for arm in "ab"
                    for i in "12" for i0 in [("g" if arm == "a" else k)+i]}) for k in "ab"}
    return rows, launches, repeats, observations


def paired_report(root):
    rows, records, repeats, obs = model_rows(root)
    pooled = {arm: pool(group, TOKENS) for arm, group in rows.items()}
    base = pooled["g"]
    floor = max(37428, *(records["g"+i]["kv_pages"] for i in "12"))
    result = {}
    for k, arm in rows.items():
        pairs = [explain(pool([g], TOKENS), pool([r], TOKENS))
                 for g, r in zip(rows["g"], arm, strict=True)]
        stable = all(p["history"] and p["same_host"] for p in pairs)
        result[k] = dict(work=vars(pooled[k]), tok_s=float(pooled[k].rate),
                         rounds=[float(pool([r], TOKENS).rate) for r in arm],
                         pairs=pairs, decomposition=explain(base, pooled[k]),
                         wins=sum(p["same_host"] for p in pairs),
                         history_wins=sum(p["history"] for p in pairs),
                         stable_throughput_win=stable, acceptance_pass=all(p["acceptance"] for p in pairs),
                         kv_pass=min(records[k+i]["kv_pages"] for i in "12") >= floor,
                         preemptions=sum(r["preemptions"] for r in arm))
    return dict(arms=result, self_matches=repeats, probes=obs,
                device_step_itl=None, amdahl=None, **LIMITS)


def sweep(e, arms, name):
    path, rows, seed, repeat, count = {
        "dev": ("dev1/development", DEV[:9], 12141, 16, 31),
        "single": ("hold1/holdout", SWEEP, 23947, 1, 50),
        "burst": ("burst1/burst", DEV[:9], 7261, 16, 50),
    }[name]
    records = list(checked(e/(path+".jsonl"), rows, ["gold", *arms], seed, repeat, count))
    check([(r["m"], r["side"]) for r in records] == [(n, s) for n in rows for s in "ABC"], "case order")
    return records


def device(root):
    meta = study(root)
    e = root/"evidence"
    tags = meta["arms"]
    dev_tags = {"A": "plaina", "B": "optb"}
    stats = {"A": {}, "B": {}}
    for name in ("dev", "single", "burst"):
        methods = dev_tags if name == "dev" else tags
        records = sweep(e, methods.values(), name)
        key = "cold" if name == "single" else "group_cold"
        for arm, tag in methods.items():
            gains = [gain(r[key][tag], r[key]["gold"]) for r in records]
            stats[arm][name+"_pct"] = median(gains)
            stats[arm][name+"_96_AB_pct"] = median(v for v, r in zip(gains, records, strict=True)
                                                   if r["m"] == 96 and r["side"] in "AB")
    dirty = [(m, s, "normal" if m else "zero", True) for s in "ABC"
             for m in (20000, 3073, 3072, 1537, 385, 384, 64, 15, 0, 8)]
    for label, cases, seed in (("fuzz", list(fuzz(9551)), 9551), ("dirty", dirty, 3449)):
        recs = events(e/(label+"1")/(label+".jsonl"))
        for j, (r, (m, side, profile, graph)) in enumerate(zip(recs, cases, strict=True)):
            check((r["m"], r["side"], r["profile"], r["seed"]) == (m, side, profile, seed+j)
                  and r["graph"] is graph and r["repeat"] == 1, "case drift")
            check(set(r["errors"]) == set(tags.values()), "missing comparison")
            for delta in r["errors"].values():
                outputs(delta, side)
    for arm in tags:
        frozen = events(e/("fixed"+arm.lower())/"frozen.jsonl")
        check([x["case"] for x in frozen] == list(range(32)), "missing frozen cases")
        for row in frozen:
            outputs(row["delta"])
        inv = events(e/("invariant"+arm.lower())/"inv.jsonl")
        check(Counter(k for k, _, _ in inv) == dict(enumerate((12,6,4,7,1,10,2,8,8,12), 1)),
              "invariant coverage")
        check(all(v is True for k, _, v in inv if 3 <= k <= 6), "invariant mismatch")
        res = [val for k, _, val in inv if k == 1]
        check(all(rational(v["residual"]) >= 0 and type(v["extreme"]) is bool for v in res), "residual")
        stats[arm].update(fuzz=109, dirty=30, fixed=32,
                          extreme_residual=max(v["residual"] for v in res if v["extreme"]),
                          normal_residual=max(v["residual"] for v in res if not v["extreme"]))
    return stats


def outputs(delta, side=None):
    check(len(delta) == 6 and all(type(d) in (float, int) and d == 0 for d in delta[:4])
          and all(d is None or type(d) in (float, int) and d == 0 for d in delta[4:]), "six outputs")
    if side:
        check((delta[4] is None) == (side in "BC") and (delta[5] is None) == (side in "AB"), "readers")


def counterexample(root=FIRST):
    stats = device(root)["B"]
    report = paired_report(root)
    arm = report["arms"]["b"]
    check(stats["burst_pct"] > 0 and arm["decomposition"]["faster_step_slower_run"],
          "no reversal")
    return dict(device=stats, paired=arm, baseline=report["arms"]["g"]["work"],
                refutes=["burst speedup implies higher throughput",
                         "less wall time per scheduler step implies higher throughput"],
                **LIMITS)
