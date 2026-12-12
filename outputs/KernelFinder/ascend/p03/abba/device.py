"""Recompute selection and validation independently from model throughput."""
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median
import json

from instruction_lab.consumer.pencil import linear_conflict
from ..cases import fuzz
from ..lanes import certificate
from ..report import require, timings, zero
from ..select_plan import DEV, SWEEP, checked, gain

ROOT = Path(__file__).parent / "evidence"


def read(root, name):
    return [json.loads(line) for line in (root/(name+"3.jsonl")).read_text(encoding="utf8").splitlines()]


def scores(cases, contenders, paired_key, anchor="gold"):
    out = {}
    for name in contenders:
        benefits = [gain(r[paired_key][name],r[paired_key][anchor]) for r in cases]
        focus = [v for r,v in zip(cases,benefits,strict=True) if r["m"]==96 and r["side"] in ("A","B")]
        total, decode = median(benefits), median(focus)
        out[name] = dict(all_pct=total, focus_pct=decode, score=(total+decode)/2,
                         wins=sum(x>0 for x in benefits), worst_pct=min(benefits))
    return out


def select(root=ROOT):
    methods = ("gold","combo","braid","weave")
    rows = list(checked(root/"scout3.jsonl", DEV[:9], methods, 4137, 16))
    dev = scores(rows, methods[1:], "group_cold")
    return max(("braid","weave"), key=lambda k:dev[k]["score"]), dev


def regression(root, tag):
    dirty = [(m,s,"normal" if m else "zero",True) for s in "ABC"
             for m in (20000,3073,3072,1537,385,384,64,15,0,8)]
    info = {}
    for label, seed, cases in (("fuzz",2137,list(fuzz(2137))), ("dirty",9931,dirty)):
        records = read(root,label)
        for j,(r,spec) in enumerate(zip(records,cases,strict=True)):
            m,side,profile,graph = spec
            require(r["m"]==m and r["side"]==side and r["profile"]==profile and r["graph"] is graph
                    and r["seed"]==seed+j and r["repeat"]==1, "unexpected shape or seed")
            err = r["errors"][tag]
            require(zero(err) and (err[4] is None)==(side in "BC")
                    and (err[5] is None)==(side in "AB"), "output mismatch")
        info[label] = len(records)
    rows = read(root,"frozen")
    require(len(rows)==32 and not rows[0]["timing"], "frozen cases")
    for i,r in enumerate(rows):
        require(r["case"]==i and zero(r["delta"]), "frozen error")
        if i:
            require(set(r["timing"])=={"native","gold",tag}, "missing comparator")
            for t in r["timing"].values():
                timings([t[k] for k in ("cold_p50_us","cold_p95_us","hot_p50_us")],3)
    def ratios(name):
        return [r["timing"][tag]["cold_p50_us"]/r["timing"][name]["cold_p50_us"]
                for r in rows[1:]]
    info["frozen"] = dict(checked=len(rows), nonempty=len(rows)-1,
                          wins_vs_gold=sum(q<1 for q in ratios("gold")),
                          losses_vs_native=sum(q>1 for q in ratios("native")),
                          worst_vs_gold_pct=100*(max(ratios("gold"))-1))
    return info


def invariants(root):
    rows = read(root,"inv")
    require(Counter(k for k,_,_ in rows)==dict(enumerate((12,6,4,7,1,10,2,8,8,12),1)),
            "missing invariant")
    require(all(v is True for k,_,v in rows if 3<=k<=6), "failed invariant")
    values = {}
    for extreme in (True,False):
        samples = [v["residual"] for k,_,v in rows if k==1 and v["extreme"] is extreme]
        require(len(samples)==6 and all(isfinite(x) and x>=0 for x in samples), "marginal errors")
        values["extreme" if extreme else "normal"] = max(samples)
    # Round down by more than the single-precision accumulation uncertainty
    # of four positive terms whose sum is near one.
    require(values["extreme"]>=0.04505, "re-evaluate conservative lower endpoint")
    values["affine_conflict"] = linear_conflict("0.045","0.00001",[1]*4,["1.3e-6"]*4)
    values["cross_shape_fp32"] = max(v["max_abs"][1][4] for k,_,v in rows if k==2)
    values["allocated_delta"] = [v["delta"] for k,_,v in rows if k==7]
    values["fp64_max_rel_l2"] = [max(c) for c in zip(
        *(v["rel_l2"] for k,_,v in rows if k==10),strict=True)]
    return values


def device(root=ROOT):
    tag, dev = select(root)
    require(tag=="weave", "selection drift")
    independent = list(checked(root/"audit3.jsonl",SWEEP,("gold","native","combo",tag),6221,1,50))
    repeated = list(checked(root/"repeat3.jsonl",DEV[:9],("gold","combo",tag),9011,16,50))
    return dict(nomination=tag, broadcast=certificate(), development=dev,
                single=scores(independent,(tag,"combo"),"cold"),
                repeated=scores(repeated,(tag,"combo"),"group_cold"),
                vs_combo=scores(repeated,(tag,),"group_cold","combo"),
                invariants=invariants(root), **regression(root,tag))


if __name__=="__main__":
    print(json.dumps(device(),indent=2,allow_nan=False))
