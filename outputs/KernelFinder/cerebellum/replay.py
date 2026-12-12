"""Replay archived decisions. Static evidence alone cannot admit or prune a plan."""
import json
import math
from pathlib import Path
import re
from statistics import median

from .feedback import digest, reduce_disassembly, TOOLS

ROOT = Path(__file__).resolve().parent / "evidence"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def is_hash(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None


def fingerprint(data):
    return digest(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(row, tag, base):
    a,b = row["samples_us"][base],row["samples_us"][tag]
    gains = [100*(1-y/x) for x,y in zip(a,b,strict=True)]
    gain = median(gains)
    fraction = sum(v>0 for v in gains)/len(gains)
    return dict(seed=row["seed"],median_gain_pct=gain,faster_fraction=fraction,
                passed=(gain>=5 and fraction>=.8))


def word_evidence(target, root=ROOT):
    require(target in TOOLS,"unsupported study")
    gpu = target=="nvidia_sm89"
    path = root/target
    study = load(path/"study.json")
    names = ["direct","integer","word"]+(["ptx"] if gpu else [])
    entry = "run" if gpu else "word_readout"
    require(study["schema"]=="rkf.paired.v1" and study["device"]["chip"]==target
            and study["boundary"]=="single_device_event" and study["key"]==15
            and study["input_shape"]==[64,4,4096] and study["warmup"]==10
            and set(study["objects"])==set(names),"protocol changed")
    objects = {}
    for tag in names:
        binding = study["objects"][tag]
        raw = (path/tag/"assembly.txt").read_text(encoding="utf-8")
        rec = load(path/tag/"feedback.json")
        check = reduce_disassembly(target,entry,raw,128 if gpu else None,0 if gpu else None)
        binary = rec["object_sha256"]
        check.update(origin="local_object",object_sha256=binary)
        require(rec==check and is_hash(binary) and is_hash(binding["source_sha256"])
                and is_hash(binding["loaded_sha256"]),"object, target or assembly mismatch")
        f = rec["static"]
        if gpu:
            require(binary==binding["loaded_sha256"] and is_hash(binding["ptx_sha256"])
                    and study["device"]["block"]==128 and f["registers"]==binding["driver_registers"],
                    "CUDA object or launch mismatch")
        else:
            require(binary==binding["embedded_sha256"] and type(binding["embedded_offset"]) is int
                    and binding["embedded_offset"]>0,"missing embedded AI Core object")
        objects[tag] = dict(instructions=f["instructions"],registers=f["registers"],
                            barriers=f["barriers"],waits=f.get("waits"),
                            static_local_ops=f["local_ops"],missing=f["missing"],
                            dependency_estimate=f["dependency_estimate"],
                            source_sha256=binding["source_sha256"],object_sha256=binary,
                            assembly_sha256=rec["assembly_sha256"])
    trials = study["trials"]
    require([t["seed"] for t in trials]==[1009,3011,5011],"missing or reused trial")
    for field in ("input_sha256","output_sha256"):
        require(all(is_hash(t[field]) for t in trials) and len({t[field] for t in trials})==3,
                "missing or repeated data hashes")
    for t in trials:
        require(t["checked_before_and_after"] is True and set(t["samples_us"])==set(names)
                and len(t["order"])==31 and all(sorted(order)==sorted(names) for order in t["order"]),
                "incomplete timing pair")
        for times in t["samples_us"].values():
            require(len(times)==31 and all(type(x) in (int,float) and math.isfinite(x) and x>0
                                           for x in times),"bad timings")
    for tag in names:
        objects[tag]["median_us"] = [median(t["samples_us"][tag]) for t in trials]
    # Match the consumer benchmark. The control is frozen by the screen only.
    base = min(names[:2],key=lambda x:objects[x]["median_us"][0])
    winner = min(names[2:],key=lambda x:objects[x]["median_us"][0])
    heldout = {tag:[paired(t,tag,base) for t in trials[1:]] for tag in names[2:]}
    passed = all(t["passed"] for t in heldout[winner])
    return dict(scope_sha256=fingerprint({k:v for k,v in study.items() if k!="trials"}),
                record_sha256=fingerprint(study),device=study["device"],boundary=study["boundary"],
                key=study["key"],input_shape=study["input_shape"],programs=objects,
                control=base,nominee=winner,heldout=heldout,clears_timing_threshold=passed,
                decision="confirm_in_graph" if passed else "retain_control",
                can_dispatch=False,can_prune=False,
                next_action="measure_graph_and_model" if passed else "preserve_controls_and_revisit_schedule")


def model_evidence():
    from ascend.p03.abba.model import report
    data = report()
    m = data["model"]
    require(not data["missing"] and m is not None and data["snapshots"] is not None,
            "incomplete model study")
    failed = [k for k in ("stable_throughput_win","acceptance_passed","kv_passed") if not m[k]]
    failed.extend(k for k in ("native_floor","extreme_passed") if not data[k])
    if m["preemptions"]:
        failed.append("preemptions")
    return dict(target="ascend_910b1",boundary="hot32_abba",baseline="v21",candidate="weave",
                record_sha256=fingerprint(data),decision=data["decision"],can_dispatch=False,
                failed=failed,unverified=data["require_external_review"],
                throughput=m["throughput"],paired_gain_pct=m["paired_gain_pct"],
                client_steps=m["client_steps"],snapshots=data["snapshots"],
                next_action="resolve_numerics_and_instrument_graph_before_retesting")
