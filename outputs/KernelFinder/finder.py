"""Resumable local CUDA boundary search. Use --help for commands."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import fmean
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

HERE = Path(__file__).resolve().parent
BASE_REGIONS = ("residual_norm","gate")
REGIONS = (*BASE_REGIONS,"norm_add_norm")
KNOWN_MODELS = {"gemma4_unified_text","gemma4_text","qwen2"}
AUTO_CASE_LIMIT = 7


def encode(value):
    return json.dumps(value, ensure_ascii=False,allow_nan=False)


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fingerprint():
    import regions
    cp = regions.cp
    dev = cp.cuda.Device()
    bus = cp.cuda.runtime.deviceGetPCIBusId(dev.id)
    if isinstance(bus,bytes): bus = bus.decode()
    info = subprocess.check_output(["nvidia-smi","-i",bus,"--query-gpu=uuid,name,driver_version",
                                    "--format=csv,noheader"],text=True).strip()
    return {"gpu":info,"cupy":cp.__version__,"cuda_runtime":cp.cuda.runtime.runtimeGetVersion(),
            "regions_sha256":file_hash(HERE/"regions.py"),"base_probe_sha256":file_hash(HERE.parent/"kernel_boundary_probe.py")}


def connect(path):
    path.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(path/"search.sqlite3",timeout=30)
    db.row_factory = sqlite3.Row
    db.executescript("""
    PRAGMA foreign_keys=ON;
    CREATE TABLE IF NOT EXISTS targets(name TEXT PRIMARY KEY, profile TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, target TEXT REFERENCES targets,
      region TEXT NOT NULL, rows INTEGER NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
      attempts INTEGER NOT NULL DEFAULT 0, origin TEXT NOT NULL, result TEXT, error TEXT,
      UNIQUE(target,region,rows,stage));
    CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, stamp TEXT DEFAULT CURRENT_TIMESTAMP, message TEXT);
    CREATE TABLE IF NOT EXISTS adapters(target TEXT REFERENCES targets, region TEXT, sha256 TEXT,
      PRIMARY KEY(target,region));
    CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY, value INTEGER);
    CREATE TABLE IF NOT EXISTS cache_audits(id INTEGER PRIMARY KEY, job_id INTEGER NOT NULL REFERENCES jobs(id),
      recorded_at TEXT DEFAULT CURRENT_TIMESTAMP, result TEXT NOT NULL);
    """)
    return db


@contextmanager
def worker_lock(path,name="worker.lock"):
    lock = (path/name).open("a+b")
    try:
        if not lock.seek(0,2): lock.write(b"0"); lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("已有 worker 正在使用搜索库或本机的 GPU 测量时段。") from exc
        yield
    finally:
        lock.close()


def event(db, message):
    db.execute("INSERT INTO events(message) VALUES(?)",(message,))


def queue(db,target,region,rows,stage,origin):
    if region=="norm_add_norm" or region.startswith("recipe/"):
        cpu=profile(db,target).get("backend")=="cpu"
        filename="cpu_backend.py" if cpu else "pointwise.py" if region.startswith("recipe/") else "norm_add_norm.py"
        version=file_hash(HERE/filename)
        db.execute("INSERT OR IGNORE INTO adapters VALUES(?,?,?)",(target,region,version))
        if db.execute("SELECT sha256 FROM adapters WHERE target=? AND region=?",(target,region)).fetchone()[0]!=version:
            raise ValueError("扩展探针版本已变化，请登记新目标。")
    db.execute("INSERT OR IGNORE INTO jobs(target,region,rows,stage,origin) VALUES(?,?,?,?,?)",
               (target,region,rows,stage,origin))


def profile(db,name):
    row = db.execute("SELECT profile FROM targets WHERE name=?",(name,)).fetchone()
    if row is None: raise ValueError(f"未知目标 {name}")
    return json.loads(row[0])


def check_shape(model,region,rows):
    if model.get("backend")=="cpu" and region!="norm_add_norm":
        raise ValueError("当前 CPU 后端支持 norm_add_norm。")
    recipes=model.get("recipes",{})
    if region not in REGIONS and region not in recipes: raise ValueError(f"未登记区域 {region}")
    width = model["intermediate_size" if region == "gate" else "hidden_size"]
    if region in recipes: width=recipes[region]["cols"]
    if region=="norm_add_norm" and not model["model_type"].startswith("gemma4"):
        raise ValueError("双归一化相邻区域仅在 Gemma 4 的计算图上登记。")
    if rows<1 or rows>4096 or width*rows>16_777_216:
        raise ValueError("超出此探针的输入范围，每个输入限 16,777,216 个元素及 4096 行。")
    if region=="gate" and model["activation"] not in ("silu","gelu_pytorch_tanh"):
        raise ValueError(f"该门控激活尚无验证器 {model['activation']}")


def register(db,args):
    src = args.config.resolve()
    data = json.loads(src.read_text(encoding="utf-8"))
    cfg = data.get("text_config",data)
    kind = cfg.get("model_type")
    if kind not in KNOWN_MODELS:
        raise ValueError(f"架构 {kind} 尚未登记。请先核对算子公式并添加该架构的适配。")
    if args.backend=="cpu":
        if not kind.startswith("gemma4"):
            raise ValueError("当前 CPU 后端对应 Gemma 4 的双 RMSNorm 区域。")
        import cpu_backend
        environment=cpu_backend.fingerprint()
    else:
        environment=fingerprint()
    model = {"config":str(src),"config_sha256":file_hash(src),"model_type":kind,
             "hidden_size":int(cfg["hidden_size"]),"intermediate_size":int(cfg["intermediate_size"]),
             "activation":cfg.get("hidden_activation") or cfg.get("hidden_act"),
             "epsilon":float(cfg["rms_norm_eps"]),"dtype":"float32","environment":environment}
    if args.backend=="cpu": model["backend"]="cpu"
    if min(model["hidden_size"],model["intermediate_size"])<5 or not 0<model["epsilon"]<1:
        raise ValueError("模型维度或 RMSNorm epsilon 无效")
    existing = db.execute("SELECT profile FROM targets WHERE name=?",(args.target,)).fetchone()
    if existing:
        original = json.loads(existing[0])
        if any(v!=original.get(k) for k,v in model.items()):
            raise ValueError("同名目标的配置或环境已变化，请用新目标名保存这轮实验。")
    else:
        db.execute("INSERT INTO targets VALUES(?,?)",(args.target,encode(model)))
    for rows in args.rows:
        for region in (("norm_add_norm",) if args.backend=="cpu" else BASE_REGIONS):
            check_shape(model,region,rows)
            queue(db,args.target,region,rows,"screen","initial")


def boundaries(db, *, target=None, region=None):
    groups={}
    query="SELECT target,region,rows,id,stage,json_extract(result,'$.edges') AS edges FROM jobs WHERE stage IN ('confirm','repeat') AND status='done'"
    params=[]
    if target is not None:
        query+=" AND target=?"
        params.append(target)
    if region is not None:
        query+=" AND region=?"
        params.append(region)
    rows=db.execute(query+" ORDER BY rows,id",params)
    for r in rows:
        for edge,v in json.loads(r["edges"]).items():
            points=groups.setdefault((r["target"],r["region"],edge),{})
            points.setdefault(r["rows"],{})[r["stage"]]=(v["action"],r["id"])
    brackets=[]
    for (target,region,edge),points in groups.items():
        previous=None
        for n,tests in points.items():
            action,jid=tests["confirm"]
            repeat=tests.get("repeat")
            if action=="uncertain" or (repeat and repeat[0]!=action): continue
            current={"rows":n,"action":action,"confirm":jid,"repeat":repeat[1] if repeat else None}
            if previous and previous["action"]!=action:
                brackets.append({"target":target,"region":region,"edge":edge,"low":previous,"high":current})
            previous=current
    return brackets


def next_interior(lo,hi,seen):
    """Maximize distance to the nearest tested size on the logarithmic axis."""
    tested=sorted({lo,hi} | {p for p in seen if lo<p<hi})
    best,score=None,-1.0
    for left,right in zip(tested,tested[1:]):
        # Inside a gap only its endpoints can be nearest. Their log distances
        # meet at sqrt(left*right); check both neighboring integers for ties.
        m=math.isqrt(left*right)
        for n in (m,m+1):
            if left<n<right:
                distance=min(abs(math.log(n/left)),abs(math.log(n/right)))
                if distance>score:
                    best,score=n,distance
    return best


def refine(db,target,region):
    bounds=boundaries(db,target=target,region=region)
    seen={r[0] for r in db.execute("SELECT rows FROM jobs WHERE target=? AND region=? AND stage='screen'",(target,region))}
    used=db.execute("SELECT count(*) FROM jobs WHERE target=? AND region=? AND stage='screen' AND origin LIKE 'transition %'",(target,region)).fetchone()[0]
    limit=boundary_budget(db)
    for b in bounds:
        lo,hi=b["low"]["rows"],b["high"]["rows"]
        for n in (lo,hi): queue(db,target,region,n,"repeat",f"independent boundary check {lo}..{hi}")
        if used>=limit or hi/lo<=1.10: continue
        # Bisect the largest remaining gap, including any previously ambiguous probes.
        pending=db.execute("SELECT 1 FROM jobs WHERE target=? AND region=? AND stage IN ('screen','confirm') AND rows>? AND rows<? AND status IN ('queued','running')",
                           (target,region,lo,hi)).fetchone()
        if pending: continue
        mid=next_interior(lo,hi,seen)
        if mid is None: continue
        queue(db,target,region,mid,"screen",f"transition {lo}..{hi}")
        seen.add(mid)
        used+=1


def boundary_budget(db):
    row=db.execute("SELECT value FROM settings WHERE name='boundary_budget'").fetchone()
    return row[0] if row else AUTO_CASE_LIMIT


def can_narrow(db,b):
    lo,hi=b["low"]["rows"],b["high"]["rows"]
    if hi/lo<=1.10 or hi-lo<2: return False
    seen=db.execute("SELECT count(*) FROM jobs WHERE target=? AND region=? AND stage='screen' AND rows>? AND rows<?",
                    (b["target"],b["region"],lo,hi)).fetchone()[0]
    return seen<hi-lo-1


def wider_regions(db):
    # Gemma's residual add also touches the producer's post-attention norm.
    # Test ownership of that add against both neighboring norms.
    found=db.execute("SELECT id,target,rows,result FROM jobs WHERE stage='confirm' AND region='residual_norm' AND status='done'").fetchall()
    for item in found:
        if json.loads(item["result"])["decision"]!="regional_gain": continue
        if profile(db,item["target"])["model_type"].startswith("gemma4"):
            queue(db,item["target"],"norm_add_norm",item["rows"],"screen",f"extend winner #{item['id']} upstream")


def opportunities(db,target=None):
    groups = {}
    used = set()
    for job in db.execute("SELECT target,region,rows,stage,status,result FROM jobs WHERE stage!='engine'"):
        t,r,n = job["target"],job["region"],job["rows"]
        used.add((t,r,n))
        if target and target!=t: continue
        if job["stage"]=="confirm" and job["status"]=="done":
            d=json.loads(job["result"])["versus_reference"]
            groups.setdefault((t,r),[]).append((n,d["saved_us"]))
    candidates=[]
    for (t,r),known in groups.items():
        for n in (2,4,8,32,64,256,512,1024):
            if (t,r,n) in used: continue
            try: check_shape(profile(db,t),r,n)
            except ValueError: continue
            neighbor=min(known,key=lambda pair:abs(math.log2(pair[0]/n)))
            candidates.append((len(known),-neighbor[1],abs(math.log2(neighbor[0]/n)),t,r,n,neighbor[0]))
    return [{"id":i+1,"target":t,"region":r,"rows":n,"stage":"screen","origin":f"extend neighborhood of {near} rows"}
            for i,(_,__,___,t,r,n,near) in enumerate(sorted(candidates)[:16])]


def attach_engine(db,args):
    model = profile(db,args.target)
    if model.get("backend")=="cpu": raise ValueError("整机 A/B 当前绑定 CUDA 版 llama.cpp。")
    exe,gguf = args.exe.resolve(),args.gguf.resolve()
    sys.path.insert(0,str(HERE.parents[1]/"work"/"compiler_deps"))
    from gguf import GGUFReader
    reader = GGUFReader(str(gguf))
    architecture = reader.fields["general.architecture"].contents()
    matching_arch = {"gemma4_unified_text":"gemma4","gemma4_text":"gemma4","qwen2":"qwen2"}[model["model_type"]]
    if architecture!=matching_arch or reader.fields[f"{architecture}.embedding_length"].contents()!=model["hidden_size"]:
        raise ValueError("GGUF 架构或隐藏维度与登记目标不一致。")
    engine = {"exe":str(exe),"gguf":str(gguf),"exe_sha256":file_hash(exe),"gguf_sha256":file_hash(gguf),
              "backend_sha256":file_hash(exe.parent/"ggml-cuda.dll"),"probe_sha256":file_hash(HERE/"engine_probe.py")}
    if "engine" in model and model["engine"]!=engine:
        old=model["engine"]
        if any(v!=old.get(k) for k,v in engine.items() if k!="probe_sha256"):
            raise ValueError("已登记不同的引擎，请使用新目标名。")
        active=db.execute("SELECT 1 FROM jobs WHERE target=? AND stage='engine' AND status IN ('running','queued')",(args.target,)).fetchone()
        if active: raise ValueError("已有待执行的旧版本引擎实验，请另建目标。")
        # Keep the original verifier identity alongside historical measurements.
        for row in db.execute("SELECT id,result FROM jobs WHERE target=? AND stage='engine' AND status='done'",(args.target,)).fetchall():
            result=json.loads(row["result"])
            result.setdefault("probe_sha256",old["probe_sha256"])
            db.execute("UPDATE jobs SET result=? WHERE id=?",(encode(result),row["id"]))
    model["engine"] = engine
    db.execute("UPDATE targets SET profile=? WHERE name=?",(encode(model),args.target))
    for variant in args.switch:
        queue(db,args.target,variant,0,"engine","whole-model A/B")


def build_files(exe):
    root=Path(exe).parent
    files={Path(exe),*root.glob("ggml*.dll"),*root.glob("llama*.dll")}
    return {p.name:file_hash(p) for p in sorted(files)}


def attach_build(db,args):
    model=profile(db,args.target)
    if "engine" not in model: raise ValueError("先用 attach-engine 绑定参考引擎和 GGUF。")
    if model["engine"]["probe_sha256"]!=file_hash(HERE/"engine_probe.py"):
        raise ValueError("请先重新执行 attach-engine，登记当前验证器版本。")
    if args.evidence is not None:
        row=db.execute("SELECT target,stage,status FROM jobs WHERE id=?",(args.evidence,)).fetchone()
        if not row or tuple(row)!=(args.target,"confirm","done"): raise ValueError("证据编号必须是本目标的已复测区域。")
    exe=args.candidate.resolve(strict=True)
    reference=build_files(model["engine"]["exe"])
    candidate=build_files(exe)
    spec={"exe":str(exe),"files":candidate,"reference_files":reference,"evidence":args.evidence,
          "identical":candidate==reference}
    name="build/"+args.label
    builds=model.setdefault("builds",{})
    if name in builds and builds[name]!=spec: raise ValueError("此构建标签已使用，请指定新标签。")
    builds[name]=spec
    db.execute("UPDATE targets SET profile=? WHERE name=?",(encode(model),args.target))
    queue(db,args.target,name,0,"engine","A/A noise control" if spec["identical"] else f"candidate build; evidence {args.evidence}")


def import_recipe(db,args):
    model=profile(db,args.target)
    if model.get("backend")=="cpu": raise ValueError("逐元素 JSON 配方目前使用 CUDA 后端。")
    import pointwise
    src=Path(model["config"])
    if file_hash(src)!=model["config_sha256"]: raise ValueError("登记目标的配置文件已变化。")
    cfg=json.loads(src.read_text(encoding="utf-8"))
    spec=json.loads(args.file.read_text(encoding="utf-8-sig"))
    recipe=pointwise.resolve(spec,cfg.get("text_config",cfg))
    name="recipe/"+args.label
    recipes=model.setdefault("recipes",{})
    if name in recipes and recipes[name]!=recipe: raise ValueError("此配方名称已使用，请换一个标签。")
    recipes[name]=recipe
    db.execute("UPDATE targets SET profile=? WHERE name=?",(encode(model),args.target))
    for n in args.rows:
        check_shape(model,name,n)
        queue(db,args.target,name,n,"screen","declarative recipe")


def audit_cache(db,path,args):
    if args.rounds<5: raise ValueError("缓存对照至少需要五轮。")
    with worker_lock(path), worker_lock(Path(tempfile.gettempdir()),"codex-kernel-finder-gpu.lock"):
        import cache_audit
        records=[]
        for jid in dict.fromkeys(args.ids):
            job=db.execute("SELECT * FROM jobs WHERE id=?",(jid,)).fetchone()
            if not job or job["region"]!="norm_add_norm" or job["stage"] not in ("confirm","repeat") or job["status"]!="done":
                raise ValueError(f"#{jid} 必须是已完成的双 RMSNorm 复测。")
            model=profile(db,job["target"])
            if model.get("backend","cuda")!="cuda" or model["environment"]!=fingerprint():
                raise ValueError("缓存对照需要与原实验相同的 CUDA 后端和设备。")
            adapter=db.execute("SELECT sha256 FROM adapters WHERE target=? AND region=?",(job["target"],job["region"])).fetchone()
            if not adapter or adapter[0]!=file_hash(HERE/"norm_add_norm.py"):
                raise ValueError("原内核版本已变化。")
            result=cache_audit.run(model,json.loads(job["result"]),args.rounds,args.seed+job["rows"])
            result.update(job_id=jid,target=job["target"],device=model["environment"],audit_sha256=file_hash(cache_audit.__file__),
                          kernel_sha256=adapter[0])
            records.append(result)
        with db:
            for result in records:
                cur=db.execute("INSERT INTO cache_audits(job_id,result) VALUES(?,?)",(result["job_id"],encode(result)))
                result["audit_id"]=cur.lastrowid
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=path,delete=False) as f:
            json.dump(records,f,ensure_ascii=False,indent=2)
            tmp=Path(f.name)
        tmp.replace(path/"cache-audit.json")
        write_snapshot(db,path)
        print(encode([{"job":r["job_id"],"audit_id":r["audit_id"],"treatments":r["treatments"]} for r in records]))


def snapshot(db):
    targets = {r["name"]:json.loads(r["profile"]) for r in db.execute("SELECT * FROM targets")}
    jobs = []
    for row in db.execute("SELECT * FROM jobs ORDER BY id"):
        job = dict(row)
        data = json.loads(job.pop("result") or "{}")
        if job["stage"]=="confirm" and data:
            job.update({k:data[k] for k in ("selected","decision","versus_reference","edges")})
        if job["stage"]=="repeat" and data:
            job.update({k:data[k] for k in ("decision","edges")})
        if job["stage"]=="engine" and data:
            job.update({k:data[k] for k in ("decision","gain_pct","token_matches","token_total","median_decode_tok_s")})
        jobs.append(job)
    retests={(j["target"],j["region"],j["rows"]):j for j in jobs if j.get("decision")=="boundary_recheck"}
    for j in jobs:
        if j["stage"]!="confirm" or "edges" not in j: continue
        again=retests.get((j["target"],j["region"],j["rows"]))
        if again:
            j["recheck_id"]=again["id"]
            j["disputed_edges"]=[k for k,v in j["edges"].items() if v["action"]!=again["edges"][k]["action"]]
    audits=[]
    latest={}
    series={}
    for a in db.execute("""SELECT id,job_id,recorded_at,json_extract(result,'$.target') AS target,
                           json_extract(result,'$.rows') AS rows,json_extract(result,'$.edge') AS edge,
                           json_extract(result,'$.audit_sha256') AS version,json_extract(result,'$.seed') AS seed,
                           json_extract(result,'$.blocks') AS blocks,json_extract(result,'$.treatments') AS treatments
                           FROM cache_audits ORDER BY id"""):
        audit=dict(a)
        audit["actions"]={k:v["action"] for k,v in json.loads(audit.pop("treatments")).items()}
        audits.append(audit)
        key=(audit["target"],audit["rows"],audit["edge"],audit["version"],audit["blocks"])
        series.setdefault(key,[]).append(audit)
        latest[audit["target"],audit["rows"]]=series[key]
    cache_map=[]
    for (target,rows),group in sorted(latest.items()):
        treatments={}
        for condition in ("steady24","reused","after_sweep"):
            by_seed={}
            for audit in group:
                if condition in audit["actions"]:
                    by_seed.setdefault(audit["seed"],set()).add(audit["actions"][condition])
            votes=[next(iter(values)) if len(values)==1 else "variable" for values in by_seed.values()]
            counts={k:votes.count(k) for k in sorted(set(votes))}
            verdict=next(iter(counts)) if len(counts)==1 and len(votes)>=2 else "variable" if len(counts)>1 else "unconfirmed"
            treatments[condition]={"verdict":verdict,"seed_counts":counts}
        # A reversal compares one invocation on each side; the 24-copy graph
        # is useful context but has a different amortization regime.
        reversal={treatments[c]["verdict"] for c in ("reused","after_sweep")}=={"join","cut"}
        case={"target":target,"rows":rows,"treatments":treatments,"single_call_reversal":reversal,
              "audits":[a["id"] for a in group]}
        if reversal:
            # Expected latency in a two-case mixture uses means, not medians.
            # Each seed provides an independent estimate of the crossing.
            crossings={}
            for a in group:
                measured=json.loads(db.execute("SELECT result FROM cache_audits WHERE id=?",(a["id"],)).fetchone()[0])
                deltas=[]
                for condition in ("reused","after_sweep"):
                    spec=measured["treatments"][condition]
                    samples=measured["samples_us"][condition]
                    deltas.append(fmean(samples[spec["reference"]])-fmean(samples[spec["candidate"]]))
                crossings.setdefault(a["seed"],[]).append(deltas)
            fractions=[]
            for observations in crossings.values():
                hot,swept=map(fmean,zip(*observations))
                if hot*swept>=0 or (hot>0)!=(treatments["reused"]["verdict"]=="join"): break
                fractions.append(-swept/(hot-swept))
            else:
                case["reuse_break_even_fraction_range"]=[min(fractions),max(fractions)]
        cache_map.append(case)
    for j in jobs:
        group=latest.get((j["target"],j["rows"]))
        if group and j.get("edges") and j["region"]=="norm_add_norm" and j["stage"]=="confirm":
            audit=group[-1]
            j["cache_audit_id"]=audit["id"]
            edge=j["edges"][audit["edge"]]
            agreement=all(set(a["actions"])=={"steady24","reused","after_sweep"}
                          and set(a["actions"].values())=={"join"} for a in group)
            if not agreement or j["selected"]!=edge["candidate"]:
                j["replicated_cache_join"]=False
            elif len({a["seed"] for a in group})>=2:
                j["replicated_cache_join"]=True
    return {"schema":1,"targets":targets,"jobs":jobs,"next_experiments":opportunities(db),
            "cache_audits":audits,"cache_map":cache_map,
            "boundary_budget":boundary_budget(db),
            "boundary_brackets":boundaries(db),
            "adapter_versions":[dict(r) for r in db.execute("SELECT * FROM adapters")],
            "recent_events":[dict(r) for r in
            db.execute("SELECT stamp,message FROM events ORDER BY id DESC LIMIT 16")],
            "resume":"python finder.py run","evidence":"python finder.py show JOB_ID",
            "extend":"python finder.py run --explore 1","scope":"local operator measurements and independent whole-engine A/B"}


def write_snapshot(db,path):
    # Serialise exports too, so a slower older writer cannot overwrite a newer handoff.
    with db:
        db.execute("BEGIN IMMEDIATE")
        data=snapshot(db)
        exports=[("handoff.json",json.dumps(data,ensure_ascii=False,indent=2)),("findings.md",findings(data))]
        if data["cache_map"]:
            exports.append(("cache-map.json",json.dumps(data["cache_map"],ensure_ascii=False,indent=2)))
        for name,content in exports:
            with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=path,delete=False) as f:
                f.write(content+"\n")
                tmp=Path(f.name)
            tmp.replace(path/name)


def findings(data):
    jobs=data["jobs"]
    lines=["# 本地巨核搜索结果","",f"已完成 {sum(j['status']=='done' for j in jobs)} 项，待执行 {sum(j['status']=='queued' for j in jobs)} 项，失败 {sum(j['status']=='failed' for j in jobs)} 项。","",
           "## 应当优先验证的区域","",
           "以下是合成 FP32 激活上的区域耗时。筛选与复测使用不同输入和计时顺序。每种模型和区域各列出已复测的单行以及节省时间最多的档位。","",
           "| 模型 | 区域 | 行数 | 参考 → 候选 | 参考 μs | 候选 μs | 成对节省 | 证据编号 |",
           "|---|---|---:|---|---:|---:|---:|---:|"]
    labels={"norm_add_norm":"前后两个 RMSNorm 之间的残差加法","residual_norm":"残差加法与 RMSNorm","gate":"门控激活与逐元素乘法"}
    shortlisted={}
    for j in jobs:
        if j.get("decision")=="regional_gain" and not j.get("disputed_edges"):
            shortlisted.setdefault((j["target"],j["region"]),[]).append(j)
    for group in shortlisted.values():
        best=max(group,key=lambda j:j["versus_reference"]["saved_us"])
        for j in group:
            if j["rows"]!=1 and j!=best: continue
            v=j["versus_reference"]
            cuts=(v["reference"]+" → "+j["selected"]).replace("|"," / ")
            lines.append(f"| {j['target']} | {labels.get(j['region'],j['region'])} | {j['rows']} | {cuts} | {v['reference_us']:.2f} | {v['candidate_us']:.2f} | {v['gain_pct']:.1f}% | {j['id']} |")
    cpu_results=[j for j in jobs if j["stage"]=="confirm" and j["status"]=="done" and data["targets"][j["target"]].get("backend")=="cpu"]
    if cpu_results:
        lines+=["","## CPU 双归一化复测","","单线程 C99。收益是全融合相对于把最后一步拆到下一遍数组遍历的成对中位节省率（以比较对象为准）。",""]
        for j in cpu_results:
            v=j["edges"]["BC"]
            lines.append(f"- {j['target']}，{j['rows']} 行，`{v['candidate']}` 对 `{v['reference']}`，{v['gain_pct']:+.2f}%，判定 `{v['action']}`，实验 #{j['id']}。")
        if all(m.get("backend")=="cpu" for m in data["targets"].values()): return "\n".join(lines)
    lines+=["","Gemma 的门控在 llama.cpp 中已有 GEGLU 路径。双归一化区域以先融合前置归一化和加法的两次启动为参考，残差与归一化区域以先拆出加法的两次启动为参考。完整层级、每条边的复测分布以及所有档位见 handoff.json 和 SQLite。","",
            "## 逐 token 推理对照","","同一 GGUF，三个提示词，每次生成 64 个 token，按 ABBA 顺序启动四个独立进程。速度取解码阶段。",""]
    for j in jobs:
        if j["stage"]=="engine" and j["status"]=="done":
            v=j["median_decode_tok_s"]
            lines.append(f"- {j['target']}，{j['region']}，参考 {v['reference']:.2f}、候选 {v['candidate']:.2f} token/s。输出位置匹配 {j['token_matches']}/{j['token_total']}。判定 `{j['decision']}`，证据 #{j['id']}。")
    if not any(j["stage"]=="engine" and j["status"]=="done" for j in jobs): lines.append("尚无已完成的整机 A/B。")
    if any(j["region"]=="norm_add_norm" and j.get("decision")=="regional_gain" for j in jobs):
        lines+=["","## 接手后的优先事项","","用保留残差输出的双 RMSNorm CUDA 实现制作独立 llama.cpp 候选构建，再用 attach-build 做同权重逐 token 对照。独立的全局后端开关实验只能检验该开关。"]
    for b in data["boundary_brackets"]:
        lo,hi=b["low"],b["high"]
        lines.append(f"\n- {b['target']} / {b['region']} / {b['edge']} 在 {lo['rows']} 行倾向 {lo['action']}，在 {hi['rows']} 行倾向 {hi['action']}。独立复核编号 {lo['repeat']}、{hi['repeat']}。这两个实测档位之间可能还有波动。")
        for end in (lo,hi):
            jid=end["repeat"] or end["confirm"]
            row=next(j for j in jobs if j["id"]==jid)
            edge=row["edges"][b["edge"]]
            lines.append(f"  - {end['rows']} 行，合并该边 `{edge['candidate']}` 耗时 {edge['candidate_us']:.2f} μs，"
                         f"切开该边 `{edge['reference']}` 耗时 {edge['reference_us']:.2f} μs。")
    if data["cache_audits"]:
        lines+=["","## 固定内核后的缓存对照","","上面的区间来自原始同缓冲区实验。下表汇总同版本、同配置的全部输入种子。至少两个种子全部给出同一方向才标为合并或切开。部分试验未过门槛也会表现为有波动。","",
                "| 目标 | 行数 | 连续复用 24 次 | 预热后单次 | 扫过独立缓冲区后单次 | 对照编号 |",
                "|---|---:|---|---|---|---:|"]
        names={"join":"合并","cut":"切开","uncertain":"未定","variable":"有波动","unconfirmed":"待复核"}
        for case in data["cache_map"]:
            timings=[names[case["treatments"][k]["verdict"]] for k in ("steady24","reused","after_sweep")]
            lines.append(f"| {case['target']} | {case['rows']} | "+" | ".join(timings)+" | "+", ".join(map(str,case["audits"]))+" |")
        for case in data["cache_map"]:
            fraction=case.get("reuse_break_even_fraction_range")
            if fraction:
                lines+=["",f"{case['rows']} 行的两种单次条件呈相反方向。按每个种子的平均耗时估算，若负载只由这两种情况构成，静态方案打平时预热复用的占比为 {fraction[0]:.0%}–{fraction[1]:.0%}。这是不同种子的估计范围，部署时还需测量真实比例及分派开销。"]
    return "\n".join(lines)


def advise(url,model,options,db):
    base = url.rstrip("/")
    def ask(endpoint,payload=None):
        body = None if payload is None else encode(payload).encode()
        headers = {"Content-Type":"application/json"}
        if os.getenv("FINDER_API_KEY"): headers["Authorization"]="Bearer "+os.environ["FINDER_API_KEY"]
        with urlopen(Request(base+endpoint,data=body,headers=headers),timeout=40) as reply:
            return json.load(reply)
    if not model: model = ask("/models")["data"][0]["id"]
    # Small context for local planners. Only enumerated, pending IDs can be executed.
    choices = [{k:r[k] for k in ("id","target","region","rows","stage","origin")} for r in options[:16]]
    recent = [r[0] for r in db.execute("SELECT message FROM events ORDER BY id DESC LIMIT 4")]
    instruction = "Choose the next experiment. Prefer independent confirmation and unresolved boundaries. Reply with one JSON object containing only an integer job_id. Candidate jobs and recent outcomes follow."
    payload={"model":model,"messages":[{"role":"user","content":
                   instruction+"\n"+encode({"choices":choices,"recent":recent})}],"temperature":0,"max_tokens":96,
                   "chat_template_kwargs":{"enable_thinking":False}}
    schema={"type":"object","properties":{"job_id":{"type":"integer","enum":[c["id"] for c in choices]}},
            "required":["job_id"],"additionalProperties":False}
    try:
        response=ask("/chat/completions",{**payload,"response_format":{"type":"json_schema","json_schema":{
                     "name":"next_experiment","strict":True,"schema":schema}}})
    except HTTPError as exc:
        if exc.code not in (400,422): raise
        response=ask("/chat/completions",payload)
    content = response["choices"][0]["message"]["content"].strip()
    if content.startswith("```") and content.endswith("```"): content="\n".join(content.splitlines()[1:-1])
    key = json.loads(content)["job_id"]
    if type(key) is not int or key not in [c["id"] for c in choices]: raise ValueError("invalid job_id")
    return next(r for r in options if r["id"]==key),model


def run(db,path,args):
    with worker_lock(path), worker_lock(Path(tempfile.gettempdir()),"codex-kernel-finder-gpu.lock"):
        with db:
            if args.boundary_budget is not None:
                db.execute("INSERT OR REPLACE INTO settings VALUES('boundary_budget',?)",(args.boundary_budget,))
            elif args.advance and not db.execute("SELECT 1 FROM jobs WHERE status IN ('queued','running') LIMIT 1").fetchone():
                for b in boundaries(db):
                    if args.target and args.target!=b["target"]: continue
                    count=db.execute("SELECT count(*) FROM jobs WHERE target=? AND region=? AND stage='screen' AND origin LIKE 'transition %'",
                                     (b["target"],b["region"])).fetchone()[0]
                    if count>=boundary_budget(db) and can_narrow(db,b):
                        db.execute("INSERT OR REPLACE INTO settings VALUES('boundary_budget',?)",(count+4,))
                        event(db,f"Added four interior probes for {b['target']}/{b['region']}")
                        break
            db.execute("UPDATE jobs SET status='queued',error='interrupted; resumed' WHERE status='running'")
            wider_regions(db)
            for t,r in db.execute("SELECT DISTINCT target,region FROM jobs WHERE stage='confirm' AND status='done'").fetchall():
                refine(db,t,r)
        environments = {}
        verified = set()
        count = 0
        extra = args.explore
        while args.count is None or count<args.count:
            query = "SELECT * FROM jobs WHERE status='queued'"
            binds = []
            for key,value in (("target",args.target),("id",args.id)):
                if value is not None: query+=f" AND {key}=?"; binds.append(value)
            options = db.execute(query+" ORDER BY attempts,CASE stage WHEN 'repeat' THEN 0 WHEN 'confirm' THEN 1 WHEN 'screen' THEN 2 ELSE 3 END,id",binds).fetchall()
            if not options:
                proposals=opportunities(db,args.target) if (args.until_covered or extra) and args.id is None else []
                if not proposals: break
                chosen,author=proposals[0],"rules"
                if args.leader_url:
                    try: chosen,author=advise(args.leader_url,args.leader_model,proposals,db)
                    except Exception as exc: event(db,f"Proposal fallback: {exc}")
                with db:
                    queue(db,chosen["target"],chosen["region"],chosen["rows"],"screen",f"{author}: {chosen['origin']}")
                    event(db,f"{author} proposed {chosen['target']}/{chosen['region']}/{chosen['rows']}")
                if extra: extra-=1
                continue
            job, leader = options[0],"rules"
            if args.leader_url:
                try: job,leader = advise(args.leader_url,args.leader_model,options,db)
                except Exception as exc:
                    event(db,f"Planner unavailable/invalid: {exc}; deterministic fallback")
            jid,target,region,rows,stage = (job[k] for k in ("id","target","region","rows","stage"))
            model = profile(db,target)
            backend=model.get("backend","cuda")
            if backend=="cpu":
                import cpu_backend as base_adapter
                transient_errors=(TimeoutError,ConnectionError,MemoryError)
                identify=base_adapter.fingerprint
            else:
                import regions as base_adapter
                transient_errors=(TimeoutError,ConnectionError,base_adapter.cp.cuda.memory.OutOfMemoryError)
                identify=fingerprint
            if backend not in environments: environments[backend]=identify()
            if model["environment"]!=environments[backend]: raise ValueError(f"{target} 的测量环境已变化，请重新登记新目标。")
            with db:
                db.execute("UPDATE jobs SET status='running', attempts=attempts+1 WHERE id=?",(jid,))
                event(db,f"{leader} selected #{jid} {target}/{region}/{rows}/{stage}")
            write_snapshot(db,path)
            print(f"#{jid} {target} {region} {rows} {stage} [{leader}]",flush=True)
            try:
                adapter=base_adapter
                if region=="norm_add_norm" and backend=="cuda":
                    import norm_add_norm as adapter
                elif region.startswith("recipe/"):
                    import pointwise as adapter
                if adapter is not base_adapter or backend=="cpu":
                    registered=db.execute("SELECT sha256 FROM adapters WHERE target=? AND region=?",(target,region)).fetchone()[0]
                    if file_hash(adapter.__file__)!=registered: raise ValueError("扩展探针版本已变化")
                if stage=="screen": result = adapter.measure(region,model,rows,1973+rows)
                elif stage=="confirm":
                    screen = db.execute("SELECT result FROM jobs WHERE target=? AND region=? AND rows=? AND stage='screen' AND status='done'",
                                        (target,region,rows)).fetchone()
                    if screen is None: raise ValueError(f"#{jid} needs a completed screen for {target}/{region}/{rows}")
                    result = adapter.confirm(region,model,rows,json.loads(screen[0]))
                elif stage=="repeat":
                    confirmed=db.execute("SELECT result FROM jobs WHERE target=? AND region=? AND rows=? AND stage='confirm' AND status='done'",
                                         (target,region,rows)).fetchone()
                    if confirmed is None: raise ValueError(f"#{jid} needs a completed confirmation for {target}/{region}/{rows}")
                    first=json.loads(confirmed[0])
                    result=adapter.measure(region,model,rows,83639+rows,first["blocks"])
                    edges={}
                    for k,old in first["edges"].items():
                        v=base_adapter.comparison(result["samples_us"],old["candidate"],old["reference"])
                        v["action"]=("join" if v["gain_pct"]>=5 and v["p20_pct"]>0 else
                                     "cut" if v["gain_pct"]<=-5 and v["p80_pct"]<0 else "uncertain")
                        edges[k]=v
                    result["edges"]=edges
                    result["decision"]="boundary_recheck"
                else:
                    from engine_probe import benchmark
                    e = model["engine"]
                    if target not in verified:
                        for filename,key in [(e["exe"],"exe_sha256"),(e["gguf"],"gguf_sha256"),
                              (Path(e["exe"]).parent/"ggml-cuda.dll","backend_sha256"),(HERE/"engine_probe.py","probe_sha256")]:
                            if file_hash(filename)!=e[key]: raise ValueError(f"Engine input changed: {filename}")
                        verified.add(target)
                    alt=model.get("builds",{}).get(region)
                    if alt and (build_files(e["exe"])!=alt["reference_files"] or build_files(alt["exe"])!=alt["files"]):
                        raise ValueError("登记后的构建文件已变化。")
                    result = benchmark(e,region,{"exe":alt["exe"],"gguf":e["gguf"]} if alt else None)
                    result["probe_sha256"]=e["probe_sha256"]
                    if alt:
                        result["regional_evidence"]=alt["evidence"]
                        if alt["identical"]:
                            result["decision"]="control_stable_tokens" if result["token_matches"]==result["token_total"] else "control_token_variation"
                with db:
                    db.execute("UPDATE jobs SET status='done',result=?,error=NULL WHERE id=?",(encode(result),jid))
                    if stage=="screen": queue(db,target,region,rows,"confirm","independent holdout")
                    if stage in ("confirm","repeat"):
                        refine(db,target,region)
                        if region=="residual_norm": wider_regions(db)
                    event(db,f"#{jid} {region}/{rows} {result.get('decision','screened')}")
            except Exception as exc:
                transient=isinstance(exc,transient_errors)
                state="queued" if transient and job["attempts"]==0 else "failed"
                with db:
                    db.execute("UPDATE jobs SET status=?,error=? WHERE id=?",(state,str(exc),jid))
                    event(db,f"#{jid} {state}: {exc}")
                print(f"#{jid} failed: {exc}",file=sys.stderr,flush=True)
            write_snapshot(db,path)
            count+=1
        write_snapshot(db,path)
        return count


def main():
    import formula_cuda
    from instruction_lab import carrier_catapult, mflashkv, precision_search, scout
    from instruction_lab.cann import __main__ as cann
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state",type=Path,default=HERE/"state",help="campaign directory")
    sub = parser.add_subparsers(dest="command",required=True)
    scout.add_arguments(sub)
    carrier_catapult.add_arguments(sub)
    mflashkv.add_arguments(sub)
    precision_search.add_arguments(sub)
    from instruction_lab.consumer import cli as consumer_cli
    consumer_cli.add_arguments(sub)
    p = sub.add_parser("prefix-graph", help="find shared ordered row prefixes in a torch.export graph")
    p.add_argument("file", type=Path, help="a local .pt2 ExportedProgram")
    cann.add_arguments(sub.add_parser("cann", help="inspect pinned fusion knowledge and search pure typed SSA on CPU"))
    p = sub.add_parser("offline-search", help="run the isolated Windows CPU selection and decoder-layout campaign")
    p.add_argument("--source", required=True, type=Path, help="pinned 1017 decoder model.py")
    p.add_argument("--directory", required=True, type=Path, help="a new private results directory")
    p.add_argument("--seconds", type=int, default=21600, help="wall-clock budget from 1 to 21600 seconds")
    p = sub.add_parser("generate", help="compile recursive partitions, verify every output and benchmark whole CUDA plans")
    formula_cuda.add_arguments(p)
    p = sub.add_parser("hardware", help="measure local device primitives and inventory vendor profiler support")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", type=Path, help="write the JSON profile to this file")
    p = sub.add_parser("atlas", help="refresh the offline atlas from saved measurements")
    p.add_argument("--file", type=Path, default=HERE/"kernel-atlas.html", help="existing atlas HTML")
    p.add_argument("--results", nargs="+", type=Path, help="generated CUDA measurement JSON files")
    p = sub.add_parser("ascend-c", help="emit a complete FP32 named-axis program and launch manifest")
    p.add_argument("file", type=Path, nargs="?", default=HERE / "norm_formula.json")
    p.add_argument("--order", choices=("all", "source", "dependency"), default="all")
    p.add_argument("--size", action="append", default=[], metavar="AXIS=N")
    p.add_argument("--max-plans", type=int, default=4096)
    p.add_argument("--max-kernels", type=int)
    p.add_argument("--index", type=int)
    p.add_argument("--max-stage-nodes", type=int)
    p.add_argument("--solver", choices=("enumerate", "ideals"), default="enumerate")
    p.add_argument("--work-limit", type=int, default=1_000_000)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("derive",help="derive element dependencies and live cut interfaces from a tensor formula")
    p.add_argument("file",type=Path,nargs="?",default=HERE/"norm_formula.json")
    p.add_argument("--order",choices=("source","dependency"),default="source")
    p.add_argument("--size",action="append",default=[],metavar="AXIS=N",help="override a named dimension")
    p = sub.add_parser("register",help="register a target Hugging Face config")
    p.add_argument("target"); p.add_argument("config",type=Path)
    p.add_argument("--backend",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--rows",nargs="+",type=int,default=[1,16,128])
    p = sub.add_parser("add",help="enqueue a new region and shape")
    p.add_argument("target"); p.add_argument("region"); p.add_argument("rows",type=int)
    p = sub.add_parser("import-recipe",help="compile and search a declarative CUDA operator chain")
    p.add_argument("target"); p.add_argument("label"); p.add_argument("file",type=Path)
    p.add_argument("--rows",type=int,nargs="+",default=[1,4,16])
    p = sub.add_parser("cache-audit",help="replay frozen norm boundary plans under two CUDA cache treatments")
    p.add_argument("ids",type=int,nargs="+"); p.add_argument("--rounds",type=int,default=41)
    p.add_argument("--seed",type=int,default=131071)
    p = sub.add_parser("attach-engine",help="enqueue llama.cpp whole-model A/B experiments")
    p.add_argument("target"); p.add_argument("exe",type=Path); p.add_argument("gguf",type=Path)
    p.add_argument("--switch",nargs="+",choices=["native_fusion","graph_opt"],default=["native_fusion","graph_opt"])
    p = sub.add_parser("attach-build",help="compare a candidate llama.cpp build with the registered engine")
    p.add_argument("target"); p.add_argument("label"); p.add_argument("candidate",type=Path)
    p.add_argument("--evidence",type=int,help="ID of the regional confirmation behind the build")
    p = sub.add_parser("run",help="drain the queue or run a bounded number of jobs")
    p.add_argument("--count",type=int); p.add_argument("--target"); p.add_argument("--id",type=int)
    p.add_argument("--explore",type=int,default=0,help="new workload shapes to propose after current queue drains")
    p.add_argument("--until-covered",action="store_true",help="keep exploring until registered workload sizes are covered")
    p.add_argument("--boundary-budget",type=int,help="persist the budget of additional interior shapes per region")
    p.add_argument("--advance",action="store_true",help="reopen an unresolved bracket for up to four additional shapes")
    p.add_argument("--leader-url",help="OpenAI-compatible API base including /v1")
    p.add_argument("--leader-model",help="planner model ID, defaults to first served model")
    sub.add_parser("status",help="machine-readable handoff")
    sub.add_parser("cache-map",help="consensus across independent seeds for each cache treatment and shape")
    sub.add_parser("next",help="compact context and one command for the next controller")
    p = sub.add_parser("show",help="complete job record with raw samples"); p.add_argument("id",type=int)
    p = sub.add_parser("show-audit",help="complete cache audit with raw samples"); p.add_argument("id",type=int)
    p = sub.add_parser("retry",help="requeue a failed experiment"); p.add_argument("id",type=int)
    args = parser.parse_args()
    if args.command in ("consumers", "discover-rules", "check-invariant", "tensor-powers"):
        try:
            result = consumer_cli.run(args)
        except (ValueError, TypeError, OSError, ImportError, RuntimeError, ArithmeticError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.command == "precision":
        try:
            result = precision_search.run(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.command == "prefix-graph":
        from instruction_lab.prefix_graph import inspect_file
        print(json.dumps(inspect_file(args.file), indent=2))
        return
    if args.command == "cann":
        cann.execute(args)
        return
    if args.command == "mflashkv":
        try:
            mflashkv.execute(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.command == "offline-search":
        if not 1 <= args.seconds <= 21600:
            parser.error("offline wall-clock budget must be 1..21600 seconds")
        subprocess.run([sys.executable, "-I", "-S", "-B", str(HERE / "instruction_lab" / "offline_worker.py"),
                        "--source", str(args.source.resolve()), "--directory", str(args.directory.resolve()),
                        "--seconds", str(args.seconds)], check=True)
        return
    if args.command == "generate":
        formula_cuda.run_from_args(args)
        return
    if args.command == "hardware":
        from hw_probe import profile
        if args.device < 0:
            parser.error("--device must be nonnegative")
        result = json.dumps(profile(args.device), ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
        return
    if args.command == "atlas":
        from atlas_evidence import refresh
        refresh(args.file.resolve(), args.state.resolve(), args.results)
        print(args.file.resolve())
        return
    if args.command in ("derive", "ascend-c"):
        from formula import derive, order_recipe
        sizes = {}
        for item in args.size:
            axis, sep, extent = item.partition("=")
            if not sep or axis in sizes:
                parser.error("--size needs a distinct AXIS=N each time")
            sizes[axis] = int(extent)
        recipe = json.loads(args.file.read_text(encoding="utf-8-sig"))
        if args.command == "ascend-c":
            from ascend.formula_codegen import write
            result = write(recipe, args.output, sizes=sizes, order=args.order, limit=args.max_plans,
                           max_kernels=args.max_kernels, index=args.index,
                           max_stage_nodes=args.max_stage_nodes, solver=args.solver, work_limit=args.work_limit)
        else:
            result = derive(order_recipe(recipe, args.order), sizes)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    path = args.state.resolve()
    db = connect(path)
    try:
        if args.command=="scout":
            print(encode(scout.dispatch(db,path,args,worker_lock)))
            return
        if args.command=="catapult":
            print(encode(carrier_catapult.dispatch(db,path,args,worker_lock)))
            return
        if args.command=="cache-audit":
            audit_cache(db,path,args)
            return
        if args.command=="status":
            data=snapshot(db)
            if scout.exists(db): data["scout"]=scout.status(db,path)
            print(encode(data)); return
        if args.command=="cache-map":
            print(encode(snapshot(db)["cache_map"])); return
        if args.command=="next":
            data=snapshot(db)
            pending=[j for j in data["jobs"] if j["status"] in ("running","queued")]
            pending.sort(key=lambda j:(j["status"]!="running",j["stage"]!="confirm",j["id"]))
            lead=sorted((j for j in data["jobs"] if j.get("decision")=="regional_gain" and not j.get("disputed_edges")
                         and j.get("replicated_cache_join") is not False and j["region"]!="gate"),
                         key=lambda j:(not j.get("replicated_cache_join"),j["region"]!="norm_add_norm",
                         -j["versus_reference"]["saved_us"]))[:3]
            wide=any(can_narrow(db,b) for b in data["boundary_brackets"])
            action=("python finder.py run --count 1" if pending else
                    "python finder.py run --explore 1" if data["next_experiments"] else
                    "python finder.py run --until-covered --advance" if wide else
                    "measure input reuse in actual prefill at the reported reversal shape before choosing a fixed layout" if any(c["single_call_reversal"] for c in data["cache_map"]) else
                    "inspect leading regional evidence and compare a candidate build via attach-build" if any(m.get("backend","cuda")=="cuda" for m in data["targets"].values()) else
                    "inspect CPU measurements or enqueue a new shape via add")
            extension={}
            if scout.exists(db):
                study=scout.status(db,path)
                extension["scout"]=study
                if not pending and (study["next_argv"] or not data["targets"]):
                    action=study["resume_issue"] or ("execute scout.next_argv" if study["next_argv"] else "inspect completed scout receipts with scout show")
            print(encode({"targets":list(data["targets"]),"queue_length":len(pending),"next_job":pending[:1],
                          "failed":[j["id"] for j in data["jobs"] if j["status"]=="failed"],
                          "regional_evidence":[{"id":j["id"],"model":j["target"],"region":j["region"],
                                                "rows":j["rows"],"saved_us":j["versus_reference"]["saved_us"],
                                                "cache_audit":j.get("cache_audit_id")} for j in lead],
                          "cache_reversals":[c for c in data["cache_map"] if c["single_call_reversal"]],
                          "formula_example":{"region":"norm_add_norm","command":"python finder.py derive",
                                             "source":"norm_formula.json"},
                          "action":action,**extension})); return
        if args.command=="show":
            row = db.execute("SELECT * FROM jobs WHERE id=?",(args.id,)).fetchone()
            if not row: raise ValueError("未知任务编号")
            obj = dict(row); obj["result"]=json.loads(obj["result"] or "null")
            print(encode(obj)); return
        if args.command=="show-audit":
            row=db.execute("SELECT * FROM cache_audits WHERE id=?",(args.id,)).fetchone()
            if not row: raise ValueError("未知缓存对照编号")
            obj=dict(row)
            obj["result"]=json.loads(obj["result"])
            print(encode(obj)); return
        if args.command=="run":
            if (args.count is not None and args.count<1) or args.explore<0 or (args.boundary_budget is not None and args.boundary_budget<0):
                raise ValueError("Invalid experiment budget")
            if args.target: profile(db,args.target)
            ran = run(db,path,args)
            print(f"本次执行 {ran} 项。交接文件 {path/'handoff.json'}")
            if db.execute("SELECT 1 FROM jobs WHERE status='failed' AND (? IS NULL OR target=?) LIMIT 1",
                          (args.target,args.target)).fetchone(): sys.exit(2)
            return
        with db:
            if args.command=="register": register(db,args)
            elif args.command=="add":
                check_shape(profile(db,args.target),args.region,args.rows)
                queue(db,args.target,args.region,args.rows,"screen","operator")
            elif args.command=="attach-engine": attach_engine(db,args)
            elif args.command=="attach-build": attach_build(db,args)
            elif args.command=="import-recipe": import_recipe(db,args)
            elif args.command=="retry":
                cur=db.execute("UPDATE jobs SET status='queued' WHERE id=? AND status='failed'",(args.id,))
                if not cur.rowcount: raise ValueError("只能重试失败的任务。")
        write_snapshot(db,path)
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(str(exc))
