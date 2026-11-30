"""Compile every contiguous partition of a declared, element-wise FP32 chain."""
import itertools
import math
import time
from statistics import median

from regions import COPIES, comparison, cp, np, probe

UNARY={"tanh":"tanhf(v)","silu":"v/(1.0f+expf(-v))","add_side":"v+side[i]","mul_side":"v*side[i]"}


def resolve(spec,cfg):
    ops=spec["ops"]
    if not isinstance(ops,list) or not 2<=len(ops)<=5: raise ValueError("配方支持 2 至 5 个有序操作。")
    width=spec["width"]
    if width not in ("hidden_size","intermediate_size","vocab_size"): raise ValueError("未知宽度字段。")
    cols=int(cfg[width])
    if not 5<=cols<=1_048_576: raise ValueError("宽度超出验证范围。")
    letters="ABCDE"[:len(ops)]
    layouts=["|".join(p) for p in probe.contiguous_partitions(letters)]
    if spec["reference"] not in layouts: raise ValueError("参考分段无效。")
    live=spec.get("live",[letters[-1]])
    if not isinstance(live,list) or any(k not in list(letters) for k in live): raise ValueError("live 输出无效。")
    stages=[]
    for op in ops:
        name=op["op"]
        if name in UNARY:
            stages.append({"op":name})
        elif name in ("scale","bias"):
            keys=set(op)&{"value","config","inverse_config"}
            if len(keys)!=1: raise ValueError("scale/bias 需要一个数值或配置字段。")
            key=keys.pop()
            value=float(op[key] if key=="value" else cfg[op[key]])
            if key=="inverse_config":
                if value==0: raise ValueError("配置字段为零，无法求倒数。")
                value=1/value
            if not math.isfinite(value) or abs(value)>1e6: raise ValueError("无效配方常数。")
            stages.append({"op":name,"value":float(np.float32(value))})
        else: raise ValueError(f"未知的逐元素操作 {name}")
    return {"ops":stages,"cols":cols,"width":width,"live":sorted(set([*live,letters[-1]])),
            "reference":spec["reference"],"description":str(spec.get("description",""))}


def expression(op):
    if op["op"] in UNARY: return UNARY[op["op"]]
    operator="*" if op["op"]=="scale" else "+"
    return f"v {operator} ({op['value']:.16e}f)"


def apply_cpu(op,values,side):
    v=values.astype(np.float64)
    name=op["op"]
    if name=="tanh": return np.tanh(v)
    if name=="silu": return v/(1+np.exp(-np.clip(v,-700,700)))
    if name=="add_side": return v+side
    if name=="mul_side": return v*side
    return v*op["value"] if name=="scale" else v+op["value"]


def measure(region,model,rows,seed,shortlist=None):
    recipe=model["recipes"][region]
    ops,cols=recipe["ops"],recipe["cols"]
    letters="ABCDE"[:len(ops)]
    layouts=["|".join(p) for p in probe.contiguous_partitions(letters)]
    choices=list(shortlist.items()) if shortlist else list(itertools.product(layouts,(128,256,512)))
    live=recipe["live"]
    source=[]
    ptrs=", ".join(f"float *x{i}" for i in range(len(ops)+1))
    for start in range(len(ops)):
        for end in range(start,len(ops)):
            name=letters[start:end+1]
            body=[f"float v=x{start}[i];"]
            for j in range(start,end+1):
                body.append(f"v={expression(ops[j])};")
                if letters[j] in live or j==end: body.append(f"x{j+1}[i]=v;")
            source.append(f'extern "C" __global__ void k{name}({ptrs},const float* side,int n) {{'
                          +'int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;'
                          +"\n".join(body)+"}")
    module=cp.RawModule(code="\n".join(source),options=("--std=c++14","--fmad=false"))
    rng=np.random.default_rng(seed)
    x=rng.standard_normal(rows*cols,dtype=np.float32)*3
    side=rng.standard_normal(x.shape,dtype=np.float32)
    cpu=x
    expected={}
    for op,key in zip(ops,letters):
        cpu=apply_cpu(op,cpu,side).astype(np.float32)
        if key in live: expected[key]=cpu
    arrays=[cp.asarray(x)]
    arrays.extend(cp.empty_like(arrays[0]) for _ in ops)
    args=(*arrays,cp.asarray(side),np.int32(x.size))
    cp.cuda.Device().synchronize()
    stream=cp.cuda.Stream(non_blocking=True)
    graphs={}
    with stream:
        for layout,block in choices:
            functions=[module.get_function("k"+part) for part in layout.split("|")]
            grid=((x.size+block-1)//block,)
            def launch():
                for fn in functions: fn(grid,(block,),args,stream=stream)
            for array in arrays[1:]: array.fill(cp.nan)
            launch()
            for key in live:
                np.testing.assert_allclose(arrays[letters.index(key)+1].get(),expected[key],rtol=2e-5,atol=3e-6)
            stream.begin_capture()
            for _ in range(COPIES): launch()
            graphs[layout,block]=stream.end_capture()
    deadline=time.monotonic()+.35
    while time.monotonic()<deadline:
        for graph in graphs.values(): graph.launch(stream)
        stream.synchronize()
    results=probe.timed_rounds(graphs,stream,COPIES,31 if shortlist else 11,seed)
    blocks={s:min((b for a,b in choices if a==s),key=lambda b:median(results[s,b])) for s in layouts}
    return {"rows":rows,"cols":cols,"seed":seed,"validated_plans":len(graphs),"copies":COPIES,"blocks":blocks,
            "samples_us":{s:results[s,b] for s,b in blocks.items()},
            "all_screen_medians_us":{f"{s}@{b}":median(v) for (s,b),v in results.items()}}


def confirm(region,model,rows,screen):
    layouts=screen["blocks"]
    pick=lambda group:min(group,key=lambda s:median(screen["samples_us"][s]))
    winner=pick(layouts)
    recipe=model["recipes"][region]
    ops="ABCDE"[:len(recipe["ops"])]
    pairs={e:(pick([s for s in layouts if e in s]),pick([s for s in layouts if e not in s]))
           for e in [ops[i:i+2] for i in range(len(ops)-1)]}
    held=measure(region,model,rows,32771+rows,layouts)
    values=held["samples_us"]
    diff=comparison(values,winner,recipe["reference"])
    decision="reference" if winner==recipe["reference"] else "inconclusive"
    if diff["gain_pct"]>=5 and diff["p20_pct"]>0: decision="regional_gain"
    edges={}
    for e,(join,cut) in pairs.items():
        v=comparison(values,join,cut)
        v["action"]=("join" if v["gain_pct"]>=5 and v["p20_pct"]>0 else
                     "cut" if v["gain_pct"]<=-5 and v["p80_pct"]<0 else "uncertain")
        edges[e]=v
    return {**held,"selected":winner,"decision":decision,"versus_reference":diff,"edges":edges}
