"""Freeze a measured CUDA boundary and vary only the pre-timing cache treatment."""
import random

import norm_add_norm as original
from regions import comparison, cp, np


def graphs_for_case(model, rows, plans, seed, stream):
    cols,eps=model["hidden_size"],model["epsilon"]
    rng=np.random.default_rng(seed)
    x,skip=(rng.normal(size=(rows,cols)).astype("f") for _ in range(2))
    x[0]*=.001
    weights=[rng.uniform(.5,1.5,cols).astype("f") for _ in range(2)]
    def norm(a,w):
        z=a.astype(np.float64)
        return (z/np.sqrt(np.mean(z*z,axis=1,keepdims=True)+eps)*w).astype("f")
    residual=norm(x,weights[0])+skip
    expected=norm(residual,weights[1])
    args=tuple(cp.asarray(a) for a in (x,skip,*weights))+tuple(cp.empty(x.shape,cp.float32) for _ in range(3))
    cp.cuda.Device().synchronize()
    graphs,resources,modules={},{},{}
    with stream:
        for layout,block in plans.items():
            if block not in modules:
                source=original.SOURCE.replace("@WIDTH@",str(cols)).replace("@BLOCK@",str(block)).replace("@EPS@",f"{eps:.16e}f")
                for part in ("A","C","AB","BC","ABC"):
                    flags=",".join("true" if op in part else "false" for op in "ABC")
                    source+=original.ENTRY.replace("NAME",part).replace("FLAGS",flags)
                modules[block]=cp.RawModule(code=source,options=("--std=c++14","--fmad=false"))
            calls=[]
            resources[layout]=[]
            for part in layout.split("|"):
                if part=="B":
                    fn=modules[block].get_function("add")
                    calls.append((fn,((rows*cols+255)//256,),(256,),(args[4],args[1],args[5],np.int32(rows*cols))))
                else:
                    fn=modules[block].get_function("k"+part)
                    calls.append((fn,(rows,),(block,),args))
                a=fn.attributes
                resources[layout].append({"part":part,"threads":calls[-1][2][0],"registers_per_thread":a["num_regs"],
                                          "local_bytes_per_thread":a["local_size_bytes"],"static_shared_bytes_per_block":a["shared_size_bytes"]})
            def launch():
                for fn,grid,threads,params in calls: fn(grid,threads,params,stream=stream)
            for array in args[-3:]: array.fill(cp.nan)
            launch()
            np.testing.assert_allclose(args[5].get(),residual,rtol=2e-5,atol=3e-6)
            np.testing.assert_allclose(args[6].get(),expected,rtol=2e-5,atol=3e-6)
            for copies in (1,original.COPIES):
                stream.begin_capture()
                for _ in range(copies): launch()
                graphs[layout,copies]=stream.end_capture()
    return graphs,resources,(args,modules)


def run(model, recorded, rounds, seed):
    rows=recorded["rows"]
    edge=recorded["edges"]["BC"]
    join,cut=edge["candidate"],edge["reference"]
    plans={k:recorded["blocks"][k] for k in (join,cut)}
    p=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    l2=int(p["l2CacheSize"])
    if l2<=0: raise ValueError("CUDA 设备未返回有效的 L2 容量。")
    stream=cp.cuda.Stream(non_blocking=True)
    graphs,resources,keepalive=graphs_for_case(model,rows,plans,seed,stream)
    rng=random.Random(seed)
    raw={t:{k:[] for k in plans} for t in ("steady24","reused","after_sweep")}
    order=[(t,k) for t in raw for k in plans]
    with stream:
        sweep=cp.ones(max(4*l2,16*1024**2)//4,cp.float32)
        start,end=cp.cuda.Event(),cp.cuda.Event()
        for rep in range(rounds+4):
            rng.shuffle(order)
            for treatment,k in order:
                copies=original.COPIES if treatment=="steady24" else 1
                graph=graphs[k,copies]
                graph.launch(stream)
                if treatment=="after_sweep": cp.add(sweep,np.float32(1),out=sweep)
                start.record(stream)
                graph.launch(stream)
                end.record(stream)
                end.synchronize()
                if rep>=4: raw[treatment][k].append(float(cp.cuda.get_elapsed_time(start,end))*1000/copies)
    stats={}
    for t,v in raw.items():
        diff=comparison(v,join,cut)
        diff["action"]=("join" if diff["gain_pct"]>=5 and diff["p20_pct"]>0 else
                        "cut" if diff["gain_pct"]<=-5 and diff["p80_pct"]<0 else "uncertain")
        stats[t]=diff
    return {"rows":rows,"cols":model["hidden_size"],"edge":"BC","seed":seed,"rounds":rounds,
            "cuda_graph_copies":{"steady24":original.COPIES,"reused":1,"after_sweep":1},"l2_bytes":l2,"disjoint_sweep_bytes":sweep.nbytes,
            "four_matrix_bytes":4*rows*model["hidden_size"]*4,"sm_count":p["multiProcessorCount"],"warp_size":p["warpSize"],
            "blocks":plans,"kernel_resources":resources,"treatments":stats,"samples_us":raw,
            "method":"Prime the same graph. Time per invocation in a 24-copy or single-copy graph. For after_sweep, also read/write a disjoint buffer before the start event. Cache hits are not measured."}
