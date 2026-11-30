"""Gemma's two neighboring weighted RMS norms with an observable residual sum."""
from statistics import median
import time

from regions import BLOCKS, COPIES, comparison, cp, np, probe

LAYOUTS = ("A|B|C","AB|C","A|BC","ABC")
SOURCE = r"""
#define WIDTH @WIDTH@
#define BLOCK @BLOCK@
__device__ float factor(float sum) {
    __shared__ float shared[32], inv;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for (int d=16;d;d/=2) sum += __shfl_down_sync(0xffffffff,sum,d);
    if (!lane) shared[warp]=sum;
    __syncthreads();
    if (!warp) {
        sum=lane<BLOCK/32 ? shared[lane] : 0.0f;
        for (int d=16;d;d/=2) sum += __shfl_down_sync(0xffffffff,sum,d);
        if (!lane) inv=rsqrtf(sum/WIDTH + @EPS@);
    }
    __syncthreads();
    return inv;
}
// A = producer RMS + weight, B = residual add, C = consumer RMS + weight.
template<bool A,bool B,bool C> __device__ void row(const float* x,const float* skip,
        const float* w1,const float* w2,float* intermediate,float* residual,float* out) {
    const int base=blockIdx.x*WIDTH;
    constexpr int slots=(WIDTH+BLOCK-1)/BLOCK;
    float values[slots];
    float sum=0;
    for(int s=0;s<slots;s++) {
        int j=s*BLOCK+threadIdx.x;
        if(j>=WIDTH) continue;
        values[s]= A ? x[base+j] : B ? intermediate[base+j] : residual[base+j];
        if(A) sum=fmaf(values[s],values[s],sum);
    }
    float first=1.0f;
    if(A) first=factor(sum);
    sum=0;
    for(int s=0;s<slots;s++) {
        int j=s*BLOCK+threadIdx.x;
        if(j>=WIDTH) continue;
        float z=values[s];
        if(A) z=(z*first)*w1[j];
        if(B) { z=z+skip[base+j]; residual[base+j]=z; }
        if(A && !B) intermediate[base+j]=z;
        if(C) { values[s]=z; sum=fmaf(z,z,sum); }
    }
    if(C) {
        float second=factor(sum);
        for(int s=0;s<slots;s++) {
            int j=s*BLOCK+threadIdx.x;
            if(j<WIDTH) out[base+j]=(values[s]*second)*w2[j];
        }
    }
}
extern "C" __global__ void add(const float* mid,const float* skip,float* r,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) r[i]=mid[i]+skip[i];
}
"""
ENTRY = '''
extern "C" __global__ void kNAME(const float* x,const float* s,const float* w,
        const float* v,float* m,float* r,float* y){row<FLAGS>(x,s,w,v,m,r,y);}
'''


def measure(region,model,rows,seed,shortlist=None):
    cols,eps=model["hidden_size"],model["epsilon"]
    rng=np.random.default_rng(seed)
    x,skip=(rng.normal(size=(rows,cols)).astype("f") for _ in range(2))
    w1,w2=(rng.uniform(.5,1.5,cols).astype("f") for _ in range(2))
    # Include a small-norm row so the configured epsilon materially affects the oracle.
    x[0]*=.001
    def norm(a,w):
        z=a.astype(np.float64)
        return (z/np.sqrt(np.mean(z*z,axis=1,keepdims=True)+eps)*w).astype("f")
    expected_r=norm(x,w1)+skip
    expected_y=norm(expected_r,w2)
    args=tuple(cp.asarray(v) for v in (x,skip,w1,w2))+tuple(cp.empty(x.shape,cp.float32) for _ in range(3))
    cp.cuda.Device().synchronize()
    stream=cp.cuda.Stream(non_blocking=True)
    graphs,modules={},{}
    choices=list(shortlist.items()) if shortlist else [(s,b) for s in LAYOUTS for b in BLOCKS]
    for block in {b for _,b in choices}:
        src=SOURCE.replace("@WIDTH@",str(cols)).replace("@BLOCK@",str(block)).replace("@EPS@",f"{eps:.16e}f")
        for part in ("A","C","AB","BC","ABC"):
            flags=",".join("true" if op in part else "false" for op in "ABC")
            src+=ENTRY.replace("NAME",part).replace("FLAGS",flags)
        modules[block]=cp.RawModule(code=src,options=("--std=c++14","--fmad=false"))
    with stream:
        for layout,b in choices:
            calls=[]
            for part in layout.split("|"):
                if part=="B":
                    calls.append((modules[b].get_function("add"),((rows*cols+255)//256,),(256,),
                                 (args[4],args[1],args[5],np.int32(rows*cols))))
                else:
                    calls.append((modules[b].get_function("k"+part),(rows,),(b,),args))
            def launch():
                for fn,grid,block,params in calls:
                    fn(grid,block,params,stream=stream)
            for destination in args[-3:]: destination.fill(cp.nan)
            launch()
            np.testing.assert_allclose(args[5].get(),expected_r,rtol=2e-5,atol=3e-6)
            np.testing.assert_allclose(args[6].get(),expected_y,rtol=2e-5,atol=3e-6)
            stream.begin_capture()
            for _ in range(COPIES): launch()
            graphs[layout,b]=stream.end_capture()
    deadline=time.monotonic()+.35
    while time.monotonic()<deadline:
        for graph in graphs.values(): graph.launch(stream)
        stream.synchronize()
    timings=probe.timed_rounds(graphs,stream,COPIES,31 if shortlist else 11,seed)
    blocks={s:min((b for a,b in choices if a==s),key=lambda b:median(timings[s,b])) for s in LAYOUTS}
    return {"rows":rows,"cols":cols,"seed":seed,"validated_plans":len(choices),"copies":COPIES,
            "blocks":blocks,"samples_us":{s:timings[s,b] for s,b in blocks.items()},
            "all_screen_medians_us":{f"{s}@{b}":median(v) for (s,b),v in timings.items()}}


def confirm(region,model,rows,screen):
    choose=lambda names:min(names,key=lambda s:median(screen["samples_us"][s]))
    winner=choose(LAYOUTS)
    pairs={e:(choose([s for s in LAYOUTS if e in s]),choose([s for s in LAYOUTS if e not in s]))
           for e in ("AB","BC")}
    held=measure(region,model,rows,32771+rows,screen["blocks"])
    samples=held["samples_us"]
    # AB|C is already a two-launch implementation; the producer owns the add.
    versus=comparison(samples,winner,"AB|C")
    decision="reference" if winner=="AB|C" else "inconclusive"
    if versus["gain_pct"]>=5 and versus["p20_pct"]>0: decision="regional_gain"
    edges={}
    for e,(joined,cut) in pairs.items():
        v=comparison(samples,joined,cut)
        v["action"]=("join" if v["gain_pct"]>=5 and v["p20_pct"]>0 else
                     "cut" if v["gain_pct"]<=-5 and v["p80_pct"]<0 else "uncertain")
        edges[e]=v
    return {**held,"selected":winner,"decision":decision,"versus_reference":versus,"edges":edges}
