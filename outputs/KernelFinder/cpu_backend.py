"""Single-thread C99 backend for Gemma's norm/add/norm region."""
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import platform
import random
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "cpu_norm.c"
LAYOUTS = {"ABC":0, "A|BC":1, "AB|C":2, "A|B|C":3}
LANES = (1, 4, 8)
FLAGS = ("-O3", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared")
PTR = ctypes.POINTER(ctypes.c_float)


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def compiler():
    local = HERE.parents[1] / "work/compiler_deps/ziglang/zig.exe"
    binary = str(local) if local.is_file() and os.name=="nt" else shutil.which("cc") or shutil.which("clang") or shutil.which("zig")
    if not binary:
        raise ValueError("CPU 探针需要带 C99 运行库的 clang、cc 或 Zig。")
    return [binary,"cc"] if Path(binary).stem=="zig" else [binary]


def cpu_name():
    if os.name=="nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    if sys.platform=="linux":
        lines=Path("/proc/cpuinfo").read_text().splitlines()
        for label in ("model name","Hardware","CPU part"):
            for line in lines:
                key,_,value=line.partition(":")
                if key.strip()==label: return value.strip()
    if sys.platform=="darwin":
        return subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    return platform.processor() or platform.machine()


@functools.cache
def fingerprint():
    cmd=compiler()
    version=subprocess.check_output([*cmd,"--version"],text=True).splitlines()[0]
    return {"backend":"cpu-c99","cpu":cpu_name(),"arch":platform.machine(),"os":platform.system(),
            "compiler":version,"compiler_sha256":digest(cmd[0]),"flags":list(FLAGS),
            "numpy":np.__version__,"source_sha256":digest(SOURCE),"adapter_sha256":digest(__file__),
            "threads":1}


@functools.cache
def function():
    root=Path(os.getenv("LOCALAPPDATA") or os.getenv("XDG_CACHE_HOME") or Path.home()/".cache")/"KernelFinder"/"cpu"
    root.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(str(fingerprint()).encode()).hexdigest()
    suffix=".dll" if os.name=="nt" else ".dylib" if sys.platform=="darwin" else ".so"
    library=root/(key+suffix)
    if not library.is_file():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            output=Path(tmp)/("probe"+suffix)
            build=subprocess.run([*compiler(),*FLAGS,str(SOURCE),"-o",str(output),"-lm"],capture_output=True,text=True)
            if build.returncode: raise RuntimeError(build.stderr[-3000:])
            os.replace(output,library)
    fn=ctypes.CDLL(str(library)).run_plan
    fn.restype=None
    fn.argtypes=[ctypes.c_int]*3+[ctypes.c_float]+[ctypes.c_int]*2+[PTR]*7
    return fn


def comparison(samples,first,second):
    a,b=np.array(samples[first]),np.array(samples[second])
    delta=b-a
    gains=100*delta/b
    return {"candidate":first,"reference":second,"candidate_us":median(a),"reference_us":median(b),
            "saved_us":median(delta),"gain_pct":median(gains),
            "p20_pct":float(np.quantile(gains,.2)),"p80_pct":float(np.quantile(gains,.8))}


def measure(region,model,rows,seed,shortlist=None):
    if region!="norm_add_norm": raise ValueError("CPU backend supports norm_add_norm")
    cols,eps=model["hidden_size"],model["epsilon"]
    rng=np.random.default_rng(seed)
    x,skip=(rng.normal(size=(rows,cols)).astype("f") for _ in range(2))
    x[0]*=.001
    w1,w2=(rng.uniform(.5,1.5,cols).astype("f") for _ in range(2))
    def norm(a,w):
        z=a.astype(np.float64)
        return (z/np.sqrt(np.mean(z*z,axis=1,keepdims=True)+eps)*w).astype("f")
    expected_r=norm(x,w1)+skip
    expected_y=norm(expected_r,w2)
    tmp,res,out=(np.empty_like(x) for _ in range(3))
    args=[a.ctypes.data_as(PTR) for a in (x,skip,w1,w2,tmp,res,out)]
    fn=function()
    copies=max(1,min(64,65536//(rows*cols)))
    choices=list(shortlist.items()) if shortlist else [(layout,lane) for layout in LAYOUTS for lane in LANES]
    for layout,lane in choices:
        for a in (tmp,res,out): a.fill(np.nan)
        fn(LAYOUTS[layout],rows,cols,eps,lane,1,*args)
        np.testing.assert_allclose(res,expected_r,rtol=2e-5,atol=5e-6)
        np.testing.assert_allclose(out,expected_y,rtol=2e-5,atol=5e-6)
    # One FFI entry per sample; loop over copies in C to amortize call overhead.
    samples={key:[] for key in choices}
    order=random.Random(seed)
    for rep in range((31 if shortlist else 11)+1):
        order.shuffle(choices)
        for layout,lane in choices:
            start=time.perf_counter_ns()
            fn(LAYOUTS[layout],rows,cols,eps,lane,copies,*args)
            us=(time.perf_counter_ns()-start)/(1000*copies)
            if rep: samples[layout,lane].append(us)
    best={s:min((v for k,v in choices if k==s),key=lambda v:median(samples[s,v])) for s in LAYOUTS}
    return {"rows":rows,"cols":cols,"seed":seed,"copies":copies,"validated_plans":len(choices),
            "blocks":best,"tuning_parameter":"reduction_accumulators","timer":"host perf_counter_ns, single C thread",
            "samples_us":{s:samples[s,v] for s,v in best.items()},
            "all_screen_medians_us":{f"{s}@{v}":median(x) for (s,v),x in samples.items()}}


def confirm(region,model,rows,screen):
    pick=lambda opts:min(opts,key=lambda k:median(screen["samples_us"][k]))
    best=pick(LAYOUTS)
    contenders={e:(pick([k for k in LAYOUTS if e in k]),pick([k for k in LAYOUTS if e not in k])) for e in ("AB","BC")}
    held=measure(region,model,rows,32771+rows,screen["blocks"])
    samples=held["samples_us"]
    value=comparison(samples,best,"AB|C")
    decision="reference" if best=="AB|C" else "inconclusive"
    if value["gain_pct"]>=5 and value["p20_pct"]>0: decision="regional_gain"
    edges={}
    for e,(join,cut) in contenders.items():
        diff=comparison(samples,join,cut)
        diff["action"]=("join" if diff["gain_pct"]>=5 and diff["p20_pct"]>0 else
                        "cut" if diff["gain_pct"]<=-5 and diff["p80_pct"]<0 else "uncertain")
        edges[e]=diff
    return {**held,"selected":best,"decision":decision,"versus_reference":value,"edges":edges}
