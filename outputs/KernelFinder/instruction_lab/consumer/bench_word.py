"""Compile all word-only witnesses. Time the first key of each discriminant class."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .bench import check_numpy, emit, run, SEEDS, SHAPES
from .discover import decode, MISSING, target
from .pencil import det
from .synthesis import compile_bank
from .word import word_program


def cases(integer):
    for key,terms in enumerate(integer):
        row = target(key)
        word = word_program(row, terms)
        if len(word) == len(terms):
            continue
        a,b = row[:4],row[4:]
        x,y = det(a),det(b)
        m = det(tuple(s+t for s,t in zip(a,b))) - x - y
        yield key,m*m-4*x*y,dict(direct=decode(key,MISSING),integer=terms,wider=word)


def validate_all(cp, programs):
    """A separate CUDA entry point per key. Nonmultiple tail and full-width input."""
    n,depth = 131,7
    arrays = []
    for seed in SEEDS:
        host = np.random.default_rng(seed).integers(0,2**32,(depth,4,n),dtype=np.uint32)
        arrays.append((host,cp.asarray(host)))
    out = cp.empty((2,n),dtype=cp.uint32)
    digest = sha256()
    for start in range(0,len(programs),32):
        group = programs[start:start+32]
        code = "".join(emit(fs["wider"],target(k)).replace("void run(",f"void run{k}(")
                       for k,_,fs in group)
        module = cp.RawModule(code=code)
        digest.update(code.encode())
        for key,_,_ in group:
            kernel = module.get_function(f"run{key}")
            for host,inputs in arrays:
                out.fill(0)
                kernel(((n+127)//128,),(128,),(inputs,out,np.uint32(n),np.uint32(depth)))
                np.testing.assert_array_equal(out.get(),check_numpy(host,target(key)))
    for host,inputs in arrays:
        np.testing.assert_array_equal(inputs.get(),host)
    return dict(n=n, depth=depth, seeds=SEEDS, compiled=len(programs), source_sha256=digest.hexdigest())


def measure():
    import cupy as cp
    receipt,_,table = compile_bank(True)
    programs = list(cases(table))
    representatives = {}
    for key,d,plans in programs:
        representatives.setdefault(d,(key,plans))
    if len(programs)!=receipt["word"]["word_only_pairs"]:
        raise ArithmeticError("word-only total changed")
    result = dict(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                  cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                  witness_sha256=receipt["word"]["witness_sha256"],
                  counts=dict(Counter(d for _,d,_ in programs)), block=128, warmup=10,
                  event="one launch, CUDA events, interleaved within each round",
                  checked=validate_all(cp,programs), representatives=[])
    for disc,(key,plans) in representatives.items():
        row = target(key)
        sources = {name:emit(fs,row) for name,fs in plans.items()}
        kernels = {name:cp.RawKernel(src,"run") for name,src in sources.items()}
        rec = dict(key=key, row=row, discriminant=disc, generated_sources=sources,
                   coefficients={name:list(map(asdict,fs)) for name,fs in plans.items()},
                   runs=[run(*shape,kernels,rounds=31,row=row,baseline="integer") for shape in SHAPES])
        result["representatives"].append(rec)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    args = p.parse_args()
    result = measure()
    with args.out.open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2,allow_nan=False)
        file.write("\n")
    print(result["checked"])
    for rec in result["representatives"]:
        for r in rec["runs"]:
            print(rec["key"],r["n"],r["locked_control"],r["clears_timing_threshold"],
                  [(round(t["vs_control"]["median_gain_pct"],2),round(t["vs_control"]["faster_fraction"],2))
                   for t in r["trials"][1:]])
