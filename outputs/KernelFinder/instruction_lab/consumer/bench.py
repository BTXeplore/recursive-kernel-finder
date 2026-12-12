"""Measure one automatically synthesized two-readout rule in the uint32 ring."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

from .discover import cpu_table, decode, key_of
from .expand import expand, unpack
from .word import word_error
from instruction_lab.tensor_factors import Factor

ROW = (1, 0, -1, -1, 1, 1, 1, 1)
SEEDS = (1009, 3011, 5011)
SHAPES = ((4096, 64), (32768, 64))


def expression(coeffs, symbols):
    terms = []
    for c, s in zip(coeffs, symbols, strict=True):
        if abs(c)>2:
            terms.append(f"+({c % 2**32}u*{s})")
        else:
            terms.extend([("+" if c > 0 else "-") + s]*abs(c))
    return "(" + ("".join(terms) or "0u") + ")"


def emit(fs, row=ROW):
    if word_error(row, fs) is not None:
        raise ValueError("refusing to lower a wrong program")
    acc = [f"p{i}" for i in range(len(fs))]
    decl = "unsigned " + ", ".join(f"{a}=0u" for a in acc) + ";" if acc else ""
    inner = "\n    ".join(f"{p} += {expression(f.left,'ab')} * {expression(f.right,'cd')};"
                             for p, f in zip(acc, fs))
    result = "\n  ".join(f"out[{k}*n+i] = {expression([f.output[k] for f in fs], acc)};"
                             for k in range(2))
    return f"""
extern "C" __global__ void run(const unsigned* __restrict__ in, unsigned* __restrict__ out,
                              const unsigned n, const unsigned depth) {{
  const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  {decl}
  for (unsigned k=0; k<depth; ++k) {{
    const unsigned *base = in+(4*k)*n+i;
    const unsigned a=base[0], b=base[n], c=base[2*n], d=base[3*n];
    {inner}
  }}
  {result}
}}
"""


def programs(gpu):
    report, bank, table = expand(gpu)
    basis = [(1,0),(0,1)]
    direct = tuple(Factor(i, j, (ROW[k],ROW[k+4])) for k,(i,j) in
                   enumerate((i,j) for i in basis for j in basis))
    key = key_of(ROW)
    plans = dict(direct=direct, unit=decode(key,int(cpu_table()[key])), wider=unpack(bank,table[key]))
    return report, plans


def check_numpy(data, row=ROW):
    a,b,c,d = data.transpose(1,0,2)
    terms = [(x*y).sum(axis=0, dtype=np.uint32) for x in (a,b) for y in (c,d)]
    result = np.zeros((2,len(terms[0])), dtype=np.uint32)
    for i,weight in enumerate(row):
        if weight==1:
            result[i//4] += terms[i%4]
        elif weight==-1:
            result[i//4] -= terms[i%4]
        elif weight!=0:
            raise ValueError("expected ternary weights")
    return result


def compare(samples, selected, reference):
    gains = [100*(1-x/y) for x,y in zip(samples[selected], samples[reference], strict=True)]
    return dict(median_gain_pct=median(gains), faster_fraction=sum(x>0 for x in gains)/len(gains))


def run(n, depth, kernels, rounds, row=ROW, baseline="unit"):
    import cupy as cp
    logs = []
    for seed in SEEDS:
        order = Random(seed)
        host = np.random.default_rng(seed).integers(0, 1<<32, size=(depth,4,n), dtype=np.uint32)
        expected = check_numpy(host,row)
        inp = cp.asarray(host)
        outs = {name:cp.empty((2,n),dtype=cp.uint32) for name in kernels}
        args = {name:(inp, outs[name], np.uint32(n), np.uint32(depth)) for name in kernels}
        names = list(kernels)
        def call(name):
            kernels[name](((n+127)//128,), (128,), args[name])
        for name in names:
            for _ in range(10):
                call(name)
            np.testing.assert_array_equal(outs[name].get(),expected)
        start, end = cp.cuda.Event(), cp.cuda.Event()
        samples = {name: [] for name in kernels}
        schedule = []
        for _ in range(rounds):
            order.shuffle(names)
            schedule.append(list(names))
            for name in names:
                start.record()
                call(name)
                end.record()
                end.synchronize()
                samples[name].append(float(cp.cuda.get_elapsed_time(start,end))*1000)
        for name in names:
            np.testing.assert_array_equal(outs[name].get(),expected)
        logs.append(dict(seed=seed, samples_us=samples, order=schedule,
                         medians_us={k:median(t) for k,t in samples.items()}))
    # Both controls have identical launch geometry and visible outputs.
    # Freeze the faster control before opening the other two seeds.
    base = min(("direct",baseline), key=logs[0]["medians_us"].get)
    for record in logs:
        record["vs_control"] = compare(record["samples_us"], "wider", base)
        record["vs_"+baseline] = compare(record["samples_us"], "wider", baseline)
    passed = all(z["vs_control"]["median_gain_pct"] >= 5 and z["vs_control"]["faster_fraction"] >= .8
                 for z in logs[1:])
    return dict(n=n, depth=depth, locked_control=base, trials=logs, clears_timing_threshold=passed)


if __name__ == "__main__":
    import cupy as cp
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    evidence, plans = programs(True)
    sources = {name:emit(fs) for name,fs in plans.items()}
    kernels = {k:cp.RawKernel(src,"run") for k,src in sources.items()}
    report = dict(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                  cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                  search=evidence, row=ROW, coefficients={k:list(map(asdict,fs)) for k,fs in plans.items()},
                  generated_sources=sources, arithmetic="uint32 mod 2**32", block=128, warmup=10,
                  event="one launch, CUDA events, interleaved within each round", runs=[])
    for shape in SHAPES:
        rec = run(*shape, kernels, rounds=31)
        print(shape, rec["locked_control"], rec["clears_timing_threshold"])
        for z in rec["trials"]:
            print(z["seed"], z["medians_us"], z["vs_control"])
        report["runs"].append(rec)
    with a.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
