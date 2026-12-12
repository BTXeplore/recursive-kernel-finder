"""GPU rule mining with exact integer keys, plus an independent CPU enumerator."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from instruction_lab.tensor_factors import Factor, additions
from .pencil import two_products, witness_error, linear_conflict

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
EMPTY = Factor((0, 0), (0, 0), (0, 0))
ATOMS = (EMPTY,) + tuple(Factor(u, v, w) for u, v, w in
                         product(DIRECTIONS, DIRECTIONS, product((-1, 0, 1), repeat=2)) if any(w))
N = len(ATOMS)
SIZE, MISSING = 3**8, 2**31-1
COEFS = np.array([[a*b*c for c in f.output for a in f.left for b in f.right]
                  for f in ATOMS], dtype=np.int8)


def target(key):
    return tuple(key // 3**i % 3 - 1 for i in range(8))


def key_of(row):
    if len(row) != 8 or not all(x in (-1, 0, 1) for x in row):
        raise ValueError("expected 8 ternary coefficients")
    return sum((x+1)*3**i for i, x in enumerate(row))


def decode(key, code):
    if code == MISSING:
        # Four coordinate products always suffice for two ternary readouts.
        r = target(key)
        return tuple(Factor(DIRECTIONS[i//2], DIRECTIONS[i%2], (r[i], r[i+4]))
                     for i in range(4) if r[i] or r[i+4])
    ids = (code//(N*N), code//N % N, code % N)
    if not 0 <= ids[0] <= ids[1] <= ids[2] < N:
        raise ValueError("bad atom ID")
    return tuple(ATOMS[i] for i in ids if i)


def cpu_table():
    # Independent CPU enumeration by prefix. First key in lexicographic order
    # has the fewest nonzero factors since all triples are sorted and padded.
    table = np.full(SIZE, MISSING, np.int32)
    j, k = np.triu_indices(N)
    pairs = COEFS[j] + COEFS[k]
    ids = (j*N+k).astype(np.int32)
    weights = np.array([3**i for i in range(8)], np.int32)
    pos = 0
    for i, atom in enumerate(COEFS):
        rows = pairs[pos:] + atom
        valid = (np.abs(rows) <= 1).all(axis=1)
        keys = (rows[valid]+1) @ weights
        np.minimum.at(table, keys, i*N*N + ids[pos:][valid])
        pos += N-i
    return table


SOURCE = r"""
extern "C" __global__ void mine(const signed char* __restrict__ atoms,
                                 int n, int* __restrict__ table) {
  const int id = blockIdx.x*blockDim.x+threadIdx.x;
  if (id >= n*n*n) return;
  const int a = id/(n*n), b = (id/n)%n, c = id%n;
  if (a>b || b>c) return;
  int key = 0;
  #pragma unroll
  for (int d = 7; d >= 0; --d) {
    int v = atoms[8*a+d] + atoms[8*b+d] + atoms[8*c+d];
    if (v < -1 || v > 1) return;
    key = 3*key + v + 1;
  }
  atomicMin(table+key, id);
}
"""


def gpu_runner():
    import cupy as cp
    n = np.int32(N)
    mine = cp.RawKernel(SOURCE, "mine")

    def run():
        # Include host to device copy, allocation, table reset, kernel, return
        # and synchronization. The process-wide context and JIT are warmed up.
        a = cp.asarray(COEFS)
        table = cp.full(SIZE, MISSING, dtype=cp.int32)
        mine(((N**3 + 255)//256,), (256,), (a, n, table))
        return table.get()
    return run, dict(device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                     cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion())


def analyze(table):
    groups = Counter()
    for key, value in enumerate(table):
        row = target(key)
        fs = decode(key, int(value))
        if witness_error(row, fs) is not None:
            raise ArithmeticError(("coefficient mismatch", key))
        status, proof = two_products(row[:4], row[4:])
        groups[status, len(fs)] += 1
        if (status == "dependent" and len(fs) > 2) or (
                status in ("no_rational_pair", "rational_only") and len(fs) <= 2):
            raise ArithmeticError(("bound violated", key))
        if proof is not None:
            if len(fs) < 2:
                raise ArithmeticError("independent outputs need at least two products")
            if all(abs(c) <= 1 for f in proof for v in asdict(f).values() for c in v) and len(fs) > 2:
                raise ArithmeticError(("missing feasible witness", key))

    out = {}
    for label, row in [
        ("trace_cross", (1, 0, 0, 1, 0, 1, 1, 0)),
        ("sum_checkerboard", (1, 1, 1, 1, 1, -1, -1, 1)),
        ("complex_product", (1, 0, 0, -1, 0, 1, 1, 0))]:
        key = key_of(row)
        fs = decode(key, int(table[key]))
        out[label] = dict(row=row, classification=two_products(row[:4], row[4:])[0],
                          products=len(fs), additions=additions(fs, 2),
                          factors=list(map(asdict, fs)))
    return {"groups": {f"{s}/{r}": n for (s, r), n in sorted(groups.items())},
            "examples": out, "checked": sum(groups.values())}


def experiment(gpu, rounds):
    if rounds < 1:
        raise ValueError("positive rounds required")
    methods, info = {"numpy": cpu_table}, dict(numpy=np.__version__)
    if gpu:
        methods["cuda"], env = gpu_runner()
        info.update(env)
    ref = cpu_table()
    times = {key: [] for key in methods}
    first = {}
    for i in range(rounds+1):
        for key in (list(methods) if i%2 else list(reversed(methods))):
            t = perf_counter_ns()
            val = methods[key]()
            ms = (perf_counter_ns()-t)*1e-6
            if i == 0:
                first[key] = ms
            else:
                times[key].append(ms)
            if not np.array_equal(val, ref):
                raise ArithmeticError("table mismatch")
    t = perf_counter_ns()
    validated = analyze(ref)
    verify_ms = (perf_counter_ns()-t)*1e-6
    return dict(environment=info, grammar_atoms=N-1, unordered_triples_including_padding=comb(N+2, 3),
                table_sha256=sha256(ref.astype("<i4").tobytes()).hexdigest(),
                first_call_ms=first, steady_ms=times, median_ms={k:median(v) for k, v in times.items()},
                cpu_analysis_ms=verify_ms, **validated,
                p03_example=linear_conflict("0.045", "0.00001", [1]*4, ["0.0000013"]*4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--rounds", type=int, default=21)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    report = experiment(args.gpu, args.rounds)
    raw = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(raw+"\n")
    print(raw)
