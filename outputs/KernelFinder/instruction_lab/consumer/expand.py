"""Probe where the initial grammar was binding. Search two-product extensions on GPU."""
from collections import Counter
from hashlib import sha256
from math import comb, gcd
from itertools import product
import numpy as np

from instruction_lab.tensor_factors import Factor
from .discover import EMPTY, SIZE, MISSING, cpu_table, decode, target
from .pencil import two_products, witness_error


def infer_limits(table):
    """Use exact witness gaps to propose coefficient budgets for each leg."""
    counts = Counter()
    for i, code in enumerate(table):
        row = target(i)
        if len(decode(i, int(code))) <= 2:
            continue
        _, fs = two_products(row[:4], row[4:])
        if fs:
            sizes = tuple(max(abs(c) for f in fs for c in getattr(f, name))
                          for name in ("left", "right", "output"))
            counts[sizes] += 1
    return counts


def pairs(lim, primitive):
    for a, b in product(range(-lim, lim+1), repeat=2):
        if not (a or b):
            continue
        if primitive and ((a or b) < 0 or gcd(a,b) != 1):
            continue
        yield a, b


def bank(limits):
    if any(type(x) is not int or x not in (1, 2) for x in limits) or len(limits) != 3:
        raise ValueError("only signed-unit coefficients and the first extension are supported")
    fs = (EMPTY,) + tuple(Factor(u,v,w) for u,v,w in product(
        pairs(limits[0], True), pairs(limits[1], True), pairs(limits[2], False)))
    # Each atom coefficient has magnitude <= 8, pair sums <= 16.
    digits = np.array([[a*b*c for c in f.output for a in f.left for b in f.right]
                       for f in fs], dtype=np.int8)
    return fs, digits


KERNEL = r"""
extern "C" __global__ void mine_pair(const signed char* a, int n, int* table) {
  const int code = blockDim.x*blockIdx.x + threadIdx.x;
  if (code >= n*n) return;
  const int i = code/n, j = code%n;
  if (i>j) return;
  int key = 0;
  #pragma unroll
  for (int k=7; k>=0; --k) {
    int x = a[8*i+k]+a[8*j+k];
    if (x>1 || x<-1) return;
    key = key*3+x+1;
  }
  atomicMin(table+key, code);
}
"""


def enumerate_pairs(digits, gpu):
    n = len(digits)
    if gpu:
        import cupy as cp
        mine = cp.RawKernel(KERNEL, "mine_pair")
        dst = cp.full(SIZE, MISSING, dtype=cp.int32)
        buf = cp.asarray(digits)
        mine(((n*n+255)//256,), (256,), (buf, np.int32(n), dst))
        return dst.get()
    result = np.full(SIZE, MISSING, dtype=np.int32)
    # Exact packed ternary indices. Do not alias out-of-range coefficient vectors.
    powers = np.array([3**k for k in range(8)], dtype=np.int32)
    for start in range(0,n,64):
        sums = digits[start:start+64,None,:] + digits[None,:,:]
        ok = (np.abs(sums) <= 1).all(axis=-1)
        i,j = np.nonzero(ok)
        ids = (i+start)*n+j
        np.minimum.at(result, (sums[i,j]+1) @ powers, ids.astype(np.int32))
    return result


def unpack(fs, code):
    return tuple(fs[q] for q in divmod(int(code), len(fs)) if q)


def expand(gpu):
    previous = cpu_table()
    gaps = infer_limits(previous)
    high = tuple(max(x[i] for x in gaps) for i in range(3))
    report = {"suggested_caps": {str(k): v for k,v in sorted(gaps.items())}}
    starting = {i for i,code in enumerate(previous) if len(decode(i,int(code))) <= 2}
    last = starting
    for label, caps in (("output_only", (1,1,high[2])), ("expanded", high)):
        fs, digits = bank(caps)
        cpu = enumerate_pairs(digits, False)
        if gpu:
            found = enumerate_pairs(digits, True)
            if not np.array_equal(cpu, found):
                raise ArithmeticError("CPU and GPU pair searches disagree")
        else:
            found = cpu
        hits = set(map(int, np.flatnonzero(found != MISSING)))
        if not last <= hits:
            raise ArithmeticError("nonmonotone grammar")
        for k in hits:
            if witness_error(target(k), unpack(fs, found[k])) is not None:
                raise ArithmeticError("bad factor certificate")
        report[label] = dict(limits=caps, unordered_pairs_including_padding=comb(len(fs)+1,2),
                             two_or_less=len(hits), extra_vs_previous=len(hits-last),
                             table_sha256=sha256(found.astype("<i4").tobytes()).hexdigest())
        last = hits
    for k in range(SIZE):
        row = target(k)
        expect = two_products(row[:4],row[4:])[0] in ("integer_pair", "dependent")
        if expect != (k in last):
            raise ArithmeticError(("classifier and enumeration disagree", k))
    report.update(exhaustive_checks=SIZE, extra_vs_initial=len(last-starting), cuda_checked=gpu)
    return report, fs, found
