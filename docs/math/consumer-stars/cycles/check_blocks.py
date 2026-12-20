"""Independent check of the four principal columns for U9 + U10/(1-2*t).

Run with python -I -B -Werror check_blocks.py. Requires NumPy only.
All pairs are tested for each k, so all cycle edges and overlaps are included.
Rows/columns of size eight touching the given edge are directly correctable
and are excluded from the reported counts. Every other ordered entry is tested.
"""
import os
from itertools import combinations
from math import comb

# Small independent products run faster without launching many BLAS threads.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

MOD = 512
CENTERS = (0, 1, 2, 3, 4, 7, 16, 25)


def masks(k, d):
    return np.array([sum(1 << j for j in S) for S in combinations(range(k), d)],
                    dtype=np.int64)


def inc(row, col):
    return ((row[:, None] & col) == col).astype(np.int64)


def product(A, B):
    """Exact nonnegative integer dot products, accumulated in binary64."""
    if A.shape[1] * (MOD - 1)**2 >= 2**53:
        raise OverflowError("Dot products no longer guaranteed exact.")
    x = (A % MOD).astype(np.float64)
    y = (B % MOD).astype(np.float64)
    return (x @ y).astype(np.int64) % MOD


def shear(m, dense):
    """The second shear lifts an orthogonal matrix that is not a permutation."""
    a, b = (m+1)//2, m//2
    U = np.eye(a, b, dtype=np.int64)
    if dense:
        d = b-(b % 2)
        assert d >= 4
        U[:d, :d] = 1-np.eye(d, dtype=np.int64)
        assert U[0].sum() > 1
    J = np.zeros((m, m), dtype=np.int64)
    J[a:, :a] = -U.T
    J[a:, a:] = np.eye(b, dtype=np.int64)
    assert not ((J @ J.T) % 2).any()
    assert np.array_equal(J[:, a:], np.eye(m, dtype=np.int64)[:, a:])
    return J


def check(k, dense):
    top, mid, low = (masks(k, d) for d in (10, 9, 8))
    n, m = len(top), len(mid)
    a, h = (m+1)//2, n+m
    X, Y, Z = slice(n), slice(n, h), slice(h, None)
    ep, F, G = inc(top, mid), inc(mid, low), inc(top, low)
    R = F @ F.T
    Im = np.eye(m, dtype=np.int64)
    J = shear(m, dense)
    EJ = ep @ J
    d = k-18
    pop = np.array([j.bit_count() for j in range(1 << k)], dtype=np.int64)
    models = []
    for t in CENTERS:
        # The external scale remains gamma^9 h^(|S|+|T|+2), gamma = -2/9.
        # Only the coefficient on union size 10 changes.
        odd = 1-2*t
        g = -2*pow(9*odd, -1, MOD) % MOD
        c, f = (1-g*d) % MOD, (1-2*g) % MOD
        ten = np.vstack((np.eye(n, dtype=np.int64), ep.T, f*G.T))
        unit = np.vstack((np.zeros_like(ep), Im, f*F.T))
        slope = np.vstack((ep @ (Im-J), R, np.zeros_like(F.T)))
        tail = np.vstack((np.zeros_like(ep), R, np.zeros_like(F.T)))
        small = unit - (g*pow(c, -1, MOD) % MOD)*tail
        V = np.hstack((ten, (unit-8*g*slope)[:, :a], unit[:, :a], small[:, a:])) % MOD
        V[X] = (V[X] - g*product(EJ, V[Y])) % MOD
        models.append((t, g, c, f, V))

    count = entries = low_entries = 0
    for i, j in combinations(range(k), 2):
        edge = (1 << i) | (1 << j)
        dt, pm, pl = [pop[S & edge] for S in (top, mid, low)]
        De, Pe, Le = [(w == 2).astype(np.int64) for w in (dt, pm, pl)]
        # The nine-layer correction still sums over the ENTIRE eight-layer.
        F2, F1 = product(F*Le, F.T), product(F*pl, F.T)
        keep = np.flatnonzero(pl == 0)
        L = low[keep]
        assert len(keep) == comb(k-2, 8)
        sets = np.concatenate((top, mid, L))
        indices = np.concatenate((np.arange(h), h+keep))
        sizes = pop[sets]
        # After multiplying by 16 the moduli are 2^(25-|S|-|T|).
        need = 1 << (25-sizes[:, None]-sizes)
        union = sets[:, None] | sets | edge
        twice = (sets[:, None] & sets) | ((sets[:, None] | sets) & edge)
        active = union == twice
        n9 = (active & (pop[union] == 9)).astype(np.int64)
        n10 = (active & (pop[union] == 10)).astype(np.int64)
        # 8,8 target is zero, including its diagonal. Its main contribution is
        # removed with a single edge-independent formula on the retained rows.
        assert not (n9[Z, Z] | n10[Z, Z]).any()
        eye = np.eye(len(L), dtype=np.int64)
        adjacent = (pop[L[:, None] | L] == 9).astype(np.int64)
        K = inc(L | edge, mid).T*Pe[:, None]
        pushed = EJ @ K
        residual = EJ @ (pm[:, None]*F[:, keep])
        for t, g, c, f, columns in models:
            V = columns[indices]
            p = -g*pm
            weights16 = np.concatenate((16*(g*De-g*g*dt), 2*p[:a],
                                        (16*c-2)*p[:a], 16*c*p[a:])) % MOD
            got = product(V*weights16, V.T)
            # HH terms supported on Pe, and the shared F-diagonal correction.
            got[X, Y] -= 16*g*(ep*Pe)
            got[Y, X] -= 16*g*(ep*Pe).T
            got[Y, Y] += 16*((1-g*(d-4))*(Im*Pe)-g*(R*Pe+Pe[:, None]*R)
                             + g*(F2-g*F1))
            # 9,8 low-cost correction and its effect under the inverse shear.
            got[Y, Z] -= 16*f*g*K
            got[Z, Y] -= 16*f*g*K.T
            got[X, Z] += (16*f*g*g % MOD)*pushed
            got[Z, X] += (16*f*g*g % MOD)*pushed.T
            # Cancel the predicted single binary digit at 10,8 and 8,10.
            got[X, Z] += (16*g*g % MOD)*residual
            got[Z, X] += (16*g*g % MOD)*residual.T
            # Check this block before subtraction so the test cannot pass
            # by resetting the retained eight-layer to its target.
            fixed8 = (16*f*f % MOD)*((g-2*c*g)*eye-2*g*g*((k-9)*eye+adjacent))
            if ((got[Z, Z]-fixed8) % MOD).any():
                raise ArithmeticError(("fixed8", k, dense, t, i, j))
            got[Z, Z] -= fixed8
            goal = 16*(n9+g*n10)
            bad = (got-goal) % need
            if bad.any():
                x, y = np.argwhere(bad)[0]
                raise ArithmeticError((k, dense, t, i, j, sets[x], sets[y],
                                       got[x,y], goal[x,y], need[x,y]))
            count += 1
            entries += len(sets)**2
            low_entries += len(L)**2
    assert count == len(CENTERS)*comb(k, 2)
    mode = "dense" if dense else "paired"
    print(f"k={k} shear={mode} edge_cases={count} entries={entries} "
          f"retained_8x8={low_entries} PASS", flush=True)
    return count, entries, low_entries


if __name__ == "__main__":
    results = [check(k, dense) for k in (10, 11, 12) for dense in (False, True)]
    total, entries, low = (sum(q) for q in zip(*results))
    print(f"TOTAL models={len(results)*len(CENTERS)} edge_cases={total} "
          f"entries={entries} retained_8x8={low} PASS")
