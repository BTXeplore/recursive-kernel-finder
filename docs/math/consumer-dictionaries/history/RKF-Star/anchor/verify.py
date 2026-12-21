"""Exact column checks for the star construction. Run python -B -Werror verify.py."""
from fractions import Fraction as Q
from itertools import combinations
import numpy as np

MOD = 256  # all main weights are multiplied by 8 before matrix multiplication


def red(x):
    return (x.numerator * pow(x.denominator, -1, MOD)) % MOD


def mul(a, b):
    # Integer dot products in binary64 with a priori bound < 2**53.
    assert a.shape[1] * (MOD-1)**2 < 2**53
    return (((a % MOD).astype(np.float64) @
             (b % MOD).astype(np.float64)).astype(np.int64) % MOD)


def masks(m, s):
    return [sum(1 << u for u in group) for group in combinations(range(m), s)]


def test(m):
    gq = Q(-2, 9)
    d = m-18
    cq, aq = 1-gq*d, 1-2*gq
    rq = -gq*gq/(cq-gq)
    g, a, ai = map(red, (gq, aq, 1/aq))
    half = (1 << (m//2))-1
    big, small = sorted(([s for s in masks(m, 9) if (s & half).bit_count()%2 == t]
                         for t in (0, 1)), key=len, reverse=True)
    top, mid, low = [np.array(z, dtype=np.int64) for z in
                     (masks(m, 10), big + small, masks(m, 8))]
    n, M, l, b, q = map(len, (top, mid, low, big, small))
    ix = np.eye(n, dtype=np.int64)
    eye = np.eye(M, dtype=np.int64)
    J = eye.copy()
    J[:b] = 0
    J[b:, :q] = -np.eye(q, dtype=np.int64)
    C = eye-J
    assert np.array_equal(J @ J.T, 2*np.diag([0]*b+[1]*q))

    def inc(s, t):
        return ((s[:, None] & t[None, :]) == t[None, :]).astype(np.int64)

    ep, F, G = inc(top, mid), inc(mid, low), inc(top, low)
    R = mul(F, F.T)
    eJ = mul(ep, J)
    hd = n+2*M
    X, Y, Z = slice(n), slice(n, n+M), slice(n+M, hd)
    zero = np.zeros_like(ep)
    columns = [np.vstack((ix, ep.T, np.zeros_like(ep.T), a*G.T, -a*g*G.T))]
    specs = []
    for smallroot in (True, False):
        if smallroot:
            root, h, u, vx, vj, kr = map(red, (
                rq, (cq-gq)/(1-rq), 1/(1-rq), -gq/(cq-gq),
                -gq**2/(cq-gq), -gq/(cq-gq)))
        else:
            root, h, u, vx, vj, kr = map(red, (
                Q(1), (gq-cq*rq)/(1-rq), -rq/(1-rq), rq*gq/(gq-cq*rq),
                gq**2/(gq-cq*rq), rq*gq/(gq-cq*rq)))
        U = mul(ep, vx*C+vj*J)
        V = np.vstack((zero, eye, root*eye, a*F.T, a*(root-g)*F.T))
        W = np.vstack((U, kr*R, np.zeros_like(eye),
                       np.zeros_like(F.T), np.zeros_like(F.T)))
        select = (np.arange(M) < b) & smallroot
        columns += [(V+8*W)[:, select], V[:, select], (V+W)[:, ~select]]
        specs.append((root, h, u, U, kr, select))

    mat = np.hstack(columns) % MOD
    assert mat.shape == (hd+2*l, n+2*M+b)
    anchor = 1 << m
    hg = np.concatenate((top, mid, mid+anchor))
    allsets = np.concatenate((hg, low, low+anchor))
    pop = np.array([i.bit_count() for i in range(2*anchor)], dtype=np.int64)
    fixedrow = pop[hg][:, None]
    fixedcol = pop[allsets][None, :]
    vals = np.array([pow(g, i, MOD) for i in range(m+3)], dtype=np.int64)
    masks_i = [0] + masks(m, 1)
    checked = 0
    for i in masks_i:
        dt, pm, pl = [((z & i) == i).astype(np.int64) for z in (top, mid, low)]
        scale = ai if i else 1
        for t in (0, 1):
            lam = g*(-g)**t % MOD
            label = i+t*anchor
            weights = [8*scale*lam*dt]
            # Explicitly remove only the inexpensive matrix families in the proof.
            diff = np.zeros((hd, hd+2*l), dtype=np.int64)
            diff[Y, Y] -= scale*lam*(mul(F*pl, F.T) if i else R)
            for root, h, u, U, kr, select in specs:
                p = scale*h*(root-g)**t*pm % MOD
                z = (-scale*lam*u if i else 0) % MOD
                weights += [p[select], (7*p+8*z)[select], (8*p+8*z)[~select]]
                linear = (p + z*(~select)) % MOD
                second = np.where(select, 8*p, p+z) % MOD
                diff[Y, Y] += kr*kr*mul(R*second, R)
                one = (kr*z*(~select)) % MOD
                diff[Y, Y] += R*one + one[:, None]*R
                err = (one if i else kr*linear) % MOD
                diff[Y, Z] += (root*err % MOD)*R
                if not i:
                    diff[X, Y] += kr*mul(U*second, R)
                else:
                    for e in (0, 1):
                        sl = slice(hd+e*l, hd+(e+1)*l)
                        j = e+t
                        zf = a*z*(root-g)**e % MOD
                        hf = h*(root-g)**j % MOD
                        diff[X, sl] += hf*mul(U, F*pl)+zf*mul(U*(~select), F)
                        diff[Y, sl] += hf*(F*pl+kr*mul(R, pm[:, None]*F))
                        diff[Y, sl] += zf*(F+kr*mul(R*(~select), F))
                        diff[Z, sl] += root*(hf*F*pl+zf*F)
            if i:
                L = pm[:, None]*F-F*pl
                for e in (0, 1):
                    sl = slice(hd+e*l, hd+(e+1)*l)
                    coeff = g*(-g)**(e+t) % MOD
                    diff[X, sl] += coeff*G*pl
                    diff[Y, sl] += coeff*(mul(R, L)+mul(ep.T, G*pl))
            diff[Y, X] = diff[X, Y].T
            diff[Z, Y] = diff[Y, Z].T
            main = mul(mat[:hd]*np.concatenate(weights), mat.T)
            got = (main-8*diff) % MOD

            # Undo the two shears before comparing to the original local table.
            got[X] = (got[X]-g*mul(eJ, got[Y])) % MOD
            got[Z] = (got[Z]-g*got[Y]) % MOD
            got[:, X] = (got[:, X]-g*mul(got[:, Y], eJ.T)) % MOD
            got[:, Z] = (got[:, Z]-g*got[:, Y]) % MOD
            S, T = hg[:, None], allsets[None, :]
            union = S | T | label
            twice = (S & T) | ((S | T) & label)
            want = 8*(union == twice)*vals[pop[union]-9]
            modulus = 8 << np.maximum(2, 23-fixedrow-fixedcol-label.bit_count())
            ncols = hd+2*l if i else hd
            bad = np.argwhere(((got-want) % modulus)[:, :ncols])
            if len(bad):
                x, y = bad[0]
                raise ArithmeticError((m, i, t, x, y, got[x,y], want[x,y],
                                       modulus[x,y], len(bad)))
            checked += hd*ncols
    print(f"m={m} labels={2*len(masks_i)} entries={checked} columns={mat.shape[1]} PASS",
          flush=True)


if __name__ == "__main__":
    for size in (9, 10, 11, 12):
        test(size)
