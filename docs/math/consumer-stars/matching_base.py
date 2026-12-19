"""Check the four principal columns with matching weights, before cube reduction.

Run python -I -B -Werror matching_base.py. All matrices carry sixteen times
the normalized coefficients modulo 512, including the 8,8 diagonal 16/g.
"""
from itertools import combinations

import numpy as np


def masks(k, d):
    return np.array([sum(1 << i for i in S) for S in combinations(range(k), d)])


def inc(row, col):
    return ((row[:, None] & col) == col).astype(np.int64)


def check(k):
    mod = 512
    g = -2 * pow(9, -1, mod) % mod
    d = k-18
    c, f = (1-g*d) % mod, (1-2*g) % mod
    top, mid, low = (masks(k, r) for r in (10, 9, 8))
    n, m, l = map(len, (top, mid, low))
    h, a = n+m, (m+1)//2
    H, X, Y, Z = slice(0, h), slice(0, n), slice(n, h), slice(h, h+l)
    eps, F, G = inc(top, mid), inc(mid, low), inc(top, low)
    R = F @ F.T
    I = np.eye(m, dtype=np.int64)
    J = I.copy()
    J[:a] = 0
    J[a:, :m-a] = -np.eye(m-a, dtype=np.int64)
    EJ = eps @ J
    ten = np.vstack((np.eye(n, dtype=np.int64), eps.T, f*G.T))
    unit = np.vstack((np.zeros_like(eps), I, f*F.T))
    diff = np.vstack((eps @ (I-J), R, np.zeros_like(F.T)))
    small = unit - (g*pow(c, -1, mod) % mod)*np.vstack((np.zeros_like(eps), R, np.zeros_like(F.T)))
    cols = np.hstack((ten, (unit-8*g*diff)[:, :a], unit[:, :a], small[:, a:])) % mod
    cols[X] = (cols[X] - g*EJ @ cols[Y]) % mod

    sets = np.concatenate((top, mid, low))
    pop = np.array([i.bit_count() for i in range(1 << k)])
    size = pop[sets]
    union = sets[:, None] | sets
    xor = sets[:, None] ^ sets
    # The required moduli after multiplication by 16 are 2^(25-|S|-|T|).
    need = 1 << (25-size[:, None]-size)
    eye8 = np.eye(l, dtype=np.int64)
    adj8 = (pop[union[Z, Z]] == 9).astype(np.int64)
    fixed = 16*f*f*((g-2*c*g)*eye8 - 2*g*g*((k-9)*eye8+adj8)) % mod
    total = 0
    for i in range(0, k-1, 2):
        edge = 3 << i
        Dsum, Psum, Lsum = [pop[s & edge] for s in (top, mid, low)]
        De, Pe, Le = [(v == 2).astype(np.int64) for v in (Dsum, Psum, Lsum)]
        p = -g*Psum
        weights = np.concatenate((16*(g*De-g*g*Dsum), 2*p[:a],
                                  (16*c-2)*p[:a], 16*c*p[a:])) % mod
        got = ((cols*weights) @ cols.T) % mod
        # Independent support oracle. Every point must occur at least twice.
        valid = ((union & edge) == edge) & ((xor & edge) == xor)
        u = pop[union | edge]
        goal = valid * (-72*(u == 8)+16*(u == 9)+16*g*(u == 10))

        # HH corrections after undoing the shear. Pe is supported on O(k^7)
        # rows; the F diagonal family is shared over all edges.
        got[X, Y] -= 16*g*(eps*Pe)
        got[Y, X] -= 16*g*(eps*Pe).T
        got[Y, Y] += 16*((1-g*(d-4))*(I*Pe)-g*(R*Pe+Pe[:, None]*R)
                         + g*(F*(Le-g*Lsum)) @ F.T)
        # For T avoiding the edge, K[S,T] counts S=T+edge-{x}, x in T.
        # All K rows contain both endpoints. Undo its shear as well.
        K = ((mid[:, None] & (low | edge)) == mid[:, None]).astype(np.int64)
        K *= Pe[:, None]
        fix = np.vstack(((16*f*g*g % mod)*(EJ @ K), -16*f*g*K))
        got[H, Z] += fix
        got[Z, H] += fix.T
        got[Z, Z] -= fixed
        # The sole predicted residual in 10,8 is -g^2 eps J Psum F.
        expected = goal.copy()
        expected[X, Z] -= (16*g*g % mod)*(EJ @ (F*Psum[:, None]))
        expected[Z, X] = expected[X, Z].T
        # Each excluded eight-set touches an endpoint. Correct those rows
        # and columns directly, at most 2*C(k-1,7) of each per edge.
        excluded = h+np.flatnonzero(Lsum)
        for M in (got, expected):
            M[excluded, :] = goal[excluded, :]
            M[:, excluded] = goal[:, excluded]
        bad = (got-expected) % need
        if bad.any():
            x, y = np.argwhere(bad)[0]
            raise AssertionError((k, edge, sets[x], sets[y], got[x, y], expected[x, y], need[x, y]))
        total += (h+int((Lsum == 0).sum()))**2
    print(f"k={k} edges={k//2} checked={total} entries outside excluded rows/cols PASS")


if __name__ == "__main__":
    for k in (10, 11, 12):
        check(k)
