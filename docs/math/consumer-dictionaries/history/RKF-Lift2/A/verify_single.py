"""Independent exact finite-field test for joint.md, section 2."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from verify import masks


def test(k, prime):
    p = prime
    g = -2*pow(9, -1, p) % p
    a, c = (1-2*g) % p, (1-g*(k-18)) % p
    ci, ai = pow(c, -1, p), pow(a, -1, p)
    top, bot = np.array(masks(k, 10)), np.array(masks(k, 8))
    paint = (1 << (k//2)) - 1
    A, B = sorted(([s for s in masks(k, 9) if (s & paint).bit_count()%2 == bit]
                   for bit in range(2)), key=len, reverse=True)
    mid = np.array(A+B)
    n, m, l, b = map(len, (top, mid, A, B))
    inc = lambda row, col: ((row[:, None] & col[None, :]) == col[None, :]).astype(np.int64)
    eps, F, G = inc(top, mid), inc(mid, bot), inc(top, bot)
    R = F @ F.T
    I = np.eye(m, dtype=np.int64)
    J = I.copy()
    J[:l] = 0
    J[l:, :b] = -np.eye(b, dtype=np.int64)
    C = I-J
    Z = np.vstack((np.eye(n, dtype=np.int64), eps.T))
    X = np.vstack((np.zeros_like(eps), I))
    U = -g * np.vstack((eps @ C, R)) % p
    W = (X - (g*ci%p)*(X @ R)) % p
    high = np.hstack((Z, (X+8*U)[:, :l], X[:, :l], W[:, l:])) % p
    low = a*np.hstack((G.T, F.T[:, :l], F.T[:, :l], F.T[:, l:])) % p
    main = np.vstack((high, low))
    fixed = (-g*F + (g*g*ci%p) * (R[:, l:] @ F[l:])) % p
    common = (g*(eps.T @ G) + (c*I-g*R) @ F) % p
    for t in masks(k, 1):
        d, w, el = [(s & t != 0).astype(np.int64) for s in (top, mid, bot)]
        add = w[:, None]*F-F*el
        t1 = w[:l] * pow(8, -1, p)
        weights = np.concatenate((g*d, t1, c*w[:l]-g-t1, c*w[l:]-g))*ai % p
        got = ((main*weights % p) @ low.T) % p
        want1 = g*eps @ J @ add + g*(G-eps @ C @ F)*el
        want2 = add + common*el + fixed
        want3 = a*((g*G.T*d) @ G+(F.T*(c*w-g)) @ F)
        assert np.array_equal(got, np.vstack((want1, want2, want3)) % p)
    print(f"k={k} p={prime} singleton columns {k*len(bot)} PASS", flush=True)


if __name__ == "__main__":
    for prime in (65537, 32749):
        for k in (10, 11, 12):
            test(k, prime)
