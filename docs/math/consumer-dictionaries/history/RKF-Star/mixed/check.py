"""Finite checks for README.md. Run python -I -B -Werror check.py."""
from itertools import combinations, product
from math import comb

import numpy as np


def masks(b, d):
    return np.array([sum(1 << i for i in S) for S in combinations(range(b), d)],
                    dtype=np.int64)


def inc(x, y):
    return ((x[:, None] & y[None, :]) == y[None, :]).astype(np.int64)


def local(x, y, z):
    """Evaluate the transformed tensor without layer identities."""
    twice = (x & y) | (x & z) | (y & z)
    if twice != x | y | z:
        return 0
    return (-8)**twice.bit_count() * (-6)**(x & y & z).bit_count()


def check_centre(t):
    a = 1 - 2*t
    vs = np.zeros((1 << t, t+1), dtype=np.int64)
    vs[0] = 1
    for i in range(t):
        vs[1 << i, 1:1+i] = 4
        vs[1 << i, 1+i] = -2
        vs[1 << i, 0] = (-2 * (4*i-2) * pow(a, -1, 32)) % 32
    assert (vs[1:, 0] % 4 == 0).all()
    weight = np.array([a] + [2]*t)
    got = np.einsum("ar,br,cr,r->abc", vs, vs, vs, weight)
    for x, y, z in product(range(1 << t), repeat=3):
        assert (got[x, y, z] - local(x, y, z)) % 32 == 0
    return got.size


def check_boundary(b, d):
    top, low = masks(b, d), masks(b, d-1)
    m = len(top)
    F = inc(top, low)
    q, h = -8, -6
    # Multiply the identity by h^2 for integer checks.
    V = np.vstack((h*np.eye(m, dtype=np.int64), F.T))
    all_sets = [int(v) for v in np.concatenate((top, low))]
    n = 0
    for i in [0] + [1 << j for j in range(b)]:
        P = ((top & i) == i).astype(np.int64)
        L = ((low & i) == i).astype(np.int64)
        w = 1 if i == 0 else h
        got = (V*(q**d*w*P)) @ V.T
        adj = -q**d*h*(h if i else 1)*(F*L)
        got[:m, m:] += adj
        got[m:, :m] += adj.T
        got[m:, m:] -= q**d*w*((F.T*P) @ F)
        for u, x in enumerate(all_sets):
            for v, y in enumerate(all_sets):
                want = h*h*local(x, y, i) if min(u, v) < m else 0
                assert got[u, v] == want
                n += 1
    return n


def check_mixed(b, t):
    """Eight times the scaled slices, calculated modulo 1024."""
    mod = 1024
    a = 1 - 2*t
    g = (-2*pow(9*a, -1, mod)) % mod
    c, f = (1-g*(b-18)) % mod, (1-2*g) % mod
    ci, fi = pow(c, -1, mod), pow(f, -1, mod)
    top, mid, low = masks(b, 10), masks(b, 9), masks(b, 8)
    n, m = len(top), len(mid)
    A = (m+1)//2
    head = n+m
    epsilon, F, G = inc(top, mid), inc(mid, low), inc(top, low)
    R = F @ F.T
    I = np.eye(m, dtype=np.int64)
    J = I.copy()
    J[:A] = 0
    J[A:, :m-A] = -np.eye(m-A, dtype=np.int64)
    C0 = I-J
    piR = R.copy()
    piR[:A] = 0
    V = np.vstack((np.eye(n, dtype=np.int64), epsilon.T, f*G.T))
    X = np.vstack((np.zeros_like(epsilon), I, f*F.T))
    U = np.vstack((epsilon @ C0, R, np.zeros_like(F.T)))
    B = X - (g*ci % mod)*np.vstack((np.zeros_like(epsilon), R, np.zeros_like(F.T)))
    cols = np.hstack((V, (X-8*g*U)[:, :A], X[:, :A], B[:, A:])) % mod
    labels = np.concatenate((top, mid, low))
    size = np.array([int(s).bit_count() for s in labels])
    delta_bits = labels[:, None] ^ labels[None, :]
    union = labels[:, None] | labels[None, :]
    maximum = np.maximum(size[:, None], size[None, :])
    count = 0
    for i in [0] + [1 << j for j in range(b)]:
        D, P, L = [((s & i) == i).astype(np.int64) for s in (top, mid, low)]
        v, sigma = (fi, g*fi % mod) if i else (1, 0)
        p, delta = v*P, (c*v*P-sigma) % mod
        w = np.concatenate((8*g*v*D, p[:A], (8*delta-p)[:A], 8*delta[A:])) % mod
        ans = ((cols*w) @ cols.T) % mod
        fix = 8*g*v*((F*L) @ F.T)
        fix -= (8*g*sigma*ci % mod)*(piR+piR.T)
        fix -= (8*g*g*ci*ci % mod)*((R[:, A:]*delta[A:]) @ R[A:, :])
        ans[n:head, n:head] += fix % mod
        if i:
            cross_t = g*(G-epsilon @ C0 @ F)*L
            cross_m = (g*epsilon.T @ G+(c*I-g*R) @ F)*L - g*F
            cross_m += (g*g*ci % mod)*(R[:, A:] @ F[A:])
            cross = np.vstack((cross_t, cross_m))
            ans[:head, head:] -= 8*cross
            ans[head:, :head] -= 8*cross.T
            ans[head:, head:] -= 8*f*(g*(G.T*D) @ G+(F.T*(c*P-g)) @ F)
        else:
            ans[head:] = 0
            ans[:, head:] = 0
        ans %= mod
        back = -g*(epsilon @ J)
        ans[:n] += back @ ans[n:head]
        ans %= mod
        ans[:, :n] += ans[:, n:head] @ back.T
        ans %= mod
        # Direct support test from the three input sets.
        support = ((delta_bits & i) == delta_bits) & ((union & i) == i) & (maximum >= 9)
        goal = support * np.where(maximum == 10, 8*g, 8)
        need = 1 << (26-size[:, None]-size[None, :]-int(bool(i)))
        bad = (ans-goal) % need
        if bad.any():
            u, v = np.argwhere(bad)[0]
            raise AssertionError((b, t, i, labels[u], labels[v], ans[u, v], goal[u, v], need[u, v]))
        count += ans.size
    return count


def main():
    centre = sum(check_centre(t) for t in range(7))
    print(f"centre modulo 32, t=0..6, {centre} entries PASS")
    basic = sum(check_boundary(b, d) for b in range(1, 10) for d in range(1, b+1))
    print(f"external boundaries, 1<=d<=b<=9, {basic} exact entries PASS")
    ts = (0, 1, 2, 3, 4, 7, 25)
    high = sum(check_mixed(b, t) for b in (10, 11) for t in ts)
    print(f"mixed layers, b=10,11 and t={ts}, {high} entries PASS")
    for k in range(51):
        for t in range(k+1):
            assert sum(comb(k-t, d)*comb(t, 10-d) for d in range(11)) == comb(k, 10)
    print("Vandermonde, 0<=t<=k<=50 PASS")


if __name__ == "__main__":
    main()
