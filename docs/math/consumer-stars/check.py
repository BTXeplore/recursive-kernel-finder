"""Finite checks for construction.md. Run python -I -B -Werror check.py."""
from itertools import combinations, product
from fractions import Fraction
from math import comb, prod
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gaps import verify as verify_gaps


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
        vs[1 << i, i+1:] = -4
        vs[1 << i, 1+i] = -2-4*i
        vs[1 << i, 0] = -4
    assert (vs[1:, 0] % 4 == 0).all()
    weight = np.array([a] + [2]*t)
    got = np.einsum("ar,br,cr,r->abc", vs, vs, vs, weight)
    for x, y, z in product(range(1 << t), repeat=3):
        assert (got[x, y, z] - local(x, y, z)) % 32 == 0
    return got.size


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


def verify_six():
    # Check the t+2 column construction with common shift 3 modulo 2^9.
    for t in range(2, 65):
        gamma = Fraction(-2, 9)
        A, B, p = 1-t*gamma, 6*gamma, 16
        u = -B*p/(B-A*p)
        s, r = (B-A*u)/(p-u), (A*p-B)/(p-u)
        for v in (8*s, 8*r, p, u, gamma):
            assert v.denominator % 2
        for degree, expected in enumerate([A,B,0,0]):
            diff = s*p**degree + r*u**degree - expected
            assert diff.denominator%2 and diff.numerator%64 == 0
    print("six-bit moments and three guard bits t=2..64 PASS")


def check_glue():
    # Include every central triple up to t=4 and every feasible external
    # union and triple count. Even impossible patterns are harmless here.
    mod = 1 << 32
    checked = 0
    for t in range(5):
        a = 1-2*t
        inv = pow(a, -1, mod)
        def coordinate(i, s):
            if not s:
                return 1
            if s.bit_count() > 1:
                return 0
            j = s.bit_length()-1
            if i < 0 or i > j:
                return -4
            return -2-4*j if i == j else 0
        for triple in product(range(1<<t), repeat=3):
            size = (triple[0]|triple[1]|triple[2]).bit_count()
            want = local(*triple)
            w = prod(coordinate(-1, x) for x in triple)
            v = sum(prod(coordinate(i, x) for x in triple) for i in range(t))
            for d in range(12):
                for count in range(d+1):
                    z = (-8)**d * (-6)**count
                    value = a*w*(z if d <= 9 else inv*z if d == 10 else 0)
                    if d == 9:
                        value += 2*v*z
                    if d <= 8:
                        value += ((want if size+d <= 10 else 0)-a*w)*z
                    assert (value-want*z)%mod == 0
                    checked += 1
    print("32-bit recombination", checked, "PASS")


def main():
    if not __debug__:
        raise SystemExit("This verifier needs Python assertions.")
    centre = sum(check_centre(t) for t in range(7))
    print(f"centre modulo 32, t=0..6, {centre} entries PASS")
    check_glue()
    verify_six()
    for d in range(1,6):
        verify_gaps(d)
    ts = (0, 1, 2, 3, 4, 7, 25)
    high = sum(check_mixed(b, t) for b in (10, 11) for t in ts)
    print(f"mixed layers, b=10,11 and t={ts}, {high} entries PASS")
    for k in range(101):
        for t in range(k+1):
            assert sum(comb(k-t, d)*comb(t, 10-d) for d in range(11)) == comb(k, 10)
    print("Vandermonde, 0<=t<=k<=100 PASS")


if __name__ == "__main__":
    main()
