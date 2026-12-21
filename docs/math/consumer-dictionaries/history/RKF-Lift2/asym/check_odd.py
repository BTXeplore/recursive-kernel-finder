"""检查奇数压缩。直接按带符号的列平方和立方比较合并前后。"""
from itertools import combinations
from math import comb, lcm

import numpy as np
from sympy import Matrix


def layer(k, d):
    return [sum(1 << i for i in s) for s in combinations(range(k), d)]


def evals(rows, cols):
    return np.array([[(-1)**s.bit_count() << (s & ~t).bit_count()
                      for s in cols] for t in rows], dtype=np.int64)


def inc(rows, cols):
    return np.array([[int((s & t) == s) for s in cols] for t in rows],
                    dtype=np.int64)


def check(k, d):
    top, low, small = [layer(k, a) for a in (d, d-1, d-2)]
    t = top + [s | (1 << k) for s in low]
    u = low + [s | (1 << k) for s in small]
    a, q, m = len(top), len(low), len(u)//2
    j = top + low
    rng = np.random.default_rng(914 + k)
    ig, jf = np.split(rng.permutation(2*m), 2)
    eps = inc(t, u)
    f = inc(low, small)
    c = k+1-2*(d-1)
    b = (-1-c) % 4
    epair = eps[:, ig] + eps[:, jf]
    r = epair @ eps[:, jf].T
    lt = evals(t, j)
    g = evals(u, j) - 4*b*eps.T@lt
    w = epair.T @ lt
    dx = (lt + 2*r@lt)[a:]
    p = dx - g[:q]
    assert not (p % 2).any()
    h = g.copy()
    h[:q] += 2*p
    # 在 U 上直接取八到九层包含矩阵转置的有理核，然后逐列清分母。
    v = Matrix(f.T).nullspace()
    z = np.zeros((len(j), a+len(v)), dtype=np.int64)
    z[:a, :a] = np.eye(a, dtype=np.int64)
    for n, col in enumerate(v):
        den = lcm(*(int(x.q) for x in col))
        z[a:, a+n] = [int(x*den) for x in col]
    assert not (f.T @ z[a:, a:]).any()
    assert not ((p @ z)[:, a:] % 4).any()
    assert not ((w @ z)[:, a:] % 2).any()
    # 乘四统一去掉平方和立方的分母。原来的非新增十层始终相同，可省略。
    old = np.vstack([dx, g[jf], g[ig]+2*w, g[ig]-2*w]) % 64
    new = np.vstack([h[jf], h[ig]+2*w, h[ig]-2*w]) % 64
    sign = np.where(np.arange(len(u)) < q, 1, -1)
    omega = 1 + 2*r.diagonal()[a:]
    eta2 = -1 + 4*comb(k-d+2, 2)
    eta2new = np.full(len(u), eta2)
    eta2new[:q] += 2*omega
    oldco = np.r_[4*omega, np.full(m, 2*eta2), np.full(2*m, eta2)]
    newco = np.r_[2*eta2new[jf], eta2new[ig], eta2new[ig]]
    for n in range(len(j)):
        x = (old.T*(oldco*old[:, n])) @ old
        y = (new.T*(newco*new[:, n])) @ new
        assert not ((x-y) % 16).any()
    labels = [0] + layer(k, 1) + layer(k, 2) + layer(k, 3)
    for ell, lam in zip(labels, evals(u, labels).T):
        # 任意偶对角修正和任意 Gamma 均可用于检验两个表示的差。
        e = 2*rng.integers(-8, 9, len(u))
        gamma = rng.integers(-8, 9, m)
        prev = -(lam - 2*e)
        post = sign*(lam+2*sign*e)
        so = np.r_[4*lam[:q], 2*prev[jf], prev[ig]-2*gamma, prev[ig]+2*gamma]
        sn = np.r_[2*post[jf], post[ig]-2*gamma, post[ig]+2*gamma]
        delta = (old.T*so)@old - (new.T*sn)@new
        assert not (delta % 16).any(), ell
        reduced = z.T @ delta @ z
        assert not (reduced[:a, a:] % 32).any(), ell
        assert not (reduced[a:, a:] % 64).any(), ell
    print(f"k={k}, d={d}，立方 {len(j)**3} 项，"
          f"平方 {len(labels)} 组，九层对应核维数 {len(v)}，通过")


if __name__ == "__main__":
    for case in ((7, 4), (9, 4), (11, 10)):
        check(*case)
