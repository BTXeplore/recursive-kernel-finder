"""用二幂环中的独立消元检查 pivot.md 式 (5)，不依赖其他项目脚本。"""
import numpy as np


def inverse(a, mod):
    n = len(a)
    w = np.hstack((a % mod, np.eye(n, dtype=np.int64)))
    for i in range(n):
        p = i + np.flatnonzero(w[i:, i] & 1)[0]
        w[[i, p]] = w[[p, i]]
        w[i] = w[i] * pow(int(w[i, i]), -1, mod) % mod
        c = w[:, i:i+1].copy()
        c[i] = 0
        w = (w - c*w[i]) % mod
    b = w[:, n:]
    assert (a @ b % mod == np.eye(n)).all()
    return b


def check(k, d):
    rng = np.random.default_rng(20271+k)
    # 所有 H 权重先乘 2^d，目标是差模 2^(d+1) 为零。
    mod = 2 << d
    u = sorted(range(1 << k), key=int.bit_count)
    n = sum(s.bit_count() <= d for s in u)
    h = np.array([(-2)**s.bit_count() for s in u[:n]], dtype=np.int64)
    l = np.array([[(-1)**s.bit_count() << (s & ~b).bit_count()
                   for s in u] for b in u], dtype=np.int64)
    li = inverse(l, mod)
    weight = np.array([(-1)**(k-b.bit_count()) << b.bit_count() for b in u])

    def normalized(coeff):
        return ((li * (l@coeff % mod)) @ l)[:n, :n] % mod

    for _ in range(12):
        x, y, z = rng.integers(-5, 6, (3, len(u)), dtype=np.int64)
        y[:n] *= 2
        y[0] += 1
        y[n] |= 1
        assert (l@y)[n] % 2 == 0
        fixed = y.copy()
        for b in range(n, len(u)):
            fixed[b] += int((l[b]@fixed) % 2 == 0)
        assert ((l@fixed) % 2).all()
        # 给保留的三片各加任意偶整扰动，包含非对称的高位改写。
        hi = np.array([(-2)**(d-s.bit_count()) for s in u[:n]])
        a, b, c = [(normalized(t) + 2*hi[:, None]*rng.integers(-2, 3, (n, n)))
                   % mod for t in (x, y, z)]
        actual = h[:, None] * (a @ inverse(b, mod) @ c)
        inv = np.array([pow(int(t), -1, mod) for t in l@fixed])
        expected = (l[:, :n].T * (weight*(l@x)*(l@z)*inv % mod)) @ l[:, :n]
        assert not ((actual-expected) % mod).any()
    print(f"k={k}, d={d}，12 组保留层可逆、原高层求值非单位的主元通过")


if __name__ == "__main__":
    for args in ((4, 2), (5, 2), (6, 4), (7, 4)):
        check(*args)
