"""有理切片与二元顶层因式的独立核对。运行 python -I -B verify_top.py。"""
from itertools import combinations, combinations_with_replacement
from math import comb
from random import Random

from sympy import Matrix, diag, eye, zeros, kronecker_product as kron


def red(A):
    def bit(x):
        u, v = x.as_numer_denom()
        if v % 2 == 0:
            raise ArithmeticError(x)
        return int(u % 2)
    return A.applyfunc(bit)


def rank2(A):
    basis = {}
    for row in red(A).tolist():
        x = sum(int(v) << i for i, v in enumerate(row))
        while x:
            p = x.bit_length()
            if p not in basis:
                basis[p] = x
                break
            x ^= basis[p]
    return len(basis)


def raw(s, t, p):
    # 直接读原张量局部值。恰好出现一次的点迫使该项为零。
    if (s | t | p) != ((s & t) | (t & p) | (s & p)):
        return 0
    h = len(s & t & p)
    return (-8)**(len(s | t | p) - h) * 48**h


def check(k, d):
    rng = Random(20261220 + 10*k + d)
    def layer(j):
        return [frozenset(c) for c in combinations(range(k), j)]

    # 冻结 10-d 个公共背景点，标签仅取活动点。全局顶层仍为 10。
    fixed = frozenset(range(k, k + 10-d))
    levels = [layer(j) for j in range(d, -1, -1)]
    rng.shuffle(levels[1])
    top, mid = levels[:2]
    idx = [s | fixed for level in levels for s in level]
    N, M, n = len(top), len(mid), len(idx)
    h, m = M//2, (M+1)//2
    Hinv = diag(*[(-2)**(10-len(s)) for s in idx])
    R = diag(*[2**(10-len(s)) for s in idx])
    eps = Matrix(N, M, lambda i, j: int(mid[j] < top[i]))
    E, f = zeros(M, m), zeros(M, m)
    for i in range(m):
        E[i, i] = 1
        if i < h:
            E[m+i, i] = f[m+i, i] = 1
    A, P = E*f.T, eps*E
    J = eps*A*eps.T
    labels = layer(0) + layer(1) + layer(2)
    Bs, Qs, As, Ls, Es, Us, qs = [], [], [], [], [], [], []
    for p in labels:
        Q = diag(*[int(p <= s) for s in top])
        q = diag(*[int(p <= s) for s in mid])
        a = q[:m, :m]
        t = diag(*[(q[i,i]+q[m+i,m+i]) % 2 if i < h else 0 for i in range(m)])
        L = red(Q*eps+eps*q)
        G = L*A*eps.T
        G = red(G+G.T+eps*f*t*f.T*eps.T)
        U = red(Q*P+P*a)
        assert red(G+eps*q*eps.T) == red(Q*J+J.T*Q+P*a*P.T)
        # 在原始整数表的十十块放入真实代表。其余位置为理想值。
        M0 = Matrix(n, n, lambda i,j: raw(idx[i], idx[j], p))
        if len(p) == 1:
            M0[:N,:N] += 2**32 * G
        elif len(p) == 2:
            T = Matrix(N, N, lambda i,j: int(top[i] ^ top[j] == p))
            M0[:N,:N] += 2**32 * 2*(G+T)
        B = R*M0*R / ((-8)**10 * 2**len(p))
        assert B == B.T
        assert red(B[:N,N:N+M]) == L
        assert red(-2*B[N:N+M,N:N+M]) == q
        assert red((B[:N,:N]-(-3)**len(p)*Q)/2) == G
        for seq, val in zip((Bs, Qs, As, Ls, Es, Us, qs), (B, Q, a, L, G, U, q)):
            seq.append(val)

    # 空主元。逐项从全层有理算子读取，独立比较交换子与共同因式。
    assert Bs[0]*Hinv == eye(n)
    ranks = []
    for i,j in combinations_with_replacement(range(len(labels)), 2):
        C = Bs[i][:N,:]*Hinv*Bs[j][:,:N]
        D = red((C-C.T)/2)
        W = Ls[i]*Ls[j].T + Es[i]*Qs[j] + Es[j]*Qs[i]
        F = Us[i]*Us[j].T
        assert D == red(W+W.T) == red(F+F.T), (k, d, labels[i], labels[j])
        ranks.append(rank2(D))
        assert ranks[-1] <= 2*m
    assert len(ranks) == comb(len(labels)+1, 2)

    # 先把多个完整星减去对应单点，再组装并计算秩。第三条边逐一取单点。
    star_ranks = []
    for j in range(k):
        centers = set(range(k)) - {j}
        def difference(seq):
            terms = [(-1 if len(p) == 1 else 1)*len(p & centers)*b
                     for p,b in zip(labels,seq)]
            return sum(terms, zeros(*seq[0].shape))
        assert red(difference(Qs)) == zeros(N)
        C = difference(Bs)[:N,:]*Hinv*Bs[1+j][:,:N]
        K = red((C-C.T)/2)
        F = difference(Us)*Us[1+j].T
        assert K == red(F+F.T)
        star_ranks.append(rank2(K))
        assert star_ranks[-1] <= 2*m

    # 用对称整数阵提升 F4 的生成元，每个标量展开为 2 阶方块。
    # 每条边的空系数为 1，其余系数为 T 的整数倍，故所有对角主元均为单位。
    I = eye(2)
    T = Matrix([[0,1],[1,1]])
    assert red(T*T+T+I) == zeros(2)
    def mixed_edge():
        w = [rng.choice([-3, -2, 1, 2]) for _ in labels[1:]]
        assert any(v % 2 for v in w[:k]) and any(v % 2 for v in w[k:])
        def mix(seq):
            S = sum((v*b for v,b in zip(w,seq[1:])), zeros(*seq[0].shape))
            return kron(seq[0], I) + kron(S,T)
        return tuple(mix(seq) for seq in (Bs, Qs, As, qs, Ls, Es))
    edges = [mixed_edge() for _ in range(3)]
    P2 = kron(P,I)
    mixed_ranks = []
    for i in range(3):
        (X,Qx,ax,_,Lx,Ex),(Y,Qy,ay,qy,Ly,Ey),(Z,Qz,az,_,Lz,Ez) = edges[i:]+edges[:i]
        C = X[:2*N,:] * Y.T.inv(method="DM") * Z[:,:2*N]
        K = red((C-C.T)/2)
        D = Qy.inv(method="DM")
        left, right = red(Qx*D), red(Qz*D)
        W = Ex*right + left*Ey*right + left*Ez
        W += (Lx+left*Ly)*red(qy.inv(method="DM"))*(Lz+right*Ly).T
        assert K == red(W+W.T), (k,d,i)
        Ap, Bp = left*P2, right*P2
        F = P2*az*Ap.T + P2*ax*Bp.T + Ap*ay*Bp.T
        assert K == red(F+F.T), (k,d,i)
        r = rank2(K)
        assert r % 4 == 0 and r <= 4*m
        mixed_ranks.append(r//2)
    print(f"k={k} d={d} n={n} N={N} M={M} pairs={len(ranks)} "
          f"max_D_rank={max(ranks)} stars_minus_singles={star_ranks} "
          f"mixed_K_ranks={mixed_ranks} bound={2*m} OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请关闭优化选项，保留断言")
    for params in [(6,2),(5,2),(6,4)]:
        check(*params)
