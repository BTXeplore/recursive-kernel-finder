"""Exact small-integer checks for mixed-all.md. Run python -B check_mixed.py."""
import itertools
import numpy as np

def diag(a):
    return np.diag(a)

def rank2(a):
    a = a.copy() % 2
    h = 0
    for i in range(a.shape[1]):
        hits = np.flatnonzero(a[h:, i])
        if not len(hits):
            continue
        a[[h, h+hits[0]]] = a[[h+hits[0], h]]
        a[h+1:] ^= a[h+1:, i:i+1] * a[h]
        h += 1
    return h

def test(k, n, seed):
    rng = np.random.default_rng(seed)
    masks = [1 << i for i in range(k)]
    pairs = [a | b for a, b in itertools.combinations(masks, 2)]
    levels = [[t for t in range(1 << k) if t.bit_count() == j] for j in range(n+1)]
    t, u = levels[n], levels[n-1]
    N, M = len(t), len(u)
    assert M % 2 == 0
    b, h = M//2, N+M
    basis = t + u + sum(levels[:n-1], [])
    ix = {p: i for i, p in enumerate(basis)}
    m = len(basis)
    I = np.eye(m, dtype=np.int64)
    eps = np.array([[int(s & y == s) for s in u] for y in t], dtype=np.int64)
    part = eps.T
    g, f = np.split(np.eye(M, dtype=np.int64)[:, rng.permutation(M)], 2, axis=1)
    E = g + f
    A, F, v = E @ f.T, eps @ E, f.T
    S = I.copy()
    S[:N, N:h] = -eps
    S[N:h, :N] = 2 * part
    # Invert modulo 2^10 by the finite geometric series, (I-S)^20=0.
    inv, power = I.copy(), I.copy()
    for _ in range(1, 20):
        power = (power @ (I-S)) % 1024
        inv = (inv + power) % 1024
    assert not ((inv @ S - I) % 1024).any()
    powers = np.array([(-2)**p.bit_count() for p in basis], dtype=np.int64)
    Xs, Bs, Cs, Ds, Ps, Vs, As, Ns, RawCs, RawNs = [[] for _ in range(10)]
    for label in [0] + masks + pairs:
        # Apply each one-site operator on the untruncated space.
        X = np.zeros((m, m), dtype=np.int64)
        for col, st in enumerate(basis):
            terms = [(st, 1)]
            for bit in masks:
                if label & bit:
                    terms = [q for s, c in terms for q in
                             ([(s, -3*c), (s ^ bit, -2*c)] if s & bit
                              else [(s | bit, c)])]
            for y, coeff in terms:
                if y in ix:
                    X[ix[y], col] += coeff
        r = label.bit_count()
        d, p = diag(X.diagonal()[:N]), diag(X.diagonal()[N:h])
        T = (p-X[N:h, N:h])//2
        Top = (d-X[:N, :N])//2
        L = X[:N, N:h] % 4
        assert not ((L - d@eps + eps@p) % 4).any()
        Nmat = diag([int((s & label).bit_count() == r-1) -
                     r*int((s & label) == label) for s in u])
        a, c = (g.T@p@g)%2, (f.T@p@f)%2
        tau = (a+c)%2
        G = (L@A@part+eps@A.T@L.T+eps@f@tau@v@part)%2
        U = (d@F+F@a)%2
        sigma = int(r == 1)
        W = (sigma*g.T+(k%2)*tau@v)%2
        Bstar = ((k%2)*U@v+sigma*F@g.T)%2
        Z = (Bstar+G@eps+eps@(T+L.T@eps))%2 if r==2 else 0*L
        X[:N,:N] += 2*((G+Top)%2)
        X[:N,N:h] += 2*Z
        X[N:h,:N] -= 4*Z.T
        assert np.array_equal(powers[:,None]*X, X.T*powers[None,:])
        sh = ((inv @ X) % 1024 @ S) % 1024
        B = (Z+G@eps+eps@(T+L.T@eps))%2
        C = (Z.T@eps+part@B)%2
        assert not ((sh[:N,:N] - d - 2*(G + L@part)) % 4).any()
        assert not ((sh[:N,N:h]-2*B)%4).any()
        assert not (sh[N:h,:N]%4).any()
        assert not ((sh[N:h,N:h]-p-2*(L.T@eps-T)-4*C)%8).any()
        assert np.array_equal((G + L@part)%2,
             (d@eps@(np.eye(M,dtype=np.int64)+A)@part+eps@A.T@part@d+F@a@F.T)%2)
        # Exact diagonal plus comparison block, before dropping the residual.
        Cstar = ((k%2)*(f@tau@v+Nmat+sigma*(f@g.T+g@f.T)))%2
        for group, item in zip([Xs,Bs,Cs,Ds,Ps,Vs,As,Ns,RawCs,RawNs],
                 [sh,Bstar,Cstar,d,p,np.hstack([U.T,W]),a,Nmat,C,L.T@eps-T]):
            group.append(item)
    def lin(group, weights):
        return sum(int(w)*item for w,item in zip(weights, group))
    losses = [0,0,0]
    small = len(levels[n-2])
    def combo():
        x = rng.integers(-2, 3, len(Xs))
        sh,B,C,d,p,Vx,a,Nmat = [lin(z,x) for z in (Xs,Bs,Cs,Ds,Ps,Vs,As,Ns)]
        losses[0] = max(losses[0],rank2(sh[:N,N:h]//2 - B))
        losses[1] = max(losses[1],rank2(lin(RawCs,x)-C))
        assert rank2(lin(RawNs,x)-Nmat) <= small
        assert losses[0] <= 3*small and losses[1] <= 20*small
        # Only the TT, TU, and UU digits used by the proof. Cross layer UT
        # is zero mod 4. Its product with TU is zero mod 8.
        model = sh[:h,:h].copy()
        model[:N,N:] = 2*B
        model[N:,:N] = 0
        model[N:,N:] = p + 2*Nmat + 4*C
        return model, Vx%2, a%2, sh
    def cross(x,z):
        X,Vx,ax,fullx = x
        Z,Vz,az,fullz = z
        # Divisibility on the original full space is checked independently.
        comm = fullx @ fullz - fullz @ fullx
        gram = S.T @ (powers[:,None]*S)
        numerator = gram @ comm
        assert not (numerator % (2**(n+1))).any()
        true_D = (numerator // (2**(n+1))) % 2
        assert np.array_equal(true_D,true_D.T) and not true_D.diagonal().any()
        assert np.array_equal(true_D[:N,:N],(Vx[:,:N].T@Vz[:,:N]+Vz[:,:N].T@Vx[:,:N])%2)
        skew = X@Z-Z@X
        p = np.empty((h,h),dtype=np.int64)
        assert not (skew[:N,:]%2).any()
        assert not (skew[N:,N:]%4).any()
        p[:N,:] = skew[:N,:]//2
        p[N:,N:] = skew[N:,N:]//4
        p[N:,:N] = p[:N,N:].T
        assert not ((p - Vx.T@Vz - Vz.T@Vx)%2).any()
        assert not ((Vx@Z + Vz@X - az@Vx - ax@Vz)%2).any()
        losses[2] = max(losses[2],rank2(true_D[:h,:h]-p))
        return p%2, true_D
    for _ in range(12):
        x,y,z = combo(),combo(),combo()
        dxz, fxz = cross(x,z)
        dyx, fyx = cross(y,x)
        dyz, fyz = cross(y,z)
        K = (dxz@y[0]+dyx@z[0]+dyz@x[0])%2
        full_K = (fxz@y[3]+fyx@z[3]+fyz@x[3])%2
        assert np.array_equal(full_K,full_K.T) and not full_K.diagonal().any()
        assert np.array_equal(K[:N,:N],full_K[:N,:N])
        Z0 = 0*x[2]
        A3 = np.block([[Z0,z[2],y[2]],[z[2],Z0,x[2]],[y[2],x[2],Z0]])
        V3 = np.vstack([x[1],y[1],z[1]])
        assert np.array_equal(K,(V3.T@A3@V3)%2)
        assert rank2(K) <= M
    # Test all star-minus-single consumers, including changing j. Only
    # (n-1) mod 2 matters for cancellation of the top diagonal.
    labels = [0]+masks+pairs
    star = []
    for a in masks:
        weights = np.array([int(i in pairs and (i & a) != 0)
                            - (n-1)*int(i == a) for i in labels])
        assert not (lin(Ds,weights)%2).any()
        star.append(lin(Xs,weights) % 1024)
    gram = S.T @ (powers[:,None]*S)
    allrows = []
    for j,bit in enumerate(masks):
        J = Xs[j+1]
        add = np.array([[int((s & bit)==0 and (s|bit)==y)
                          for s in u] for y in t], dtype=np.int64)
        block = []
        for X in star:
            numerator = gram[:N,:N] @ (X[:N,:]@J[:,:N]-J[:N,:]@X[:,:N])
            assert not (numerator % (2**(n+1))).any()
            block.append((numerator // (2**(n+1))) @ add % 2)
        rows = np.vstack(block)
        assert rank2(np.vstack([rows,F.T@add])) == rank2(F.T@add)
        allrows.append(rows)
    joint = rank2(np.vstack(allrows))
    assert joint <= b+small
    print("PASS",k,n,"labels",len(Xs),"triples",12,"low dimension",m-h,
          "max residual ranks B,C,D",losses,"all consumers rank/bound",joint,b+small)

if __name__ == "__main__":
    for k,n in [(5,3),(6,4),(8,3),(8,4),(9,3)]:
        test(k,n,101*k+n)
