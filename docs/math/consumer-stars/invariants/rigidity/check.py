"""Run with Python, NumPy and SymPy. All ranks below are exact."""
from itertools import combinations
from random import Random
import numpy as np
import sympy as sp


def rank2(a):
    z = a.astype(np.uint8) & 1
    r = 0
    for j in range(z.shape[1]):
        cand = np.flatnonzero(z[r:, j])
        if len(cand) == 0:
            continue
        z[[r, r+cand[0]]] = z[[r+cand[0], r]]
        add = np.flatnonzero(z[r+1:,j])+r+1
        z[add] ^= z[r]
        r += 1
    return r


def marker_test(seed):
    # 11 unmarked points, 6 marked points. All 55 genuine backgrounds.
    rng = np.random.default_rng(seed)
    groups = [(0,1),(2,3),(4,5)]
    t, m = len(groups), 6
    bg = list(combinations(range(11),9))
    h = len(bg)
    u = len(list(combinations(range(11),10)))
    n = m*h+u
    bits = lambda shape: rng.integers(0,2,shape,dtype=np.uint8)
    I = np.eye(n,dtype=np.uint8)
    P = [I[:,j*h:(j+1)*h] for j in range(m)]
    Z = I[:,m*h:]
    # Supported errors diagonal plus one outer product off the marked point.
    # Their parts incident to that point are freely non-symmetric.
    L,R = bits((n,m)),bits((n,m))
    L[-u:] = R[-u:] = np.eye(u,m,dtype=np.uint8)
    diag = bits((m,n))
    G = []
    for j in range(m):
        region = slice(j*h,(j+1)*h)
        L[region,j] = R[region,j] = 0
        a = np.diag(diag[j]) ^ np.outer(L[:,j],R[:,j])
        a[region,:] = bits((h,n))
        a[:,region] = bits((n,h))
        G.append(a)
    # Coordinates: all top blocks, then the block 2R of nine-sets.
    def blocks(top,bot):
        return np.vstack([top,bot])
    Q = blocks(np.zeros((n,h),np.uint8),np.eye(h,dtype=np.uint8))
    zero = np.zeros((h,h),np.uint8)
    T,S,ga,op,pa,active = [],[],[],[],[],[]
    for group in groups:
        base = sum(P[j] for j in group)
        T.append(blocks((base + Z[:,:m]@(L.T@base))%2,zero))
        S.append(blocks((base + Z[:,:m]@(R.T@base))%2,zero))
        js = group if seed%2 else (group[seed%2],)
        active.append(js)
        # Normalized true single-site action /2 from top and 2R into top.
        ga.append(sum(G[j] for j in js)%2)
        p = sum(P[j] for j in js)
        pa.append(p)
        op.append(np.hstack((np.diag(p.sum(1).astype(np.uint8)),p)))
    def evaluate(i,j,x,y):
        # Exact mod 2 expansion in lower.md, equation (1).
        x0,y0=x[:n],y[:n]
        oa,ob=op[i],op[j]
        a,b=ga[i],ga[j]
        ideal = ((x0.T@pa[i])@(pa[j].T@y0)+(x0.T@pa[j])@(pa[i].T@y0))
        return (ideal + (x0.T@a)@(ob@y)+(oa@x).T@(b@y0)
                +(x0.T@b)@(oa@y)+(ob@x).T@(a@y0))%2
    hor,ver = {},{}
    hit = 0
    for i in range(t):
        for j in range(t):
            if i==j:
                continue
            l = 3-i-j
            assert not evaluate(i,j,T[l],np.hstack((S[j],Q))).any()
            assert not evaluate(i,j,np.hstack((T[i],Q)),S[l]).any()
            assert not evaluate(i,j,Q,Q).any()
            expected = sum(1+diag[a,b*h:(b+1)*h]+diag[b,a*h:(a+1)*h]
                           for a in active[i] for b in active[j])%2
            got = evaluate(i,j,T[i]^Q,S[j]^Q)
            assert np.array_equal(got,np.diag(expected))
            hor[i,j]=rank2(evaluate(i,j,T[i],np.hstack((S[j],Q))))
            ver[j,i]=rank2(evaluate(i,j,np.hstack((T[i],Q)),S[j]))
            assert hor[i,j]+ver[j,i]>=rank2(got)
            hit += rank2(got)
    hub = [sum(hor[i,j]+ver[i,j] for i in range(t) if i!=j) for j in range(t)]
    assert t*max(hub)>=hit
    print("PASS marker",seed,"ordered hits",hit,"hub bounds",hub)


def image(a):
    return sp.Matrix.hstack(*a.columnspace())


def intersection(a,b):
    a,b=image(a),image(b)
    ker = sp.Matrix.hstack(a,-b).nullspace()
    return a*sp.Matrix.hstack(*ker)[:a.cols,:]


def check_extension():
    # A commuting dilation over the rationals with independent anchor spaces.
    n,s=8,2
    rng=Random(322)
    mat=lambda a,b: sp.Matrix(a,b,lambda i,j:rng.randint(-3,3))
    H=mat(n+s,n+s)
    R=H.inv()
    ext=[R*sp.diag(*list(mat(n+s,1)))*H for _ in range(5)]
    A=[x[:n,:n] for x in ext]
    U=[x[:n,n:] for x in ext]
    V=[x[n:,:n] for x in ext]
    K=lambda i,j:A[i]*A[j]-A[j]*A[i]
    assert sp.Matrix.hstack(*U[:3]).rank()==3*s
    assert sp.Matrix.vstack(*V[:3]).rank()==3*s
    assert K(0,1).rank()==2*s
    assert sp.Matrix.hstack(K(0,1),K(0,2)).rank()==3*s
    assert sp.Matrix.vstack(K(0,1),K(0,2)).rank()==3*s
    W=intersection(K(0,1),K(0,2))
    Z=intersection(K(0,1).T,K(0,2).T)
    assert W.cols==Z.cols==s
    assert sp.Matrix.hstack(W,U[0]).rank()==s
    assert sp.Matrix.hstack(Z,V[0].T).rank()==s
    left=sp.Matrix.hstack(*W.T.nullspace()).T
    right=sp.Matrix.hstack(*Z.T.nullspace())
    for j in range(5):
        assert left*K(0,j)*right==sp.zeros(n-s)
    # Independently conjugate the latent coordinates and recover the change.
    L=sp.Matrix([[2,1],[1,2]])
    ext2=[sp.diag(sp.eye(n),L.inv())*x*sp.diag(sp.eye(n),L) for x in ext]
    v=V[1]
    T=v.T*(v*v.T).inv()
    lock=ext2[1][n:,:n]*T
    Q=sp.diag(sp.eye(n),lock)
    assert all(Q.inv()*b*Q==a for a,b in zip(ext,ext2))
    print("PASS exact rational common quotient and alignment, n=8 s=2")


if __name__=="__main__":
    for seed in range(4):
        marker_test(seed)
    check_extension()
