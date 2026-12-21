"""Integer test of the two contractions and arbitrary pairing.
Use python -B check_weights.py. g=2, f=-3; division by c is avoided.
"""
import numpy as np
from itertools import combinations
from random import Random


def masks(k, n):
    return np.array([sum(1 << i for i in s) for s in combinations(range(k), n)])


def inc(S,T):
    return ((S[:,None] & T) == T).astype(np.int64)


def test(k):
    rng = np.random.default_rng(217+k)
    t,m,l,u7 = [masks(k,n) for n in (10,9,8,7)]
    m = rng.permutation(m)
    N,M = len(t),len(m)
    a = (M+1)//2
    g,c = 2,1-2*(k-18)
    ep,F,G,F7 = inc(t,m),inc(m,l),inc(t,l),inc(l,u7)
    R = F @ F.T
    J = np.eye(M,dtype=np.int64)
    J[:a] = 0
    J[a:,:M-a] = -np.eye(M-a,dtype=np.int64)
    C = np.eye(M,dtype=np.int64)-J
    D,alpha,beta,eta = [rng.integers(-7,8,n) for n in (N,a,a,M-a)]
    b = np.r_[8*alpha,eta]
    delta = np.r_[alpha+beta,c*eta]
    # Discard terms on the fixed left space im(R) directly at column level.
    I = np.eye(M,dtype=np.int64)
    X = (D[:,None]*G)-((8*g*(ep@C[:,:a]))*alpha)@F[:a]
    Y = (ep.T*D)@G + delta[:,None]*F
    Z = (ep.T*D)@ep + (I[:,:a]*alpha)@(I-8*g*R)[:a] + (I[:,:a]*beta)@I[:a] + (I[:,a:]*eta)@(c*I-g*R)[a:]
    V = Z@F - 2*Y + (g*b[:,None]*F)@F7@F7.T
    assert np.array_equal(V,-(delta+g*(k-16)*b)[:,None]*F)
    top = {int(s):i for i,s in enumerate(t)}
    mid = {int(s):i for i,s in enumerate(m)}
    tests = 0
    for point in range(k):
        r = 1 << point
        rows = np.flatnonzero(((m&r)==0)&(np.arange(M)>=a))
        cols = np.flatnonzero((l&r)==0)
        rr = [top[int(m[i])|r] for i in rows]
        cc = [mid[int(l[i])|r] for i in cols]
        W = X[np.ix_(rr,cols)]-Z[np.ix_(rows,cc)]
        extra = ep[rr].copy()
        extra[:,(m&r)==0] = 0
        W += g * (extra @ C * b) @ F[:,cols]
        L = (1+2*g)*W + g*V[np.ix_(rows,cols)]
        want = -g*(1+2*g)*b[rows-a,None]*F[np.ix_(rows-a,cols)]
        assert np.array_equal(L,want)
        tests += L.size
    print("PASS contractions",k,tests)


def coloring():
    rng = Random(417)
    for overlap in range(9):
        for _ in range(1000):
            S = set(range(0,18,2))
            T = set(rng.sample(sorted(S),overlap))
            T.update(rng.sample(sorted(set(range(38))-S),9-overlap))
            choices = [i for i in S if len(T-((S-{i})|{i^1}))>=2]
            assert choices
            i = choices[0]
            red = (S-{i})|{i^1}
            blue = {i}|set(sorted(T-red)[:2])
            assert not blue&red and len(blue|red)<=12 and len(T-blue)<=7
    print("PASS coloring 9000")


if __name__ == "__main__":
    for k in (10,11,12):
        test(k)
    coloring()
