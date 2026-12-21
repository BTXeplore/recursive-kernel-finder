"""Compute sparse mixed blocks as polynomials over F_2, before counting ranks."""
from itertools import combinations
from math import comb

def row(T,center,leaves):
    # L[center,u]: sum over all additions that complete this edge inside T.
    out={}
    for u in leaves:
        if center in T and u in T:
            for v in (center,u):
                col=T-{v}
                out.setdefault(col,set()).symmetric_difference_update([u])
    return out

def dot(r,s):
    poly=set()
    for key in r.keys() & s.keys():
        poly.symmetric_difference_update((x,y) for x in r[key] for y in s[key])
    return poly

def check(n,h,U,V,allones=False):
    leaves=set(range(n))
    labels=[frozenset(j) for j in combinations(leaves,h)]
    rows=[S|{i} for i in (-1,-2) for S in labels]
    x=[row(T,-1,U) for T in rows]
    y=[row(T,-2,V) for T in rows]
    m=len(labels)
    count=0
    for u in range(2*m):
        for v in range(2*m):
            pol=dot(x[u],y[v]) ^ dot(x[v],y[u])
            diag=abs(u-v)==m
            if diag:
                S=labels[u % m]
                assert pol=={(i,j) for i in S & U for j in S & V}
            else:
                assert not pol
            count+=len(pol)%2 if allones else bool(pol)
    want=comb(n,h)-comb(n-len(U),h)-comb(n-len(V),h)+comb(n-len(U|V),h)
    if not allones: assert count==2*want
    return count

cases=0
for n,h in [(6,3),(9,9),(10,9),(11,9)]:
    for j in range(n+1):
        U=set(range(j))
        for V in (U, set(range(n-j,n)),set(range(j,n)),set(range(n))):
            check(n,h,U,V)
            cases+=1
for j,ind,one in ((1,90,90),(2,108,36),(11,110,110)):
    U=set(range(j))
    assert check(11,9,U,U)==ind
    assert check(11,9,U,U,allones=True)==one
    print("k=13, leaves",j,"independent rank",ind,"all-ones rank",one)
print("PASS:",cases,"weighted leaf families and k=13 example, rank 108")
