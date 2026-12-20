"""Exact check of README sections 1-4. Python 3.10+, standard library only.
No imported paper files. All F2 rank calculations use integer bitsets.
"""
from itertools import combinations, product
from math import comb
from functools import reduce
from operator import xor

def bits(n):
    while n:
        b=n&-n
        yield b.bit_length()-1
        n-=b

def vec(S):
    return sum(1<<x for x in S)

def vectors(k,r):
    return [vec(S) for S in combinations(range(k),r)]

def mul(a,v):
    # Multiply exterior polynomial a (set of masks) by a vector v.
    return reduce(set.symmetric_difference,
        ({s|(1<<i) for s in a if not (s>>i)&1} for i in bits(v)),set())

def wedge(S,B):
    z={0}
    for i in bits(S):
        z=mul(z,B[i])
    return z

def rank(A):
    piv={}
    for row in A:
        while row:
            j=row.bit_length()-1
            if j not in piv:
                piv[j]=row
                break
            row ^= piv[j]
    return len(piv)

def example(sizes,r,kind):
    k=sum(sizes)
    X=vectors(k,r); Y=vectors(k,r-1)
    idx={s:i for i,s in enumerate(X)}
    pairs=[]; rest=[]; edges=[]
    comp=[None]*k
    root=set()
    B=[0]*k
    inverse=[0]*k
    p=0
    for t,l in enumerate(sizes):
        V=list(range(p,p+l))
        p+=l
        for i in V: comp[i]=t
        if kind=="path" or kind=="cycle":
            edges.extend(zip(V,V[1:]))
            if kind=="cycle" and l>=3: edges.append((V[-1],V[0]))
        else:
            edges.extend(combinations(V,2))
        a=V[-1] if l%2 else V[-2]
        root.add(a)
        B[a]=inverse[a]=1<<a
        if l%2: rest.append(a)
        for i,j in zip(V[::2],V[1::2]):
            pairs.append((i,j))
            B[j]=(1<<j)|(1<<i)  # u
            if i!=a:
                B[i]=(1<<i)|(1<<a)  # d
                inverse[i]=B[i]
            inverse[j]=(1<<j)^inverse[i]
    for i in range(k):
        assert reduce(xor,(B[j] for j in bits(inverse[i])),0)==(1<<i)
    edges=[(1<<a)|(1<<b) for a,b in edges]
    def first(S):
        for i,j in pairs:
            if ((S>>i)^(S>>j))&1:
                return i,j
        return None
    powers={}; K=[]
    inactive=[]
    for S in X:
        f=first(S)
        if not f:
            inactive.append(S)
            continue
        i,j=f
        if S&(1<<i):
            Z=S^(1<<i)^(1<<j)
            powers[S]=powers[Z]=1<<len(K)
            K.append((S,Z))
    # Pure odd-root tuples together first. The other inactive tuples have Q=0.
    inactive.sort(key=lambda s:bool(s&~vec(rest)))
    for n in range(0,len(inactive),2):
        P=tuple(inactive[n:n+2])
        for s in P: powers[s]=(1<<len(K)) if len(P)==2 else 0
        K.append(P)
    def proj(S):
        c=[comp[i] for i in bits(S)]
        return 0 if len(set(c))<r else 1<<cind[vec(c)]
    cind={s:i for i,s in enumerate(vectors(len(sizes),r))}
    qk=rank(reduce(xor,map(proj,g),0) for g in K)
    C=comb(len(sizes),r); odd=comb(len(rest),r)
    assert qk==(odd+1)//2
    def flat(j,raw=False):
        for e in edges:
            for T in Y:
                z=0
                for u in bits(e&~T):
                    w=T|(1<<u)
                    z^=powers[w] if j else 1<<idx[w]
                if raw and (e&T).bit_count()%2:
                    for u in bits(((1<<k)-1)^T):
                        w=T|(1<<u)
                        z^=powers[w] if j else 1<<idx[w]
                yield z
    assert rank(flat(False))==len(X)-C
    exact=rank(flat(True))
    assert exact==len(X)//2-C+qk
    original=rank(flat(False,True))
    # Test actual change-of-basis, not just a size bound.
    JX={}; retained=[]
    for S in X:
        z=reduce(xor,(powers[v] for v in wedge(S,B)),0)
        JX[S]=z
        f=first(S)
        if f and S&(1<<f[1]) and all(not ((S>>i)&1 and (S>>j)&1)
                                             for i,j in pairs):
            assert not z
        if S&~vec(root) and z:
            retained.append(S)
    assert exact<=len(retained)<=exact+len(pairs)*comb(k-2,r-2)
    YB={t:wedge(t,B) for t in Y}
    for T in Y:
        assert reduce(set.symmetric_difference,(wedge(t,inverse) for t in YB[T]),set())=={T}
    err={T:0 for T in Y}
    for S in retained:
        for i in bits(S):
            err[S^(1<<i)]^=JX[S]
    good=bad=0
    for e in edges:
        a=reduce(xor,(inverse[j] for j in bits(e)),0)
        assert not (a&vec(root)) and a.bit_count()<=4
        product_columns={T:0 for T in Y}
        for S in retained:
            if (S&a).bit_count()%2:
                # On two good transformed 8-sets the integer square is diagonal.
                support=[S^(1<<i) for i in bits(S)]
                assert sum(not(t&a) for t in support)<=1
                for T in support: product_columns[T]^=JX[S]
        for T in Y:
            actual=reduce(xor,(powers[s] for s in mul(YB[T],e)),0)
            assert actual==reduce(xor,(JX[T|(1<<i)] for i in bits(a&~T)),0)
            assert actual==(product_columns[T]^(err[T] if (T&a).bit_count()%2 else 0))
            if not (T&a):
                assert actual==product_columns[T]
                good+=1
            else:
                bad+=1
        assert sum(bool(T&a) for T in Y)<=4*comb(k-1,r-2)
    print("PASS",kind,sizes,"degree",r,"mu/raw",len(X)-C,original,
          "Jmu",exact,"terms",len(retained),"good/bad",good,bad)

def triangles():
    # One transversal block of nine triangles. 0=root, 1=d, 2=u.
    X=list(product(range(3),repeat=9))
    active=[S for S in X if any(S) and next(q for q in S if q)==1]
    assert len(active)==9841
    # The rank is attained by the 9841 independent projected columns.
    # For a leading d, expanding later d's only produces lexicographically
    # earlier words, while a leading u contributes no projected coordinate.
    def image(s):
        u=next((j for j,v in enumerate(s) if v),None)
        return s[:u]+(1,)+s[u+1:] if u is not None else None
    def expansion(s):
        return product(*([(0,),(0,1),(1,2)][v] for v in s))
    checked=0
    for S in X:
        if not any(S): continue
        Z=set()
        for row in expansion(S):
            Z.symmetric_difference_update([image(row)])
        if next(q for q in S if q)==1:
            assert S in Z and all(q is None or q<=S for q in Z)
            checked+=1
        else:
            assert not Z
    assert checked==9841
    print("PASS 9 triangles, transformed columns",len(X),"terms",len(active))
if __name__=="__main__":
    for sizes,r,kind in [([2]*6,9,"clique"),([3]*4,9,"clique"),
                          ([3]*4,3,"clique"),([3]*4,3,"path"),
                          ([4,2,3,1,3,1],4,"clique"),
                          ([2,2,2,2]+[1]*7,9,"path"),
                          ([13],9,"cycle"),([12],4,"clique")]:
        example(sizes,r,kind)
    triangles()
