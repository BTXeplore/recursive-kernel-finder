"""Exact checks for the projected Koszul invariant. Python >=3.10, stdlib only."""
from fractions import Fraction as Q
from itertools import combinations
from math import comb
from collections import Counter

def rank(columns,return_pivots=False):
    piv={}
    for col in columns:
        z={i:Q(x) for i,x in col.items() if x}
        while z:
            i=min(z)
            if i not in piv:
                c=z[i]
                piv[i]={j:x/c for j,x in z.items()}
                break
            a=z[i]
            for j,x in piv[i].items():
                val=z.get(j,0)-a*x
                if val: z[j]=val
                elif j in z: del z[j]
    return piv if return_pivots else len(piv)

def tensor(k,groups,t):
    a=sum(map(len,groups))
    n=a+len(groups)
    A=[[{} for _ in range(n)] for i in range(k+1)]
    for i in range(n): A[0][i][i]=1
    s=0
    for b,G in enumerate(groups):
        for i,j in G:
            A[i][s][s]=1
            A[j][s][a+b]=t
            A[j][a+b][s]=t
            s+=1
    return A,a

def addindex(T,i):
    if i in T: return None,0
    return tuple(sorted((*T,i))),(-1)**sum(x<i for x in T)

def koszul(A,p):
    for T in combinations(range(len(A)),p):
        for s in range(len(A[0])):
            col={}
            for i,B in enumerate(A):
                H,sign=addindex(T,i)
                if sign:
                    for v,x in B[s].items(): col[H,v]=sign*x
            yield col

def prod(A,B,s):
    out=Counter()
    for u,b in B[s].items():
        for v,a in A[u].items():
            out[v]+=a*b
    return out
def schur(A,p,cut=None):
    for T in combinations(range(1,len(A)),p-1):
        for s in range(len(A[0]) if cut is None else cut):
            col=Counter()
            for i,j in combinations(range(1,len(A)),2):
                U,sgn=addindex(T,j)
                if not sgn: continue
                H,eta=addindex(U,i)
                if not eta: continue
                z=prod(A[i],A[j],s)
                z.subtract(prod(A[j],A[i],s))
                for v,x in z.items():
                    if cut is None or v>=cut: col[H,v]+=sgn*eta*x
            yield col
def check(k,graphs,p,t=1):
    A,a=tensor(k,graphs,t)
    d=len(A[0])
    w=comb(k,p)
    predicted=sum(any(i in T and j in T for i,j in G)
              for G in graphs for T in combinations(range(1,k+1),p+1))
    if not t: predicted=0
    proj=rank(schur(A,p,a))
    assert proj==predicted
    full=rank(koszul(A,p))
    S=rank(schur(A,p))
    assert full==w*d+S and S>=proj
    print("PASS k,p,d,t",k,p,d,t,"projected",proj,"Schur",S,
          "full Koszul rank",full,"normalized",Q(full,w))
    return Q(full,w)

def graph(k,m):
    row=[]
    l=k if k%2 else k-1
    for color in range(l):
        edges=[((color+i)%l,(color-i)%l) for i in range(1,(l+1)//2)]
        if l<k: edges.append((color,k-1))
        assert len({a for e in edges for a in e})==2*len(edges)
        row.extend(edges)
        if len(row)>=m: break
    assert len({tuple(sorted(e)) for e in row})==len(row)
    return row[:m]
def count_check():
    cnt=0
    for k in range(4,12):
        for m in range(1,comb(k,2)+1):
            G=graph(k,m)
            Delta=max(Counter(i for e in G for i in e).values())
            assert Delta<=1+Q(m,k//2)
            for p in range(1,k):
                H=sum(any(i in T and j in T for i,j in G)
                      for T in combinations(range(k),p+1))
                lower=m*comb(k-2,p-1)*(1-Q(Delta*(p-1),k-2)
                     -Q(m*(p-1)*(p-2),2*(k-2)*(k-3)))
                assert lower<=H<=m*comb(k-2,p-1)
                cnt+=1
    print("PASS incidence bounds",cnt)
def shadow_check():
    # Row projection of a generic symmetric pencil. Use increasing subset
    # tuples of fixed size, which invert the order on the indicator vectors.
    import random
    rng=random.Random(131)
    cases=0
    strict=0
    for k in [4,5,6]:
        for n in (5,8):
            A=[[{i:1} for i in range(n)]]
            for i in range(k):
                block=[{} for _ in range(n)]
                for u in range(n):
                    for v in range(u,n):
                        block[u][v]=block[v][u]=rng.randrange(-4,5)
                A.append(block)
            for c in (2,3):
                Z=[{(q,T):x for (T,q),x in col.items()} for col in schur(A,1,c)]
                piv=rank(Z,True)
                for p in range(1,k):
                    # min pivot used by rank(), so the first coordinate is
                    # ordered in reverse. The exterior multiplication argument
                    # is identical. Count all supersets of pivot edges.
                    hits={(q,T) for (q,(i,j)) in piv for T in
                            combinations(range(1,k+1),p+1) if i in T and j in T}
                    proj=rank(schur(A,p,c))
                    assert len(hits)<=proj
                    if p==1: assert len(hits)==proj
                    strict+=len(hits)<proj
                    cases+=1
    print("PASS projected initial terms",cases,"strict inequalities",strict)
if __name__=="__main__":
    shadow_check()
    small=[[(1,2),(1,3),(3,4)],[(1,2),(1,2),(3,4),(4,5)]]
    for p in range(1,5): check(5,small,p,3)
    K8=[list(combinations(range(1,9),2))]
    assert check(8,K8,1,0)==29
    assert check(8,K8,1,2**32)>29+2
    count_check()
