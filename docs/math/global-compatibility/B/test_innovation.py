"""Executable finite checks accompanying B/innovation.md."""
from itertools import product,combinations
from collections import Counter
def pairmask(A):
    S=set(i for i,x in enumerate(A) if x)
    pairs=[(1<<i)|(1<<j) for i,j in combinations(S,2) if A[i]!=A[j]]
    if not all(any(not (v>>i)&1 for v in pairs) for i in range(len(A))):return
    return sum(1<<i for i in S),tuple(pairs)
for n in range(3,7):
    maps={r for A in product(range(4),repeat=n) if (r:=pairmask(A))}
    nbad=0
    for s,X in maps:
        for t,Y in maps:
            good=any(not (x&y) for x in X for y in Y)
            if not good:
                assert s==t and s.bit_count()==3 and len(X)==len(Y)==3
                nbad+=1
    print(n,len(maps),len(maps)**2,nbad)
for m in (4,8):
    pairs=list(product(range(m),repeat=2))
    def v2(z):return (z&-z).bit_length()-1 if z else 100
    def detect(X):
        a,i=min((min(map(v2,v)),i) for i,v in enumerate(X))
        if a==100:return True
        x,y=[z>>a for z in X[i]]
        return all((x*d-y*c)%m==0 for c,d in X)
    def direct(X):
        group={tuple(sum(s*b for s,b in zip(scalars,col))%m for col in zip(*X)) for scalars in product(range(m),repeat=len(X))}
        return len(group)<=m and any(len(group)==len({(j*a%m,j*b%m) for j in range(m)}) for a,b in group)
    res=Counter()
    for X in product(pairs,repeat=2):
        p=detect(X)
        assert p==direct(X)
        res[p]+=1
    print(m,res)
