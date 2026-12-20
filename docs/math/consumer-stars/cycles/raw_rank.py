"""Exact rank comparison for the actual concatenation [(P_i+P_j)F].
Tests every component-size partition of k up to 12, at odd degree <=9.
No third-party dependencies.
"""
from itertools import combinations
from math import comb
def formula(sizes,r=9):
    assert r%2==1
    k=sum(sizes)
    o=sum(a%2 for a in sizes)
    c=len(sizes)
    free=0
    for t in range(r):
        for group in combinations(sizes,t):
            if sum(group)>=r and sum(group)%2:
                free+=1
    relations=0
    if o:
        relations=sum(comb(c-o,b)*comb(o-1,r-1-b) for b in range(1,r-1,2))
    return comb(k,r)-comb(c,r)-free+relations
def columns(k,r):
    idx={sum(1<<x for x in s):i for i,s in enumerate(combinations(range(k),r))}
    for s in combinations(range(k),r-1):
        t=sum(1<<x for x in s)
        row=[0 if i in s else 1<<idx[t|(1<<i)] for i in range(k)]
        allcol=sum(row)
        yield [x or allcol for x in row]
def direct(sizes,table):
    p=0
    edges=[]
    for size in sizes:
        edges.extend((i,i+1) for i in range(p,p+size-1))
        p+=size
    piv={}
    for row in table:
        for i,j in edges:
            x=row[i]^row[j]
            while x:
                z=x.bit_length()
                if z not in piv:
                    piv[z]=x
                    break
                x^=piv[z]
    return len(piv)
def partitions(k,t=1):
    if not k:
        yield []
    for i in range(t,k+1):
        for tail in partitions(k-i,i):
            yield [i]+tail
if __name__=="__main__":
    cnt=0
    for k in range(1,13):
        for r in range(1,min(9,k)+1,2):
            table=list(columns(k,r))
            for sizes in partitions(k):
                a=formula(sizes,r)
                b=direct(sizes,table)
                assert a==b,(sizes,r,a,b)
                cnt+=1
    print("PASS direct vs formula:",cnt)
    for sizes in [[3]*4,[2]*4+[1]*7,[13],[12],[9]+[1]*8]:
        k=sum(sizes)
        d=direct(sizes,list(columns(k,9)))
        assert d==formula(sizes)
        print(sizes,"raw",d,"exterior",comb(k,9)-comb(len(sizes),9))
