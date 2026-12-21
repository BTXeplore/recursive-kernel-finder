"""Exact integer regression. Run with python -I -B check.py. No dependencies."""
from itertools import product
import json
from pathlib import Path

def unit(i,n=3):
    return tuple(int(x==i) for x in range(n))
def outer(x,y):
    return tuple(a*b for a in x for b in y)
def target(n,i):
    return (tuple(int(a==b) for a in range(n) for b in range(n))
            if i==0 else outer(unit(0,n),unit(i,n)))
def verify(terms,targets,w,d):
    mod=1<<(w+d)
    for i,T in enumerate(targets):
        for j,v in enumerate(T):
            got=sum(z[i]*outer(x,y)[j] for x,y,z in terms)
            assert (got-(v<<d))%mod==0,(w,d,i,j,got,v)
def certificate(w,d,m):
    h=1<<(w//2)
    t=1<<d
    L=1<<w
    if d<=w//2:
        terms=[(unit(i),unit(i),(t,0,0)) for i in range(3)]
        terms.extend((unit(0),unit(i),tuple(t*x for x in unit(i))) for i in range(1,m+1))
    elif d<w:
        terms=[((1,s*h,0),(h,s,0),(t//(2*h),s*(t//2),0)) for s in (-1,1)]
        terms.append((unit(2),unit(2),(t,0,0)))
        if m==2: terms.append((unit(0),unit(2),(0,0,t)))
    else:
        terms=[(unit(0),(L,-1,-1),(t//L,0,0)),
              ((1,L,0),unit(1),(t//L,t,0)),
              ((1,0,L),unit(2),(t//L,0,t))]
    verify(terms,[target(3,i) for i in range(m+1)],w,d)
    return terms

def dot(a,b):
    return (a&b).bit_count()&1
def matrix(rows):
    return sum(r<<(3*i) for i,r in enumerate(rows))
def op(x,y):
    return matrix([y if x>>i&1 else 0 for i in range(3)])
def rank1(A):
    return len({(A>>i)&7 for i in (0,3,6)}-{0})==1
def critical():
    # Enumerate the binary consequences of the bounded substitution.
    # Both alpha,b are packed 2-bit vectors. No arbitrary rational coefficient
    # has been reduced before the proof justifying its integrality.
    counts=[]
    for m in [1,2]:
        stages=[0]*6
        for aa in product(range(1<<m),repeat=m):
            for bb in product(range(4),repeat=m):
                for cc in product((0,1),repeat=m):
                    stages[0]+=1
                    u=b=0
                    for i in range(m):
                        if cc[i]: u^=aa[i]; b^=bb[i]
                    if not dot(u,b): continue
                    stages[1]+=1
                    # b_j is a linear function of alpha_j
                    if not all(any(all(dot(r,aa[i])==((bb[i]>>bit)&1)
                                       for i in range(m)) for r in range(4))
                               for bit in (0,1)): continue
                    stages[2]+=1
                    q=[dot(x,b) for x in aa]
                    delta=[q[i]^dot(u,bb[i]) for i in range(m)]
                    i=next(i for i in range(m) if cc[i] and q[i])
                    if not delta[i]: continue
                    stages[3]+=1
                    assert m==2 and cc==(1,1) and delta==[1,1]
                    j=1-i
                    assert not q[j] and u and aa[j] and aa[j]!=u
                    Z=[]
                    for x,y in zip(aa,bb):
                        A=matrix([x<<1,y&1,y>>1])
                        P=op((y<<1)|dot(x,b),(x<<1)|dot(u,y))
                        assert rank1(P)
                        Z.append(A^P)
                    if Z[i]!=0: continue
                    stages[4]+=1
                    N=matrix([(u<<1)|1,(b&1)|2,(b>>1)|4])
                    if sum(map(rank1,[N,Z[j],N^Z[j]]))>=2: stages[5]+=1
        assert stages[-1]==0
        counts.append(stages)
    return counts

def small():
    # Precision collision on 2 x 2. P and Q are integral idempotents.
    for w in (2,4,32):
        h=1<<(w//2)
        e0=unit(0,2); e1=unit(1,2)
        I=target(2,0)
        P=(h,0,0,0); Q=(h,h,0,0)
        verify([(e0,e0,(1,h)),(e1,e1,(1,0))],[I,P],w,0)
        verify([(e0,(1,1),(1,h)),((-1,1),e1,(1,0))],[I,Q],w,0)
        verify([(e0,e0,(1,h,h)),(e1,e1,(1,0,0)),(e0,e1,(0,0,h))],[I,P,Q],w,0)
        assert h*h==1<<w
if __name__=="__main__":
    cases=json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8-sig"))
    for c in cases:
        terms=certificate(c["width"],c["shift"],c["consumers"])
        assert len(terms)==c["minimum_products"]
        assert (c["budget"]>=len(terms))==c["feasible"]
    count=0
    for w in range(4,34,2):
        for d in range(w+3):
            for m in (1,2):
                certificate(w,d,m)
                count+=1
    print("PASS regression",len(cases),"integer certificates",count)
    print("PASS critical binary stage counts",critical())
    small()
    print("PASS 2x2 precision collision, widths 2,4,32")
