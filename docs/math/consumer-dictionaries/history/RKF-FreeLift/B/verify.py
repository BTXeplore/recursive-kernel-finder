"""Exact integer and GF(2) checks for the bounds and the primitive-column lemma."""
from itertools import combinations
from math import comb, isqrt
from fractions import Fraction
from random import Random

def rank(rows):
    piv={}
    for r in rows:
        while r:
            j=r.bit_length()-1
            if j in piv:
                r^=piv[j]
            else:
                piv[j]=r
                break
    return len(piv)

def pairings(U):
    if not U:
        yield []
        return
    for j in U[1:]:
        for tail in pairings([x for x in U if x not in (U[0],j)]):
            yield [(U[0],j)]+tail

def J(n,pairs):
    z=[0]*n
    for p,q in pairs:z[q]=(1<<p)|(1<<q)
    return z

def check_match():
    n=8
    base=[(i,i+4) for i in range(4)]
    A=J(n,base)
    count=0
    for pairs in pairings(list(range(n))):
        for mask in range(16):
            ps=[p[::-1] if mask>>j&1 else p for j,p in enumerate(pairs)]
            B=J(n,ps)
            a=sum((p,q) not in ps and (q,p) not in ps for p,q in base)
            s=sum((q,p) in ps for p,q in base)
            assert 2*rank([x^y for x,y in zip(A,B)])>=a+2*s
            count+=1
    print('paired-coordinate checks',count)

def check_select():
    k,l,t=8,3,2
    R=Random(82031)
    cols=list(combinations(range(k),l))
    N=len(cols)
    pos={c:j for j,c in enumerate(cols)}
    Q=[R.getrandbits(N) for _ in range(4)]
    P=[sum(1<<j for j,c in enumerate(cols) if i in c) for i in range(k)]
    L=list(combinations(range(k),l-1))
    H=[R.getrandbits(len(L)) for _ in Q]
    h=rank(H)
    assert h==len(Q)
    d=sum(rank([w&p for w in Q]) for p in P)
    assert d<=l*rank([w&p for p in P for w in Q])
    tot=0
    hits=0
    for I in combinations(range(k),t):
        C=sum(1<<j for j,c in enumerate(cols) if len(set(c)&set(I))==1)
        eta=rank([w&C for w in Q])
        tot+=eta
        rows=[]
        for i in I:
            for a in H:
                rows.append(sum(1<<pos[tuple(sorted((i,)+s))] for j,s in enumerate(L)
                                if (a>>j)&1 and i not in s)&C)
        hits+=rank(rows)
    assert tot*k<=comb(k,t)*t*d
    assert hits*len(L)>=comb(k,t)*t*h*comb(k-t,l-1)
    print('marked-set checks',comb(k,t))

def bound(k):
    t=isqrt(k//10)
    P=Fraction(comb(k-t,9),comb(k,9))
    Q=Fraction(1,t)+Fraction(10*t,k)
    H=P-Fraction(2,t)-Fraction(10*t,k)
    print('k',k,'t',t,'ceiling 10^6*h/d <=',-(-(10**6*Q/H).numerator//(10**6*Q/H).denominator))
    assert H>0
if __name__=='__main__':
    check_match()
    check_select()
    for k in (1000,10000,1000000):bound(k)
