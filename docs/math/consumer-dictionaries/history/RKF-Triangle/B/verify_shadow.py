"""Exact checks. No floating-point rank estimates or fractional-power comparisons."""
from math import comb, factorial
from itertools import combinations
from fractions import Fraction
import random
import sympy as s

def shadow(k,a):
    rng=random.Random(2026+k+a)
    low=sorted(combinations(range(k),a),reverse=True)
    high=sorted(combinations(range(k),a+1),reverse=True)
    m,n=len(low),len(high)
    pos={v:j for j,v in enumerate(high)}
    lifts=[]
    for i in range(k):
        D=s.zeros(n,m)
        for j,S in enumerate(low):
            if i not in S:D[pos[tuple(sorted(S+(i,)))],j]=1
        lifts.append(D)
    num=0
    for siz in (1,m//4,m//2,m):
        for trial in range(3):
            W=s.Matrix(siz,m,[rng.randint(-1,1) for _ in range(siz*m)])
            R,piv=W.rref()
            outputs={}
            for i,L in enumerate(lifts):
                val=R*L.T
                for z,p in enumerate(piv):
                    if i in low[p]:continue
                    j=pos[tuple(sorted(low[p]+(i,)))]
                    assert val[z,j]==1 and not any(val[z,:j])
                    outputs[j]=True
            count=len(outputs)
            u=n-count
            assert (factorial(a+1)*u)**a <= (factorial(a)*(m-len(piv)))**(a+1)
            assert count*m>=n*len(piv)
            if trial==0 and siz!=m:
                rank=s.Matrix.hstack(*(L*W.T for L in lifts)).rank()
                assert rank>=count
            num+=1
    print('shadow checks k, lower layer, cases:',k,a,num)

def finite(k):
    N,M=comb(k,10),comb(k,9)
    ell=2*(M//2)
    d=(ell+3)//4
    lo,hi=0,N
    # upper bound on possible uncovered sets using only integer powers
    while lo<hi:
        u=(lo+hi+1)//2
        if (factorial(10)*u)**9 <= (factorial(9)*(M-d))**10:
            lo=u
        else:hi=u-1
    # uniform safe pM <= ell in the negative term in (7)
    gain=(N-lo-3*ell+1)//2
    n=sum(comb(k,i) for i in range(11))
    print('k',k,'ell',ell,'r-n >=',N+gain-n,'scaled floor 10^7*(r-n)/N >=',10**7*(N+gain-n)//N)

if __name__=='__main__':
    shadow(6,2)
    shadow(7,3)
    for k in (1000,10000,100000):finite(k)
    f=lambda t:(1-2*t)**9
    assert f(Fraction(1367972017,10**10))>Fraction(3,4)**10>f(Fraction(1367972018,10**10))
    print('strictly between 0.1367972017 and 0.1367972018')
