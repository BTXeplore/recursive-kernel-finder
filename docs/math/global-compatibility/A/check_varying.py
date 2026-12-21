"""Only the Python standard library. Reuses A/verify.py for exact ranks."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify import rank, bracket, hcat
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt

L = 2**32


def outer(x,y):
    return [[u*v for v in y] for u in x]


def combine(ds, weights):
    n = len(ds[0])
    assert len(ds) == len(weights)
    return [[sum(w*M[i][j] for w,M in zip(weights,ds)) for j in range(n)]
            for i in range(n)]


def on_diag(entries):
    return [[a*int(i==j) for j in range(len(entries))] for i,a in enumerate(entries)]


def check():
    basis = on_diag([1]*5)
    top = [outer(basis[i],[4*int(i==j)-1 for j in range(3)]+[0,0])
           for i in range(3)] + [outer([1,1,1,0,0],[1,1,1,0,0])]
    anchors = []
    for i in range(3):
        A = [[Q(x,4) for x in row] for row in top[i]]
        A[3][3]=A[4][4]=8
        anchors.append(A)
    joins = [bracket(A,B) for A,B in combinations(anchors,2)]
    assert [rank(C) for C in joins] == [2]*3
    assert rank(hcat(*joins)) == 3
    labels = {0:{(3,3):1,(3,4):1,(4,4):0},
              1:{(3,3):1,(4,3):12,(4,4):0},
              2:{(3,4):6,(4,3):12}}
    def valid(M,j):
        return all((M[u][v]-t)%L == 0 for (u,v),t in labels[j].items())
    for b,c,pair in [(1,12,{0:1,1:1}),(1,2,{0:1,2:6}),(6,12,{1:1,2:1})]:
        t = isqrt(1+4*b*c)
        assert t*t==1+4*b*c
        even,odd = sorted([(1-t)//2,(1+t)//2],key=lambda x:x%2)
        alpha = c*pow(1-even,-1,L)%L
        beta = -b*pow(odd-even,-1,L)%L
        p = 1+alpha*beta
        ds = top+[outer([0]*3+[1,alpha],[0]*3+[p,-beta]),
                  outer([0]*3+[beta,p],[0]*3+[-alpha,1])]
        assert all(rank(M)==1 for M in ds)
        assert combine(ds,[1]*6)==on_diag([4,4,4,1,1])
        for j in range(3):
            assert combine(ds,[int(i==j) for i in range(4)]+[8,8]) == \
                   combine([top[j],on_diag([0,0,0,8,8])],[1,1])
        for j,k in pair.items():
            actual = combine(ds,[0]*4+[k*odd,k*even])
            assert valid(actual,j)
    assert (12-6*12)%L != 0
    ds = top+[outer(basis[i],basis[i]) for i in [3,4]]
    ds += [outer([0,0,0,1,2],[0,0,0,1,1])]
    for j,k in enumerate([1,6,6]):
        assert valid(combine(ds,[0]*4+[1-k,-2*k,k]),j)
    print("Anchor ranks 2,2,2 and 3. All 3 six-term pure-word pairs and 7-term union OK.")


def dependent():
    count=0
    for d in range(2,10):
        for mask in range((1<<(d+1))-1):
            a = [0]*d
            if mask>>d:
                j = next(j for j in range(d) if not (mask>>j)&1)
                a[j]=1
            assert all(a[j]==0 for j in range(d) if mask>>j&1)
            assert not (mask>>d) or sum(a)==1
            count+=1
    print("Dependent-label proper windows:",count,"OK")


if __name__=="__main__":
    check()
    dependent()
