"""Exact tests for the shared row of two four-block tests."""
from itertools import permutations
from random import Random
import sympy as s

def test_sharp():
    Id=s.eye(8)
    orders={(1,2):(4,5,6,7),(1,3):(5,4,6,7),(2,3):(5,4,7,6)}
    def params(P,Q):
        g=Id[:,:4]
        f=Id[:,list(orders[min(P,Q),max(P,Q)])]
        sign=1 if P<Q else -1
        return (f+sign*g)*f.T,f*(f-sign*g).T
    G=2*Id
    for x,y,z in permutations([1,2,3]):
        J1,J2=params(x,y)[1],params(x,z)[1]
        def row(u,v):
            K=params(u,v)[0]
            return s.Matrix.hstack(*(K*G*J-(Id-K)*(Id-J) for J in (J1,J2)))
        A,B,C=row(x,y),row(z,y),row(y,z)
        d=A.col_join(B).rank()
        h=B.row_join(C).rank()
        e=B.rank()
        print((x,y,z),'d,h,e,completion lower',d,h,e,d+h-e)
        assert d+h-e>=8

def test_zeros():
    rng=Random(881)
    m=12
    r=m+2
    I=s.eye(m)
    v=s.ones(m,1); w=s.Matrix([(-1)**j for j in range(m)])
    X=I.row_join(v).row_join(w)
    Y=(I-v*v.T).row_join(v).row_join(s.zeros(m,1))
    Z=(I-w*v.T).row_join(w).row_join(v)
    B=s.diag(*([1]*(m+1)+[0]))
    C=s.diag(*([1]*(m+1)+[1]))
    R=C*Y.T
    S=B*Z.T
    assert X*R==X*S==I
    def diag(n):
        return s.diag(*[rng.randint(1,3) if i<n else 0 for i in range(r)])
    cy,cz=diag(2),diag(3)
    Q=(cz*Y.T).row_join(cy*Z.T)
    Pi,H=diag(r),diag(r)
    E=s.Matrix.hstack(Z*B-Y*C,X[:,m+1:],Y[:,m+1:],Z[:,m+1:],X[:,:3],Y[:,:3],Z[:,:3])
    P=s.Matrix.hstack(*E.T.nullspace())
    A=P.T*X*Pi*Y.T*X*Q
    B1=P.T*Z*H*Y.T*X*Q
    C1=P.T*Y*H*Z.T*X*Q
    F=P.T*Z*C*H
    assert F==P.T*Y*B*H
    assert B1==F*(R*X-s.eye(r))*Q and C1==F*(S*X-s.eye(r))*Q
    comp=(P.T*X*C*Pi).col_join(F)*(R*X-s.eye(r)).row_join(S*X-s.eye(r))*s.diag(Q,Q)
    assert comp[:P.cols,:2*m]==A and comp[P.cols:,:2*m]==B1 and comp[P.cols:,2*m:]==C1
    assert comp.rank()<=r-m
    print('zero-weight exact factorization verified, rank',comp.rank())
if __name__=='__main__':
    test_sharp()
    test_zeros()
