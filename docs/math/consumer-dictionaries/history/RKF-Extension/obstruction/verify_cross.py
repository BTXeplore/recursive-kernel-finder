from math import comb
from fractions import Fraction as F
import sympy as s
def check_toy(k):
    pairs = [(i,j) for i in range(k) for j in range(i+1,k)]
    N = len(pairs)
    L = [s.zeros(N,k) for _ in range(k)]
    D = [s.zeros(N) for _ in range(k)]
    for a,(i,j) in enumerate(pairs):
        L[i][a,j]=L[j][a,i]=1
        D[i][a,a]=D[j][a,a]=1
    eps = sum(L,s.zeros(N,k))
    h,q,t = -6,-8,s.Rational(-4,3)
    b=k//2
    E=s.eye(b).col_join(s.eye(b))
    v=s.zeros(b).row_join(s.eye(b))
    H=(-s.eye(b)).row_join(s.eye(b))
    K=E*v
    J=v.T*H
    assert K*K==K and J*J==J
    def op(i,transposed):
        P=s.zeros(k)
        P[i,i]=1
        C=v.T*(H*P*E)*v
        G=L[i]*K*eps.T+eps*J*L[i].T+eps*C*eps.T
        top=h*D[i]+t*(G.T if transposed else G)
        return top.row_join(q*L[i]).col_join(L[i].T.row_join(h*P))
    def coeff(Q):
        return Q+Q.T-s.eye(k)+s.Rational(2,9)*Q*eps.T*eps*Q.T
    U=s.Matrix.hstack(*eps.T.nullspace())
    R=coeff(K)
    S=coeff(J.T)
    assert R.det() and S.det()
    print('toy k',k,'layer 1,2; det R,S =',R.det(), S.det())
    for i,j in [(0,1),(0,b)]:
        A,B,C=op(i,False),op(j,True),op(j,False)
        def compressed(V):
            return U.T*((A*V-V*A)[:N,:N])*U
        actual=compressed(B)
        expected=8*U.T*(L[i]*R*L[j].T-L[j]*S*L[i].T)*U
        assert actual==expected
        print('marker (0-based)',i,j,'projected ranks mixed / same =', actual.rank(), compressed(C).rank())
def check_small_example():
    X=s.eye(4).row_join(s.ones(4,1))
    Y=s.eye(4).row_join(s.Matrix([5,4,2,3]))
    Z=s.eye(4).row_join(s.Matrix([5,3,5,2]))
    def slice_at(B,W,u): return X*s.diag(*(W.T*u))*B.T
    u=s.ones(4,1)
    a=s.Matrix([1,3,2,4])
    b=s.Matrix([5,5,2,2])
    def shared(B,W):
        return B.T*slice_at(B,W,u).inv()
    Y0,Z0=shared(Y,Z),shared(Z,Y)
    C=s.diag(*(Z.T*u))*Y0-s.diag(*(Y.T*u))*Z0
    U=s.Matrix.hstack(*C.nullspace())
    A=slice_at(Y,Z,a)*slice_at(Y,Z,u).inv()
    B=slice_at(Z,Y,b)*slice_at(Z,Y,u).inv()
    print('decomposition n=4 r=5, defect / mixed / restricted =',C.rank(), (A*B-B*A).rank(), ((A*B-B*A)*U).rank())
    assert (C.rank(), (A*B-B*A).rank(), ((A*B-B*A)*U).rank())==(1,3,2)
def bound(k):
    m=comb(k-(k%2),9)
    N=comb(k,10)
    M=comb(k,9)
    n=sum(comb(k,j) for j in range(11))
    beta=1-F((k-10)*(k-11),k*(k-1))
    a=2*comb(k-1,8)+comb(k-2,8)
    tau=(2*m-2*a-2*beta*m)/(2+beta)
    r=N+m+max(0,-(-tau.numerator//tau.denominator))
    print('k',k,'r lower',r,'r-n lower',r-n,'ratio %.7f'%float(F(r-n,M)))
if __name__=='__main__':
    check_small_example()
    check_toy(10)
    for number in (100,101,200,1000,10000): bound(number)
