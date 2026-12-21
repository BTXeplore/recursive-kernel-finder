"""Check the coefficient identity symbolically and by an exact reduced example."""
from sympy import Matrix, Rational, symbols, eye, zeros, diag, factor

def phi(X,Y,g,t):
    I = eye(X.rows)
    return I-X-X.T+g*X*X.T-t*(I-g*X)*Y*(I-g*X.T)

J = Matrix([[0,0],[-1,1]])
K = Matrix([[0,1],[0,1]])
Z = (eye(2)-J)*(eye(2)-K)
assert Z**2 == zeros(2)
g,t = symbols('g t')
for X,Y in ((K,Z),(J.T,Z.T)):
    det = factor(phi(X,Y,g,t).det())
    assert factor(det-2*(g-1)*(g*t-t+1)) == 0
    print("det =",det)

# Model of the reduced operator algebra: d disjoint copies of the same block.
# Here R=0 exactly. This checks multiplication including the order of the inverses.
ga,t = Rational(-2,9),8
kap = 1/(1-2*ga)
for d in (3,4):
    J4,K4,Z4 = [diag(W,W) for W in (J,K,Z)]
    m,n = 4,4*d
    eps = Matrix.vstack(*([eye(m)]*d))
    L = [zeros(n,m) for _ in range(d)]
    for i in range(d):
        L[i][i*m:(i+1)*m,:]=eye(m)
    U = Matrix.hstack(*eps.T.nullspace())
    H = U.col_join(zeros(m,U.cols))
    S,T = eye(n+m),eye(n+m)
    S[:n,n:]=ga*eps*J4
    T[n:,:n]=ga*K4*eps.T
    B = diag(ga*(eye(n)+t*ga*eps*Z4*eps.T),eye(m))
    W = B.inv()
    assert W == diag(eye(n)/ga-t*eps*Z4*eps.T,eye(m))
    A,Q = [],[]
    for i in range(d):
        D = L[i]*L[i].T
        lift = eye(n).col_join(eps.T)
        # The extra bottom term checks that this block really drops out.
        Mi = S.inv()*(ga*kap*lift*D*lift.T+diag(zeros(n), (i+1)*eye(m)))*T.inv()
        A.append(Mi*W)
        Q.append(Mi.T*W.T)
    X,Y = phi(K4,Z4,ga*d,t),phi(J4.T,Z4.T,ga*d,t)
    for i in range(d):
        for j in range(d):
            lhs = H.T*(A[i]*Q[j]-Q[j]*A[i])*H/(kap**2*ga)
            rhs = U.T*(L[i]*X*L[j].T-L[j]*Y*L[i].T)*U
            assert lhs == rhs
    print("PASS reduced example: d =",d,"ordered pairs =",d*d)

# Independent matchings, two orientations for each edge. Test the common
# submatrix bound as well as the transported normalization in the four blocks.
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent / "obstruction"))
from verify_triangle import all_pairs, data
m,d = 4,3
n = m*d
g,c = ga*d,1-ga*d
I = eye(m)
def z(a):
    return (I-a[3])*(I-a[2])
def coef(a,b,a0):
    K,J = a[2],b[3]
    return (I-K)*(I-J)-c*K*J-t*(I-g*K)*z(a0)*(I-g*J)
def matrices(a):
    K,J = a[2],a[3]
    S,T = eye(n+m),eye(n+m)
    S[:n,n:]=ga*eps*J
    T[n:,:n]=ga*K*eps.T
    B = diag(ga*(eye(n)+t*ga*eps*z(a)*eps.T),eye(m))
    singles=[S.inv()*(ga*kap*lift*V*V.T*lift.T+diag(zeros(n),eye(m)))*T.inv() for V in L[:2]]
    return B,singles
eps = Matrix.vstack(*([eye(m)]*d))
L=[zeros(n,m) for _ in range(d)]
for i in range(d):
    L[i][i*m:(i+1)*m,:]=eye(m)
lift = eye(n).col_join(eps.T)
W = Matrix.vstack(eye(m),zeros(m),-eye(m))
V = Matrix.vstack(zeros(m),eye(m),-eye(m))
W = W.col_join(zeros(m))
V = V.col_join(zeros(m))
assert W[:n,:].T*L[1]==zeros(m)
num,base_checks = 0,0
for o1,o2 in product(list(all_pairs(m)), repeat=2):
    for d0,d1,d2 in product([True,False],repeat=3):
        a,b,c0 = data(tuple(range(m)),d0),data(o1,d1),data(o2,d2)
        UY,UX = a[1].row_join(b[1]),a[0].row_join(c0[0])
        Z = z(a)
        f = eye(m)[:,m//2:]
        assert Z**2==zeros(m) and f.T*Z*f==-eye(m//2)
        reduced = diag(UY.T*UX,-c*eye(m//2))-t*UY.T.col_join(c*f.T)*Z*UX.row_join(c*f)
        actual = Matrix.vstack(*[Matrix.hstack(*[coef(h,l,a) for l in [a,c0]]) for h in [a,b]])
        goal = m//2 + UX.rank()+UY.rank()-m
        assert actual.rank() >= reduced.rank() == goal
        if num%7==0:
            B0,M0 = matrices(a)
            B1,M1 = matrices(b)
            B2,M2 = matrices(c0)
            As = [M0[0]*B0.inv(),B0*B1.inv()*M1[0]*B0.inv()]
            Bs = [M0[1]*B0.inv(),M2[1]*B2.inv()]
            projected = Matrix.vstack(*[Matrix.hstack(*[W.T*(A*B-B*A)*V/(kap**2*ga) for B in Bs]) for A in As])
            assert projected == actual
            base_checks += 1
        num += 1
print("PASS: independent matching and orientation cases =",num,"transported four-block checks =",base_checks)
