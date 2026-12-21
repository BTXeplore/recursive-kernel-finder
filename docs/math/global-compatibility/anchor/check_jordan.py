"""Exact Jordan, quotient, invisible-column and mixed rank checks.
Run python -I -B -Werror check_jordan.py with SymPy.
"""
import sympy as s
from random import Random

def comm(a,b):
    return a*b-b*a

def cols(n,vectors):
    return s.Matrix.hstack(*vectors) if vectors else s.zeros(n,0)

def ker(m):
    return cols(m.cols,m.nullspace())

def intersection(x,y):
    z=ker(x.row_join(-y))
    return cols(x.rows,(x*z[:x.cols,:]).columnspace())

def jordan(N,W):
    Y=intersection(W*ker(N*W),N*W)
    return Y.cols

def sharp():
    n=s.Matrix([[0,1],[0,0]])
    b=s.Matrix([[0,1,0],[0,0,1],[0,1,0]])
    assert b.is_diagonalizable() and set(b.eigenvals())=={-1,0,1}
    for num in range(1,6):
        for transpose in range(num+1):
            pieces=[b.T if i<transpose else b for i in range(num)]
            D=s.diag(*pieces)
            p=[3*i+j for i in range(num) for j in (0,1)]+[3*i+2 for i in range(num)]
            D=D.extract(p,p)
            A=D[:2*num,:2*num]
            V=D[2*num:,:2*num]
            U=D[:2*num,2*num:]
            E=ker(A)
            Y=intersection(E,A)
            Y0=intersection(Y,ker(V))
            assert (V*E).rank()==transpose
            assert Y0.cols==V.rank()-(V*E).rank()==num-transpose
            assert Y.cols==U.rank()==V.rank()==num
            assert A*A==s.zeros(2*num)
    print("PASS 20 quotient equality cases, including both endpoints")

def additive():
    # Three visible coordinates of the four-state translation representation.
    base=[]
    for i in (1,2):
        base.append(s.Matrix(3,3,lambda a,b:int(((int(b)+1)^i)==int(a)+1)))
    J=s.Matrix([[0,1],[1,1]])
    N=s.Matrix([[0,1],[0,0]])
    for t in (1,2):
        for h in (1,2,3,4):
            a,b=(s.diag(*([x]*t),s.zeros(2*h)) for x in base)
            k=comm(a,b)
            assert k.rank()==2*t
            for extra in (J,N):
                z=s.diag(s.zeros(3*t),*([extra]*h))
                assert not any(comm(a,z)) and not any(comm(b,z))
                for k1,z1 in ((k,z),(k.T,z.T)):
                    W=ker(k1)
                    if extra==N:
                        assert jordan(z1,W)==jordan(z1,s.eye(z.rows))==h
                    else:
                        f=z1*z1-z1-s.eye(z.rows)
                        assert ker(f).cols==intersection(W,ker(f)).cols==2*h
                assert (k.rank()+2*h)//2==t+h
    print("PASS 16 additive costs, both sides of each kernel")

def augmented():
    # A rank-one invisible term may destroy the ab identity after padding.
    a,b=s.diag(1,0),s.diag(0,1)
    E=s.ones(2)
    assert comm(a,b)==s.zeros(2)
    assert b*E*a-a*E*b==s.Matrix([[0,-1],[1,0]])
    rng=Random(601)
    R=lambda i,j: s.Matrix(i,j,lambda x,y:rng.choice([-2,-1,0,0,0,1,2]))
    strict=0
    for _ in range(75):
        n,h,t=rng.randint(2,6),rng.randint(1,3),rng.randint(1,2)
        S=h+t
        P,Q,X,Y=R(n,n),R(n,n),R(n,t),R(t,n)
        ua,ub,uz=R(n,h),R(n,h),R(n,h)
        va,vb,vz=R(h,n),R(h,n),R(h,n)
        K=ub*va-ua*vb
        L=uz*va-ua*vz+comm(P,X*Y)
        M=uz*vb-ub*vz+comm(Q,X*Y)
        UA,UB,U=ua.row_join(-P*X),ub.row_join(-Q*X),uz.row_join(X)
        VA,VB,V=va.col_join(-Y*P),vb.col_join(-Y*Q),vz.col_join(Y)
        assert U*VA-UA*V==L and U*VB-UB*V==M
        strict+=int(UB*VA-UA*VB!=K)
        r=K.rank()
        u,v=U.rank(),V.rank()
        ml,mr=(U.T*ker(K.T)).rank(),(V*ker(K)).rank()
        assert ml==U.row_join(K).rank()-r
        assert mr==V.col_join(K).rank()-r
        assert 2*v<=2*S-r+u+L.row_join(M).rank()-ml
        assert 2*u<=2*S-r+v+L.col_join(M).rank()-mr
    print("PASS 75 padded tests, invalid ab shortcut failures:",strict)

if __name__=="__main__":
    sharp()
    additive()
    augmented()
