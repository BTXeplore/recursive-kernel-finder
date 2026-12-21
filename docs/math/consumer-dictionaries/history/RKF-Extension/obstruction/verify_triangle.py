"""Verify the four-block argument over Q. Tested by exact linear algebra."""
from itertools import product
from collections import Counter
import sympy as s
from verify_stars import matchings, incidence

def kernel(A):
    return s.Matrix.hstack(*A.nullspace()) if A.nullspace() else s.zeros(A.cols,0)

def test_real_tensor():
    from random import Random
    rnd=Random(543)
    m,r=10,11
    def rng(a,b):
        return s.Matrix(a,b,[rnd.randint(1,5) for _ in range(a*b)])
    xx,yy,zz=[rng(m,r) for _ in range(3)]
    X=xx
    R=yy.T*(X*yy.T).inv()
    S=zz.T*(X*zz.T).inv()
    Z=(zz*R).inv()*zz
    assert X*R==X*S==Z*R==s.eye(m)
    cols=[s.diag(*rng(r,1)) for _ in range(2)]
    rows=[cols[0],s.diag(*rng(r,1))]
    for li in (0,1):
        P=[s.diag(*rng(r,1)) for _ in range(2)] if li else rows
        U=[X,Z]
        V=[R,S]
        defect=s.Matrix.hstack(Z-X,*[X*cols[b]*(V[b]*U[a]-s.eye(r)) for b in range(2) for a in range(2)])
        D=kernel(R-S)
        W=kernel(defect.T)
        A=[U[a]*P[a]*R for a in range(2)]
        B=[X*cols[b]*V[b] for b in range(2)]
        def block(w,d):
            return s.Matrix.vstack(*[s.Matrix.hstack(*[w.T*(A[a]*B[b]-B[b]*A[a])*d for b in range(2)]) for a in range(2)])
        total=block(s.eye(m),s.eye(m))
        T=block(W,D)
        exact=s.Matrix.vstack(*[W.T*U[a]*P[a] for a in range(2)])*(R*X-s.eye(r))*s.Matrix.hstack(*[cols[b]*V[b]*D for b in range(2)])
        assert T==exact and T.rank()<=1 and defect.rank()<=5
        print('true decomposition m,r, left loss, right loss, raw rank, projected rank:',m,r,defect.rank(),m-D.cols,total.rank(),T.rank())

def all_pairs(n):
    for p in matchings(tuple(range(n))):
        l,r=zip(*p)
        yield l+r

def data(order,forward):
    E,H,f=incidence(order)
    p,q=(E,H.T) if forward else (H.T,E)
    return (p,q,p*f.T,f*q.T,set(order[len(order)//2:]))

def check_block(n):
    eye=s.eye(n)
    G=eye+s.Rational(2,9)*(s.ones(n)+eye)**2
    b=n//2
    def F(K,J): return K*G*J-(eye-K)*(eye-J)
    all_orders=list(all_pairs(n))
    tested=0
    for o1,o2 in product(all_orders,repeat=2):
        for r1,r2 in product([True,False],repeat=2):
            A=data(tuple(range(n)),True)
            B=data(o1,r1)
            C=data(o2,r2)
            left=s.Matrix.hstack(A[1],B[1])
            right=s.Matrix.hstack(A[0],C[0])
            H=s.Matrix.vstack(*[s.Matrix.hstack(*[F(P[2],Q[3]) for Q in (A,C)]) for P in (A,B)])
            slots1=sorted(A[4]|B[4])
            slots2=sorted(A[4]|C[4])
            assert (left.T*right).rank()==left.rank()+right.rank()-n
            assert H.rank()==G.extract(slots1,slots2).rank()+left.rank()+right.rank()-n
            tested+=1
    print('four-block exact matrix identity n, cases:',n,tested)

def combinatorial(n):
    # AB, BC, CA; by relabeling and reversing all arrows it is enough to check
    # cyclic and transitive orientations. The signs are attached to endpoints.
    l=list(matchings(tuple(range(n))))
    b=n//2
    from verify_stars import cycles
    table={}
    for i,P in enumerate(l):
        for j,Q in enumerate(l):
            z=cycles(P,Q)
            table[i,j]=(len(z),sum(t%2==0 for t in z))
    for pattern in [(1,1,1),(1,0,0)]:
        out=Counter()
        for i,j in product(range(len(l)), repeat=2):
            c=[table[0,i][pattern[0]],table[i,j][pattern[1]],table[j,0][pattern[2]]]
            assert sum(c)<=n
            d=3*b-sum(sorted(c)[:2])
            assert 8*d>=7*n
            out[d]+=1
        print('dimension, mixed signs, triples, weakest guaranteed rank:',n,pattern,sum(out.values()),min(out))
if __name__=='__main__':
    test_real_tensor()
    check_block(4)
    for n in (4,6,8): combinatorial(n)

def sharp_case():
    n=8
    e=s.eye(n)
    G=e+s.Rational(2,9)*(s.ones(n)+e)**2
    order12=tuple(range(8))
    order23=(0,1,2,3,5,4,7,6)
    order13=(0,1,2,3,5,4,6,7)
    edges={(1,2):order12,(2,3):order23,(1,3):order13}
    def edge(p,q):return data(edges[min(p,q),max(p,q)],p<q)
    def F(K,J):return K*G*J-(e-K)*(e-J)
    budgets=[]
    for x,y in ((1,2),(2,3),(1,3)):
        z=6-x-y
        A,B,C=edge(x,y),edge(z,y),edge(x,z)
        blocks=s.Matrix.vstack(*[s.Matrix.hstack(*[F(P[2],Q[3]) for Q in (A,C)]) for P in (A,B)])
        budgets.append(blocks.rank())
    assert budgets==[7,7,6]
    print('explicit eight-dimensional case: d12, d23, d13',budgets)

if __name__=='__main__':
    sharp_case()
