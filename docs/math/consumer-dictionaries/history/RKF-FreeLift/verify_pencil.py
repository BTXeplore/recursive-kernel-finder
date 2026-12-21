"""Exact low-degree tests for the pivot, the paired obstruction and the star obstruction."""
from itertools import combinations,product
from random import Random
from sympy import Matrix,eye,zeros,diag,ones,Rational,kronecker_product as kron
from sympy.polys.matrices import DomainMatrix
from sympy import GF

rng=Random(20261219)
def rand(n): return Matrix(n,n,lambda a,b:rng.randrange(-2,3))
def red(A):
    def f(x):
        n,d=x.as_numer_denom()
        assert d%2
        return n%2
    return A.applyfunc(f)
def rank(A): return DomainMatrix.from_Matrix(red(A)).convert_to(GF(2)).rank()
def eq(A,B): assert red(A-B).is_zero_matrix
def sm(L): return sum(L[1:],L[0])
def alt(A): return A-A.T
# Symmetric multiplication matrices allow ordinary transpose. T^3+T+1 vanishes mod 2.
T=Matrix([[0,0,1],[0,1,1],[1,1,1]])
eq(T**3+T+eye(3),zeros(3))
sc=[sm([((v>>i)&1)*T**i for i in range(3)]) for v in range(8)]
def dot(L,w):return sm([kron(a,sc[b]) for a,b in zip(L,w)])
def graph(X,Y,Z):
    # edge order 12,23,31
    return Matrix.vstack(eye(X.rows),Y.T.inv(method="DM")*Z,Y.inv(method="DM")*X.T)
def skew(X,Y,Z):
    O=zeros(X.rows)
    return Matrix.vstack(Matrix.hstack(O,X,-Z.T), Matrix.hstack(-X.T,O,Y),
                         Matrix.hstack(Z,-Y.T,O))
def C(X,Y,Z):return alt(X*Y.T.inv(method="DM")*Z)
def raw(k,d):
    labels=[frozenset(s) for j in range(d,-1,-1) for s in combinations(range(k),j)]
    n=len(labels)
    def A(i):
        M=zeros(n)
        for c,s in enumerate(labels):
            if i in s:
                M[c,c]=-3
                M[labels.index(s-{i}),c]=-2
            elif len(s)<d:
                M[labels.index(s|{i}),c]=1
        return M
    return (labels,diag(*[Rational(-1,2)**(d-len(s)) for s in labels]),
            diag(*[2**(d-len(s)) for s in labels]),[A(i) for i in range(k)])
def pivots():
    k,d=4,2
    idx,H,R,L=raw(k,d)
    n=len(idx)
    a=[H]+[H*M for M in L]
    assert all(A==A.T for A in a)
    w=[[4,1,3,2,1],[5,2,1,3,3],[6,3,1,2,2]]
    perfect=[dot(a,t) for t in w]
    HH=kron(H,eye(3))
    for mode in range(1):
        # Arbitrary nonsymmetric errors at all levels, including the empty label.
        err=[dot([4*R*rand(n)*R]+[2*R*rand(n)*R for _ in L],t) for t in w]
        actual=[p+q for p,q in zip(perfect,err)]
        F=skew(*actual)
        K=[]
        for rot in range(3):
            roll=lambda L:L[rot:]+L[:rot]
            p=roll(perfect)
            b=roll(actual)
            g=graph(*p)
            D=red(C(*b)/2)
            eq(D,C(*p)/2+g.T*skew(*roll(err))*g/2)
            assert D.is_symmetric() and not any(D.diagonal())
            vo=graph(*b)
            eq(vo,g)
            assert skew(*b)*vo==Matrix.vstack(C(*b),zeros(2*D.rows,D.rows))
            K.append(D)
            if rot:
                block=(3-rot)*D.rows
                Q=red(vo[block:block+D.rows,:])
                assert rank(Q)==Q.rows
                eq(D,Q.T*K[0]*Q)
        assert len(set(rank(k0) for k0 in K))==1
    print("Exact rational 33x33 slices over an integral lift of F8: 3 pivot graphs and first variations OK")
    # Verify the specialization on S+i,S+j,S for every possible local pair of errors.
    D=diag(1,1,-2)
    X=Matrix([[-3,0,1],[0,0,0],[1,0,0]])
    Z=Matrix([[0,0,0],[0,-3,1],[0,1,0]])
    for b in product(range(2),repeat=8):
        G=diag(Matrix(2,2,b[:4]),0)
        J=diag(Matrix(2,2,b[4:]),0)
        c=red(alt((X+2*G)*D*(Z+2*J).T)/2)
        assert [c[0,1],c[0,2],c[1,2]]==[(1+b[1]+b[6])%2,(b[1]+b[4])%2,(b[6]+b[3])%2]
    print("256/256 arbitrary local bit pairs OK")
    for bits in product(range(2),repeat=6):
        # Two marks, three edges. If all six comparisons hold, each mark is edge-independent.
        if all(bits[e]!=bits[3+f] for e in range(3) for f in range(3) if f!=e):
            assert len(set(bits[:3]))==len(set(bits[3:]))==1
    print("64/64 cross-edge consistency tests OK")
def joint():
    # Degree 2 plays the role of 10. A star acts by 1 on occupied top sites, 0 below.
    k=4
    idx,H,R,L=raw(k,2)
    idx3,H3,R3,L3=raw(k,3)
    keep=[idx3.index(s) for s in idx]
    n=len(idx); N=6; M=4
    P=[diag(*[int(i in t) for t in idx[:N]]) for i in range(k)]
    eps=Matrix(N,M,lambda a,b:int(idx[N+b]<idx[a]))
    W=eps*eps.T
    U=Matrix(N,N,lambda a,b:W[a,b] if a<b else 0)
    eq(U+U.T,W)
    def scaled(i):
        return sm([(L3[i]*L3[j]).extract(keep,keep) for j in range(k) if j!=i])
    ideals=[scaled(i) for i in range(k)]
    SW=[p[:N,:N] for p in ideals]
    for i in range(k):
        assert H*ideals[i]==ideals[i].T*H
        eq(ideals[i][:N,N:N+M],P[i]*eps)
    for mode in range(3):
        pieces=[]
        for e,w in enumerate([[2,4,6,2],[4,6,2,2],[6,2,4,4]]):
            Bs=[]; Es=[]
            for i in range(k):
                Ei=rand(N) if mode else U.T*P[i]+P[i]*U
                G=rand(n)
                G[:N,:N]=2*Ei+9*P[i]-SW[i]
                if not mode:G[:N,:N]+=4*eye(N)
                Bs.append(H*ideals[i]+R*G*R)
                Es.append(Ei)
            b=kron(H+4*R*rand(n)*R,sc[1])+dot(Bs,w)
            ds=kron(eye(N),sc[1])+dot(P,w)
            pieces.append((b,ds,dot(Es,w),dot([p*eps for p in P],w)))
        (X,Dx,Ex,Jx),(Y,Dy,Ey,Jy),(Z,Dz,Ez,Jz)=pieces
        A=Dx*Dy.inv(method="DM"); B=Dz*Dy.inv(method="DM")
        F=Ex*B+A*Ey.T*B+A*Ez+(Jx+A*Jy)*(Jz+B*Jy).T
        K=red(C(X,Y,Z)[:3*N,:3*N]/2)
        eq(K,alt(F))
        if not mode:assert K.is_zero_matrix
    print("Star reduction via full two-step operators, arbitrary errors, and zero-response orientation OK")
def paired():
    k=4
    idx,H,R,L=raw(k,2)
    N=6; M=4; h=2
    I=eye(h); E=Matrix.vstack(I,I); f=Matrix.vstack(zeros(h),I)
    eps=Matrix(N,M,lambda a,b:int(idx[N+b]<idx[a]))
    Vs=[]; As=[]; Bs=[]
    for i,A in enumerate(L):
        D=A[:N,N:N+M]
        a=diag(*[int(i in s) for s in idx[N:N+h]])
        c=diag(*[int(i in s) for s in idx[N+h:N+M]])
        t=a+c
        V=Matrix.hstack(E.T*D.T+t*f.T*eps.T,f.T,zeros(h,1))
        G=D*E*f.T*eps.T+eps*f*E.T*D.T+eps*f*t*f.T*eps.T
        assert G==G.T
        Vs.append(V); As.append(a)
        Bs.append(H*A+2*diag(G,zeros(M+1)))
    w=[[4,1,3,2,1],[5,2,1,3,3],[6,3,1,2,2]]
    HH=kron(H,eye(3))
    values=[dot([H]+Bs,t) for t in w]
    B=[HH.inv(method="DM")*g for g in values]
    V=[dot(Vs,t[1:]) for t in w]
    A=[dot([I]+As,t) for t in w]
    K=red(B[1].T*C(*values)*B[1]/2)
    parts=[]; model=[]
    for i,j,l in [(0,2,1),(1,0,2),(1,2,0)]:
        D=red(HH*(B[i]*B[j]-B[j]*B[i])/2)
        eq(D[:3*N,:3*N],(V[i].T*V[j]+V[j].T*V[i])[:3*N,:3*N])
        eq((V[i]*B[j]+V[j]*B[i])[:,:3*N],(A[i]*V[j]+A[j]*V[i])[:,:3*N])
        parts.append(D*B[l])
        model.append(V[i].T*A[l]*V[j]+V[j].T*A[l]*V[i])
    eq(K,sm(parts))
    eq(K[:3*N,:3*N],sm(model)[:3*N,:3*N])
    assert rank(sm(model))<=3*M
    print("Symmetric pairing: rational Schur = three commutators, leading blocks and rank factorization OK")
def degeneration():
    vectors=list(product([0,1],repeat=2))[1:]
    terms={tuple(a[i]*b[j]*c[k] for i,j,k in product(range(2),repeat=3))
           for a,b,c in product(vectors,repeat=3)}
    W=tuple(int(i+j+k==1) for i,j,k in product(range(2),repeat=3))
    assert W not in terms and not any(tuple(x^y for x,y in zip(t,W)) in terms for t in terms)
    assert sum(W)==3 and len(terms)==27
    print("W tensor: no decomposition among the 27^2 ordered binary pairs")
if __name__=="__main__":
    pivots()
    joint()
    paired()
    degeneration()
