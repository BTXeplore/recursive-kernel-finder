"""Exact modular checks for README. Python 3 with numpy. No external source files."""
from itertools import combinations
from math import comb
import numpy as np

def layer(k,r):
    return [sum(1<<i for i in a) for a in combinations(range(k),r)]
def evals(B,S):
    return np.array([[(-1)**s.bit_count() << (s & ~b).bit_count()
                       for s in S] for b in B], dtype=np.int64)
def incidence(B,S):
    return np.array([[int(s&b==s) for s in S] for b in B],dtype=np.int64)
def mat(a): return np.eye(a,dtype=np.int64)

def check_cube(k,d):
    T,U,O=(layer(k,r) for r in (d,d-1,d+1))
    J=T+U
    n,m,j=len(T),len(U)//2,len(J)
    ep=incidence(T,U)
    Z=incidence(J,J)
    g,f=np.split(mat(2*m)[:,np.random.default_rng(914).permutation(2*m)],2,axis=1)
    E=g+f
    R=ep@E@f.T@ep.T
    P=ep@E
    rt=np.zeros((j,j),dtype=np.int64)
    rt[:n,:n],rt[n:,:n]=R,ep.T
    p=np.vstack([P,np.zeros((2*m,m),dtype=np.int64)])
    gg=np.vstack([np.zeros((n,m),dtype=np.int64),g])
    X=evals(T,J)@Z%8
    Y=evals(U,J)@Z%8
    V=evals(O,J)@Z%8
    D=(mat(n)+2*R)@X%8
    G=(Y-12*ep.T@X)%8
    W=P.T@X%8
    H=g.T@G%8
    wt=1+2*R.diagonal()
    eta=-1+4*comb(k-d+1,2)
    assert np.array_equal(V%2,incidence(O,J))
    # Multiply the difference by two. Work mod 8 with exact integers.
    # For large J, take representative slices but check every entry of each.
    slices=list(range(j)) if j<150 else sorted(set([0,1,n-1,n,n+1,j-1]+
              np.random.default_rng(914).integers(0,j,14).tolist()))
    def square(L,v): return (L.T*v)@L
    for a in slices:
        L=square(V,V[:,a])
        L[a,:]+=rt[a,:]
        L[:,a]+=rt[a,:]
        L+=(p*gg[a,:])@p.T+(gg*p[a,:])@p.T+(p*p[a,:])@gg.T
        L[np.diag_indices(j)]+=rt[:,a]
        L[a,a]=0
        cube=2*square(D,wt*D[:,a])+eta*square(G,G[:,a])
        cube+=4*eta*(square(W,H[:,a])+(H.T*W[:,a])@W+(W.T*W[:,a])@H)
        target=2*square(X,X[:,a])-square(Y,Y[:,a])-4*square(V,V[:,a])
        assert not ((cube-target-4*L)%8).any(),(k,d,a)
    print("PASS cube k,d",k,d,"exact entries",len(slices)*j*j)

def check_extra():
    # Test the identities after deleting fixed ends in (8) and the TU block.
    g=np.array([[1],[0]],dtype=np.int64)
    E=np.ones((2,1),dtype=np.int64)
    A=E@(1-g).T
    I=mat(2)
    for c in range(-18,34,2):
        q=1-2*c
        F=I+2*c*A
        for u0 in range(-15,18,4):
            assert u0%4==1
            hits=[]
            for b in (1,3):
                v=1-4*b*c
                z=-2-4*b*q
                TU=q*(F.T@F-2*c*u0*E@E.T)-(z*v*u0//2)*I
                assert not ((TU-(1+(1+2*b*q)*u0)*I)%8).any()
                if not (TU%8).any(): hits.append(b)
                empty=2*c*(F.T@F)-v*v*u0*I-4*c*c*u0*E@E.T
                assert not ((empty-(2*c-v*v*u0-4*c*c)*I)%32).any()
                for l,r in ((0,0),(0,1),(1,0),(1,1)):
                    K=(1-2*c)*I+(c-2)*np.diag([l,r])
                    off=F.T@K@F-2*c*c*(l-2)*E@E.T-2*c*v*(g@E.T+E@g.T)
                    assert not ((off-K)%8).any()
            assert len(hits)==1
            if u0%8==(1+2*c)%8:
                assert (hits[0]+1+c)%4==0
        b=(-1-c)%4
        v=1-4*b*c
        u0=1-2*(-5*c+2*c*c)
        assert (2*c-v*v*u0-4*c*c+1)%32==0
        for p in (0,1):
            e=2*c-2+(4-c)*p
            assert (2*(1-2*c+(c-2)*p)-v*v*(-2+p-2*e)-3*p)%16==0
    print("PASS empty UU mod 16, singleton UU mod 8, empty TU mod 8")
if __name__=='__main__':
    check_extra()
    for k,d in ((6,4),(8,4),(12,10)):
        check_cube(k,d)
