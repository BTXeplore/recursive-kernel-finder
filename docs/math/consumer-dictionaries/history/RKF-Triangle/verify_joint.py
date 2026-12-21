"""Exact checks. The asymptotic claim is proved in joint.md, not by sampling."""
from itertools import combinations, permutations
from math import factorial as fac, comb
from collections import Counter
import sympy as s

def kernel(A):
    return s.Matrix.hstack(*A.nullspace()) if A.nullspace() else s.zeros(A.cols,0)

def check_general(X,Y,Z,a,b,c,name):
    # a,b,c are r x (#labels). Slot j across all labels is a row.
    t,r=X.shape
    assert all(any(q[j,h] for q in (a,b,c) for h in range(q.cols)) for j in range(r))
    def compute(u):
        A,B,C=[s.diag(*(q*u)) for q in (a,b,c)]
        H=X*C*Y.T
        assert H==H.T==X*B*Z.T==Y*A*Z.T
        E=s.Matrix.vstack(C*Y.T-B*Z.T,A*Z.T-C*X.T,B*X.T-A*Y.T)
        assert s.diag(X,Y,Z)*E==s.zeros(3*t,t)
        return H,E,A.row_join(B).row_join(C)
    H,E,L=compute(s.Matrix([1,2]))
    assert H.det() and all(any(L.row(j)) for j in range(r))
    d=r-t
    K=s.diag(kernel(X),kernel(Y),kernel(Z))
    W=kernel(E)
    w=E.rank()
    assert (L*K).rank()==d+w and w<=d
    V=compute(s.Matrix([3,7]))[1]
    assert L*V*W==s.zeros(r,W.cols)
    joint=s.Matrix.vstack(*(compute(s.eye(2)[:,i])[1] for i in range(2)))
    assert (joint*W).rank()==(V*W).rank()
    assert joint.rank()==w+(V*W).rank()<=2*d
    print(name,"t, r, rank(E), rank(Phi), joint, cap:",t,r,w,(L*K).rank(),joint.rank(),2*d)
    return joint.rank()

def atoms():
    p=s.Matrix([1,-1,0])
    n=s.Matrix([1,1,-2])
    v=s.ones(3,1)
    X=v.row_join(p).T
    Z=v.row_join(p+n).T
    a=v.row_join(p)
    c=v.row_join(p+n)
    L=(X,X,Z,a,a,c)
    assert check_general(*L,"nonzero base")==2
    X=s.Matrix([[1,0,0],[0,1,0]])
    Y=s.Matrix([[1,0,1],[0,1,0]])
    Z=s.Matrix([[1,0,0],[0,1,1]])
    base=s.Matrix([[1,0],[1,0],[0,0]])
    b=base.copy()
    b[2,0]=1
    c=b.copy()
    c[2,1]=1
    R=(X,Y,Z,base,b,c)
    assert check_general(*R,"zero label family")==2
    # Last slot has all three original base weights zero.
    b=base.copy()
    b[2,1]=1
    T=(X,Y,Z,base,b,base)
    assert check_general(*T,"zero base triple")==1
    big=[s.diag(L[i],R[i],T[i]) if i<3 else s.Matrix.vstack(L[i],R[i],T[i]) for i in range(6)]
    assert check_general(*big,"mixed direct sum")==5

def shadows():
    points=range(7)
    pairs=list(combinations(points,2))
    triples=list(combinations(points,3))
    H=s.Matrix([[int(j in e) for j in points] for e in pairs])
    cycle=[e for e in pairs if e[1]-e[0] in (1,6)]
    assert abs(H.extract([pairs.index(e) for e in cycle],points).det())==2
    piv=[pairs[i] for i in H.T.rref()[1]]
    def upper(L):
        return sum(any(set(e)<=set(t) for e in L) for t in triples)
    blocks=[]
    for i in points:
        B=s.Matrix([[int(i in t and tuple(x for x in t if x!=i)==e) for e in pairs] for t in triples])
        blocks.append(B*H)
    actual=s.Matrix.hstack(*blocks).rank()
    assert (upper(cycle),upper(piv),actual)==(28,19,21)
    print("seven-cycle: arbitrary minor shadow, lex shadow, actual:",upper(cycle),upper(piv),actual)

def max_uncovered(k,h):
    M=comb(k,9)
    B=fac(9)*(M-h)
    root,exact=s.integer_nthroot(B**10,9)
    q=root//fac(10)
    assert (fac(10)*q)**9<=B**10<(fac(10)*(q+1))**9
    return int(q)

def bounds():
    for k in (50,100,128,256,512,1000,10000,10**6):
        N,M=comb(k,10),comb(k,9)
        n=sum(comb(k,j) for j in range(11))
        # Common even coordinate space: no absent positions other than parity.
        h=M//2
        q=max_uncovered(k,h)
        cover=max((h*(k-9)+9)//10,N-q)
        bound=N-M+max(0,(cover-M+1)//2)
        print("k=%d exact r lower %d, r lower/N %.8f, vs n+M %+d"%(k,bound,bound/N,bound-n-M))
        if k>=256: assert bound>n+M
    for k in range(11,25):
        # Proper subset of the common upper class may be unmatched.
        odds=sum(comb(k//2,j)*comb(k-k//2,9-j) for j in (1,3,5,7,9))
        assert abs(2*odds-comb(k,9))<=(0 if k%2==0 else comb(k//2,4))

# Rows of a joint kernel system are signed unary/binary equations.
# Eliminate using exact integer Gaussian pivots; no tolerance or random test.
def rowrank(rows):
    basis={}
    for r in rows:
        v=list(r)
        for i in range(len(v)):
            if v[i]:
                if i not in basis:
                    basis[i]=v
                    break
                p=basis[i]
                v=[p[i]*a-v[i]*b for a,b in zip(v,p)]
    return len(basis)

def settings(m):
    half=m//2
    for lower in combinations(range(m),half):
        rest=tuple(j for j in range(m) if j not in lower)
        for upper in permutations(rest):
            for sig in (1,-1):
                sides=[]
                for sign in (sig,-sig):
                    R=[[0]*m for _ in range(m)]
                    for d,u in zip(lower,upper):
                        R[d][d]=1
                        R[d][u]=sign
                    sides.append(R)
                yield sides

def joint_tests(m):
    all_edges=list(settings(m))
    A=all_edges[0]
    def diff(U,V):
        return [tuple(x-y for x,y in zip(p,q)) for p,q in zip(U,V)]
    results=Counter()
    for B in all_edges:
        r0=diff(A[0],B[0])
        for C in all_edges:
            h=rowrank(r0+diff(A[1],C[0])+diff(B[1],C[1]))
            assert 2*h>=m
            results[h]+=1
    print("matching dimension",m,"histogram",sorted(results.items()))

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    atoms()
    shadows()
    for m in [2,4,6]: joint_tests(m)
    bounds()
    print("PASS")
