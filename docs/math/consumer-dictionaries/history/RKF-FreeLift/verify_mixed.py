"""Check the mixed Schur identity and simultaneous elimination of an arbitrary common term."""
from itertools import combinations, product
from sympy import Matrix, diag, zeros, eye
from verify_pencil import red, eq, rank, rand, raw, sm, C, alt, rng

def mixed():
    k=6
    idx,H,R,L=raw(k,2)
    idx3,_,_,L3=raw(k,3)
    keep=[idx3.index(s) for s in idx]
    N=15
    n=len(idx)
    eps=Matrix(N,k,lambda a,b:int(idx[N+b]<idx[a]))
    P=[diag(*[int(i in t) for t in idx[:N]]) for i in range(k)]
    P9=[diag(*[int(i in t) for t in idx[N:N+k]]) for i in range(k)]
    W=eps*eps.T
    U=Matrix(N,N,lambda a,b:W[a,b] if a<b else 0)
    A=Matrix.vstack(eye(3),eye(3))*Matrix.hstack(zeros(3),eye(3))
    ideals=[sm([(L3[i]*L3[j]).extract(keep,keep) for j in range(k) if j!=i]) for i in range(k)]
    marks=range(3)
    for mode in range(2):
        delta=[]; read=[]
        for i in range(k):
            Li=L[i][:N,N:N+k]
            Ti=diag(*[(P9[i][a,a]+P9[i][a+3,a+3])%2 for a in range(3)])
            Ci=diag(zeros(3),Ti)
            G=Li*A*eps.T+eps*A.T*Li.T+eps*Ci*eps.T
            E=U.T*P[i]+P[i]*U
            if mode: G=rand(N); E=rand(N)
            star=rand(n)
            star[:N,:N]=9*P[i]-ideals[i][:N,:N]+2*E+4*rand(N)
            single=rand(n)
            single[:N,:N]=G+2*rand(N)
            delta.append(H*(ideals[i]-L[i])+R*(star-2*single)*R)
            read.append(E+G)
        for j in marks:
            others=[a for a in marks if a!=j]
            X=sm([delta[a] for a in others])
            Y=H+4*R*rand(n)*R
            Z=H*L[j]+2*R*rand(n)*R
            K=red(C(X,Y,Z)[:N,:N]/2)
            D=sm([read[a] for a in others])
            J=sm([eps*P9[a] for a in others])
            eq(K,alt(D*P[j]+J*L[j][:N,N:N+k].T))
            row=lambda a:[idx.index(frozenset({a,u})) for u in range(3,k)]
            ix=sum([row(a) for a in others],[])
            assert K.extract(ix,ix).is_zero_matrix
            eq(K.extract(ix,row(j)),D.extract(ix,row(j)))
            assert rank(K)>=2*rank(K.extract(ix,row(j)))
    print("Six exact mixed Schur tests OK (paired + oriented lift and arbitrary nonsymmetric perturbations)")

def tournaments():
    total=0
    for t in range(3,7):
        pairs=list(combinations(range(t),2))
        for mask in range(1<<len(pairs)):
            wins=[0]*t
            for u,(i,j) in enumerate(pairs):
                wins[i if mask>>u&1 else j]+=1
            assert sum(0<w<t-1 for w in wins)>=t-2
            total+=1
    # Check every binary 2x2 common matrix and all pairs of 3-point tournaments.
    for b in product([0,1],repeat=6):
        choices=[zeros(3) for _ in range(2)]
        for t,U in enumerate(choices):
            for u,(i,j) in enumerate(combinations(range(3),2)):
                U[i,j]=b[3*t+u]; U[j,i]=1-U[i,j]
        for coeff in product([0,1],repeat=4):
            A=Matrix(2,2,coeff)
            counts=[]
            for j in range(3):
                stack=Matrix.vstack(*[A+diag(*[U[i,j] for U in choices]) for i in range(3) if i!=j])
                counts.append(rank(stack))
            assert sum(counts)>=2
    print("Tournament bound OK:",total,"orientations, 1024 simultaneous two-background cases")
if __name__=="__main__":
    mixed()
    tournaments()
