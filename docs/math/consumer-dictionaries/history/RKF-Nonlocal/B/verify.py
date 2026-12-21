"""Exact rational checks. This script only uses SymPy and the standard library."""
from random import Random
from itertools import combinations
from sympy import Matrix,eye,zeros,diag,Rational
from sympy.polys.matrices import DomainMatrix
from sympy import GF,kronecker_product as kron
rng=Random(44517)

def red(A):
    def f(x):
        p,q=x.as_numer_denom()
        assert q%2
        return int(p%2)
    return A.applyfunc(f)

def eq(A,B):
    assert red(A-B).is_zero_matrix

def rank(A):
    return DomainMatrix.from_Matrix(red(A)).convert_to(GF(2)).rank()

def verify(k,d,all_pairs):
    layers={j:list(map(frozenset,combinations(range(k),j))) for j in range(d+2)}
    layers[-1]=[]
    top=layers[d]; up=layers[d-1]; low=layers[d-2]
    allS=sum((layers[i] for i in range(d,-1,-1)),[])
    idx=allS+layers[d+1]
    N,M,n=len(top),len(up),len(allS)
    m=M//2
    assert M==2*m
    perms=list(range(M))
    rng.shuffle(perms)
    l,r=[eye(M)[:,a] for a in (perms[:m],perms[m:])]
    E=l+r
    f=r
    H=E.T
    v=f.T
    A=E*v
    eps=Matrix(N,M,lambda i,j:int(up[j]<top[i]))
    em=Matrix(M,len(low),lambda i,j:int(low[j]<up[i]))
    W=diag(*[Rational(-1,2)**(d-len(S)) for S in allS])
    pos={S:i for i,S in enumerate(idx)}
    def unit(i):
        U=zeros(len(idx))
        for c,S in enumerate(idx):
            if i in S:
                U[c,c]=-3
                U[pos[S-{i}],c]=-2
            elif len(S)<=d:U[pos[S|{i}],c]=1
        return U
    L=[unit(i) for i in range(k)]
    def term(I):
        a,b=I if len(I)==2 else (list(I)[0],None)
        raw=(L[a] if b is None else L[a]*L[b])[:n,:n]
        assert W*raw==raw.T*W
        P=diag(*[int(I<=s) for s in up])
        Q=diag(*[int(I<=s) for s in top])
        N0=diag(*[int(len(I-s)==1)-len(I)*int(I<=s) for s in up])
        T=zeros(M)
        if len(I)==2:
            for j,s in enumerate(up):
                if len(I-s)==1:T[up.index(s^I),j]=1
        D=Q*eps-eps*P
        R=raw[N:N+M,N+M:N+M+len(low)]
        J=raw[:N,N+M:N+M+len(low)]
        Jm=raw[N:N+M,N+M+len(low):]
        ax=l.T*P*l
        t=ax+v*P*f
        nu=v*N0*f
        G=D*A*eps.T+eps*A.T*D.T+eps*f*t*v*eps.T
        F=eps*f*H*T
        X=raw.copy()
        X[:N,:N]=(-3)**len(I)*Q+2*G
        X[:N,N:N+M]=raw[:N,N:N+M]+2*F
        X[N:N+M,:N]=-2*X[:N,N:N+M].T
        assert X.T*W==W*X
        eq(W*(X-raw),zeros(n))
        V=Matrix.hstack(H*D.T+t*v*eps.T,nu*v+H*T,zeros(m,n-N-M))
        return [X,V,ax,D,R,J,Jm,T,t]
    data=[term(frozenset(I)) for sz in [1,2] for I in combinations(range(k),sz)]
    def mix():
        coeff=[rng.randrange(-2,3) for u in data]
        def lin(slot):
            return sum((c*rec[slot] for c,rec in zip(coeff,data)),zeros(*data[0][slot].shape))
        vals=[lin(j) for j in range(len(data[0]))]
        vals[0]+=eye(n)
        vals[2]+=eye(m)
        return vals
    def res(x,y):
        X,V,a,D,R,J,Jm,T,t=x
        Y,U,b,Q,S,K,Km,Z,u=y
        TU=(D*E+eps*f*t)*v*S*em.T+(eps*f*H*R+J)*S.T
        UU=em*R.T*f*H*Z+T*E*v*S*em.T+Jm*Km.T
        C=H*R*S.T+t*v*S*em.T
        return TU,UU,C
    def kernel_mod2(B):
        B=red(B)
        s=0; piv=[]
        for c in range(B.cols):
            t=next((p for p in range(s,B.rows) if B[p,c]),None)
            if t is None: continue
            B.row_swap(s,t)
            for j in range(B.rows):
                if j!=s and B[j,c]: B[j,:]=red(B[j,:]+B[s,:])
            piv.append(c);s+=1
        free=[p for p in range(B.cols) if p not in piv]
        K=zeros(B.cols,len(free))
        for i,c in enumerate(free):
            K[c,i]=1
            for j,b in enumerate(piv): K[b,i]=B[j,c]
        return K
    ker=kernel_mod2(em.T)
    eq(em.T*ker,zeros(em.cols,ker.cols))
    P=diag(eye(N),ker)
    def factor(x,y):
        X,V,a,D,R,J,Jm,T,t=x
        Y,U,b,Q,S,K,Km,Z,u=y
        C=eps*f*H*R+J
        return V[:,:N+M].T*U[:,:N+M]+Matrix.vstack(
                Matrix.hstack(zeros(N),C*S.T),
                Matrix.hstack(R*(eps*f*H*S+K).T,Jm*Km.T))
    def pair(x,y):
        X,V,a=x[:3]; Y,U,b=y[:3]
        d0=red(W*(X*Y-Y*X)/2)
        e=d0-(V.T*U+U.T*V)
        j=V*Y+U*X+a*U+b*V
        TU,UU,C=[p+q for p,q in zip(res(x,y),res(y,x))]
        eq(e[:N,:N],zeros(N))
        eq(e[:N,N:N+M],TU)
        eq(e[N:N+M,N:N+M],UU)
        eq(j[:,:N],zeros(m,N))
        eq(j[:,N:N+M],C)
        eq(P.T*(d0[:N+M,:N+M]-factor(x,y)-factor(y,x))*P,zeros(P.cols))
        return d0
    if all_pairs:
        for x,y in combinations(data,2):pair(x,y)
        print('all label pairs',len(data)*(len(data)-1)//2,'OK')
    for i in range(3):
        x,y,z=[mix() for _ in range(3)]
        D=pair(x,z); F=pair(y,x); J=pair(y,z)
        X,V,a=x[:3]; Y,U,b=y[:3]; Z,R,c=z[:3]
        tri=red(D*Y+F*Z+J*X)
        core=red(V.T*b*R+R.T*b*V+U.T*c*V+V.T*c*U+U.T*a*R+R.T*a*U)
        assert rank(core)<=M
        eq(tri[:N,:N],core[:N,:N])
        if d<=3:
            T2=Matrix([[0,1],[1,1]])
            Y=kron(eye(n),eye(2))+kron(Y-eye(n),T2)
            Q=kron(W*X,eye(2))*Y.inv(method='DM')*kron(Z,eye(2))
            lifted=kron(D,eye(2))+kron(tri-D,T2)
            eq(Y.T*(Q-Q.T)*Y/2,lifted)
        if d<=3:
            # Diagonal odd error on ten-sets inside a small chosen set.
            sel=set(range(d+1))
            O=diag(*[int(len(s)==d and s<=sel) for s in allS])
            X0=x[0]; Y0=y[0]; Z0=z[0]
            T2=Matrix([[0,1],[1,1]])
            def sch(L,B,R):
                Y4=kron(eye(n),eye(2))+kron(B-eye(n),T2)
                Q=kron(W*L,eye(2))*Y4.inv(method='DM')*kron(R,eye(2))
                C=Q-Q.T
                red(C)
                return C
            def split(A):return (eye(n)-O)*A*(eye(n)-O)+O*diag(*A.diagonal())
            assert sch(split(X0+O),split(Y0+O),split(Z0+O))==sch(split(X0),split(Y0),split(Z0))
            Codd=sch(X0+O,Y0+O,Z0+O)
            Ceven=sch(X0,Y0,Z0)
            red(Ceven/2)
            print('odd rank mod 2, even rank after division',rank(Codd),rank(Ceven/2))
        print('k,top,n,mixed,full/core/remainder',k,d,n,i,rank(tri),rank(core),rank(tri-core))
if __name__=='__main__':
    verify(4,2,True)
    verify(5,3,False)
    verify(6,4,False)
