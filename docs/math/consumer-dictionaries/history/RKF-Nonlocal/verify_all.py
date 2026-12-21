"""Exact binary and integer tests for all-labels.md. Python 3.10+, NumPy."""
from math import comb
from itertools import combinations
import numpy as np
rng=np.random.default_rng(914)
def bit(a):return a.astype(np.uint8)&1
def zero(a):return np.zeros(a,dtype=np.uint8)
def eye(n):return np.eye(n,dtype=np.uint8)
def coin(*s):return rng.integers(0,2,s,dtype=np.uint8)
def alt(a):return bit(a+a.T)
def check(a,b):assert not np.any((a.astype(np.int64)-b.astype(np.int64))&1)
def rank(x):
    piv={}
    for row in np.packbits(bit(x),axis=1):
        v=int.from_bytes(row.tobytes(),"little")
        while v:
            h=v.bit_length()
            if h not in piv:
                piv[h]=v;break
            v^=piv[h]
    return len(piv)
def incl(x,y):return np.array([[int((s&t)==t) for t in y] for s in x],dtype=np.uint8)
def subsets(k,d):return [s for s in range(1<<k) if s.bit_count()==d]
def off(A):return A-np.diag(np.diag(A))

class Trial:
    def __init__(self,k,d):
        self.k=k;self.d=d
        T,U,W=[subsets(k,b) for b in (d,d-1,d+1)]
        self.T=T; self.U=U; self.O=W
        J=T+U; self.J=J
        N,M,j=len(T),len(U),len(J); self.j=j; self.N=N
        m=M//2
        assert k%2==0 and d%2==0 and len(U)==2*m
        self.m=m
        ep=incl(T,U)
        self.ep=ep
        self.W=incl(W,J)
        self.Z=incl(J,J)
        block=eye(M)[:,rng.permutation(M)]
        g,f=block[:,:m],block[:,m:]
        E=g+f
        self.g=np.vstack([zero((N,m)),g])
        self.P=bit(np.vstack([ep@E,zero((M,m))]))
        self.R=zero((j,j))
        self.R[:N,:N]=bit(ep@E@f.T@ep.T)
        self.R[N:,:N]=ep.T
        self.WG=bit(self.W.T@self.W)
        low=comb(k,d-2)
        assert rank(off(self.WG+self.R+self.R.T+self.P@self.P.T))<=3*low
        assert not np.any(self.W[:,:N]@ep%2)
        self.I=list(range(1<<k))
        self.eval=incl(J+W,self.I)
        self.gamma=zero((1<<k,m))
        self.gamma[J]=bit(self.Z.T@self.P)
        self.gamma[subsets(k,1)]=1
        # Construct every entry of Delta on J^3 by symmetry, in the Z basis.
        cube=zero((j,j,j))
        for i in range(j):
            ii=self.W[:,i]
            L=bit((self.W.T*ii)@self.W)
            L[i,:]^=self.R[i,:]
            L[:,i]^=self.R[i,:]
            if i>=N:
                q=self.g[i,:]
                if q.any():
                    v=self.P[:,q.argmax()]
                    L^=v[:,None]*v
            for t in np.nonzero(self.P[i,:])[0]:
                v=self.g[:,t].argmax()
                L[v,:]^=self.P[:,t]; L[:,v]^=self.P[:,t]
            cube[i]=bit(L)
        for t in range(j):cube[:,t,t]=cube[t,t,:].copy()
        assert np.array_equal(cube,cube.swapaxes(1,2))
        assert np.array_equal(cube,cube.swapaxes(0,2))
        self.cube=cube
        print("PASS k,d",k,d,"J",j,"all ordered J^3 entries",cube.size)
    def raw(self,x):
        j,N,Z=self.j,self.N,self.Z
        coords=bit(self.eval@x)
        b,r=coords[:j],coords[j:]
        a=bit(self.g.T@b); gamma=bit(self.gamma.T@x)
        base=bit((self.W.T*r)@self.W)
        target=bit(base+alt(b[:,None]*self.R)+(self.P*a)@self.P.T+
                       alt((self.P*gamma)@self.g.T))
        U=bit(b[:,None]*self.P+self.P*a+self.g*gamma)
        return target,base,b,a,U
    def adjusted(self,x):
        # Apply each congruence restriction in the original subset basis.
        j,N,Z=self.j,self.N,self.Z
        out=zero((j,j))
        for a in (1,2,3):
            w=x.copy()
            for u in self.I:
                if not ((u.bit_count()==a if a<3 else u.bit_count()>=3) and u not in self.J):
                    w[u]=0
            if not w.any():continue
            t=self.raw(w)[0]
            A=bit(Z.T@t@Z)
            if a==1:A[N:,:]=0; A[:,N:]=0
            if a==2:A[N:,N:]=0
            out^=bit(Z.T@A@Z)
        c=bit(Z@x[self.J])
        if c.any():out^=bit(np.bitwise_xor.reduce(self.cube[c==1],axis=0))
        return out
    def proof(self):
        j,N,Z=self.j,self.N,self.Z
        src=[]; losses=[]
        for _ in range(3):
            x=coin(1<<self.k)
            tar,base,b,a,U=self.raw(x)
            dx=self.adjusted(x)
            extra=bit(dx+tar)
            # Remove known harmless diagonals, not arbitrary error diagonals.
            w=zero(len(x));w[0]=x[0]; w[self.J]=x[self.J]
            c=bit(Z@x[self.J])
            dd=bit(self.raw(w)[0]+x[0]*self.raw(np.eye(1,len(x),dtype=np.uint8)[0])[0])
            if c.any():dd^=bit(np.bitwise_xor.reduce(self.cube[c==1],axis=0))
            assert not np.any(off(dd))
            extra^=dd
            if x[0]:extra[N:,N:]^=(comb(self.k-self.d+1,2)+comb(self.d-1,2))%2*eye(j-N)
            sig=sum(int(x[i]) for i in subsets(self.k,1))%2
            tau=sum(int(x[i]) for i in subsets(self.k,2))%2
            w=zero(len(x)); w[subsets(self.k,1)]=x[subsets(self.k,1)]; w[subsets(self.k,2)]=x[subsets(self.k,2)]
            p=bit(self.eval[N:j]@w)
            c0=(comb(self.k-self.d+1,2)+comb(self.d-1,2))%2
            rate=zero(j-N)
            for a0 in subsets(self.k,2):
                if w[a0]:rate^=np.array([(s&a0).bit_count()%2 for s in self.U],dtype=np.uint8)
            extra[N:,N:]^=np.diag((c0*p)^(sig^tau)^rate)
            losses.append(rank(extra))
            assert losses[-1]<=25*comb(self.k,self.d-2)
            src.append((b,a,U,bit(base+dx),extra))
        acc=zero((j,j)); core=acc.copy(); rest=acc.copy()
        rem=bit(self.WG+alt(self.R)+self.P@self.P.T)
        for i,p,t in [(0,1,2),(1,2,0),(2,0,1)]:
            b,a,U,Q,E=src[i]; f,c,V,F,G=src[p]; d,at,H,_,_=src[t]
            actual=alt(b[:,None]*self.WG*f+b[:,None]*F+f[:,None]*Q)
            main=alt(U@V.T)
            err=alt(b[:,None]*rem*f+b[:,None]*G+f[:,None]*E)
            check(actual,main+err)
            check(actual[:N,:N],main[:N,:N])
            check(b[:,None]*V+f[:,None]*U,U*c+V*a)
            acc^=actual*d
            core^=alt((U*at)@V.T)
            rest^=err*d
        check(acc,core+rest)
        check(acc[:N,:N],core[:N,:N])
        assert rank(core)<=2*self.m
        print("PASS dense all-label reduction: labels",len(x),"core rank",rank(core),"error ranks",losses,"combined residual",rank(rest))
    def exhaustive(self):
        k,d,j=self.k,self.d,self.j
        assert k<=7
        I=self.I
        V=self.J+[u for u in I if u.bit_count()<=d-2]
        n=len(V)
        pos={s:i for i,s in enumerate(V)}
        full=len(I)
        tensor=zero((full,full,full))
        corrections=[]
        for a in I:
            e=zero(full);e[a]=1
            delta=self.adjusted(e)
            corrections.append(delta)
            raw=bit(self.Z.T@delta@self.Z)
            tensor[a][np.ix_(self.J,self.J)]=raw
        for u in I:
            if u in self.J:continue
            r=tensor[u][np.ix_(self.J,self.J)]
            tensor[:,u,:][np.ix_(self.J,self.J)]=r
            tensor[:,:,u][np.ix_(self.J,self.J)]=r
        assert np.array_equal(tensor,tensor.swapaxes(0,1)) and np.array_equal(tensor,tensor.swapaxes(0,2))
        sizes=np.array([s.bit_count() for s in I])
        s,t,u=tensor.nonzero()
        assert np.all(sizes[s]+sizes[t]+sizes[u]>=2*d+1)
        assert not tensor[0].any()
        print("PASS all symmetric entries",tensor.size,"support",len(s),"modulus 2^"+str(3*d+2))
        # Independent local target product computed before row/column truncation.
        eig=incl(V,I)
        B=[]; data=[]
        hdiag=np.array([(-1)**(d-u.bit_count())*(1<<u.bit_count()) for u in V],dtype=np.int64)
        invh=np.array([(-2)**(d-u.bit_count()) for u in V],dtype=np.int64)
        for a in I:
            X=np.zeros((n,n),dtype=np.int64)
            for col,t in enumerate(V):
                keep=t&a
                v=keep
                while True:
                    r=(a^t)|v
                    if r in pos:X[pos[r],col]=(-2)**(keep.bit_count()-v.bit_count())*(-3)**v.bit_count()
                    if v==0:break
                    v=(v-1)&keep
            X+=2*invh[:,None]*tensor[a][np.ix_(V,V)]
            gram=hdiag[:,None]*X
            assert np.array_equal(gram,gram.T)
            B.append(X)
            e=zero(full); e[a]=1
            _,base,b,_,_=self.raw(e)
            check(self.Z@bit(X[:j,:j])@self.Z,np.diag(eig[:j,a]))
            data.append((b,bit(base+corrections[a])))
        cnt=0
        for i,l in combinations(I,2):
            pair=hdiag[:,None]*(B[i]@B[l]-B[l]@B[i])
            assert not np.any(pair%(2<<d))
            gram=bit(pair//(2<<d))[:j,:j]
            b,Q=data[i]; f,G=data[l]
            target=alt(b[:,None]*self.WG*f+b[:,None]*G+f[:,None]*Q)
            check(self.Z.T@gram@self.Z,target)
            cnt+=1
        print("PASS literal all-layer integer commutators",cnt,"distinct pairs incl. labels above cutoff")
        # Odd instance by deleting one point. No inverse/saturation shortcut.
        keep=[i for i,t in enumerate(V) if t<(1<<(k-1))]
        sel=np.ix_(keep,keep)
        for a in range(8):
            x,y=[sum((X for X,z in zip(B[:full//2],coin(full//2)) if z),np.zeros((n,n),dtype=np.int64)) for _ in range(2)]
            diff=(x@y-y@x)[sel]-(x[sel]@y[sel]-y[sel]@x[sel])
            assert not np.any((hdiag[keep,None]*diff)%(4<<d))
        print("PASS odd restriction 8 dense trials")
        return B,hdiag
if __name__=="__main__":
    trial=Trial(6,4)
    trial.proof()
    trial.exhaustive()
    Trial(12,10).proof()
