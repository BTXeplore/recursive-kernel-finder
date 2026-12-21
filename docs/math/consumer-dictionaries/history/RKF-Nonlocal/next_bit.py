"""Read the next bit of the same lift. Empty pivot. Small exact instance only."""
from verify_all import Trial,rank,bit,eye,np
def kernel(A):
    A=bit(A)
    n=A.shape[1]
    piv=[]
    for j in range(n):
        r=len(piv)
        if r==len(A):break
        where=np.flatnonzero(A[r:,j])
        if not len(where):continue
        a=where[0]+r
        A[[r,a]]=A[[a,r]]
        mask=np.flatnonzero(A[:,j]);mask=mask[mask!=r]
        A[mask]^=A[r]
        piv.append(j)
    free=[i for i in range(n) if i not in piv]
    K=eye(n)[:,free].copy()
    K[piv]=A[:len(piv),free]
    return K.astype(np.int64)
def check(A):
    R=kernel(A); L=kernel(A.T)
    t=rank(A)
    assert not (A@R%2).any() and not (L.T@A%2).any()
    assert rank(R)==len(A)-t and rank(L)==len(A)-t
    val=L.T@A@R
    assert not (val%2).any()
    u=rank(val//2)
    # Independently eliminate all odd pivots over Z/4.
    Z=A%4
    for j in range(t):
        rows,cols=np.nonzero(Z[j:,j:]%2)
        r,c=rows[0]+j,cols[0]+j
        Z[[j,r]]=Z[[r,j]]
        Z[:,[j,c]]=Z[:,[c,j]]
        Z[j]=Z[j]*Z[j,j]%4
        Z[j+1:]=(Z[j+1:]-Z[j+1:,j,None]*Z[j])%4
    assert not (Z[t:,t:]%2).any() and rank(Z[t:,t:]//2)==u
    return t,u,t+u
if __name__=="__main__":
    trial=Trial(6,4)
    B,h=trial.exhaustive()

    def lin(labels):
        return sum((B[i] for i in labels),np.zeros_like(B[0]))
    print("single-lift observation; lower scaled model n=57 M=20; columns t u t+u")
    for p,q in [([1],[2]),([1],[6]),([3],[12]),([1,3,5,9,17,33],[2]),([7],[25]),([31],[47]),([1,3,7,15,31,63],[2,6,14,30,62])]:
        X=lin(p);Y=lin(q)
        num=h[:,None]*(X@Y-Y@X)
        assert not (num%32).any()
        A=num//32
        fixed=[]
        for u,v in [(0,0),(0,1),(1,0),(1,1)]:
            N=kernel(np.vstack([A,X.astype(np.int64)+u*eye(len(X)),Y.astype(np.int64)+v*eye(len(Y))]))
            T=N.T@A@N
            assert not (T%2).any()
            fixed.append(rank(T//2))
        if p==[7] and q==[25]:
            assert check(A)==(14,38,52) and fixed==[38,0,0,0]
            N=kernel(np.vstack([A,X,Y]))
            rr=np.random.default_rng(17)
            for _ in range(10):
                F,G,L=rr.integers(-3,4,(3,len(A),len(A)),dtype=np.int64)
                # (H+4L)^-1 through mod 8. H^-1 is integral.
                delta=F@Y+X.T@G-X.T@L@Y-G@X-Y.T@F+Y.T@L@X
                nextA=A+2*delta
                assert check(nextA)[2]>=52
                assert not ((N.T@(nextA-A)@N)%4).any()
            print("PASS: 10 independent nonsymmetric updates; common kernel dimension",N.shape[1])
        print(p,q,*check(A),"invariant subblocks",fixed)
