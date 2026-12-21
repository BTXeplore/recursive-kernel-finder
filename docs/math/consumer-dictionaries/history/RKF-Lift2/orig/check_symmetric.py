"""Verify the symmetric two-layer pencil at the original 32-bit precision.
All main check operations on the scaled slices use uint8 with exact reduction
mod 256.  We compute twice the rational result to absorb a factor of 1/2.
"""
import numpy as np
from itertools import combinations
from math import comb

def subsets(k,r):
    return np.array([sum(1<<j for j in I) for I in combinations(range(k),r)],
                    dtype=np.int64)

def val(x):
    return np.uint8(int(x)%256)

def inc(a,b):
    return ((a & b)==b).astype(np.uint8)

def run(k,limit=None):
    rng=np.random.default_rng(931+k)
    t=subsets(k,10)
    u=rng.permutation(subsets(k,9))
    v=subsets(k,8)
    N,M,H=map(len,(t,u,v))
    b=M//2
    a=M-b
    ep=inc(t[:,None],u)
    F=inc(u[:,None],v)
    R=F@F.T
    gamma=(-2*pow(9,-1,256))%256
    q=val(gamma)
    J=np.zeros((M,M),dtype=np.uint8)
    J[a:,:b]=-np.eye(b,dtype=np.uint8)
    J[a:,a:]=np.eye(b,dtype=np.uint8)
    assert np.array_equal(J@J.T,2*np.diag(np.r_[np.zeros(a),np.ones(b)]))
    C=np.eye(M,dtype=np.uint8)-J
    assert not C[:,a:].any()
    S_inv=np.eye(N+M,dtype=np.uint8)
    S_inv[:N,N:]=val(-gamma)*(ep@J)
    eyeU=np.vstack((np.zeros((N,M),dtype=np.uint8),np.eye(M,dtype=np.uint8)))
    top=np.vstack((np.eye(N,dtype=np.uint8),ep.T))
    vec=np.vstack((val(-gamma)*(ep@C[:,:a]),np.zeros((M,a),dtype=np.uint8)))
    cols=np.hstack((top,eyeU,eyeU[:,:a]+2*vec))
    assert cols.shape[1]==N+M+a
    allsets=np.r_[t,u]
    sizes=np.array([i.bit_count() for i in range(1<<k)])
    counts=sizes[allsets]
    both=allsets[:,None]|allsets
    xor=allsets[:,None]^allsets
    ngamma=np.array([2*pow(gamma,max(j-9,0),256)%256 for j in range(k+1)])
    tested=0
    nlabels=[]
    exact_empty=0
    # The cubic uses Y_s with lower block I - gamma R/c.
    c=(1-gamma*(k-18))%256
    Y=eyeU.copy()
    Y[N:]-=val(gamma*pow(c,-1,256))*R
    cubic=S_inv@np.hstack((top,Y,Y[:,:a]+2*vec))
    twice=np.r_[np.full(N,val(2*gamma)),np.full(M,val(2*c)),np.ones(a,dtype=np.uint8)]
    twice[N:N+a]-=val(1)
    cubic_total=0
    # Expose the missing two-low-slot directions independently of label checks.
    # Work mod 256, but divide the even inclusion counts before reduction.
    sing=u & -u
    eight=u ^ sing
    def restricted(label):
        p=inc(u[:,None],label)
        n=(sizes[u[:,None]&label] == sizes[label]-1).astype(np.uint8)
        n-=p*sizes[label].astype(np.uint8)
        return p,n
    p1,n1=restricted(sing)
    p8,n8=restricted(eight)
    invbeta=np.full(M,val(pow(c,-1,256)),dtype=np.uint8)
    invbeta[:a]=val(2*pow(2*c-1,-1,256))
    z1=p1-q*invbeta[:,None]*n1
    z8=p8-q*invbeta[:,None]*n8
    # Twice the cubic readout from its actual low factors.
    twobeta=np.full(M,val(2*c),dtype=np.uint8)
    twobeta[:a]-=val(1)
    diag=twobeta[:,None]*z1*z8
    diag[:a]+=(p1*p8)[:a]
    eye=np.eye(M,dtype=np.uint8)
    bottom=eye-val(gamma*pow(c,-1,256))*R
    actual=val(2*gamma)*(ep.T@ep)+bottom@diag
    rem7=np.zeros((H,M),dtype=np.int64)
    for j in range(8):
        keep=np.array([sum(1<<i for i in range(k) if ((w>>i)&1) and
            (int(w)&((1<<i)-1)).bit_count()!=j) for w in eight])
        rem7+=inc(v[:,None],keep)
    result=F.astype(np.int64)@rem7
    assert not (result%2).any()
    p7=(result//2).astype(np.uint8)
    pWj=inc(u[:,None],eight)
    low=p7-2*(R-pWj)-16*pWj
    assert np.array_equal(n1*n8,low+32*eye)
    assert np.array_equal(n1*p8+n8*p1,R-18*eye)
    # Explicit rank <= 2h correction via im F + im (B F).
    rank_correction=val(2*gamma*gamma)*(invbeta[:,None]*low)-val(gamma*pow(c,-1,256))*(R@diag)
    assert not ((actual-rank_correction-val(2*(1+18*gamma))*eye)%64).any()
    selected=np.arange(N+M)
    if limit:
        selected=rng.choice(selected,limit,replace=False)
    for z in selected:
        label=allsets[z]
        ans=(cubic*(cubic[z]*twice))@cubic.T
        legal=((xor&label)==xor)&((both&label)==label)
        expect=legal*ngamma[sizes[both|label]]
        assert not ((ans-expect)%8).any()
        cubic_total+=ans.size
    for r in range(9):
        labels=subsets(k,r)
        if limit and len(labels)>limit:
            labels=rng.choice(labels,limit,replace=False)
        nlabels.append(len(labels))
        for label in labels:
            p=inc(u,label)
            d=inc(t,label)
            low=inc(v,label)
            miss=val(0)+((sizes[label&u]==r-1).astype(np.uint8))
            Ndiag=miss-val(r)*p
            delta=val(1-gamma*(k-18))*p-q*Ndiag
            # Columns [top, nine-layer standard, shifted]; twice the weights
            w=np.r_[val(2*gamma)*d,2*delta,p[:a]]
            w[N:N+a]-=p[:a]
            ans=(cols*w)@cols.T
            correction=val(2*gamma)*((F*low)@F.T-(p[:,None]*R)-(R*p))
            ans[N:,N:]+=correction
            ans=S_inv@ans@S_inv.T
            assert np.array_equal(ans,ans.T)
            # Independent target from the 1,0,-8,48 support and union size.
            legal=((xor&label)==xor)&((both&label)==label)
            expect=legal*ngamma[sizes[both|label]]
            exp=np.maximum(3,24-counts[:,None]-counts-r)
            error=ans.astype(np.int64)-expect.astype(np.int64)
            bad=error%(1<<exp)
            if bad.any():
                i,j=np.argwhere(bad)[0]
                raise AssertionError((k,label,allsets[i],allsets[j],bad[i,j]))
            if not r:
                exact_empty=int(np.count_nonzero(error[:N,:N]%32))
            tested+=ans.size
    print(f"PASS k={k} N={N} M={M} columns={N+M+a} labels={nlabels} entries={tested} "
          f"cubic={cubic_total} empty TT failures with one EXTRA bit={exact_empty}",flush=True)

if __name__=='__main__':
    run(10)
    run(11)
    run(12,6)
