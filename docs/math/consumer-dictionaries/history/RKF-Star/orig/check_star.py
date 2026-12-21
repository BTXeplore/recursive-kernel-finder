"""Exact modular checks of star.md on the real 8, 9, 10 layers.
Run with python -B check_star.py. NumPy uint8 performs arithmetic mod 256.
The scaled matrices are multiplied by 8 for the finite-difference columns.
"""
from itertools import combinations,product
from math import comb
import numpy as np

def u(a):
    return np.uint8(int(a)%256)

def masks(p,d):
    return np.array([sum(1<<i for i in S) for S in combinations(range(p),d)],
                    dtype=np.int64)

def contains(x,y):
    return ((x & y)==y).astype(np.uint8)

def check_center():
    # Test every possible union/triple profile without truncating input masks.
    count=0
    for m in range(17):
        for t in range(m+1):
            raw=(-8)**m*48**t//((-8)**t)
            assert raw==(-8)**m*(-6)**t
            X=raw if m<=9 else (-raw if m==10 else 0)
            Y=raw if m<=9 else 0
            for bits in product((0,1),repeat=3):
                r=sum(bits)
                target=raw*(1,0,-8,48)[r]
                assert (-X*(-4)**r+2*Y*(-2)**r-target)%2**32==0
                count+=1
    print("PASS center profiles",count)

def check(p, scale=-1):
    rng=np.random.default_rng(500+p)
    top=masks(p,10)
    mid=rng.permutation(masks(p,9))
    low=masks(p,8)
    N,M,h=map(len,(top,mid,low))
    b=M//2
    a=M-b
    theta=(-2*pow(9*scale,-1,256))%256
    rate=(1-2*theta)%256
    ir=pow(rate,-1,256)
    c=(1-theta*(p-18))%256
    ic=pow(c,-1,256)
    ep=contains(top[:,None],mid)
    F=contains(mid[:,None],low)
    G=contains(top[:,None],low)
    R=F@F.T
    I=np.eye(M,dtype=np.uint8)
    J=I.copy()
    J[:a]=0
    J[a:,:b]=-I[:b,:b]
    C=I-J
    assert not C[:,a:].any()
    assert np.array_equal(J@J.T,2*np.diag((np.arange(M)>=a).astype(np.uint8)))
    proj=R.copy()
    proj[:,:a]=0
    V=np.vstack([np.eye(N,dtype=np.uint8),ep.T])
    B=np.vstack([np.zeros_like(ep),I])
    shifted=B+u(-8*theta)*np.vstack([ep@C,R])
    other=B-u(theta*ic)*(B@R)
    mat=np.hstack([V,shifted[:,:a],B[:,:a],other[:,a:]])
    ext=u(rate)*np.hstack([G.T,F[:a].T,F[:a].T,F[a:].T])
    Sinv=np.eye(N+M,dtype=np.uint8)
    Sinv[:N,N:]=u(-theta)*(ep@J)
    sets=np.r_[top,mid]
    sizes=np.array([i.bit_count() for i in range(1<<p)])
    both=sets[:,None]|sets
    xor=sets[:,None]^sets
    ds=sizes[sets]
    ntest=0
    nlow=0
    # all fixed low-low matrices, checked against inclusion-exclusion
    size_union=sizes[low[:,None]|low]
    for H,inputs,degree in ((G,top,10),(F,mid,9)):
        def ways(s):
            return u(comb(p-s,degree-s) if s<=degree and s<=p else 0)
        fixed=np.array([ways(s+1) for s in range(p+1)])[size_union]
        diff=np.array([ways(s)-ways(s+1) for s in range(p+1)])[size_union]
        for j in range(p):
            lo=contains(low,1<<j)
            hi=contains(inputs,1<<j)
            out=fixed+lo[:,None]*diff+diff*lo-(lo[:,None]*diff)*lo
            assert np.array_equal(out,(H.T*hi)@H)
            nlow+=h*h
    for label in [0]+[1<<i for i in range(p)]:
        single=int(label!=0)
        fac=ir if single else 1
        D=contains(top,label)
        P=contains(mid,label)
        L=contains(low,label)
        sigma=(theta*ir if single else 0)
        mD,mP,mL=(u(fac)*Z for Z in (D,P,L))
        delta=u(c)*mP-u(sigma)
        weights=np.r_[u(8*theta)*mD,mP[:a],8*delta[:a]-mP[:a],8*delta[a:]]
        assert len(weights)==N+M+a
        Z=(mat*weights)@mat.T
        Z[N:,N:]+=u(8*theta)*((F*mL)@F.T)-u(8*theta*sigma*ic)*(proj+proj.T)-u(8*theta**2*ic**2)*((R[:,a:]*delta[a:])@R[a:,:])
        Z=Sinv@Z@Sinv.T
        W=np.zeros_like(Z)
        W[N:,N:]=8*np.diag(P)
        ok=((xor&label)==xor)&((both&label)==label)
        modulus=1 << (26-ds[:,None]-ds-single)
        core_ref=ok*np.where(sizes[both]==9,8,8*theta)
        assert not ((Z.astype(np.int64)-core_ref)%modulus).any()
        if scale!=-1:
            ntest+=Z.size
        # Compare the composed result directly with the original center table.
        for i,j,r in (product((0,1),repeat=3) if scale==-1 else ()):
            occupied=i+j+r
            # Relative to the core scaling, the center coefficient is raw.
            got=u(-(-4)**occupied)*Z+u(2*(-2)**occupied)*W
            ref=ok*np.where(sizes[both]==9,8,-8*theta)*(1,0,-8,48)[occupied]
            diff=(got.astype(np.int64)-ref)%modulus
            if diff.any():
                a0,b0=np.argwhere(diff)[0]
                raise AssertionError((p,label,i,j,r,sets[a0],sets[b0],diff[a0,b0]))
            ntest+=Z.size
        if single:
            # Check each term of the high/eight formula, mod 256 before
            # multiplying by 8. The shifted difference cancels the 1/8.
            u8=(u(theta)*D[:,None])*G-u(theta)*(ep@C)@(P[:,None]*F)
            u9=u(theta)*ep.T@(D[:,None]*G)+(u(c)*P[:,None]-u(theta))*F-u(theta)*R@(P[:,None]*F)+u(theta**2*ic)*proj@F
            delivered=(mat*weights)@ext.T
            assert np.array_equal(delivered,8*np.vstack((u8,u9)))
            add=P[:,None]*F-F*L
            assert np.array_equal(u8-u(theta)*ep@J@add,u(theta)*(G-ep@C@F)*L)
            assert np.array_equal(u9-add,(u(theta)*ep.T@G+(u(c)*I-u(theta)*R)@F)*L-u(theta)*F+u(theta**2*ic)*proj@F)
            assert np.array_equal(P[:,None]*F-add,F*L)
            nlow+=(N+2*M)*h
    print("PASS p",p,"scale",scale,"main",N+M+a+(M if scale==-1 else 0),
          "high entries",ntest,"low identities",nlow,flush=True)

if __name__=="__main__":
    check_center()
    for scale in range(1,32,2):
        check(11,scale)
    for p in (10,11,12):
        check(p)
