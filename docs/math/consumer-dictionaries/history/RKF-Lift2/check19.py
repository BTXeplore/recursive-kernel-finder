"""k=19, cutoff 10. No dense inclusion matrices. Exact residues for the odd merge."""
from itertools import combinations
import numpy as np

k, star = 19, 1 << 19
def layer(d):
    return [sum(1<<j for j in c) for c in combinations(range(k),d)]
def lower(s):
    while s:
        bit=s&-s
        yield bit
        s^=bit

def run():
    rng=np.random.default_rng(1920)
    T,U,L=map(layer,[10,9,8])
    Tplus=T+[s|star for s in U]
    Uplus=U+[s|star for s in L]
    m,n,u=len(Uplus)//2,len(T),len(U)
    assert (n,u,2*m)==(92378,92378,167960)
    ig,jf=np.split(rng.permutation(2*m),2)
    loc={s:i for i,s in enumerate(Uplus)}
    down=np.array([[loc[t^b] for b in lower(t)] for t in Tplus],dtype=np.int32)
    # Verify four independent 8->9 incidence-kernel vectors with 512 signs each.
    cases=[]
    for _ in range(4):
        order=rng.permutation(k).tolist()
        pairs=[(1<<a,1<<b) for a,b in zip(order[:9],order[9:18])]
        v={0:1}
        for a,b in pairs:
            v={s|bit:sgn*c for s,c in v.items() for bit,sgn in [(a,1),(b,-1)]}
        fv={}
        for s,c in v.items():
            for bit in lower(s):
                fv[s^bit]=fv.get(s^bit,0)+c
        assert len(v)==512 and not any(fv.values())
        cases.append(v)
    witness=np.array([[v.get(s,0) for v in cases] for s in U])
    assert all(
        np.any((witness[:,i]!=0)&(np.count_nonzero(witness,axis=1)==1)) for i in range(4))
    tests=rng.choice(T,3,replace=False).tolist()
    def rows(S):
        out=np.empty((len(S),7),dtype=np.int64)
        for j,s in enumerate(tests):
            out[:,j]=[1<<(s & ~t).bit_count() for t in S]
        # The signed sum vanishes except when t contains one of each pair.
        # Then only its unique nine-element transversal v_s is needed.
        for j,v in enumerate(cases,3):
            if S is Uplus:
                out[:,j]=[v.get(t,0) for t in S]
            else:
                # A top row can contain two transversals with opposite signs.
                out[:,j]=[sum(v.get(t^b,0) for b in lower(t)) for t in S]
            for t,z in zip(S[::4379],out[::4379,j]):
                assert z==sum(-c*(1<<(s&~t).bit_count()) for s,c in v.items())
        return out % 64
    lt,lu=rows(Tplus),rows(Uplus)
    V=np.zeros_like(lu)
    for j in range(10):
        np.add.at(V,down[:,j],lt)
    V%=64
    assert np.array_equal(V[:u,3:]%64,2*witness%64)
    assert not (V[u:,3:]%64).any()
    av=np.empty_like(V)
    av[ig]=av[jf]=V[jf]
    dx=lt[n:].copy()
    for j in range(10):
        dx+=2*av[down[n:,j]]
    dx%=64
    w=(V[ig]+V[jf])%64
    for b in (1,3):
        g=(lu-4*b*V)%64
        p=dx-g[:u]
        assert not (p%2).any() and not (p[:,3:]%4).any() and not (w[:,3:]%2).any()
        y=g.copy()
        y[:u]+=2*p
        old=np.vstack([dx,g[jf],g[ig]+2*w,g[ig]-2*w])%64
        new=np.vstack([y[jf],y[ig]+2*w,y[ig]-2*w])%64
        sign=np.where(np.arange(2*m)<u,1,-1)
        tight=np.zeros(3,dtype=int)
        labels=[0,1,3,7,15,255,2047,8191]
        for label in labels:
            lam=np.array([(-1)**label.bit_count()<<(label&~s).bit_count() for s in Uplus])
            e=2*rng.integers(-5,6,len(lam))
            gamma=rng.integers(-8,9,m)
            prev=-lam+2*e
            post=sign*lam+2*e
            so=np.r_[4*lam[:u], 2*prev[jf], prev[ig]-2*gamma,prev[ig]+2*gamma]%64
            sn=np.r_[2*post[jf],post[ig]-2*gamma,post[ig]+2*gamma]%64
            # Four times the squares. Mod 64 checks UU but only TT/TU tightness.
            delta=(new.T*sn)@new-(old.T*so)@old
            for i,block in enumerate([delta[:3,:3],delta[:3,3:],delta[3:,3:]]):
                assert not (block%(16<<i)).any()
                if i<2: tight[i]+=np.count_nonzero(block%(32<<i))
        print("k=19, b=",b,"ordinary U",u,"independent signed inputs",len(cases),
              "labels",len(labels),"TT,TU tight residues",tight[:2].tolist(),"PASS")
if __name__=="__main__":
    run()
