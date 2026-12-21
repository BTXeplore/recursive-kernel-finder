"""Direct 32-bit congruence check for README. Python 3.10+, numpy, no other files.
Use eight times each scaled slice modulo 4096. Matrix arithmetic is int64
with intermediate reductions. l is the number of ordinary points.
"""
import numpy as np
from itertools import combinations
from math import comb

MOD=4096
def inv(x): return pow(int(x),-1,MOD)
def I(n): return np.eye(n,dtype=np.int64)
def layer(l,d):
    return [sum(1<<i for i in s) for s in combinations(range(l),d)]
def inc(L,R):
    return np.array([[int(s&r==r) for r in R] for s in L],dtype=np.int64)
def zeros(a,b): return np.zeros((a,b),dtype=np.int64)
def run(l):
    rng=np.random.default_rng(581+l)
    T,U,V=[layer(l,d) for d in [10,9,8]]
    n,m,h=map(len,[T,U,V])
    j=1<<l
    ep,F,G=inc(T,U),inc(U,V),inc(T,V)
    R=F@F.T
    A=[i for i,s in enumerate(U) if (s&((1<<(l//2))-1)).bit_count()%2==0]
    B=[i for i in range(m) if i not in A]
    if len(A)<len(B): A,B=B,A
    rng.shuffle(A)
    J=zeros(m,m)
    J[B,B]=1
    J[B,A[:len(B)]]=-1
    C=I(m)-J
    assert not C[:,B].any()
    ga=-2*inv(9)%MOD
    c=(1-ga*(l-18))%MOD
    a=(1-2*ga)%MOD
    ia=inv(a)
    th=-ga*inv(c)%MOD
    kap=c*inv(1-th)%MOD
    nu=-th*kap%MOD
    assert (kap+nu-c)%MOD==0 and (kap*th+nu)%MOD==0
    assert (kap*th*th+nu-ga)%MOD==0
    assert (kap*th**3+nu-ga*(1+th))%MOD==0
    # Keep all high slots in k=11 and k=12. Larger k uses samples per block.
    def sel(size):
        if l<=11: return np.arange(size)
        return np.sort(rng.choice(size,min(size,15),replace=False))
    tt,uu,ww=sel(n),sel(m),sel(m)
    hh=n+2*m
    sh=np.r_[tt,n+uu,n+m+ww]
    sv=sel(h)
    sw=sel(h)
    nh=len(sh)
    # Rectangular selector times inverse shear, before coordinate testing.
    O=I(hh)[sh]
    O[:len(tt),n:n+m]=-ga*(ep[tt]@J)%MOD
    O[:len(tt),n+m:]=th*(ep[tt]@C)%MOD
    OT,OU,OW=O[:,:n],O[:,n:n+m],O[:,n+m:]
    SR=OU@R%MOD
    SC=OT@ep@C%MOD
    SZ=(OT+OU@ep.T)%MOD
    SU=(OU+th*OW)%MOD
    SY=(OU+OW)%MOD
    XF=(-ga*SC+th*kap*SR)%MOD
    Hcols=np.hstack((SZ,(SY+th*SR)%MOD,(SU+th*SR)[:,B]%MOD,
                     (SU+8*XF)[:,A]%MOD,SU[:,A]))
    fu=np.vstack((a*F[:,sv].T,a*th*F[:,sw].T))%MOD
    fv=np.vstack((a*F[:,sv].T,a*F[:,sw].T))%MOD
    fz=np.vstack((a*G[:,sv].T,zeros(len(sw),n)))%MOD
    Vcols=np.hstack((fz,fv,fu[:,B],fu[:,A],fu[:,A]))
    assert Hcols.shape[1]==n+2*m+len(A)
    masks=[T[z] for z in tt]+[U[z] for z in uu]+[U[z]|j for z in ww]
    low=[V[z] for z in sv]+[V[z]|j for z in sw]
    def verify(actual,X,Y,label,block):
        # Direct original local product. No use of projected formula (2).
        for ix,x in enumerate(X):
            for iy,y in enumerate(Y):
                lonely=(x|y|label)&~((x&y)|(x&label)|(y&label))
                ideal=0 if lonely else 8*pow(ga,(x|y|label).bit_count()-9,MOD)
                precision=23-x.bit_count()-y.bit_count()-label.bit_count()+3
                diff=(int(actual[ix,iy])-ideal)%(1<<precision)
                if diff: raise AssertionError((l,block,x,y,label,diff,precision))
        return len(X)*len(Y)
    checked=0
    for alpha in [0,1]:
        for i in [0]+[1<<q for q in range(l)]:
            label=(j if alpha else 0)|i
            p=np.array([int(i&s==i) for s in U],dtype=np.int64)
            D=np.array([int(i&s==i) for s in T],dtype=np.int64)
            if alpha:
                z=0*D
                rho=tau=th*p%MOD
                sig=p
            elif i:
                z=ga*ia*D%MOD
                rho=sig=ia*(p+th)%MOD
                tau=ia*p%MOD
            else:
                z=ga*D%MOD
                rho=sig=tau=p
            # Eight times the actual coefficients in table (6).
            wt=np.r_[8*z,8*nu*sig,8*kap*rho[B],tau[A],
                     8*kap*rho[A]-tau[A]]%MOD
            HH=(Hcols*wt)@Hcols.T%MOD
            # Direct correction for the changed R-linear terms on A and
            # missing R^2 terms there. All formulas below have scale one.
            coeff=(th*kap*(tau[A]-rho[A]))%MOD
            L=(SR[:,A]*coeff)@SU[:,A].T%MOD
            corr=L+L.T-(SR[:,A]*(th*th*kap*rho[A]%MOD))@SR[:,A].T
            if alpha and not i:
                L=ga*th*(SR@OW.T%MOD)%MOD
                corr+=L+L.T
            elif not alpha and not i:
                corr+=ga*(-(SR@OU.T%MOD)-th*(SR@SR.T%MOD))%MOD
            elif not alpha and i:
                pv=np.array([int(i&s==i) for s in V],dtype=np.int64)
                UF=OU@F%MOD
                K=(-(UF*pv)@UF.T-2*th*(SR@OU.T%MOD)
                   -th*((SR*((p+th)%MOD))@SR.T%MOD))%MOD
                corr+=ga*ia*K%MOD
            checked+=verify((HH-8*corr)%MOD,masks,masks,label,"HH")
            if not i: continue
            # The empty ordinary label needs no HV test. Its whole HV block
            # is corrected by the low dimension. Test all i and j+i below.
            HV=(Hcols*wt)@Vcols.T%MOD
            corr=(SR[:,A]*coeff)@fu[:,A].T%MOD
            p0=np.array([int(i&V[z])>0 for z in sv],dtype=np.int64)
            p1=np.array([int(i&V[z])>0 for z in sw],dtype=np.int64)
            f0,f1=F[:,sv],F[:,sw]
            if not alpha:
                top=ga*((OT@G[:,sv]-SC@f0)%MOD)*p0%MOD
                # gamma*partial*G, c*F, -gamma*RF all times P_i^-,
                # then -gamma*F+gamma^2/c*RF.
                u0=(ga*(OU@ep.T@G[:,sv]%MOD)+c*(OU@f0%MOD)
                    -ga*(SR@f0%MOD))*p0%MOD
                u0+=-ga*(OU@f0%MOD)-ga*th*(SR@f0%MOD)
                right=(-ga*th*(SC@f1%MOD)*p1+
                       ga*(OW@f1%MOD)*(p1+th))%MOD
                corr+=np.hstack(((top+u0)%MOD,right))
            else:
                left=a*ga*((-th*(SC@f0%MOD)+OW@f0)%MOD)*p0%MOD
                right=a*ga*((-th*th*(SC@f1%MOD)+OU@f1+
                         (1+th)*(OW@f1%MOD))%MOD*p1+
                         th*((SR*p)@f1%MOD))%MOD
                corr+=np.hstack((left,right))
            checked+=verify((HV-8*corr)%MOD,masks,low,label,"HV")
    print("PASS k",l+1,"ordinary",l,"columns",Hcols.shape[1],
          "HH and HV coefficients",checked)
def check_incidence(l):
    """Check the small-cost decompositions in (7),(10),(11), and Sec. 5.3."""
    T,U,V=[layer(l,d) for d in [10,9,8]]
    ep,F,G=inc(T,U),inc(U,V),inc(T,V)
    R=F@F.T
    m,h=len(U),len(V)
    unions=np.array(V)[:,None]|np.array(V)[None,:]
    sizes=np.array([[int(j).bit_count() for j in row] for row in unions])
    paint=(1<<(l//2))-1
    col=np.array([int((s&paint).bit_count()%2==0) for s in U])
    red=np.array([[int((int(s)&paint).bit_count()%2==0) for s in row] for row in unions])
    for i in [1<<b for b in range(l)]:
        d,p,f=[np.array([int(i&s!=0) for s in S]) for S in [T,U,V]]
        assert np.array_equal((ep.T*d)@ep,
              (l-20)*np.diag(p)+I(m)+p[:,None]*R+R*p-(F*f)@F.T)
        B=p[:,None]*F-F*f
        assert np.array_equal(d[:,None]*G,ep@B+G*f)
        assert not (F.T@B-I(h))[f==0].any()
        # Color identity away from the diagonal. The common nine-set is unique.
        B0=(F.T*(col*p))@F
        np.fill_diagonal(B0,0)
        assert np.array_equal(B0,(sizes==9)*red*((unions&i)!=0))
        for W,r,q in [(F,9,p),(G,10,d)]:
            # Use two scalar functions of |S union S'| to generate K0', K1'.
            lut=np.array([comb(l-z,r-z) if z<=r else 0 for z in range(l+2)])
            k0=lut[sizes+1]
            k1=lut[sizes]-k0
            assert np.array_equal((W.T*q)@W,
                 k0+f[:,None]*k1+k1*f-(f[:,None]*k1)*f)
    print("PASS collective residual identities k",l+1)
if __name__=="__main__":
    for l in [10,11,12]: check_incidence(l)
    for l in [10,11,12,13]: run(l)
