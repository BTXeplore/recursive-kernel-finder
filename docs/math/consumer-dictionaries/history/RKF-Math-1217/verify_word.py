"""Two pure-word products per 9-set and at most one global correction."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from verify_series import series_upper, C, solve

MOD = 1 << 32


def word(q):
    q = F(q)
    assert q.denominator % 2
    return q.numerator * pow(q.denominator, -1, MOD) % MOD


def pure_upper(k):
    return min(1 << k, series_upper(k) - comb(k,9) + comb(k,9)%2)


def factors(k):
    a, b, p = 1 - (k+18)*C, 2*C, 1024
    r = -b*p/(b-a*p)
    w1, w2 = (b-a*r)/(p-r), (a*p-b)/(p-r)
    # Scale before reducing. Unscaled w1 and w2 need not be 2-integral.
    u, v = word(C**9*w1), word(C**9*w2)
    pp, rr = word(p), word(r)
    assert [(u*pp**t+v*rr**t)%MOD for t in range(4)] == [
        word(C**9*a),word(C**9*b),0,MOD//2]
    return u,v,pp,rr


def vectors(k,chosen,t):
    # L and the unnormalized first derivative on one coordinate of the axis.
    bits=[t>>i&1 for i in range(k)]
    base=[(1,-6*int(i in chosen))[b] for i,b in enumerate(bits)]
    deriv=[(-1,6*int(i not in chosen))[b] for i,b in enumerate(bits)]
    x=prod(base)
    y=sum(deriv[i]*prod(base[:i])*prod(base[i+1:]) for i in range(k))
    assert (y+k*x)%2==0
    z=(y+k*x)//2
    assert z%2==int(t.bit_count()==1)
    return x,y,z


def check_tensor(k):
    u,v,p,r=factors(k)
    masks=[0,1,2,4,3,1<<(k-1),(1<<k)-1]
    errors=0
    for chosen in combinations(range(k),9):
        rows=[vectors(k,chosen,t) for t in masks]
        for triple in product(rows,repeat=3):
            base=prod(x for x,_,_ in triple)
            derivative=sum(triple[i][1]*prod(triple[j][0] for j in range(3) if i!=j)
                           for i in range(3))
            expected=(word(C**9)*base+word(C**10)*(derivative+2*(k-9)*base))%MOD
            observed=(u*prod(x+p*z for x,_,z in triple)+v*prod(x+r*z for x,_,z in triple))%MOD
            correction=(MOD//2)*prod(z%2 for _,_,z in triple)
            assert (observed+correction)%MOD==expected
            errors+=int(observed!=expected)
    assert errors==comb(k,9)*4**3
    return errors


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    d,a,s,b=solve()
    assert (d[1],a[0],s[1],b[1])==(2,-1,-1,0)
    for k in range(9,257):
        factors(k)
    for k in (9,10,11,12):
        print("k",k,"residual entries before correction",check_tensor(k),
              "global correction products",comb(k,9)%2)
    for k in (11,12,32,64,256):
        print("pure upper",k,pure_upper(k))
