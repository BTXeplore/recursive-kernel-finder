"""Exact coefficient and counting checks. Standard library only."""
from fractions import Fraction as F
from math import comb


def valuation(v):
    if not v:
        return 999
    v = F(v)
    return (v.numerator & -v.numerator).bit_length() - (v.denominator & -v.denominator).bit_length()


def test_moments(d, a, b):
    p = F(1 << 10)
    q = -b*p/(b-a*p)
    w, v = (b-a*q)/(p-q), (a*p-b)/(p-q)
    assert valuation(q) == 10 and valuation(p-q) == 11
    assert min(valuation(w*d), valuation(v*d)) >= 0
    moments = [d*(w*p**i + v*q**i) for i in range(4)]
    assert moments == [d*a, d*b, 0, -d*p*q*b]
    assert valuation(moments[3]) == 31


def run():
    g = F(-2, 9)
    for l in range(301):
        test_moments(2*g**9, F(-l-16), F(2))
        for m in [1,9]:
            test_moments(g**9, 1-(l+2*m)*g, 2*g)
    print("903 pairs of 2-adic moments PASS")
    count = 0
    for k in range(10, 141):
        for t in range(k+1):
            b = k-t
            n10, m = comb(k,10), comb(k,9)
            assert sum(comb(b,i)*comb(t,10-i) for i in range(9)) == n10-comb(b,10)-t*comb(b,9)
            assert sum(comb(b,i)*comb(t,9-i) for i in range(9)) == m-comb(b,9)
            for p in set((0,b//3,b//2)):
                s = 2*comb(b-p,9)-comb(b-2*p,9)
                cubes = sum((2**i-2)*comb(p,i)*comb(b-2*p,9-i) for i in range(1,10))
                clean = sum(2**i*comb(p,i)*comb(b-2*p,9-i) for i in range(10))
                assert clean - cubes == s
                cost2 = (2*comb(b,10)+4*comb(b,9)-s
                         +2*t*(comb(b,9)+2*comb(b,8))
                         +2*(n10-comb(b,10)-t*comb(b,9))+4*(m-comb(b,9)))
                assert cost2 == 2*n10+4*m-s+4*t*comb(b,8)
                count += 1
    print(count, "support / matching counts PASS")
    ratio = 1-F(3,80)*F(39,40)**8
    assert ratio < F(97,100)
    print("connected example upper coefficient", float(ratio))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run()
