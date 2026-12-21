"""Finite algebra checks for shadow-bound.md, no floating-point inference."""
from fractions import Fraction as F
from math import comb

q = F(29, 125)
p = 1 - q
low = F(15, 7) - F(51, 7) * q + F(64, 63) * q*q
assert low == p - F(36, 7)*(q-F(2,9)*p-F(16,81)*q*q)
L = 1 + F(80, 9)*q + F(1, 36)
high = L * (q + 8*q*q)/(1 + L)
assert (low > high > 0) and 1-p/2 == F(77,125)
assert min(comb(j,2)+comb(9-j,2) for j in range(10)) == 16
assert max(j*(9-j) for j in range(10)) == 20
for j in range(1,10):
    alpha = F(comb(7,j), comb(9,j))
    assert alpha <= F(7,9) - F(0 if j==1 else 7 if j==2 else 13,36)
print("q =",q,"lower =",low,"upper =", high,"gap =",low-high)

# All 512 symmetric face colorings on uniform binary coordinates.
# An unbalanced coloring is allowed, so center g for the variance test.
for bits in range(512):
    F8 = [1 if (bits >> j)&1 else -1 for j in range(9)]
    def f(j):
        if j==0: return F8[0]
        if j==9: return F8[8]
        return (F8[j-1]+F8[j])//2
    def ev(n, v):
        return sum((F(comb(n,j),2**n)*v(j) for j in range(n+1)), F(0))
    mean = ev(9,f)
    q0 = 1-ev(9,lambda j: f(j)**2)
    mu = ev(8,lambda j: F8[j])
    g = [ev(8,lambda j:f(j+i))-mean for i in (0,1)]
    def Y(j):
        return j*F8[j-1]*g[1]+(9-j)*F8[min(j,8)]*g[0]
    w = 9*(g[1]**2+g[0]**2)/2
    assert ev(9,Y) == 0
    assert ev(9,lambda j:f(j)**2 * Y(j)) == w
    assert ev(9,lambda j:Y(j)**2) <= w*(1+F(80,9)*q0)
    for i in (0,1):
        assert ev(8,lambda j:Y(j+i)) == mu*g[i]
    if mean==0:
        A = 9*ev(1,lambda i:(1-ev(8,lambda j:f(j+i)**2)-q0)**2)
        assert A <= (1-q0)*q0 and w+9*mu**2 <= 9*q0**2+A
        L0 = 1+F(80,9)*q0+F(1,36)
        assert w*(1+L0) <= L0*(q0+8*q0**2)
print("PASS: exact constants, 9 projection weights, 512 symmetric face colorings")
