"""python -I -B -S -Werror check_branch.py. Exact scalar verification, no device libraries."""
from fractions import Fraction as F
from itertools import product
from collections import Counter

Q = ((1,0,0),(0,1,0),(0,0,1),(-1,-1,-1))
H = 4
checks = Counter()


def exact(x, bits):
    # All nonzero intermediates are normal in both BF16 and FP32.
    x = F(x)
    checks[bits] += 1
    if x:
        assert F(1, 2**126) <= abs(x) < 2**127
        assert x.denominator & (x.denominator-1) == 0
        n = abs(x.numerator)
        assert (n//(n & -n)).bit_length() <= bits, (bits, x)
    return x


def rank(rows):
    pivots = {}
    for row in rows:
        row = list(map(F, row))
        for i in range(len(row)):
            z = row[i]
            if not z:
                continue
            if i not in pivots:
                pivots[i] = [x/z for x in row]
                break
            row = [x-z*y for x, y in zip(row, pivots[i], strict=True)]
    return len(pivots)


def col_inputs(mode, s, h, X, Y):
    x = Y[h] if mode != "variable" or h < s else Y[0]
    if mode=="affine" or h < s:
        t = X[h]
    elif (h-s)%2:
        t = Y[h-1]
    elif h+1 < H:
        t = X[h]
    else:
        t = 0
    d = t if mode=="variable" else t-x
    return x,t,d


def observe(mode, s, a, b, v):
    X,Y = v[::2], v[1::2]
    M = ((a,b,0),(b,-a,0),(0,0,a))
    C = [[exact(F(1,4)+sum(l[i]*M[i][j]*r[j] for i,j in product(range(3),repeat=2)),24)
          for r in Q] for l in Q]
    assert C == list(map(list,zip(*C)))
    assert all(sum(row)==1 and min(row)>=F(3,32) for row in C)
    p = [1,1,1,1+a] if mode=="variable" else [1,1,1+a,1-a+F(mode=="affine",2)]
    assert all(0 < exact(z,24) < 2 for z in p)
    assert sum(p) == {"variable":4+a, "fixed":4, "affine":F(9,2)}[mode]
    outs = []
    for h in range(H):
        x,t,d = col_inputs(mode,s,h,X,Y)
        assert exact(x,8) > 0
        w = [X[h],-Y[h],d,0]
        R = [exact(z-F(sum(w),4)-x,8) for z in w]
        vals = []
        for k in range(4):
            z = exact(p[k]*x,24)
            for i in range(4):
                z = exact(z+exact(C[i][k]*R[i],24),24)
            vals.append(exact(z,8))
        u = a*X[h]-b*Y[h]
        v2 = b*X[h]+a*Y[h]
        extra = {"variable":a*x, "fixed":0, "affine":F(x,2)}[mode]
        assert vals == [u,v2,a*t,-u-v2-a*t+extra]
        outs.extend(vals)
    return outs


def times_k(row):
    return [z for x,y in zip(row[::2],row[1::2]) for z in (y,-x)]


def verify(mode, s):
    delta = F(1,32)
    base = [0,1]*H
    right = [base]+[[a+(j==i) for j,a in enumerate(base)] for i in range(2*H)]
    grid = {(i,j):[observe(mode,s,i*delta,j*delta,v) for v in right]
            for i,j in product((-1,0,1), repeat=2)}
    def coeff(which):
        data = grid[which]
        return [[row[k]-data[0][k] for row in data[1:]] for k in range(4*H)]
    L = coeff((0,0))
    def bilinear(which):
        return [[(x-y)/delta for x,y in zip(r,l)] for r,l in zip(coeff(which),L)]
    A,B = bilinear((1,0)),bilinear((0,1))
    W = [[x+y for x,y in zip(u,times_k(v))] for u,v in zip(A,B)]
    assert all(not any(row) for i,row in enumerate(W) if i%4 < 2)
    d = rank(W)
    twice_q = rank(W+list(map(times_k,W)))
    assert twice_q%2==0
    price = 3*H+d-twice_q//2
    assert price == (3*H if mode=="affine" else 3*H+(H+s)//2)
    flat = rank([a+b for a,b in zip(A,B)])
    aug = rank([a+b+l for a,b,l in zip(A,B,L)])
    if mode=="affine":
        assert flat == 3*H and aug == 4*H
    else:
        assert rank(L)==0
        if s==H:
            assert flat == 4*H
    print(mode, "effective branch rank",s, "d",d, "q",twice_q//2,
          "price",price, "bilinear/augmented output ranks",flat,aug)


if __name__ == "__main__":
    for s in range(1,H+1):
        verify("variable",s)
    verify("fixed",0)
    verify("affine",0)
    print("exact representability checks (8 BF16 / 24 FP32 significand bits)",dict(checks))
