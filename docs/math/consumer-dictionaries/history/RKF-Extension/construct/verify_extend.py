"""Exact rational checks of extend.md.  Requires SymPy."""
from math import comb
from itertools import combinations
from sympy import SparseMatrix, Rational, diag, eye, zeros, Matrix


def masks(k, r):
    return [sum(1 << i for i in u) for u in combinations(range(k), r)]


def inc(x, y):
    return SparseMatrix(len(x), len(y),
                        {(i, j): 1 for i, a in enumerate(x) for j, b in enumerate(y)
                         if b & a == b})


def sparse_diag(values):
    return SparseMatrix(len(values), len(values),
                        {(i, i): v for i, v in enumerate(values) if v})


def check(k):
    g = Rational(-2, 9)
    a, c = 1-2*g, 1-g*(k-18)
    paint = (1 << (k//2)) - 1
    top, low = masks(k, 10), masks(k, 8)
    A, B = sorted(([s for s in masks(k, 9) if (s & paint).bit_count()%2 == z]
                   for z in [0,1]), key=len, reverse=True)
    mid = A+B
    N, M, L, r, b = map(len, (top, mid, low, A, B))
    F = inc(mid, low)
    G = inc(top, low)
    eps = inc(top, mid)
    R = F*F.T
    J = sparse_diag([0]*r+[1]*b)
    K = J.copy()
    pi = J.copy()
    for i in range(b):
        J[i+r, i] = -1
        K[i, i+r] = 1
    C, E = SparseMatrix.eye(M)-J, SparseMatrix.eye(M)-K
    assert (J*K).is_zero_matrix
    # One column per rank-one term, actual coordinates including layer eight.
    main = SparseMatrix.eye(N).col_join(eps.T).col_join(a*G.T)
    x = SparseMatrix.zeros(N, M).col_join(SparseMatrix.eye(M)).col_join(a*F.T)
    derx = (-g*eps*C).col_join(-g*R).col_join(SparseMatrix.zeros(L, M))
    dery = (-g*eps*E.T).col_join(-g*R).col_join(SparseMatrix.zeros(L, M))
    single = x - (g/c)*SparseMatrix.zeros(N,M).col_join(R).col_join(SparseMatrix.zeros(L,M))
    def points(der):
        return main.row_join((x+8*der)[:, :r]).row_join(x[:, :r]).row_join(single[:, r:])
    X, Y = points(derx), points(dery)
    fixed = -g*F+g*g/c*R*pi*F
    mc = g*eps.T*G+(c*SparseMatrix.eye(M)-g*R)*F
    for i in masks(k, 1):
        p = [int(bool(i & s)) for s in mid]
        d = [int(bool(i & t)) for t in top]
        weights = [g*z/a for z in d] + [z/(8*a) for z in p[:r]]
        weights += [((c-Rational(1,8))*z-g)/a for z in p[:r]]
        weights += [(c*z-g)/a for z in p[r:]]
        el = sparse_diag([int(bool(i & t)) for t in low])
        P = sparse_diag(p)
        D = sparse_diag(d)
        add = P*F-F*el
        for xx, yy, j, cc in [(X,Y,J,C), (Y,X,K.T,E.T)]:
            result = xx*sparse_diag(weights)*yy[N+M:,:].T
            first = g*eps*j*add+g*(G-eps*cc*F)*el
            second = add+mc*el+fixed
            third = a*g*G.T*D*G+a*F.T*(c*P-g*SparseMatrix.eye(M))*F
            assert result == first.col_join(second).col_join(third)
    # (14) in the basis empty, i, j, ij.
    T = Matrix([[1,0,0,2*g*g/(a*(1-4*g))],
                [0,1/a,0,-g/(a*(1-4*g))],
                [0,0,1/a,-g/(a*(1-4*g))],
                [0,0,0,1/(1-4*g)]])
    assert T*Matrix([-2*g*g/a,g,g,1-4*g]) == Matrix([0,0,0,1])
    print(f'k={k}:  {2*k} transposed or direct exact tests on {(N+M+L)} x {L},'
          f' {N+2*r+b} main terms, star transform PASS', flush=True)


if __name__ == '__main__':
    check(10)
    check(11)
    for k in (100, 1000, 10000):
        m = comb(k,9)
        b = (m - (comb(k//2,4) if k%2 else 0)) // 2
        l = b-3*comb(k-1,8)-comb(k-2,8)
        print(f'k={k}: additional lower bound {l}; ratio {l/m:.9f}')
