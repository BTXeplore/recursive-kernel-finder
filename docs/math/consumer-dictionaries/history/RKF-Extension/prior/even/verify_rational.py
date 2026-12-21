"""Test the coefficient identities in rational.md over Q, using SymPy.

The formal row and column slots are (epsilon, L_x, L_y, layer 9, auxiliary)
and (partial, B_x, B_y, layer 9, auxiliary). They need not be independent
in a concrete tensor. The test uses the replacement in Eq. (6) and checks
the remaining coefficients, including noncommuting T_x and T_y.
"""
from random import Random
from sympy import Matrix, Rational, eye, zeros, diag


def check(k, b, seed, exhaustive=False):
    rng = Random(seed)
    n = 2*b
    q, h = -8, -6
    d = k-18
    alpha, gamma = Rational(-1, 3), Rational(-2, 9)
    c = 1 - gamma*d
    I, O = eye(b), zeros(b)
    E, f = I.col_join(I), O.col_join(I)
    H, v = (-I).row_join(I), O.row_join(I)
    A, B = alpha*E*v, alpha*f*H
    size = 4*n+b
    e0 = slice(0, n)
    lo = slice(3*n, 4*n)
    aux = slice(4*n, size)

    def label(j, case=None):
        sl = slice(j*n, (j+1)*n)
        if case is None:
            P = diag(*[rng.randrange(-3, 4) for _ in range(n)])
            N = diag(*[rng.randrange(-7, 8) for _ in range(n)])
            T = Matrix(n, n, lambda i, j: rng.randrange(-2, 3))
            T = T+T.T
        else:
            P, N, T = case
        a, b0 = P[:b, :b], P[b:, b:]
        nu = N[b:, b:]
        J = H*T*E
        tau = b0-a-gamma*J
        u = tau-gamma*nu/c
        theta = a+gamma*(nu+J+d*u)
        C = alpha*f*tau*v
        X, Y = -gamma*f*H*T, -gamma*T*E*v
        # K holds the non-leading part of the enlarged operator.
        K = zeros(size)
        K[sl, e0], K[e0, sl], K[e0, e0] = 4*A, 4*B, 4*C
        K[sl, lo], K[e0, lo] = (q//2)*eye(n), (q//2)*X
        K[lo, sl], K[lo, e0] = 2*eye(n), 2*Y
        K[lo, lo] = h*P+Rational(q,h)*T
        K[sl, aux], K[e0, aux] = E, f*u
        K[lo, aux] = alpha*f*nu/c+alpha*T*E
        K[aux, sl], K[aux, e0] = -8*c*H, -8*c*u*v
        K[aux, lo] = -2*q*alpha*(nu*v+c*H*T)
        K[aux, aux] = h*theta
        # Only Alt(D_x L_y) matters. Its common symmetric part is set to 0.
        action = diag(P, P, P, zeros(n), zeros(b))
        action[sl, e0] = eye(n)
        return K, h*action, P, T, N+T

    x, y = slice(n, 2*n), slice(2*n, 3*n)

    def pair(first, second):
        Kx, Dx, Px, Tx, Wx = first
        Ky, Dy, Py, Ty, Wy = second
        g = eye(size)
        g[e0, e0] = d*eye(n)
        g[e0, x], g[x, e0] = Wx, Wx
        g[e0, y], g[y, e0] = Wy, Wy
        g[x, y], g[y, x] = -Px*Ty-Tx*Py, -Py*Tx-Ty*Px
        left = Dx*Ky+Kx*Dy.T+Kx*g*Ky
        right = Dy*Kx+Ky*Dx.T+Ky*g*Kx
        err = left-right
        assert err[:4*n, :4*n].is_zero_matrix, (k, b, 'main', err)
        assert err.is_zero_matrix, (k, b, 'extension', err)

    if not exhaustive:
        pair(label(1), label(2))
        return

    # Every entry after clearing (81*(9+2d))^2 is of degree <=5 in d.
    # Each label occurs at most affinely. Use zero and a basis on each side.
    cases = [(zeros(n), zeros(n), zeros(n))]
    for i in range(n):
        unit = zeros(n)
        unit[i, i] = 1
        cases.extend([(unit, zeros(n), zeros(n)), (zeros(n), unit, zeros(n))])
        for j in range(i, n):
            t = zeros(n)
            t[i, j] = t[j, i] = 1
            cases.append((zeros(n), zeros(n), t))
    left = [label(1, z) for z in cases]
    right = [label(2, z) for z in cases]
    for first in left:
        for second in right:
            pair(first, second)
    print(f'k={k}: {len(cases)**2} ordered basis tests passed', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    for k in (10, 11, 13, 14, 18, 55, 144):
        for b in (1, 2, 3, 5):
            check(k, b, k*100+b)
    print('PASS: 28 exact rational formal matrix cases, main and extension')
    for k in range(14, 20):
        check(k, 3, 0, exhaustive=True)
    print('PASS: all 6936 coefficient tests over Q')
