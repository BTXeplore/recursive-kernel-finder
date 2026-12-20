"""Exact rational checks of (5)--(11). Run python -I -B -Werror verify.py."""
from itertools import combinations, product
from random import Random
from sympy import Matrix, eye, zeros


def basis(A):
    ids = A.rref()[1]
    return A[:, ids] if ids else zeros(A.rows, 0)


def meet(A, B):
    A, B = basis(A), basis(B)
    vectors = [A*v[:A.cols, :] for v in A.row_join(B).nullspace()]
    return Matrix.hstack(*vectors) if vectors else zeros(A.rows, 0)


def projector(A, B):
    C = basis(Matrix.hstack(A, B, eye(A.rows)))
    return A*C.inv()[:A.cols, :]


def ginv(A):
    cols = A.rref()[1]
    rows = A.T.rref()[1]
    out = zeros(A.cols, A.rows)
    if cols:
        B = A.extract(rows, cols).inv()
        for i, x in enumerate(cols):
            for j, y in enumerate(rows):
                out[x, y] = B[i, j]
    assert A*out*A == A and out*A*out == out
    return out


def rebuild(C, labels):
    a, b, c = 0, 1, 2
    pairs = [(a, b), (a, c), (b, c)]
    h = len(Matrix.hstack(*(C[p] for p in pairs)).rref()[1])
    v = len(Matrix.vstack(*(C[p] for p in pairs)).rref()[1])
    K, N = {}, {}
    for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
        K[i] = meet(C[i, j], C[i, k])
        N[i] = meet(C[i, j].T, C[i, k].T)
    kappa = len(Matrix.hstack(*K.values()).rref()[1])
    I = eye(C[a, b].rows)
    P, R = projector(K[c], K[a]), projector(N[c], N[b]).T
    T = {(i, j): projector(K[i], K[j])*C[j, i]
         for i in range(3) for j in range(3) if i != j}
    H = {p: ginv(t) for p, t in T.items()}
    Z = [-P*C[x, a]*H[c, a]*T[c, b]-(I-P)*C[x, c]*H[a, c]*T[a, b] for x in labels]
    Y = [T[a, c]*H[b, c]*C[y, b]*R+T[a, b]*H[c, b]*C[y, c]*(I-R) for y in labels]
    Q = {(x, y): Z[x]*H[a, b]*Y[y] for x, y in product(labels, repeat=2)}
    return (h, v, kappa), Q


def positive():
    rng = Random(71023)
    n, s, labels = 9, 2, range(5)
    r = n+s
    P = eye(r)
    for _ in range(160):
        i, j = rng.sample(range(r), 2)
        P[i, :] += rng.choice((-1, 1))*P[j, :]
    Pinv = P.inv()
    A, U, V, D = [], [], [], []
    for _ in labels:
        B = P*Matrix.diag(*(rng.randrange(-5, 6) for _ in range(r)))*Pinv
        A.append(B[:n, :n])
        U.append(B[:n, n:])
        V.append(B[n:, :n])
        D.append(B[n:, n:])
    C = {(x, y): A[x]*A[y]-A[y]*A[x] for x, y in product(labels, repeat=2)}
    stats, Q = rebuild(C, labels)
    assert stats == (3*s, 3*s, 3*s)
    for x, y in product(labels, repeat=2):
        assert Q[x, y] == U[x]*V[y]
        assert C[x, y] == Q[y, x]-Q[x, y]
    for q in (2, 3, 4):
        blk = Matrix.vstack(*(Matrix.hstack(*(C[i, j] for j in range(q))) for i in range(q)))
        assert len(blk.rref()[1]) == q*q*s
    # Formula (11), using one anchor pair only.
    left = ginv(U[0].row_join(U[1]))
    Pa, Pb = left[:s, :], left[s:, :]
    E = lambda i, j: A[i]*U[j]-A[j]*U[i]
    Dstar = Pb*E(0, 1)
    for z in labels:
        assert Pa*(E(z, 0)+U[z]*Dstar) == D[z]
    print("exact compressed commuting family: 25 reconstructed pairs, q=2,3,4, 5 lower blocks PASS")


def obstruction():
    labels = range(4)
    C = {}
    for x, y in product(labels, repeat=2):
        B = zeros(6)
        for i, j in combinations(labels, 2):
            B[i, j] = eye(4).extract(range(4), (x, y, i, j)).det()
            B[j, i] = -B[i, j]
        if max(x, y) < 3:
            B[4, 5] = int(x < y)-int(y < x)
            B[5, 4] = -B[4, 5]
        C[x, y] = B
    stats, Q = rebuild(C, labels)
    assert stats == (6, 6, 3)
    assert (C[3, 0]-Q[0, 3]+Q[3, 0]).rank() == 2
    A = []
    for x in labels:
        B = zeros(36)
        B[:6, 6:30] = Matrix.hstack(*(C[x, i] for i in labels))/2
        B[6+6*x:12+6*x, 30:] = eye(6)
        A.append(B)
    for x, y in product(labels, repeat=2):
        target = zeros(36)
        target[:6, 30:] = C[x, y]
        assert A[x]*A[y]-A[y]*A[x] == target
    print("obstruction: h=v=6 kappa=3 residual=2, 16 actual commutators PASS")


if __name__ == "__main__":
    positive()
    obstruction()
