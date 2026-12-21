"""Exact checks over Q.  No files or external data required.  Python -B verify.py."""
from itertools import combinations
from random import Random
from math import comb
import sympy as s


def base_example():
    m, t = 10, 7
    D = s.diag(*[(-8)**(9+(i % 2)) for i in range(m)])
    omega = s.diag(*[D[i, i] for i in range(m) for _ in range(2 if i<t else 1)])
    axes = []
    for x in ((2, 0), (s.Rational(1, 2), 1), (s.Rational(1, 2), s.Rational(3, 4))):
        A = s.zeros(m, m+t)
        for i in range(m):
            if i < t:
                A[i,2*i], A[i,2*i+1] = x
            else:
                A[i,i+t] = 1
        axes.append(A)
    rho = []
    for i in range(3):
        X, Y, Z = axes[i], axes[(i+1)%3], axes[(i+2)%3]
        R, S = omega*Y.T*D.inv(), omega*Z.T*D.inv()
        assert X*R == X*S == s.eye(m)
        rho.append((R-S).rank())
    assert rho == [7]*3
    print('common base: m, r, rho =', m, m+t, rho)


def eight(G):
    I = s.eye(8)
    perm = {(1,2): (0,1,2,3), (2,3): (1,0,3,2), (1,3): (1,0,2,3)}
    def edge(x, y):
        g = I[:, :4]
        f = I.extract(range(8), [i+4 for i in perm[tuple(sorted((x,y)))]])
        A, B = f+g, f-g
        if x > y:
            A, B = B, A
        return A*f.T, f*B.T
    def F(K, J):
        return K*G*J-(I-K)*(I-J)
    ranks = []
    for x in range(1,4):
        cols = [edge(x, q)[1] for q in range(1,4) if x != q]
        arrays = []
        for y in range(1,4):
            if x == y:
                continue
            rows = [edge(x,y)[0], edge(6-x-y,y)[0]]
            arrays.append(s.Matrix.vstack(*[s.Matrix.hstack(*[F(K,J) for J in cols])
                                             for K in rows]))
        A, B = arrays
        ranks.append([A.rank(), B.rank(), A.col_join(B).rank(),
                      A[8:,:].row_join(B[8:,:]).rank(), (cols[0]-cols[1]).rank()])
    assert ranks == [[7,6,9,8,1],[7,7,10,8,2],[6,7,9,8,1]]
    print('eight: single ranks, stacked, shared rows, J difference =',ranks)


def check_row_lemma():
    # Includes zero weights in the two bases, independent normalization.
    m, r, k = 7, 10, 9
    rng = Random(194)
    def mat(x,y):
        return s.Matrix(x,y,[rng.randrange(-5, 8) for _ in range(x*y)])
    X, A, B = mat(m,r), mat(r,m), mat(r,m)
    u, v = s.diag(0,0,*([1]*8)), s.diag(0,1,0,*([1]*7))
    Y, Z = A*(X*u*A).inv(), B*(X*v*B).inv()
    assert X*u*Y == X*v*Z == s.eye(m)
    L, R = mat(k,r), mat(k,r)
    # Some of the row families have dimensions 0 or 1.
    L[:,0], R[:,0] = s.zeros(k,1), s.zeros(k,1)
    R[:,1] = L[:,1]
    ts = [s.diag(*L.row(i))*Y-s.diag(*R.row(i))*Z for i in range(k)]
    def mix():
        scale = mat(1,k)
        return sum((scale[i]*ts[i] for i in range(k)),s.zeros(r,m))
    a, b = mix(), mix()
    for j in range(r):
        assert a.row(j).col_join(b.row(j)).rank() == s.Matrix.vstack(*[T.row(j) for T in ts]).rank()
    stacked = s.Matrix.vstack(*[X*T for T in ts])
    assert stacked.rank() <= a.rank()+b.rank() <= (X*a).rank()+(X*b).rank()+2*(r-m)
    print('two combinations with singular base weights: PASS')


def check_incidence():
    k, t = 8, 1
    # Toy layers t, t+1, analogous to 9 and 10.  Mixed vertex 2 in eight().
    ix = [set(a) for a in combinations(range(k), t+1)]
    L = [s.Matrix([[int(i != j and {i,j} == A) for j in range(k)] for A in ix])
         for i in range(k)]
    E = sum(L,s.zeros(len(ix),k))
    H = s.Matrix.vstack(*[s.zeros(4,8),s.eye(4).row_join(s.eye(4))])
    P = s.eye(4).extract([1,0,3,2],range(4))
    J = s.zeros(4,8).col_join((-P).row_join(s.eye(4)))
    W = H-J
    assert W.rank() == 2
    fam = [E*W*Z.T for Z in L]
    raw = s.Matrix.vstack(*fam).rank()
    ker = s.Matrix.hstack(*E.T.nullspace())
    cut = (s.Matrix.vstack(*fam)*ker).rank()
    assert sum(A.rank() for A in fam) >= (k-t)*W.rank()
    assert (t+1)*raw >= sum(A.rank() for A in fam)
    assert cut >= raw-E.rank()
    print('toy incidence: sum, stack, restricted =',sum(A.rank() for A in fam),raw,cut)
    # Numerical sizes at the original levels, using the lower bound, not dense arrays.
    for k in (256,1000,10000):
        n, m = comb(k,10), comb(k,9)
        lower = ((k-9)*m - 200*m + 79)//80
        print('k, tau lower, tau/N =',k,lower,round(lower/n,8))


if __name__ == '__main__':
    base_example()
    eight(s.eye(8))
    eight(s.eye(8)+s.Rational(2,9)*(s.eye(8)+s.ones(8))**2)
    check_row_lemma()
    check_incidence()
