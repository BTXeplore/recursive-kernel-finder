"""Exact checks for saturation, repeated weights, and the module argument."""
from fractions import Fraction as Q
from itertools import product, combinations


def mm(A, B):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*B)] for row in A]


def sub(A, B):
    return [[x-y for x, y in zip(r, s)] for r, s in zip(A, B)]


def bracket(A, B):
    return sub(mm(A, B), mm(B, A))


def hcat(*blocks):
    return [sum(rows, []) for rows in zip(*blocks)]


def rank(A):
    rows = [[Q(x) for x in row] for row in A]
    r = 0
    for j in range(len(rows[0])):
        i = next((i for i in range(r, len(rows)) if rows[i][j]), None)
        if i is not None:
            rows[i], rows[r] = rows[r], rows[i]
            p = rows[r][j]
            rows[r] = [x/p for x in rows[r]]
            for i in range(r+1, len(rows)):
                a = rows[i][j]
                rows[i] = [x-a*y for x, y in zip(rows[i], rows[r])]
            r += 1
    return r


def diag(xs):
    return [[x*int(i == j) for j in range(len(xs))] for i, x in enumerate(xs)]


def anchor():
    X = [[1,0,0,-1,0,0],[0,1,0,-1,0,0],[0,0,1,-1,0,0],
         [0,0,0,0,1,0],[0,0,0,0,0,1]]
    Y = [[Q(4*int(i == j)-1, 4) for j in range(3)] + [0, 0] for i in range(4)]
    Y.extend([[0,0,0,1,0],[0,0,0,0,1]])
    assert mm(X, Y) == diag([1]*5)
    def rho(A):
        return mm(mm(X, A), Y)
    anchors = [rho(diag([4*int(i == j) for j in range(4)] + [8,8])) for i in range(3)]
    K = [bracket(anchors[i],anchors[j]) for i,j in combinations(range(3),2)]
    assert [rank(x) for x in K] == [2]*3
    assert rank(hcat(*K)) == 3
    units = [(i,i) for i in range(4)] + list(product([4,5], repeat=2))
    images = []
    for i,j in units:
        m = [[0]*6 for _ in range(6)]
        m[i][j] = 1
        images.append(sum(rho(m), []))
    assert rank(images) == 8
    print("s=1 triple ranks 2,2,2; concatenation 3; commutant image 8")


def examples():
    A = [[1,0],[0,0]]
    B = [[2,1],[0,0]]
    assert bracket(A,B) == [[0,1],[0,0]]
    bad = sub(B, [[2,0],[0,0]])
    assert rank(bad) == 1 and rank(mm(bad,bad)) == 0
    mod = 2**32
    for a,b in product(range(-12,13), repeat=2):
        c = a or mod
        G = [[1,-b],[0,c]]
        T = [[c,b],[0,0]]
        assert mm(T,G) == mm(G,diag([c,0]))
        assert (T[0][0]-a)%mod == 0 and T[0][1] == b
    print("nonzero nilpotent collision; 625 individual lifted directions OK")


def span(gens, m):
    return {tuple(sum(a*x[i] for a,x in zip(coeff,gens)) % m for i in range(2))
            for coeff in product(range(m),repeat=len(gens))}


def mu(group,m):
    tor = sum(all((2*x)%m == 0 for x in v) for v in group)
    return tor.bit_length()-1


def modules():
    m = 4
    xs = list(product(range(m),repeat=2))
    total = 0
    for cols in combinations(xs,3):
        G = span(cols,m)
        d = mu(G,m)
        assert any(span(y,m) == G for y in combinations(cols,d))
        if d>1:
            assert any(mu(span(y,m),m)>1 for y in combinations(cols,2))
        for H in [span([x],m) for x in cols]:
            assert mu(H,m) <= d
        total += 1
    assert mu(span([(2,0)],4),4) == 1
    print("all",total,"three-column families in (Z/4)^2 OK")


if __name__ == "__main__":
    anchor()
    examples()
    modules()
