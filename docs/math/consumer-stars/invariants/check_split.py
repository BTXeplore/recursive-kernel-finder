"""Check the constants and a toy projected Koszul matrix in split.md.

Standard library.  python -I -B -Werror check_split.py
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb, factorial


def rank(A, prime=1000003):
    pivots = {}
    for source in A:
        row = [x % prime for x in source]
        for i in range(len(row)):
            v = row[i]
            if not v:
                continue
            if i not in pivots:
                z = pow(v, -1, prime)
                pivots[i] = [z*x % prime for x in row]
                break
            row = [(x-v*y) % prime for x, y in zip(row, pivots[i])]
    return len(pivots)


def wedge(labels, t):
    sign = 1
    t = set(t)
    for i in reversed(labels):
        if i in t:
            return (), 0
        if sum(j < i for j in t) % 2:
            sign *= -1
        t.add(i)
    return tuple(sorted(t)), sign


def sample(defect):
    # Labels 0,...,4 and special j=5. The pivot identity was eliminated.
    m, p, b, r, nz = 6, 2, 3, 2, 2
    j = m-1
    edges = list(combinations(range(j), 2))
    a = r+r*nz+len(edges)
    B = [[[0]*(a+b) for _ in range(a+b)] for _ in range(m)]
    for z in range(nz):
        for s in range(r):
            col = r+z*r+s
            B[z][col][col] = 1
    for t, (u, v) in enumerate(edges):
        col = r+r*nz+t
        B[u][col][col] = 1
        for i in range(b):
            B[v][col][a+i] = B[v][a+i][col] = (1+t)**i
    # Make the retained 2-by-2 blocks equal or give one a rank-one defect.
    for s in range(r):
        q = [1+int(s == x) for x in range(r)]
        q += [int(x % r == s) for x in range(r*nz)]
        if defect and s == 0:
            q[r] = 0
        q += [s+2*x for x in range(len(edges))] + [0]*b
        for x in range(a):
            for y in range(a):
                B[j][x][y] += q[x]*q[y]
    targets = [(t, x) for t in combinations(range(j), p+1) for x in range(a, a+b)]
    nlow = len(targets)
    targets += [(t+(j,), x) for t in combinations(range(j), p) for x in range(r)]
    sources = [(t, y) for y in list(range(r+r*nz, a))+list(range(r, r+r*nz))
               for t in combinations(range(j), p-1)]
    cut = comb(j, p-1)*len(edges)
    result = []
    for t, x in targets:
        row = []
        for w, y in sources:
            coeff = 0
            if set(w) <= set(t):
                u, v = sorted(set(t)-set(w))
                out, sign = wedge((u, v), w)
                assert out == t
                coeff = sign*sum(B[u][x][i]*B[v][i][y]-B[v][x][i]*B[u][i][y]
                                 for i in range(a+b))
            row.append(coeff)
        result.append(row)
    assert not any(any(row[cut:]) for row in result[:nlow])
    top = rank([row[:cut] for row in result[:nlow]])
    bottom = rank([row[cut:] for row in result[nlow:]])
    assert top == b*comb(j, p+1)
    hit = comb(j, p)-comb(j-nz, p)
    assert bottom >= (r-int(defect))*hit
    assert bottom == r*hit-int(defect)*comb(j-nz, p-1)
    assert rank(result) >= top+bottom
    print(f"finite Schur projection mod 1000003: low={top}, high={bottom}, joint={rank(result)} PASS")


def star(k):
    """Exact finite lower bound for the single-center specialization."""
    out, m, p = k-1, k-2, 11
    left, right = 9, out
    while left < right:
        middle = (left+right)//2
        if 2*comb(middle, 9) >= comb(out, 9):
            right = middle
        else:
            left = middle+1
    u = left
    z = 63*out//1000
    r = comb(u, 9)
    assert u+z <= out and z <= m-1
    a2 = comb(out, 10) - r*z
    b = sum(comb(k, i) for i in range(3, 9))
    hits = (a2//comb(m-1, 2))*comb(p+1, 2)
    assert hits >= b
    low = b*comb(m-1, p+1)
    high = (r-comb(u, 8))*(comb(m-1, p)-comb(m-1-z, p))
    excess = F(low+high, comb(m, p)) - (1+k+comb(k, 2))
    return excess/comb(k, 9)


def partners():
    # Smaller subset analogue of the restricted incidence blocks in (4).
    from random import Random
    rng = Random(43)
    checks = 0
    for level, u, n in [(2, 7, 9), (3, 9, 11), (4, 10, 11)]:
        large = list(combinations(range(u), level))
        small = [v for v in combinations(range(n), level) if max(v) >= u]
        assert len(small) <= len(large)
        for _ in range(3):
            rng.shuffle(large)
            rng.shuffle(small)
            for z in range(u, n):
                inc = [[int(set(v).issubset(s+(z,))) +
                        int(i < len(small) and set(small[i]).issubset(s+(z,)))
                        for i, v in enumerate(large)] for s in large]
                disturbances = sum(z in v and max(set(v)-{z}) < u for v in small)
                assert disturbances == comb(u, level-1)
                assert rank(inc) >= len(large)-disturbances
                checks += 1
    print(f"restricted incidence blocks: {checks} PASS")


if __name__ == "__main__":
    eta, c, beta = F(37, 500), F(299, 25), F(1, 2)
    assert (1-eta)**9 > beta
    capacity = c*c*(1-10*eta*beta)/90
    assert capacity == F(10012912, 10000000) > 1
    taylor = sum((c*eta)**j/factorial(j) for j in range(6))
    lower = 9/c+beta*(1-1/taylor)
    assert lower > F(104609, 100000)
    print(f"capacity={capacity}, strict lower bound={lower} PASS")
    star_eta = F(63, 1000)
    assert (1-star_eta)**9 > beta
    assert (1-5*star_eta)*11*12/90 == F(1507, 1500) > 1
    star_limit = F(3, 4) + beta*(1-(1-star_eta)**11)
    assert star_limit > F(100559, 100000)
    finite = star(10**6)
    assert 1 < finite < star_limit
    print(f"single star at k=1000000: certified excess / M >= {float(finite):.7f} (rounded)")
    partners()
    sample(False)
    sample(True)
