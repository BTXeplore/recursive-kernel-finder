"""Exact local checks for shift.md. Run python -I -B -S -Werror check_shift.py."""
from itertools import product

P = ((0,1,0,0), (0,0,0,1), (1,1,1,1), (0,1,0,1), (1,0,1,0))
Q = ((0,1,0,0), (0,0,0,1), (1,1,1,1), (1,0,1,0), (0,1,0,1))
T = ((1,0,0,0,0), (0,1,0,0,0), (0,0,1,0,0), (1,1,0,1,1))
E = (1,1,2,2,*range(3,13))
modes = {
    "C": (((1,0),(1,0)), ((0,1),(0,1))),
    "U": (((1,0),(1,1)), ((-1,1),(0,1))),
    "V": (((1,1),(1,0)), ((0,1),(-1,1))),
    "P": (((1,1),(1,1)), ((1,-1),(1,-1))),
}


def vector(matrix, block, coeff):
    return tuple(sum(row[2*block+i]*coeff[i] for i in range(2)) for row in matrix)


def encode(bits):
    return sum((b % 2) << i for i,b in enumerate(bits))


def span(cols):
    weights = {0: 0}
    for i,col in enumerate(cols):
        weights.update({v ^ col: w | (1 << i) for v,w in weights.items()})
    return weights


def obs(left, right):
    return tuple(left[4+i] * right[9+i] for i in range(5))


def exact(w, f):
    n = 14
    H, k = 1 << (w+f-1), max(1,f)
    X = [[int(i == j) for j in range(n)] for i in range(n)]
    Y = [r.copy() for r in X]
    for i in range(5):
        X[4+i][:4] = [H*x for x in P[i]]
        Y[9+i][:4] = Q[i]
    spaces = []
    for omit, labels in enumerate(("PC", "CP", "UV", "CC", "CC")):
        terms = []
        for block, name in enumerate(labels):
            for x,y in modes[name]:
                weight = 1 << (k - int(name == "P"))
                terms.append((vector(X,block,x), vector(Y,block,y), weight, (block+1)*weight))
        if omit == 4:
            x,y = modes["P"][0]
            terms.append((vector(X,0,x), vector(Y,0,y), 0, 0))
        for j in range(4,n):
            left = [r[j] for r in X]
            right = [r[j] for r in Y]
            assert obs(left,right) == (0,)*5
            terms.append((left, right, 1 << f, E[j] << f))
        assert len(terms) == n + int(omit == 4)
        # Both exact anchors, computed independently at every matrix entry.
        for i,j,a in product(range(n),range(n),range(2)):
            want = sum(X[i][l]*Y[j][l]*(E[l] if a else 1)*
                       (1 << (k if l < 4 else f)) for l in range(n))
            got = sum(t[0][i]*t[1][j]*t[2+a] for t in terms)
            assert want == got
        masked = [obs(t[0],t[1]) for t in terms]
        assert all(x % H == 0 for row in masked for x in row)
        words = span(encode(x // H for x in row) for row in masked)
        if omit < 4:
            spaces.append(set(words))
        for j,row in enumerate(T):
            if j == omit:
                assert encode(row) not in words
                continue
            bits = words[encode(row)]
            for i in range(5):
                value = sum(m[i] for l,m in enumerate(masked) if (bits >> l) & 1)
                assert (value - H*row[i]) % (2*H) == 0
    assert set.intersection(*spaces) == {0}
    print(f"w={w} f={f} 4 local exact witnesses, joint 15 terms, common image zero")


def binary_exhaustion():
    # A nonzero mod-2 rank-one 2x2 matrix is encoded row-major by four bits.
    rank_one = [r for r in range(1,16)
                if ((r & 1)*(r >> 3)) == (((r >> 1)&1)*((r >> 2)&1))]
    assert len(rank_one) == 9
    # Dependent pairs cannot fill four target dimensions. For independent
    # pairs repeated division of the exact anchor forces R+S=I mod 2.
    pairs = [(x,y) for x,y in product(rank_one,repeat=2) if (x ^ y) == 9]
    assert len(pairs) == 6
    def project(block, r):
        return encode(sum(P[i][2*block+a]*((r >> (2*a+b))&1)*Q[i][2*block+b]
                          for a,b in product(range(2),repeat=2)) for i in range(5))
    clean = 0
    wanted = set(span(map(encode,T)))
    assert len(wanted) == 16
    for a,b in product(pairs,repeat=2):
        cols = [project(0,x) for x in a] + [project(1,x) for x in b]
        if all(c in wanted for c in cols):
            assert set(a) == set(b) == {1,8}
            clean += 1
        assert not wanted.issubset(span(cols))
    assert clean == 4
    print("9 binary rank-one directions, 6 ordered independent pairs per block,")
    print("36 ordered combinations, 4 with no nuisance, 0 joint solutions")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    binary_exhaustion()
    for w,f in ((1,0),(4,0),(32,0),(32,1),(32,17),(32,32)):
        exact(w,f)



def check_many(m):
    """Binary verification of the mask construction and all deletion windows."""
    a = [1 << i for i in range(m)]
    c = [1 << (m+j) for j in range(m-1)]
    d, z = 1 << (2*m-1), 1 << (2*m)
    goals = a+c+[sum(a)+d]
    def read(i, term):
        x,y = term
        # Evaluate the actual mask rows before the mod-two change of coordinates.
        first = [int(i == j)*x[1]*y[1] for j in range(m)]
        second = [int(i in (j,m-1))*sum(x)*sum(y) for j in range(m-1)]
        return encode(first+second+[x[1]*y[0],x[0]*y[1]+x[1]*y[0]])
    def reduce_column(pivots, x):
        while x and x.bit_length() in pivots:
            x ^= pivots[x.bit_length()]
        return x
    def basis(cols):
        pivots = {}
        for col in cols:
            x = reduce_column(pivots, col)
            if x:
                pivots[x.bit_length()] = x
        return pivots
    assert len(basis(goals)) == 2*m
    for omit in range(2*m+1):
        tags = ["C"]*m
        if omit < m:
            tags[omit] = "P"
        elif omit < 2*m-1:
            tags[omit-m], tags[-1] = "U", "V"
        cols = [read(i,term) for i,name in enumerate(tags) for term in modes[name]]
        if omit == 2*m:
            cols.append(read(0,modes["P"][0]))
        pivots = basis(cols)
        assert len(pivots)-int(any(x & z for x in cols)) == 2*m-int(omit < 2*m)
        missing = [j for j,g in enumerate(goals) if reduce_column(pivots,g)]
        assert missing == ([omit] if omit < 2*m else [])
    return 2*m+1


if __name__ == "__main__":
    print(sum(check_many(m) for m in range(2,21)),
          "binary deletion/joint witnesses passed for 2..20 repeated blocks")
