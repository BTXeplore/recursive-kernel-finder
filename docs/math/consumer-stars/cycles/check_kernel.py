"""Test the saturation argument of freeweights.md on small exact matrices.

These tests concern the rank lemma after elimination, not tensor minimality.
Uses rational arithmetic and the Python standard library.
"""
from fractions import Fraction as Q
from itertools import combinations
from random import Random


def v2(x):
    def low(n):
        return (n & -n).bit_length()
    return low(x.numerator) - low(x.denominator)


def reduce_rows(rows, saturated=False):
    a = [list(map(Q, r)) for r in rows]
    piv = []
    while len(piv) < len(a):
        t = len(piv)
        if saturated:
            candidates = ((v2(x), j, i) for i in range(t,len(a))
                          for j,x in enumerate(a[i]) if x)
            _, j, i = min(candidates, default=(None, None, None))
        else:
            j, i = next(((j,i) for j in range(len(a[0]))
                         if j not in piv for i in range(t, len(a)) if a[i][j]),
                        (None, None))
        if j is None:
            break
        a[i], a[t] = a[t], a[i]
        p = a[t][j]
        a[t] = [x/p for x in a[t]]
        for i in range(len(a)):
            if i != t and a[i][j]:
                p = a[i][j]
                a[i] = [x-p*y for x,y in zip(a[i], a[t])]
        piv.append(j)
    return a[:len(piv)], piv


def null(rows, n):
    base, piv = reduce_rows(rows)
    for j in range(n):
        if j not in piv:
            v = [Q(0)]*n
            v[j] = Q(1)
            for row,p in zip(base,piv):
                v[p] = -row[j]
            yield v


def modspace(rows):
    a,piv = reduce_rows(rows, True)
    assert all(x.denominator%2 for row in a for x in row)
    return [tuple(x.numerator%2 for x in row) for row in a], set(piv)


def exercise(seed, dependent=False):
    rng = Random(seed)
    d, k = 3, 6
    vert = set(range(k))
    edges = [{j,(j+1)%k} for j in range(k)]
    pairs = [(set(s), vert-set(s)) for s in combinations(range(1,k),d)]
    rng.shuffle(pairs)
    h = len(pairs)
    ts = list(map(set,combinations(range(k),d-1)))
    columns = []
    for T in ts:
        for e in edges:
            col = []
            for S,partner in pairs:
                a = int(T <= S)*(len(S & e)%2)
                if T <= partner:
                    a = int(0 in e) if dependent else Q(rng.randrange(1,32,2), 2**rng.randint(1,9))
                col.append(Q(a))
            if dependent:
                assert sum(col)%2 == 0
                col[0] -= sum(col)
                # Keep a nonzero rational left kernel while putting arbitrarily
                # deep powers of two in the unrestricted partner positions.
                free = [j for j,(_,b) in enumerate(pairs) if T <= b]
                if len(free) >= 2:
                    a,b = rng.sample(free,2)
                    shift = Q(1,2**rng.randrange(1,33))
                    col[a] += shift
                    col[b] -= shift
                assert not sum(col)
            columns.append(col)
    L = list(null(columns, h))
    if dependent:
        assert len(L) >= 1
    assert any(x.denominator > 1 for col in columns for x in col)
    # Non-unit changes of basis must not destroy the reduced dimension.
    basis,piv = modspace([[x*2**(i+1) for x in row] for i,row in enumerate(L)])
    assert len(piv)==len(L)
    cost=0
    for T in ts:
        A = {i for i,(s,_) in enumerate(pairs) if T<=s}
        B = {i for i,(_,s) in enumerate(pairs) if T<=s}
        constraints = [[int(i==j) for j in range(h)] for i in B]
        local,_ = modspace(null(columns+constraints, h))
        assert len(local)>=len(L)-len(B)
        for x in local:
            assert all(x[i]==0 for i in B)
            assert all(sum(x[i]*len(e & pairs[i][0]) for i in A)%2==0 for e in edges)
        assert len(piv & (A|B)) <= len(B)+1
        cost+=len(piv & (A|B))
    assert (2*d-1)*len(piv) <= cost <= d*h+len(ts)
    return len(basis)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert list(null([[1,Q(1,2)],[2,1]],2))  # naive triangular reduction fails
    for dep in (False, True):
        print("dependent",dep,"left nullities",[exercise(i,dep) for i in range(6)])
    print("PASS exact left-kernel checks")
