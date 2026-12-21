"""Finite exact checks. Standard Python, no external packages or files."""
from fractions import Fraction as F
from itertools import combinations, product

q, h, lam = -8, -6, 1 << 32
g = F(-2, 9)


def val2(x):
    x = F(x)
    if not x:
        return 10**9
    a, b = abs(x.numerator), x.denominator
    return (a & -a).bit_length() - (b & -b).bit_length()


def moments(k):
    p = F(1024)
    a, b = 1-(k+18)*g, 2*g
    t = -b*p/(b-a*p)
    w = (g**9*(b-a*t)/(p-t), g**9*(a*p-b)/(p-t))
    mu = (-4*g**9*t/(p-t), 4*g**9*p/(p-t))
    assert all(val2(x) == 0 for x in w)
    assert all(val2(x) == 10 for x in mu)
    assert all(val2(4-m/s) >= 2 for m,s in zip(mu,w))
    for j, target in enumerate((4*g**9, 0, -4*g**9*p*t)):
        assert mu[0]*p**j+mu[1]*t**j == target
    eta = g**9*p*t*h**20
    assert eta > 0 and val2(eta) == 49
    return eta, p, t, mu


def incidence(k):
    sets = lambda n: [sum(1<<i for i in a) for a in combinations(range(k), n)]
    top, mid, low = sets(10), sets(9), sets(8)
    eta, p, t, mu = moments(k)
    both = top+mid
    L = [[h**u.bit_count()*int(u & s == u) for u in both] for s in mid]
    Z = []
    for row,s in enumerate(mid):
        z = []
        for j,u in enumerate(both):
            a = sum(u & v == u and s & v == s for v in top)
            b = sum(u & v == u and s & v == v for v in low)
            value = F(k*L[row][j] - (a+b)*h**u.bit_count(), 2)
            if u in top:
                assert value == -F(h**10, 2)*int(u & s == s)
            else:
                assert value == F(h**9, 2)*(9*int(s == u)-int((s^u).bit_count() == 2))
            z.append(value)
        Z.append(z)
    # Directly form the two-node contribution, without the moment simplification.
    nodes = [[[l+x*v for l,v in zip(a,b)] for a,b in zip(L,Z)] for x in (p,t)]
    for i,u in enumerate(both):
        for j,v in enumerate(both):
            val = F(4*q**u.bit_count()*int(i == j))
            val -= sum(w*sum(row[i]*row[j] for row in mat) for w,mat in zip(mu,nodes))
            assert val2(val) >= 32
            if u in top and v in top:
                assert val == lam*int(i == j)+eta*sum(s & u == s and s & v == s for s in mid)
            else:
                assert val2(val) >= 47
    print(f'k={k}: full K on 10 and 9, {len(both)**2} entries, PASS')


def wronskian_test():
    # For l=2, p=5 would also work; 7 gives a larger field.  Find the null
    # space of the nine scalar tests, and check every nonzero element.
    l, p = 2, 7
    equations = []
    for deriv, count in [(False,2*l+1),(True,2*l)]:
        for t in range(count):
            x = [pow(t,i,p) for i in range(l+1)]
            y = [v + (i*t**(i-1) if deriv and i else 0) for i,v in enumerate(x)]
            equations.append([a*b % p for a in x for b in y])
    def reduce_mod(rows):
        mat = [r[:] for r in rows]
        piv = []
        for c in range(len(mat[0])):
            u = len(piv)
            k = next((j for j in range(u,len(mat)) if mat[j][c] % p), None)
            if k is None:
                continue
            mat[u], mat[k] = mat[k], mat[u]
            a = pow(mat[u][c], -1, p)
            mat[u] = [b*a % p for b in mat[u]]
            for j in range(len(mat)):
                if j != u:
                    mat[j] = [(v-mat[j][c]*w) % p for v,w in zip(mat[j],mat[u])]
            piv.append(c)
        return piv, mat
    piv, mat = reduce_mod(equations)
    free = [i for i in range(9) if i not in piv]
    total = 0
    for values in product(range(p),repeat=len(free)):
        if not any(values):
            continue
        z = [0]*9
        for i,v in zip(free,values):
            z[i] = v
        for i,row in zip(piv,mat):
            z[i] = -sum(row[j]*z[j] for j in free) % p
        assert all(sum(a*b for a,b in zip(row,z)) % p == 0 for row in equations)
        assert len(reduce_mod([z[:3],z[3:6],z[6:]])[0]) == 3
        total += 1
    print(f'Wronskian: l={l}, prime={p}, rank of tests={len(piv)}, nonzero null matrices of rank 3={total}, PASS')


def prime_test():
    # Every nonzero 2 by 2 mixed coefficient matrix up to multiplication
    # by a field unit. The sample table has a stronger distance than needed.
    p, n = 23, 17
    table = [[pow(t,i,p) for t in range(2,n+2)] for i in (1,2,3)]
    total = 0
    worst = []
    for X,Y in combinations(table,2):
        assert all(x != y for x,y in zip(X,Y))
        largest = 0
        for i in range(4):
            for tail in product(range(p),repeat=3-i):
                a,b,c,d = (0,)*i + (1,) + tail
                zeros = sum((a+b*y+c*x+d*x*y) % p == 0 for x,y in zip(X,Y))
                largest = max(largest,zeros)
                total += 1
        worst.append(largest)
    assert max(worst) <= 8
    print(f'Finite-field test: p={p}, N={n}, cases={total}, max zeros={worst}, PASS')


def weighted_test():
    # For d=2, projective rank-2 forms have no left/right zero vector.
    # All four-row minors nonzero => at most three vanishing evaluations.
    # Rank-1 forms have at most one zero on each side, total cost <=2.
    from random import Random
    from itertools import permutations
    rng = Random(1778)
    p,n = 1000003,14
    perm = list(permutations(range(4)))
    sign = [(-1)**sum(v[i] > v[j] for i,j in combinations(range(4),2))
            for v in perm]
    table = [rng.sample(range(p),n) for _ in range(3)]
    count = 0
    for X,Y in combinations(table,2):
        assert all(x != y for x,y in zip(X,Y))
        rows = [(1,x,y,x*y%p) for x,y in zip(X,Y)]
        for a,b,c,d in combinations(rows,4):
            det = sum(e*a[i]*b[j]*c[k]*d[l] for e,(i,j,k,l) in zip(sign,perm))
            assert det % p
            count += 1
    print(f'Weighted test: d=2, N={n}, p={p}, {count} nonzero four-row minors, deficit <=3, PASS')


def valuation(x,p):
    if not x:
        return 10**9
    if isinstance(x,F):
        return valuation(x.numerator,p)-valuation(x.denominator,p)
    v = 0
    while x%p == 0:
        x //= p
        v += 1
    return v


def balance():
    import random
    rng = random.Random(6021)
    p = 23
    total = 0
    for d in [2,3,5,11]:
        for _ in range(50):
            L = [[F(rng.randrange(-4,5))*F(p)**rng.randrange(-5,6)
                  for _ in range(2*d)] for _ in range(2)]
            def det(i,j):
                return L[0][i]*L[1][j]-L[1][i]*L[0][j]
            val = lambda i,j: valuation(det(i,j),p)
            r1 = min(val(i,j) for i,j in combinations(range(d),2))
            r2 = min(val(i,j) for i,j in combinations(range(d,2*d),2))
            w,u,v = min((val(i,j),i,j) for i in range(d) for j in range(d,2*d))
            if w == 10**9:
                continue
            assert r1+r2 >= 2*w
            h = max(w-r1,min(0,r2-w))
            for row in L:
                for i in range(d):
                    row[i] *= F(p)**h
            T = [[det(j,v)/det(u,v) for j in range(2*d)],
                 [det(u,j)/det(u,v) for j in range(2*d)]]
            assert min(valuation(e,p) for row in T for e in row) == 0
            assert T[0][u] == T[1][v] == 1 and T[1][u] == T[0][v] == 0
            total += 1
    print(f'Rational mixed-pivot changes: {total} cases, PASS')


if __name__ == '__main__':
    for k in range(10,257):
        moments(k)
    print('Moment identities k=10..256, PASS')
    incidence(10)
    incidence(11)
    wronskian_test()
    prime_test()
    weighted_test()
    balance()
