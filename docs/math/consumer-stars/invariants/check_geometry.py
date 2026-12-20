"""Exact finite checks for density.md and ceiling.md. Requires SymPy."""
from itertools import combinations, combinations_with_replacement, product
from math import comb, isqrt
from random import Random

from sympy import Matrix, Rational, diag, eye, zeros


def wedge_matrix(comm, m, p, rows, cols):
    """Form the selected block of the eliminated Koszul matrix, signs included."""
    src = list(combinations(range(m), p - 1))
    dst = {v: i for i, v in enumerate(combinations(range(m), p + 1))}
    mat = zeros(len(dst) * rows, len(src) * cols)
    for (i, j), block in comm.items():
        for t, base in enumerate(src):
            if i in base or j in base:
                continue
            total = (i, j) + base
            parity = sum(a > b for a, b in combinations(total, 2))
            r = rows * dst[tuple(sorted(total))]
            mat[r:r + rows, t * cols:(t + 1) * cols] = (-1)**parity * block
    return mat


def weighted(m, a, b, p):
    # Build symmetric slices, not the closed-form wedge images.
    edges = list(combinations(range(m), 2))
    assignment = [edges[(s + 3) % len(edges)] for s in range(a)]
    slices = [zeros(a+b) for _ in range(m)]
    for s, (i, j) in enumerate(assignment):
        slices[i][s, s] = 1
        for q in range(b):
            slices[j][a+q, s] = slices[j][s, a+q] = (s+1)**q
    blocks = {}
    for i, j in edges:
        x, y = slices[i], slices[j]
        blocks[i, j] = (x*y - y*x)[a:, :a]
    actual = wedge_matrix(blocks, m, p, b, a).rank()
    expected = sum(min(b, sum(i in t and j in t for i, j in assignment))
                   for t in combinations(range(m), p+1))
    lower = comb(m, p+1) * min(b, (a // len(edges)) * comb(p+1, 2))
    assert actual == expected and actual >= lower
    return actual


def common_space(seed):
    # A cube sum on the double-high region plus an arbitrary symmetric
    # perturbation involving two low slots. All computations are over Q.
    rand = Random(seed)
    n = 10
    high = eye(n)[:, 1:]
    ell = eye(n).col_join(Matrix([[rand.randrange(1, 6) for _ in range(n)]]))
    low = eye(n)[:, 0]
    g = Matrix([rand.randrange(-2, 3) for _ in range(n)])

    def approx(z):
        return ell.T * diag(*(ell*z)) * ell

    def exact(z):
        return approx(z) + low*low.T*(g.T*z)[0] + (low*g.T + g*low.T)*z[0]

    p = Matrix([rand.randrange(1, 4) for _ in range(n)])
    x = Matrix([rand.randrange(-3, 4) for _ in range(n)])
    assert all(ell*p)
    d = exact(p)
    f = d.inv() * exact(x)
    # Require v, fv in H. The residual then lies in ann(ell H).
    residual = diag(*(ell*x))*ell - diag(*(ell*p))*ell*f
    ann = Matrix.hstack(*(ell*high).T.nullspace())
    constraints = low.T.col_join(low.T*f).col_join(ann.T*residual)
    e = Matrix.hstack(*constraints.nullspace())
    assert e.cols >= n - (ell.rows-n) - 3 and residual*e == zeros(ell.rows, e.cols)
    ranks = []
    for i in range(n):
        z = eye(n)[:, i]
        assert high.T * (exact(z)-approx(z)) * high == zeros(n-1)
        k = exact(x)*d.inv()*exact(z) - exact(z)*d.inv()*exact(x)
        assert k == f.T*exact(z) - exact(z)*f
        assert e.T*k*e == zeros(e.cols)
        ranks.append(k.rank())
    assert max(ranks) > 0
    return e.cols


def preserve_old_outputs():
    # L=<e0,e1>, H=<e4,...,e7>. The new span intersects H modulo L.
    n = 8
    unit = eye(n)
    e = [unit[:, i] for i in range(n)]
    z = [e[0]+e[4], e[1]+e[2]+e[6]]
    f = e[4]*e[4].T + (e[2]+e[6])*e[2].T
    g = unit-f
    assert g*e[0] == e[0] and g*e[1] == e[1]
    assert g[:4, 4:] == zeros(4) and g*z[0] == e[0] and g*z[1] == e[1]
    rng = Random(130)
    coeff = {ind: rng.randint(-7, 7) for ind in combinations_with_replacement(range(2, n), 3)
             if ind[1] < 4}

    def residual(a, b, c):
        return sum(coeff.get(tuple(sorted((i, j, k))), 0)*a[i]*b[j]*c[k]
                   for i, j, k in product(*[[l for l in range(n) if x[l]] for x in (a, b, c)]))

    cases = 0
    for a, b, c in product(e+z, repeat=3):
        delta = residual(a, b, c) - residual(g*a, g*b, g*c)
        assert delta == (residual(f*a, b, c) + residual(g*a, f*b, c) + residual(g*a, g*b, f*c))
        if a in e[:2]+z or (a in e[4:] and b in e[4:]):
            assert delta == residual(a, b, c)
        cases += 1
    return cases


def finite_bounds():
    # The inequality before passing to the limit for the growing edge family.
    readings = []
    for k in (100, 10_000, 1_000_000):
        t = isqrt(k)
        m = t*(k-t)-1
        a = comb(k, 9) + comb(k, 10)
        b = sum(comb(k, i) for i in range(3, 9))
        p = isqrt(90*m*m)//k
        increment = Rational(m-p, p+1)*min(b, (a//comb(m, 2))*comb(p+1, 2))
        readings.append((increment - 1 - k - comb(k, 2))/comb(k, 9))
    assert Rational(948, 1000) < readings[-1] < Rational(949, 1000)
    return [round(float(x), 7) for x in readings]



def local_delivery():
    """Test the simultaneous three-axis extension and the ordered error mask."""
    n, u, h = 7, 2, 2
    rng = Random(86)
    # In an adapted basis Z is first. We shrink H to keep it disjoint from Z.
    # One of these directions also belongs to the original high subspace.
    f = Matrix(n+2, n, lambda i, j: rng.randint(-3, 3))
    ell = f.copy()
    for i in range(ell.rows):
        ell[i, 0] = 0
        ell[i, -1] = 0
    low = {0, n-1}

    def target(i, j, k):
        # Symmetric extension with arbitrarily prescribed low-low values.
        if sum(l in low for l in (i, j, k)) >= 2:
            return (1+i+j+k)**2
        return sum(f[a, i]*f[a, j]*f[a, k] for a in range(f.rows))

    high_start = u+h-1
    high_stop = n-1
    g = ell.copy()
    g[:, :u] = f[:, :u]
    g[:, u:high_start] = zeros(g.rows, high_start-u)
    groups = {}
    for v in product(range(n), repeat=3):
        if min(v) >= u:
            continue
        i, j, k = v
        residual = target(*v) - sum(g[a, i]*g[a, j]*g[a, k] for a in range(g.rows))
        if not residual:
            continue
        x, y = next((x, y) for x, y in product(range(3), repeat=2)
                    if x != y and v[x] < u and not high_start <= v[y] < high_stop)
        values = groups.setdefault((x, y, v[x], v[y]), [0]*n)
        values[v[3-x-y]] = residual
    assert groups and len(groups) <= 6*u*(u+h)
    for v in product(range(n), repeat=3):
        if min(v) >= u:
            continue
        i, j, k = v
        recovered = sum(g[a, i]*g[a, j]*g[a, k] for a in range(g.rows))
        recovered += sum(values[v[3-x-y]] for (x, y, a, b), values in groups.items()
                         if v[x] == a and v[y] == b)
        assert recovered == target(*v)
    return len(groups)

if __name__ == "__main__":
    cases = [weighted(m, a, b, p)
             for m, a, b in [(3, 5, 2), (4, 13, 3), (5, 12, 4), (6, 16, 2)]
             for p in range(1, m)]
    print("Weighted wedge ranks:", cases)
    print("Common subspace dimensions:", [common_space(i) for i in range(4)])
    print("Preserved-output checks:", preserve_old_outputs())
    print("Ordered residual groups:", local_delivery())
    print("Finite lower bounds, rounded:", finite_bounds())
