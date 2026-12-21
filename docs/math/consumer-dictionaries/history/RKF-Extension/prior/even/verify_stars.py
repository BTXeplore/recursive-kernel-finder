"""Run with python -I -B -S verify_stars.py. No third-party dependencies.

The full test forms the normalized commutator by sparse matrix action on all
layers, without using its block expansion.  The other tests check incidence,
the obstruction for general even lifts, and precision in the upper bound.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb
from random import Random

q, h = -8, -6


def layer(k, d):
    return [sum(1 << i for i in s) for s in combinations(range(k), d)]


def bits(s):
    while s:
        p = s & -s
        yield p
        s ^= p


def add(out, key, x):
    out[key] = out.get(key, 0) + x


def apply(columns, x, modulus=64):
    out = {}
    for j, v in x.items():
        for i, w in columns[j].items():
            add(out, i, w*v)
    return {i: w % modulus for i, w in out.items() if w % modulus}


def full_slice(states, top, d, edges, rng, variant, mask, modulus=64):
    """Return D^{-1} M'_z mod 64. Bits, rather than bit indices, label edges."""
    columns = {}
    for s in states:
        out, flip, err = {}, {}, {}
        for (i, j), w in edges.items():
            # Form A_i A_j before imposing the degree cutoff.
            col = {s: w}
            for p in (j, i):
                nxt = {}
                for t, c in col.items():
                    if t & p:
                        add(nxt, t ^ p, q*c)
                        add(nxt, t, h*c)
                    else:
                        add(nxt, t | p, c)
                col = nxt
            for t, c in col.items():
                if t.bit_count() <= d:
                    add(out, t, c)
            if s.bit_count() == d:
                if bool(s & i) != bool(s & j):
                    add(flip, s ^ i ^ j, w)
                if variant == 'cancel' and s & i and s & j:
                    # epsilon times the transpose of L_z
                    for p in (i, j):
                        for t in bits(mask ^ (s ^ p)):
                            add(err, (s ^ p) | t, w)
        if s.bit_count() == d:
            for t, w in flip.items():
                add(out, t, 8*w)
            for t, w in err.items():
                add(out, t, 8*w)
            if variant == 'diagonal':
                add(out, s, rng.randrange(8)*8)
        # Nonsymmetric noise in every type of row/column block.
        for pool in (top, states, states):
            t = rng.choice(pool)
            mult = 4 if t.bit_count() == s.bit_count() == d else 1
            add(out, t, 4*q**(d-t.bit_count())*mult*rng.randint(-21, 21))
        columns[s] = {i: w % modulus for i, w in out.items() if w % modulus}
    return columns


def comm_top(k, d, x, y, variant, seed):
    """Compute the full pivot-normalized commutator on every top column."""
    mask = (1 << k) - 1
    rng = Random(seed)
    states = [s for j in range(d+1) for s in layer(k, j)]
    top = layer(k, d)
    # D^{-1}D'=I+J. The D^{-1} factors have already been absorbed.
    J = {}
    for s in states:
        col = {}
        for pool in (states, top, top):
            t = rng.choice(pool)
            add(col, t, 4*q**(d-t.bit_count())*rng.randint(-9, 9))
        J[s] = {i: w % 64 for i, w in col.items() if w % 64}
    X = full_slice(states, top, d, x, rng, variant, mask)
    Y = full_slice(states, top, d, y, rng, variant, mask)

    def action(matrix, v):
        # (I+J)^{-1}=I-J+J^2 mod 64, since J is divisible by 4.
        u = apply(matrix, v)
        a = apply(J, u)
        b = apply(J, a)
        for i, w in a.items():
            add(u, i, -w)
        for i, w in b.items():
            add(u, i, w)
        return {i: w % 64 for i, w in u.items() if w % 64}

    out = {}
    for s in top:
        ab = action(X, action(Y, {s: 1}))
        ba = action(Y, action(X, {s: 1}))
        for t in top:
            val = (ab.get(t, 0) - ba.get(t, 0)) % 64
            assert val in (0, 32), (s, t, val)
            out[t, s] = val // 32
    return out


def incidence(s, edges):
    row = set()
    for (i, j), w in edges.items():
        if w % 2 and s & i and s & j:
            row.symmetric_difference_update((s ^ i, s ^ j))
    return row


def check_full(k, d):
    top = layer(k, d)
    leaves = [1 << j for j in range(2, k)]
    x, y = ({(a, j): 1 for j in leaves} for a in (1, 2))
    p = [s for s in top if s & 3 == 1]
    assert len(p) == comb(k-2, d-1)
    for variant in ('canonical', 'diagonal', 'cancel'):
        out = comm_top(k, d, x, y, variant, 20261217 + k)
        l, r = ({s: incidence(s, e) for s in top} for e in (x, y))
        for s in top:
            for t in top:
                val = (len(l[s] & r[t]) + len(r[s] & l[t])) % 2
                assert out[s, t] == (0 if variant == 'cancel' else val)
        for s in p + [t ^ 3 for t in p]:
            for t in p + [u ^ 3 for u in p]:
                assert out[s, t] == int(variant != 'cancel' and s ^ t == 3)
    print(f'full pivot k={k} top={d} tested rank={2*len(p)} and cancellation')


def check_all_edges(k, d):
    # Check all edge pairs on all ordered pairs of top indices, independently
    # building the commutator of Q with epsilon times L^t.
    top = layer(k, d)
    edges = list(combinations([1 << i for i in range(k)], 2))
    down = {s: {s ^ i for i in bits(s)} for s in top}
    rows = [{s: incidence(s, {e: 1}) for s in top} for e in edges]
    for s in top:
        for t in top:
            if (s ^ t).bit_count() > 2:
                # No common predecessor in layer d-1, so every product is zero.
                continue
            triples = [(r[s], r[t], bool(r[s]) ^ bool(r[t])) for r in rows]
            for (us, ut, a), (vs, vt, b) in combinations(triples, 2):
                val = len(us & vt) + len(vs & ut)
                val += a * len(down[s] & vt) + b * len(down[s] & ut)
                assert val % 2 == 0
    print(f'cancellation k={k} top={d}: all {comb(len(edges), 2)} edge pairs')


def check_overlaps():
    # A shared leaf contributes one intersection. Disjoint leaves can also
    # contribute individually. After summation the latter occur 9*8 times.
    for k in range(11, 18):
        bg = [s << 2 for s in layer(k-2, 9)]
        common = sum(1 for s in bg if s & 4)
        assert common == comb(k-3, 8)
        for s in bg:
            a = incidence(s | 1, {(1, j): 1 for j in bits(s)})
            b = incidence(s | 2, {(2, j): 1 for j in bits(s)})
            assert a & b == {s}
            assert not incidence(s | 1, {(2, j): 1 for j in bits(s)})
            assert not incidence(s | 2, {(1, j): 1 for j in bits(s)})
        print(f'k={k} fixed shared pair={2*common} two stars={2*len(bg)}')


def v2(x):
    x = F(x)
    a, b = abs(x.numerator), x.denominator
    assert a
    return (a & -a).bit_length() - (b & -b).bit_length()


def check_upper():
    c = F(q, h*h)
    assert c**10*h**20 == q**10
    # A tenth coordinate in Z_S is +/-3 h^9. Its contribution is invisible
    # even when lifting the top x top tensor from 32 to 34 bits.
    assert v2(3*h**9) == 9
    for k in range(11, 513):
        a, b, p = 1-(k+18)*c, 2*c, 1024
        t = -b*p/(b-a*p)
        r, s = c**9*(b-a*t)/(p-t), c**9*(a*p-b)/(p-t)
        assert min(v2(r), v2(s)) >= 0
        assert r+s == c**9*a and r*p+s*t == c**9*b
        assert r*p*p+s*t*t == 0
        assert v2(r*p**3+s*t**3) == 31
        assert v2((r*p**3+s*t**3)*(3*h**9)**2) >= 34
    print('upper bound: exact rational moments and top precision k=11..512')


def check_shadow(k, d):
    # An independent test of both rectangular blocks in shadow.md (C).
    # R is D^{-1}M. To read the 9,10 block, retain an extra factor |q|.
    rng = Random(k+57)
    modulus = 128
    states = [s for j in range(d+1) for s in layer(k, j)]
    top = layer(k, d)
    keep = [s for s in top if not s & 1]
    centres = (2, 4)
    low = [s for s in layer(k, d-1) if not s & 7]
    edges = {}
    for j in centres:
        for t in bits(((1 << k)-1) ^ j):
            add(edges, tuple(sorted((j, t))), 1)
    Y = full_slice(states, top, d, edges, rng, 'cancel', (1 << k)-1, modulus)
    X, J, H = {}, {}, {}
    for s in states:
        col = {s ^ 1: q, s: h} if s & 1 else ({s | 1: 1} if s.bit_count() < d else {})
        err, pivot = {}, {}
        for pool in (top, top, states, states):
            add(err, rng.choice(pool), rng.randrange(32))
            t = rng.choice(pool)
            add(pivot, t, 4*q**(d-t.bit_count())*rng.randrange(32))
        if s in keep:
            H[s] = {t for t in err if err[t] % 2 and t in keep}
        for t, w in err.items():
            add(col, t, 4*q**(d-t.bit_count())*w)
        X[s], J[s] = col, pivot

    def normalized(mat, vector):
        power = apply(mat, vector, modulus)
        result = dict(power)
        for sign in (-1, 1, -1):
            power = apply(J, power, modulus)
            for t, c in power.items():
                add(result, t, sign*c)
        return result

    def comm(s):
        a = normalized(X, normalized(Y, {s: 1}))
        b = normalized(Y, normalized(X, {s: 1}))
        return {t: (a.get(t, 0)-b.get(t, 0)) % modulus for t in a.keys() | b.keys()}

    assert low and keep
    for s in low:
        col = comm(s)
        for t in keep:
            want = sum(t in H[s | j] for j in centres) % 2
            assert col.get(t, 0) % 16 == 8*want
    for t in keep:
        col = comm(t)
        for s in low:
            want = sum(((s | j) in H[t]) ^ ((s | j) == t) for j in centres) % 2
            assert col.get(s, 0) % 128 == 64*want
    print(f'mixed stars k={k} top={d}: both orientations with random pivot')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    check_overlaps()
    for k, d in ((7, 4), (11, 10), (12, 10)):
        check_full(k, d)
        check_all_edges(k, d)
    check_upper()
    for k, d in ((8, 4), (12, 10), (13, 10)):
        check_shadow(k, d)
    print('PASS')
