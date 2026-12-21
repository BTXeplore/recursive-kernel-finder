"""Exact 57 x 57 trial. Run as python -B verify38.py (Python 3.10+ and NumPy)."""
from pathlib import Path
from itertools import combinations, permutations
from math import gcd
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / 'RKF-Nonlocal'))
import verify_all as va
from next_bit import kernel, rank, check


def rational_rank(A):
    # Exact elimination over Z with primitive rows, using Python arbitrary integers.
    basis = {}
    for row in A.tolist():
        while any(row):
            i = next(i for i, a in enumerate(row) if a)
            d = gcd(*row)
            row = [a // d for a in row]
            if i not in basis:
                basis[i] = row
                break
            b = basis[i]
            row = [b[i]*z-row[i]*w for z, w in zip(row, b)]
    return len(basis)


def smith8(A):
    """Three successive counts of unit pivots, after removing earlier units."""
    counts = []
    for m in (8, 4, 2):
        A = A % m
        t = 0
        while True:
            r, c = np.nonzero(A[t:, t:] % 2)
            if not len(r):
                break
            i, j = t+r[0], t+c[0]
            A[[t, i]] = A[[i, t]]
            A[:, [t, j]] = A[:, [j, t]]
            A[t] = (A[t]*pow(int(A[t, t]), -1, m)) % m
            A[t+1:] = (A[t+1:]-A[t+1:, t, None]*A[t]) % m
            t += 1
        counts.append(t)
        assert not np.any(A[t:, t:] % 2)
        A = A[t:, t:] // 2
    return tuple(counts)


def toggles():
    changes = json.loads((HERE / 'toggles.json').read_text(encoding='utf8'))
    mask = np.zeros((64,)*3, dtype=np.int64)
    count = 0
    for a, rows in changes.items():
        for b, cols in rows.items():
            for c in cols:
                triple = int(a), int(b), c
                assert not mask[triple]
                for placement in permutations(triple):
                    mask[placement] = 1
                count += 1
    assert count == 296 and mask.sum() == 1698
    return mask


def main():
    va.rng = np.random.default_rng(914)
    tr = va.Trial(6, 4)
    V = tr.J + [i for i in range(64) if i.bit_count() <= 2]
    n = len(V)
    assert n == 57
    sizes = np.array([i.bit_count() for i in range(64)])
    h = (-2)**sizes[V]  # 16H

    # Build the previous binary representative on all 64^3 triples.
    old = np.zeros((64,)*3, dtype=np.int64)
    J = np.ix_(tr.J, tr.J)
    for i, e in enumerate(np.eye(64, dtype=np.uint8)):
        old[i][J] = (tr.Z.T @ tr.adjusted(e) @ tr.Z) % 2
        if i not in tr.J:
            old[:, i, :][J] = old[:, :, i][J] = old[i][J]
    new = old ^ toggles()
    for T in (old, new):
        assert np.array_equal(T, T.swapaxes(0, 1))
        assert np.array_equal(T, T.swapaxes(0, 2))
        r, s, u = np.nonzero(T)
        assert np.all(sizes[r]+sizes[s]+sizes[u] >= 9) and not T[0].any()
    # Direct product of local table divided by 2^(number of occurrences).
    sel = np.ix_(range(64), V, V)
    labels = np.arange(64)
    target = np.ones((64, n, n), dtype=np.int64)
    for bit in range(6):
        a, b, c = np.ix_(*[((labels >> bit) & 1)[v] for v in [range(64), V, V]])
        target *= np.array([1, 0, -2, 6])[a+b+c]
    assert np.array_equal(target[0], np.diag(h))

    def operators(T):
        gram = target + 32*T[sel]   # 16B
        assert not (gram % h[None, :, None]).any()
        X = gram // h[None, :, None]
        assert np.max(abs(X)) <= 2048
        return X

    X, Y = operators(old), operators(new)
    assert np.array_equal(X % 2, Y % 2)
    for i, j in ((7, 25), (25, 7)):
        D = (new[i]-old[i])[np.ix_(V, V)]
        assert not D[:, [s for s, v in enumerate(V) if v & j == j]].any()
        assert not (D @ X[j] % 2).any()

    def matrix(C, i, j):
        raw = h[:, None]*(C[i]@C[j]-C[j]@C[i])
        assert not (raw % 32).any() and np.array_equal(raw.T, -raw)
        return raw // 32

    def profile(C):
        A = matrix(C, 7, 25)
        N = kernel(np.vstack((A, C[7], C[25])))
        t, u, w = smith8(A)
        assert (t, u, t+u) == check(A)
        assert not ((N.T@A@N) % 2).any()
        return (t, u, w, rational_rank(A), N.shape[1], rank(N.T@A@N//2)), N

    p, N = profile(X)
    q, R = profile(Y)
    assert np.array_equal(matrix(X, 7, 25) % 2, matrix(Y, 7, 25) % 2)
    assert np.array_equal(N, R)
    assert p == (14, 38, 4, 56, 42, 38) and q == (14, 0, 40, 54, 42, 0)
    print('v0 v1 v2 rank_Q dim_N00 protected', p, '->', q)
    stats = []
    for i, j in combinations(range(64), 2):
        A, B = matrix(X, i, j) % 2, matrix(Y, i, j) % 2
        stats.append((rank(A), rank(B), np.array_equal(A, B)))
    a, b, eq = np.array(stats).T
    counts = tuple(map(int, (len(a), eq.sum(), (a == b).sum(), (a < b).sum(),
                             (a > b).sum(), a.max(), b.max())))
    assert counts == (2016, 757, 1442, 556, 18, 56, 56)
    print('pairs, same matrix, same rank, increased, decreased, max before/after', counts)


if __name__ == '__main__':
    main()
