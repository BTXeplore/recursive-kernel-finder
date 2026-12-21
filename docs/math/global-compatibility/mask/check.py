"""Exact integer checks for the varying-mask construction in README.md."""

from itertools import product


def nu2(x):
    assert x != 0
    return (x & -x).bit_length() - 1


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def outer(x, y):
    return [[a * b for b in y] for a in x]


def combine(weights, directions):
    """Sum rank-one directions with the specified integer numerator weights."""
    assert len(weights) == len(directions)
    n = len(directions[0])
    out = [[0] * n for _ in range(n)]
    for weight, matrix in zip(weights, directions):
        if weight:
            for i, row in enumerate(matrix):
                for j, value in enumerate(row):
                    out[i][j] += weight * value
    return out


def anchor_target(X, Y, diagonal):
    """Compute the complete anchor independently as X diag(diagonal) Y."""
    return [[sum(a * b * c for a, b, c in zip(row, diagonal, col))
             for col in zip(*Y)] for row in X]


def instance(w, f):
    evens = range(0, 2 << f, 2)
    half = 1 << (w - 1)
    observations = [
        ("C", (0, 1), (1, 0)),
        ("D", (half, 0), (0, 1)),
        ("F", (half, -half), (1, 1)),
        ("G", (0, 1 << (w + f)), (1, 0)),
    ]
    observations += [(a, (1, -a), (a, 1)) for a in evens]
    n = len(observations) + 2
    assert n == (1 << f) + 6
    X, Y = identity(n), identity(n)
    positions = {}
    for k, (label, row, col) in enumerate(observations):
        i, j = k + 2, 2 + (k + 1) % len(observations)
        assert i != j
        X[i][:2] = row
        Y[0][j], Y[1][j] = col
        positions[label] = (i, j)
    assert len(set(positions.values())) == n - 2
    return X, Y, positions, evens


def dictionary(X, Y, p):
    if p is None:
        P = [[1, -1], [0, 1]]
    else:
        P = [[p, p + 1], [1, 1]]
    (a, b), (c, d) = P
    det = a * d - b * c
    assert abs(det) == 1
    inverse = [[det * d, -det * b], [-det * c, det * a]]
    left, right = [list(col) for col in zip(*X)], Y.copy()
    for i in range(2):
        left[i] = [row[0] * P[0][i] + row[1] * P[1][i] for row in X]
        right[i] = [inverse[i][0] * u + inverse[i][1] * v
                    for u, v in zip(Y[0], Y[1])]
    return [outer(x, y) for x, y in zip(left, right)]


def check_certificates(w, f):
    X, Y, pos, evens = instance(w, f)
    n, L = len(X), 1 << w
    diagonal = [0, 0] + list(range(1, n - 1))
    anchors = [(diag, anchor_target(X, Y, diag))
               for diag in ([1] * n, diagonal)]
    special = {"C": 1, "D": 0, "F": 0}
    count = 0

    def certify(direction_list, shift, weights, mask):
        nonlocal count
        padded = weights + [0] * (len(direction_list) - len(weights))
        numerator = combine(padded, direction_list)
        for label, target in mask.items():
            i, j = pos[label]
            assert (numerator[i][j] - (target << shift)) % (L << shift) == 0
        count += 1
        return numerator

    # Each choice of p omits one ordinary slice. None omits the special one.
    for p in [*evens, None]:
        dirs = dictionary(X, Y, p)
        shift = 0 if p is None else f
        assert len(dirs) == n
        for diag, expected in anchors:
            actual = combine([x << shift for x in diag], dirs)
            assert actual == [[x << shift for x in row] for row in expected]
        if p is not None:
            certify(dirs, f, [p << f, (p + 1) << f], special)
        for a in evens:
            if a == p:
                continue
            if p is None:
                weights = [pow(a + 1, -1, L), 0]
            else:
                residue = -(a - p) * (a - p - 1)
                v = nu2(residue)
                assert v <= f
                factor = pow(residue >> v, -1, L) << (f - v)
                weights = [factor * p, factor * (p + 1)]
            result = certify(dirs, shift, weights, {a: 1, "G": 0})
            if p is not None and f and a == (p ^ (1 << f)):
                # The unobserved C entry has denominator exactly 2^f.
                i, j = pos["C"]
                assert result[i][j] % 2 == 1
        if p is None:
            # Reuse every previous pure-word output with zero last weight.
            i, j = pos["C"]
            dirs.append(outer(identity(n)[i], identity(n)[j]))
            certify(dirs, 0, [0] * n + [1], special)
    assert count == (len(evens) + 1) * len(evens) + 1
    return count


def check_residue_obstruction(f):
    modulus = 2 << f
    evens = range(0, modulus, 2)
    odds = range(1, modulus, 2)
    count = 0
    for h1, h2, h3 in product(odds, evens, odds):
        values = [(h2 + a * h1 - a * a * h3) % modulus for a in evens]
        assert values.count(0) == 1
        p = 2 * values.index(0)
        for a, value in zip(evens, values):
            if a != p:
                assert nu2(value) == nu2(a - p)
        if f:
            assert nu2(values[(p ^ (1 << f)) // 2]) == f
        count += 1
    return count


if __name__ == "__main__":
    for f in range(6):
        checked = sum(check_certificates(w, f) for w in (1, 4, 32))
        triples = check_residue_obstruction(f)
        print("PASS shift", f, "minimal conflict size", (1 << f) + 1,
              "masked outputs", checked, "residue triples", triples)
