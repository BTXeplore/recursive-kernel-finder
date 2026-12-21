"""Reproduce a seven-product certificate for the two readers in PR #33.

Run with Python 3.10+ (standard library only). The search is restricted to
one symmetric ansatz. Verification uses all original tensor coordinates.
"""
from itertools import combinations_with_replacement, permutations, product
from math import comb, prod

MOD = 128


def orbit(p):
    return sorted(set(permutations(p)))


def weights(groups):
    # In the basis (e0, e1 - 3 e0) write each factor as (1, 2*s_i).
    # Match the constant, s_1 and s_1*s_2 moments to 1, 0 and 0.
    # Solving after cancelling powers of two is a sufficient search filter.
    rows = [[sum(prod(p[:j]) for p in group) for group in groups] + [int(j == 0)]
            for j in range(3)]
    # The parity patterns 000, 100 and 110 make this matrix invertible mod 2.
    for j in range(3):
        r = next(i for i in range(j, 3) if rows[i][j] % 2)
        rows[j], rows[r] = rows[r], rows[j]
        inv = pow(rows[j][j], -1, MOD)
        rows[j] = [v * inv % MOD for v in rows[j]]
        for i in range(3):
            if i != j:
                rows[i] = [(u - rows[i][j] * v) % MOD for u, v in zip(rows[i], rows[j])]
    return [r[-1] for r in rows]


def matches(groups, w):
    # A single transformed bit contributes 1, 0, -8, 48 at degrees 0..3.
    for powers in combinations_with_replacement(range(4), 3):
        want = prod((1, 0, -8, 48)[j] for j in powers)
        got = sum(c * prod((2*x)**j for x, j in zip(p, powers))
                  for c, group in zip(w, groups) for p in group)
        if (got - want) % MOD:
            return False
    return True


def search():
    even = (0, -2, 2, -4, 4, -6, 6)
    odd = (1, -1, 3, -3, 5, -5)
    for a, b, c, d, e in product(even, odd, even, odd, even):
        groups = [orbit((a, a, a)), orbit((b, c, c)), orbit((d, d, e))]
        w = weights(groups)
        if matches(groups, w):
            # Undo the basis change. Each original factor is (1, 3+2*s_i).
            return [(weight, tuple(3 + 2*x for x in p))
                    for weight, group in zip(w, groups) for p in group]
    raise RuntimeError("search range exhausted")


def verify(terms):
    def u(p, mask):
        return prod(v for i, v in enumerate(p) if mask & (1 << i))

    residuals = []
    for x, y, z in product(range(8), repeat=3):
        got = sum(c * u(p, x) * u(p, y) * u(p, z) for c, p in terms)
        residuals.append(got - 3**((x ^ y ^ z).bit_count()))
    if any(r % MOD for r in residuals):
        raise ArithmeticError("original coefficient mismatch")
    # The Smith lower bound from POWERS.md counts each visible factor 8**j.
    lower = sum(comb(3, j) for j in range(4) if 3*j < 7)
    if len(terms) != lower:
        raise ArithmeticError("expected a witness attaining the Smith bound")
    print(f"{len(terms)} products, {len(residuals)} coefficients checked")
    for m in (128, 256):
        print(f"residuals mod {m} = {sorted({r % m for r in residuals})}")


if __name__ == "__main__":
    certificate = search()
    for term in certificate:
        print(term)
    verify(certificate)
