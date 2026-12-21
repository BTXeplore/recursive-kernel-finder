"""Exact local check of the designated-center recursion, no dependencies."""
from itertools import product


def split(a):
    x = -4 if a % 4 == 1 else 4
    y = -6 - x
    alpha = -a * (y // 2) * pow((x - y) // 2, -1, 32) % 32
    beta = (a - alpha) % 32
    assert alpha % 2 == 1
    assert all((alpha*x**r + beta*y**r - val) % 32 == 0
               for r, val in enumerate((a, 0, -8, 48)))
    return x, y, alpha, beta


def check(d):
    a = 1
    params = []
    for _ in range(d):
        x, y, a, beta = split(a)
        params.append((x, y, beta))
    count = 0
    for triple in product(range(8), repeat=d):
        occ = [mask.bit_count() for mask in triple]
        active = [i for i, r in enumerate(occ) if r]
        last = active[-1] if active else -1
        pref, got = 1, 0
        for t, (x, y, beta) in enumerate(params):
            if t >= last:
                got += beta * pref * y**occ[t]
            pref = pref * x**occ[t] % 32
        got += a * pref
        want = 1 if not active else (0, 0, -8, 48)[occ[last]] if len(active) == 1 else 0
        assert (got - want) % 32 == 0, (d, triple, got, want)
        assert (pref - int(not active)) % 4 == 0, (d, triple, pref)
        count += 1
    print("PASS d", d, "odd weight", a, "profiles", count)


if __name__ == "__main__":
    for odd in range(1, 32, 2):
        split(odd)
    print("PASS 16 odd weights")
    for d in range(7):
        check(d)
