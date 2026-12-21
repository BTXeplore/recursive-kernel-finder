"""Check each grouped gap in sublinear.md with integer coefficients scaled by 9^v."""
from itertools import combinations, product
from math import comb, prod


def verify(d):
    # Multiplicities 0,1,2,3 determine each local value by symmetry.
    B = (0, 0, -72, 432)
    R = tuple(-2 * (-6)**i for i in range(4))
    assert R[2:] == B[2:]
    cnt = 0
    for occ in product(range(4), repeat=d):
        support = {i for i, r in enumerate(occ) if r}
        for v in range(1, d+1):
            got = sum(prod(R[occ[i]] for i in group)
                      for group in combinations(range(d), v)
                      if support.issubset(group))
            for rest in combinations(range(d), v-1):
                outside = support.difference(rest)
                if len(outside) > 1:
                    continue
                endpoints = (-1,) + rest + (d,)
                for t in range(v):
                    left, right = endpoints[t:t+2]
                    if not outside:
                        delta = (right-left-1)*(B[0]-R[0])
                    else:
                        i = next(iter(outside))
                        delta = B[occ[i]]-R[occ[i]] if left < i < right else 0
                    got += delta * prod(B[occ[i]] for i in rest[:t]) * prod(
                        R[occ[i]] for i in rest[t:])
            want = prod(B[occ[i]] for i in support) if len(support) == v else 0
            assert got == want, (d, occ, v, got, want)
            cnt += 1
    print("PASS grouped gaps", d, cnt)


if __name__ == "__main__":
    for d in range(1, 6):
        verify(d)
    for k in range(10, 101):
        for d in range(k-9):
            p = k-d
            total = comb(p, 10) + d*comb(p, 9)
            total += sum(comb(p, u)*comb(d, 10-u) for u in range(9))
            assert total == comb(k, 10)
    print("PASS leading count k=10..100")
