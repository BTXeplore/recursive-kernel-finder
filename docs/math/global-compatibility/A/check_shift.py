"""Exact checks for the lattice and two-torsion steps in shift.md."""
from itertools import product, combinations_with_replacement
from functools import lru_cache


def binary_rank(rows):
    piv = {}
    for x in rows:
        while x:
            j = x.bit_length()-1
            if j not in piv:
                piv[j] = x
                break
            x ^= piv[j]
    return len(piv)


def anchor_example():
    # One 2x2 repeated block. A pure diagonal basis and the two
    # unnormalised +/- projectors are both primitive integer lists.
    diag = ((1,0,0,0),(0,0,0,1))
    pm = ((1,1,1,1),(1,-1,-1,1))
    ranks = []
    for mask in range(8):
        weights = [0,0]
        for j, tag in enumerate((0,2,4)):
            odd = (mask >> j) & 1
            cols = pm if odd else diag
            for z,c in enumerate((1,tag)):
                a = c if odd else 2*c
                assert all(a*(x+y)==goal for x,y,goal in
                           zip(*cols,(2*c,0,0,2*c)))
                weights[z] |= (a%2)*(3 << (2*j))
        ranks.append(binary_rank(weights))
    assert ranks == [0]+[1]*7
    print("anchor weight ranks", ranks, "h_obs = 1, h = 3")


def torsion_tests():
    # Enumerate T mod 4 for g=3 with a single divisibility
    # congruence and all unordered pairs of witness exponent vectors.
    all_u = list(product(range(4),repeat=3))
    hs = list(product(range(3),repeat=3))
    tuples = list(combinations_with_replacement(hs,2))
    count = 0
    strict = 0
    for row in all_u:
        T = [x for x in all_u if sum(a*b for a,b in zip(x,row))%4==0]
        @lru_cache(None)
        def socle(H,J):
            # Socle of (T intersect V_J)/(T intersect V_H).
            mods = [1 << v for v in H]
            reps = set()
            for u in T:
                if any(a%(1<<j) for a,j in zip(u,J)):
                    continue
                z = tuple(a%m for a,m in zip(u,mods))
                if all(2*a%m==0 for a,m in zip(z,mods)):
                    reps.add(z)
            d = len(reps).bit_length()-1
            assert len(reps)==1<<d
            return d
        for j,k in tuples:
            H = tuple(map(max,j,k))
            d = socle(H,(0,0,0))
            a,b = socle(H,j),socle(H,k)
            assert min(a,b) <= max(0,d-1)
            count += 1
            if d>0 and max(a,b)==d:
                strict += 1
    print("two-torsion cases",count,"cases requiring witness choice",strict)


if __name__ == "__main__":
    anchor_example()
    torsion_tests()
