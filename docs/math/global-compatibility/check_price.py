"""Exact small checks for 5*t + 3*L + p with independent I_i,J_i and coupled W.

Run python -I -B -S -Werror check_price.py. Standard library only.
The exhaustive parts concern the stated finite domains. Random decompositions
exercise substitution on actual product lists. They do not prove the theorem.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from random import Random


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def bits(word):
    while word:
        bit = word & -word
        yield bit.bit_length()-1
        word ^= bit


def binary_rank(rows):
    basis = {}
    for v in rows:
        while v:
            k = v.bit_length()
            if k not in basis:
                basis[k] = v
                break
            v ^= basis[k]
    return len(basis)


def rank(rows, q=0):
    """Row rank over Q (q=0) or a small prime field."""
    basis = {}
    for row in rows:
        v = [x % q for x in row] if q else list(map(Fraction, row))
        for i, x in enumerate(v):
            if not x:
                continue
            if i not in basis:
                scale = pow(x, -1, q) if q else 1/x
                basis[i] = [scale*y % q if q else scale*y for y in v]
                break
            for j, y in enumerate(basis[i]):
                z = v[j]-x*y
                v[j] = z % q if q else z
    return len(basis)


def koszul(t):
    """Independently construct P E_ii Q over the integers, including signs."""
    v = [1, 1, 1, -1, -1]
    p = [[int(i == k)-v[k] for k in range(5)] for i in range(4)]
    q = [[int(j == k) if k < 4 else v[j] for j in range(4)] for k in range(5)]
    n = 4*t
    a = [[[sum(p[i%4][k]*q[k][j%4] for k in support) if i//4 == j//4 else 0
           for j in range(n)] for i in range(n)] for support in (range(5), [0], [1])]
    check(a[0] == [[int(i == j) for j in range(n)] for i in range(n)], "PQ")
    zero = [0]*n
    minus = lambda row: [-x for x in row]
    matrix = ([zero+x+y for x, y in zip(a[0], a[1])]
              + [minus(x)+zero+z for x, z in zip(a[0], a[2])]
              + [minus(y)+minus(z)+zero for y, z in zip(a[1], a[2])])
    for field in (0, 2, 3):
        check(rank(matrix, field) == 10*t, "basic Koszul rank")


def local_boundary():
    """All lifts of X,Y by I,J over two small fields. The two sides can differ."""
    for q in (2, 3):
        check(all((c*c-c-1) % q for c in range(q)), "J-cI singular")
        counts = Counter()
        for a, b, c, d in product(range(q), repeat=4):
            # X+aI+bJ and Y+cI+dJ, written as row pairs.
            r, s = [1+a, b], [b, a+b]
            u, v = [c, 1+d], [d, c+d]
            left, right = rank([r+u, s+v], q), rank([r, s, u, v], q)
            check(max(left, right) == 2, "missing two-dimensional side")
            counts[left, right] += 1
        check(counts[1, 2] and counts[2, 1], "both forced orientations needed")
        print(f"F{q} lifts (left rank, right rank)", dict(sorted(counts.items())))
    # Split-field negative control: distinct roots, hence a two-product core over F11.
    check([c for c in range(11) if (c*c-c-1) % 11 == 0] == [4, 8], "split-field control")


def spaces(n):
    """All subspaces of F2^n, one reduced row echelon basis each."""
    for d in range(n+1):
        for pivots in combinations(range(n), d):
            free = [(i, 1 << j) for i, p in enumerate(pivots)
                    for j in range(p+1, n) if j not in pivots]
            for mask in range(1 << len(free)):
                rows = [1 << p for p in pivots]
                for k in bits(mask):
                    i, bit = free[k]
                    rows[i] |= bit
                yield tuple(rows)


# Nibble bits are entries 11,12,21,22 respectively. Low two bits encode xX+yY.
I, J, X, Y = 9, 14, 1, 2


def projections(L, W):
    return [tuple((z >> (2*i)) & 3 for z in W) for i in range(L)]


@lru_cache(None)
def sides(mats):
    """Axes with two independent slices, first rows (axis 0), then columns."""
    left = binary_rank(v for m in mats for v in
                       ((m & 1) | ((m >> 1) & 2), ((m >> 1) & 1) | ((m >> 2) & 2)))
    right = binary_rank(v for m in mats for v in (m & 3, m >> 2))
    return tuple(i for i, r in enumerate((left, right)) if r == 2)


def exhaust(L, base_labels):
    """Every simultaneous output substitution, including changes to each basic label."""
    count = cases = forced = 0
    for W in spaces(2*L):
        count += 1
        blocks = projections(L, W)
        full = [binary_rank(z) == 2 for z in blocks]
        singles = [i for i in range(L) if not full[i]]
        # Remaining coordinates are W, retained J_j, and the basic labels.
        m = len(W)+len(singles)+base_labels
        variants = []
        for i, local in enumerate(blocks):
            residual = local + tuple(J if j == i else 0 for j in singles) + (0,)*base_labels
            span = (0, I, J, I ^ J) if full[i] else (0, I)
            choices = []
            for mixing in product(span, repeat=m):
                after = tuple(a ^ b for a, b in zip(residual, mixing))
                axes = sides(after)
                check(axes and (full[i] or len(axes) == 2), "deficient input flattening")
                choices.append(axes)
            variants.append(choices)
        seen = 0
        for selection in product(*variants):
            seen += 1
            forced += (0,) in selection and (1,) in selection
        check(seen == 1 << ((L+sum(full))*m), "incomplete output substitutions")
        cases += seen
    print(f"F2 L={L}, basic labels={base_labels}: W={count}, substitutions={cases}, "
          f"forced opposite sides={forced}")
    return count, cases, forced


def outer(u, v, n):
    return sum(v << (n*i) for i in bits(u))


@lru_cache(None)
def dictionary(targets):
    """Find a shortest dictionary by exhaustive search over all nine nonzero binary atoms."""
    for r in range(1, 5):
        for atoms in combinations(product(range(1, 4), repeat=2), r):
            coeff = {0: 0}
            for k, (u, v) in enumerate(atoms):
                a = outer(u, v, 2)
                coeff.update({m ^ a: c | (1 << k) for m, c in coeff.items()})
            if all(x in coeff for x in targets):
                return [(u, v, sum(((coeff[x] >> k) & 1) << i for i, x in enumerate(targets)))
                        for k, (u, v) in enumerate(atoms)]
    raise AssertionError("no binary dictionary")


def tensor(terms, n, outputs):
    data = [0]*outputs
    for u, v, w in terms:
        a = outer(u, v, n)
        for j in bits(w):
            data[j] ^= a
    return data


def patch2(matrix, offset, n):
    return ((matrix & 3) | ((matrix >> 2) << n)) << (offset*(n+1))


def extract2(matrix, offset, n):
    shift = offset*(n+1)
    return ((matrix >> shift) & 3) | (((matrix >> (shift+n)) & 3) << 2)


def build(t, L, W):
    """Direct target slices and independently produced upper-bound product list over F2."""
    n = 4*t+2*L
    base = 4 if t else 0
    start = base+2*L
    target = [0]*(start+len(W))
    terms, cuts = [], []
    for b in range(t):
        shift = 4*b
        target[0] |= sum(1 << ((shift+j)*(n+1)) for j in range(4))
        for j in range(3):
            target[j+1] |= sum(1 << ((shift+k)*n+shift+j) for k in range(4) if k != j)
        for j in range(5):
            a = 1 << j if j < 4 else 0
            terms.append(((15 ^ a) << shift, (a or 15) << shift, 1 | (2*a if j < 3 else 0)))
    for i, local in enumerate(projections(L, W)):
        off, label = 4*t+2*i, base+2*i
        full = binary_rank(local) == 2
        cuts.append(label)
        if full:
            cuts.append(label+1)
        for j, value in zip((label, label+1, *range(start, len(target))), (I, J, *local)):
            target[j] |= patch2(value, off, n)
        atoms = dictionary((I, J, *local))
        check(len(atoms) == 3+full, "local minimum")
        for u, v, w in atoms:
            terms.append((u << off, v << off, ((w & 3) << label) | ((w >> 2) << start)))
    # Independent check: over F2 two distinct nonzero pairs span the plane.
    p = sum(len(set(local)-{0}) >= 2 for local in projections(L, W))
    price = 5*t+3*L+p
    check(len(cuts)+2*L == 3*L+p, "lower-bound pivot count")
    check(len(terms) == price and tensor(terms, n, len(target)) == target, "upper bound")
    return n, target, terms, cuts


def intertwine(terms, rng):
    """(a+c)b w + c(b+d)z + cb(w+z) = abw + cdz in F2."""
    terms = terms.copy()
    for _ in range(2*len(terms)):
        i, j = rng.sample(range(len(terms)), 2)
        a, b, w = terms[i]
        c, d, z = terms[j]
        if a == c or b == d:
            continue
        terms[i], terms[j] = (a ^ c, b, w), (c, b ^ d, z)
        if w != z:
            terms.append((c, b, w ^ z))
    rng.shuffle(terms)
    return terms


def eliminate(terms, axis, coordinate, rng):
    """One actual rank-one pivot, with arbitrary nonzero pivot choice."""
    bit = 1 << coordinate
    eligible = [j for j, term in enumerate(terms) if all(term) and term[axis] & bit]
    check(eligible, "missing pivot")
    pivot = terms.pop(rng.choice(eligible))[axis]
    for j, term in enumerate(terms):
        if term[axis] & bit:
            terms[j] = (*term[:axis], term[axis] ^ pivot, *term[axis+1:])


def replay(t, L, W, rng, mix, replacement=None):
    n, target, terms, cuts = build(t, L, W)
    if replacement is not None:
        check(len(replacement) == len(terms), "interleaving raised the exact price")
        terms = replacement.copy()
    if mix:
        terms = intertwine(terms, rng)
    check(tensor(terms, n, len(target)) == target, "mixed decomposition")
    rng.shuffle(cuts)
    for label in cuts:
        eliminate(terms, 2, label, rng)
    residual = tensor(terms, n, len(target))
    check(not any(residual[k] for k in cuts), "output not eliminated")
    blocks = list(range(4*t, n, 2))
    rng.shuffle(blocks)
    for off in blocks:
        mats = tuple(extract2(m, off, n) for m in residual)
        axes = sides(mats)
        check(axes, "no input side")
        axis = rng.choice(axes)
        for j in (off, off+1):
            eliminate(terms, axis, j, rng)
        # Discard the opposite input block. Other blocks must be exactly unchanged.
        mask = ~(3 << off)
        terms = [(u & mask, v & mask, w) for u, v, w in terms]
        erase = ~patch2(15, off, n)
        residual = [m & erase for m in residual]
        check(tensor(terms, n, len(target)) == residual, "a substitution crossed a remaining block")
    base = 4 if t else 0
    check(residual == target[:base]+[0]*(len(target)-base), "lost basic block")
    check(sum(all(term) for term in terms) >= 5*t, "Koszul remainder")


def exact_interleaving(rng):
    """Mix both tail blocks with no extra product, for W=span(X1+X2,Y1+Y2)."""
    W = (5, 10)
    n, target, original, _ = build(1, 2, W)
    # Use three atoms to serve I,J,X on each block. Both Y atoms have the same output.
    terms = original[:5]
    for i in range(2):
        for u, v, coeff in dictionary((I, J, X)):
            w = ((coeff & 3) << (4+2*i)) | ((coeff >> 2) << 8)
            terms.append((u << (4+2*i), v << (4+2*i), w))
    a, b, c, d = (1 << j for j in range(4, 8))
    terms.extend([(a ^ c, b, 1 << 9), (c, b ^ d, 1 << 9)])
    check(len(terms) == 13 and tensor(terms, n, len(target)) == target, "optimal crossing")
    for _ in range(32):
        rng.shuffle(terms)
        replay(1, 2, W, rng, False, terms)


def all_input_cuts():
    """One adversarial output shear, both orders, every subsequent input shear.

    X1+X2 and Y1+Y2 project onto two dimensions in both blocks. Add I2+J2
    to the second slice. The first block now supports just one row, the
    second just one column. The four basic labels are also retained.
    """
    n, target, _, _ = build(1, 2, (5, 10))
    residual = target[:4] + target[8:]
    residual[-1] ^= target[6] ^ target[7]
    # Further invertible change of output basis mixes both remaining tail
    # directions into the basic labels, preserving the forced orientation.
    for j in range(4):
        residual[j] ^= residual[4+(j & 1)]
    count = 0
    for order in ((4, 6), (6, 4)):
        current = residual
        active = (1 << n)-1
        for off in order:
            axes = sides(tuple(extract2(m, off, n) for m in current))
            check(axes == ((1,) if off == 4 else (0,)), "orientation not forced")
            axis, local = axes[0], 3 << off
            keep = active ^ local
            maps = [m for m in range(1 << n) if m & ~keep == 0]
            expected = [m & ~patch2(15, off, n) for m in current]
            # For each of the two eliminated coordinates, its image can be
            # ANY vector in the remaining input, including basic coordinates.
            row_strip = outer(local, active, n)
            col_strip = outer(active, local, n)
            for image in product(maps, repeat=2):
                for m, want in zip(current, expected):
                    mixed = m & ~(row_strip if axis == 0 else col_strip)
                    for j, v in enumerate(image, off):
                        if axis == 0:
                            mixed ^= outer(v, (m >> (n*j)) & active, n)
                        else:
                            col = sum(((m >> (n*i+j)) & 1) << i for i in bits(active))
                            mixed ^= outer(col, v, n)
                    check(mixed & ~(col_strip if axis == 0 else row_strip) == want,
                          "input shear changed a different block")
                count += 1
            # All images gave the very same remaining tensor. Test the next
            # stage only once per order, covering the Cartesian product.
            active, current = keep, expected
        check(current == target[:4]+[0, 0], "basic labels after both input cuts")
    check(count == 2*(64**2+16**2), "input-map coverage")
    print("F2 forced opposite sides:", count, "input maps covering", 2*64**2*16**2, "ordered paths")


def main():
    for t in (1, 2, 4):
        koszul(t)
    print("Koszul rank 10t over Q, F2, F3 for t=1,2,4")
    local_boundary()
    check(exhaust(1, 4)[:2] == (5, 4320), "one-block coverage")
    count, cases, forced = exhaust(2, 0)
    check((count, cases, forced) == (67, 142032, 288), "two-block coverage")
    rng = Random(731)
    all_input_cuts()
    exact_interleaving(rng)
    for t, L in ((0, 0), (1, 0), (0, 1), (0, 2)):
        for W in spaces(2*L):
            replay(t, L, W, rng, False)
    print("F2: one optimal 13-term interleaving, 32 pivot trials and 74 boundary cases")
    count = 0
    for W in spaces(6):
        replay(1, 3, W, rng, False)
        count += 1
    check(count == 2825, "three-block coverage")
    # Shared X and Y give a two-dimensional W whose projections all have dimension two.
    for L in (2, 3, 5):
        x = sum(1 << (2*i) for i in range(L))
        for j in range(48):
            W = ((), (x,), (x, 2*x), (x, 2*x, x ^ (2*x)))[j % 4]
            replay(2, L, W, rng, True)
    print("F2: all 2825 subspaces for L=3, 144 mixed product lists including dependent labels")


if __name__ == "__main__":
    main()
