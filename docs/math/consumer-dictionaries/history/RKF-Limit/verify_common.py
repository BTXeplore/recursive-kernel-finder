"""Finite F2 checks of common.md. Run python -B -S verify_common.py.

The ordinary and the factored matrices are constructed by separate formulas.
No external libraries, repository modules, or input files are required.
"""

from itertools import combinations
from math import comb


def bits(n):
    while n:
        bit = n & -n
        yield bit.bit_length() - 1
        n ^= bit


class Mat:
    """A binary matrix stored as packed rows, including zero-width cases."""

    def __init__(self, rows, width):
        self.rows = tuple(rows)
        self.h = len(self.rows)
        self.w = width
        assert all(0 <= x and x.bit_length() <= width for x in self.rows)

    def __eq__(self, other):
        return self.w == other.w and self.rows == other.rows

    def __xor__(self, other):
        assert (self.h, self.w) == (other.h, other.w)
        return Mat((a ^ b for a, b in zip(self.rows, other.rows)), self.w)

    def __matmul__(self, other):
        assert self.w == other.h

        def multiply(row):
            out = 0
            for j in bits(row):
                out ^= other.rows[j]
            return out

        return Mat(map(multiply, self.rows), other.w)

    @property
    def T(self):
        columns = [0] * self.w
        for i, row in enumerate(self.rows):
            for j in bits(row):
                columns[j] |= 1 << i
        return Mat(columns, self.h)

    def sub(self, rows, cols):
        mapping = {j: p for p, j in enumerate(cols)}
        return Mat((sum(1 << mapping[j] for j in bits(self.rows[i]) if j in mapping)
                    for i in rows), len(cols))


def zero(h, w):
    return Mat([0] * h, w)


def diag(vals):
    rows = [int(v) << i for i, v in enumerate(vals)]
    return Mat(rows, len(rows))


def eye(n):
    return diag([1] * n)


def vcat(*mats):
    assert all(m.w == mats[0].w for m in mats)
    return Mat((x for m in mats for x in m.rows), mats[0].w)


def hcat(*mats):
    rows = [0] * mats[0].h
    width = 0
    for m in mats:
        assert m.h == len(rows)
        for i, x in enumerate(m.rows):
            rows[i] |= x << width
        width += m.w
    return Mat(rows, width)


def by_mask(k, d):
    return [sum(1 << i for i in t) for t in combinations(range(k), d)]


def add_one(source, target, mask):
    """Exterior multiplication by the sum of coordinates selected by mask."""
    index = {s: j for j, s in enumerate(source)}
    return Mat((sum(1 << index[t ^ (1 << i)] for i in bits(t & mask))
                for t in target), len(source))


def comm(a, b):
    return (a @ b) ^ (b @ a)


def direct(left, right):
    """Actual 10+9 reduced matrix, with the same formula for smaller layers."""
    li, gi = left
    lj, gj = right
    bi, bj = li.T, lj.T
    pi, pj = li @ bi, lj @ bj
    tt = (li @ bj) ^ (lj @ bi) ^ comm(gi, pj) ^ comm(gj, pi)
    tr = (gi @ lj) ^ (gj @ li)
    bl = (bi @ gj) ^ (bj @ gi)
    return vcat(hcat(tt, tr), hcat(bl, zero(li.w, li.w)))


def build(k, d):
    assert k % 2 == 0 and d % 2 == 1 and 3 <= d < k
    half = k // 2
    left = (1 << half) - 1
    even = [s for s in by_mask(k, d) if (s & left).bit_count() % 2 == 0]
    odd = [((s & left) << half) | (s >> half) for s in even]
    low = even + odd
    assert sorted(low) == sorted(by_mask(k, d))
    top, small, tiny = (by_mask(k, t) for t in (d + 1, d - 1, d - 2))
    h, n, m = len(even), len(top), len(low)
    i, o = eye(h), zero(h, h)
    e, f = vcat(i, i), vcat(o, i)
    hmap, v = e.T, f.T
    a, b, pi = e @ v, f @ hmap, f @ v
    assert (eye(m) ^ a ^ b) == e @ hmap
    pi8 = diag((s & left).bit_count() % 2 for s in small)
    up = add_one(low, top, (1 << k) - 1)
    up8 = add_one(small, low, (1 << k) - 1)
    down, down9 = up.T, up8.T
    labels = []
    for j in range(k):
        bit = 1 << j
        t = diag(bool((x ^ y) & bit) for x, y in zip(even, odd))
        c = f @ t @ v
        li = add_one(low, top, bit)
        li8 = add_one(small, low, bit)
        li7 = add_one(tiny, small, bit)
        bi, bi9, bi8 = li.T, li8.T, li7.T
        p = diag(bool(s & bit) for s in low)
        assert (comm(a, p) ^ c) == e @ t @ v
        assert (comm(b, p) ^ c) == f @ t @ hmap
        g = (li @ a @ down) ^ (up @ b @ bi) ^ (up @ c @ down)
        high_u = (li @ e) ^ (up @ f @ t)
        low_u = (eye(m) ^ (up8 @ bi9)) @ f
        high_v = (hmap @ bi) ^ (t @ v @ down)
        low_v = v @ (eye(m) ^ (li8 @ down9))
        # Each pair of consecutive factors is a distinct correction space.
        pairs = [(vcat(high_u, low_u), hcat(high_v, low_v))]

        def correction(u, w, top_out=False, top_in=False):
            u = vcat(u, zero(m, u.w)) if top_out else vcat(zero(n, u.w), u)
            w = hcat(w, zero(w.h, m)) if top_in else hcat(zero(w.h, n), w)
            pairs.append((u, w))

        correction(up @ b @ li8, bi9, top_out=True)
        correction(li8, bi9 @ a @ down, top_in=True)
        correction(up8, bi9 @ pi)
        correction(pi @ li8, down9)
        correction(up8 @ li7, bi8 @ pi8 @ down9)
        correction(up8 @ li7 if bit & left else zero(m, len(tiny)), bi8 @ down9)
        u = hcat(*(x for x, _ in pairs))
        w = vcat(*(y for _, y in pairs))
        assert u.w == w.h == h + 4 * comb(k, d - 1) + 2 * comb(k, d - 2)
        labels.append((li, g, u, w))
    return labels, top, low


def check(k, d, drop):
    labels, top, low = build(k, d)
    if drop:
        rows = [p for p, s in enumerate(top) if s < 1 << (k - 1)]
        cols = [p for p, s in enumerate(low) if s < 1 << (k - 1)]
        indices = rows + [len(top) + p for p in cols]
        labels = [(li.sub(rows, cols), gi.sub(rows, rows),
                   u.sub(indices, range(u.w)), w.sub(range(w.h), indices))
                  for li, gi, u, w in labels[:-1]]
    tested = 0
    for (li, gi, ui, vi), (lj, gj, uj, vj) in combinations(labels, 2):
        actual = direct((li, gi), (lj, gj))
        factored = (ui @ vj) ^ (uj @ vi)
        assert actual == factored
        tested += 1
    print(f"k={k - drop}, layers {d + 1}+{d}, verified all {tested} pairs")


def add_set(space, mask):
    """Multiplication by one square-free monomial, including the empty set."""
    idx = {s: j for j, s in enumerate(space)}
    return Mat((1 << idx[t ^ mask] if t & mask == mask else 0 for t in space), len(space))


def xor_sum(terms, size):
    result = zero(size, size)
    for t in terms:
        result ^= t
    return result


def check_extended(k=6, d=3):
    """Use all layers and every nonempty output, with cap d+1.

    Test the exact analogues of all four blocks. Build G for each output
    before choosing the other output in a pair. Verify the lower correction
    by normal ordering rather than inserting the required opposite block.
    """
    assert k % 2 == 0 and d % 2 == 1 and d >= 3
    left = (1 << (k // 2)) - 1
    even = [s for s in by_mask(k, d) if (s & left).bit_count() % 2 == 0]
    odd = [((s & left) << (k // 2)) | (s >> (k // 2)) for s in even]
    top = by_mask(k, d + 1)
    lower = [s for t in range(d) for s in by_mask(k, t)]
    space = top + even + odd + lower
    n, h = len(space), len(even)
    markers = range(1, 1 << k)
    zeros, identity = zero(n, n), eye(n)
    layer = [diag(s.bit_count() == r for s in space) for r in range(d + 2)]
    top_proj, nine = layer[d + 1], layer[d]
    lo = identity ^ top_proj
    less = lo ^ nine
    emb = Mat((1 << (j % h) if 0 <= j < 2 * h else 0
               for j in range(-len(top), n - len(top))), h)
    parity = diag((s & left).bit_count() % 2 for s in space)
    f = parity @ emb
    a, b = emb @ f.T, f @ emb.T
    pi = f @ f.T
    assert pi == parity @ nine
    add = [add_set(space, i) for i in range(1 << k)]
    rem = [li.T for li in add]
    up = xor_sum((add[1 << i] for i in range(k)), n)
    down = up.T
    tau, gs, acts, us, vs = {}, {}, {}, {}, {}
    for label in sorted(markers, key=int.bit_count):
        size = label.bit_count()
        li, bi = add[label], rem[label]
        tau[label] = xor_sum((add[label ^ (1 << i)] @ rem[1 << i]
                              for i in bits(label)), n)
        # 'acts' is the first-order operator: retain the top diagonal of
        # singleton slices and apply monomial multiplication on lower layers.
        acts[label] = li @ lo
        if size == 1:
            acts[label] ^= li @ bi @ top_proj
        hu, hv = zero(n, h), zero(h, n)
        if size == 1:
            t = diag(bool((s ^ r) & label) for s, r in zip(even, odd))
            c = f @ t @ f.T
            gs[label] = (li @ a @ down) ^ (up @ b @ bi) ^ (up @ c @ down)
            hu = (li @ emb) ^ (up @ f @ t)
            hv = hu.T
        elif size <= d:
            gs[label] = (up @ b @ tau[label]) ^ (tau[label].T @ a @ down)
        elif size == d + 1:
            # Set the one-bit columns and one-bit rows to cancel singleton pairs.
            half = xor_sum((gs[1 << i] @ li @ layer[0] @ rem[1 << i]
                            for i in range(k)), n)
            gs[label] = half ^ half.T
        else:
            gs[label] = zeros
        if size <= d:
            lu = bi @ up @ f
            us[label] = hcat(hu ^ lu, up @ b @ li @ less, lo @ tau[label].T @ less)
            vs[label] = vcat(hv ^ lu.T, less @ tau[label] @ lo, less @ bi @ a @ down)
        else:
            us[label], vs[label] = zero(n, h + 2 * n), zero(h + 2 * n, n)
        assert gs[label] == gs[label].T

    masks = [x for x in range(1 << k) if x.bit_count() <= d]
    ordered = {}
    for i in masks:
        for j in masks:
            di, dj = i.bit_count(), j.bit_count()
            mid = i & j
            value = zeros
            s = mid
            while True:
                e = d - di - dj + s.bit_count()
                if e >= 0:
                    weight = parity ^ (identity if (j & left).bit_count() % 2 else zeros)
                    term = add[j ^ s] @ layer[e] @ rem[i ^ s] @ weight @ layer[d - dj]
                    value ^= term
                if not s:
                    break
                s = (s - 1) & mid
            assert value == rem[i] @ pi @ add[j]
            # Full matches at the two extremes cancel after exchanging labels.
            ordered[i, j] = zeros if i == j and di in (0, d) else value

    def lower_part(i, j):
        if max(i.bit_count(), j.bit_count()) > d:
            return zeros
        rows = [(i, up)] + [(i ^ (1 << a0), identity) for a0 in bits(i)]
        cols = [(j, down)] + [(j ^ (1 << a0), identity) for a0 in bits(j)]
        return xor_sum((l @ ordered[u, v0] @ r for u, l in rows for v0, r in cols), n)

    pairs = 0
    for i, j in combinations(markers, 2):
        # Scaling the low rows by 2 leaves only high rows in G_i A_j / 2.
        err = top_proj @ ((gs[i] @ acts[j]) ^ (gs[j] @ acts[i]))
        expected = err ^ err.T
        if i.bit_count() == j.bit_count() == 1:
            a0 = top_proj @ add[i] @ rem[j] @ top_proj
            expected ^= a0 ^ a0.T
        factored = (us[i] @ vs[j]) ^ (us[j] @ vs[i])
        factored ^= lower_part(i, j) ^ lower_part(j, i)
        assert expected == factored, (i, j)
        pairs += 1
    print(f"k={k}, all layers 0..{d+1}, verified {len(ordered)} normal orders and {pairs} pairs")


def check_delta():
    """Test two-direction factorizations of delta_ij I with padding."""
    count = 0
    for width, labels, step in ((7, 11, 2), (17, 15, 3), (40, 19, 4)):
        block_size = 1 << step
        padded = ((width + block_size - 1) // block_size) * block_size
        source = list(range(padded))
        ids = list(range(width))
        for i in range(labels):
            for j in range(labels):
                if i // step == j // step:
                    left = add_one(source, source, 1 << (i % step)).T
                    right = add_one(source, source, 1 << (j % step))
                    value = comm(left, right).sub(ids, ids)
                else:
                    value = zero(width, width)
                assert value == (eye(width) if i == j else zero(width, width))
                count += 1
    print("Delta identities with block padding", count)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertion checks")
    for d, k in ((3, 6), (3, 8), (5, 8), (9, 10), (9, 12)):
        for drop in (0, 1):
            check(k, d, drop)
    check_delta()
    check_extended()
