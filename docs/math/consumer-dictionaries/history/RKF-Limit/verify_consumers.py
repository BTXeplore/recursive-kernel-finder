"""Finite checks for consumers.md. No imports from the project.

Run python -B -S verify_consumers.py with Python 3.10 or newer.
These checks test the constructions and hypotheses, not a general rank lower bound.
"""

from itertools import combinations, product
from math import comb


MOD, Q, H = 1 << 32, -8, -6


def check_adjacent():
    """Check every coefficient type for the two outputs F_0 and F_e1.

    On the other bits B = v v^T + Q e_1 e_1^T, v = (1,3). Only simultaneous
    ones admit the second term. Group them by count, without enumerating 2**k.
    """
    v, e = (1, 3), (0, 1)
    for i, j in product(range(2), repeat=2):
        assert v[i] * v[j] + Q * e[i] * e[j] == (1, 3)[i ^ j]
    local = {}
    for x, y, z in product(range(2), repeat=3):
        exact = (1, 3)[x ^ y ^ z]
        two = 2 - (-1)**(x + y + z)
        one = v[x] * v[y] * v[z]
        assert exact == two
        assert (one - exact) * Q**10 % MOD == 0
        local[x, y, z] = exact, two, one
    assert Q**10 % MOD and not Q**11 % MOD
    for k in range(1, 65):
        count = 2 * sum(comb(k - 1, j) for j in range(10)) + comb(k - 1, 10)
        assert count == sum(comb(k, j) for j in range(11))
    checked = 0
    # The remaining k-1 bits have 'common' pairs 11, 'diff' pairs 01 or 10
    # and any number of 00 pairs. This covers every k from 1 through 64.
    for common in range(64):
        for diff in range(64 - common):
            terms = [comb(common, j) * Q**j * 3**(2 * (common - j) + diff)
                     for j in range(min(common, 10) + 1)]
            for exact, two, one in local.values():
                expected = 3**diff * exact
                value = sum(w * (two if j < 10 else one) for j, w in enumerate(terms))
                assert (value - expected) % MOD == 0
                for guard in (1, 17, 328):
                    numerator = (value << guard) % (MOD << guard)
                    assert divmod(numerator, 1 << guard) == (expected % MOD, 0)
                checked += 1
    return checked


def bits(mask):
    while mask:
        low = mask & -mask
        yield low
        mask ^= low


def apply_operator(mask, vector, raw):
    """Apply the full product of A_i or 3I+A_i before cutting off any layers."""
    for bit in bits(mask):
        out = {}
        for t, x in vector.items():
            same = (H if t & bit else 0) + (3 if raw else 0)
            toggle = Q if t & bit else 1
            out[t] = out.get(t, 0) + same * x
            out[t ^ bit] = out.get(t ^ bit, 0) + toggle * x
        # The two required projections use only mod 4 and mod 2, respectively.
        vector = {t: x % 4 for t, x in out.items() if x % 4}
    return vector


def projections(vector):
    retained = {t: x % 4 for t, x in vector.items() if t.bit_count() <= 10 and x % 4}
    omitted = {t for t, x in vector.items() if t.bit_count() == 11 and x % 2}
    return retained, omitted


def check_high_terms():
    """Use both retained mod 4 and omitted mod 2. Larger layers cost 36 bits."""
    assert Q**11 == -2 * MOD and Q**12 % (4 * MOD) == 0
    count = 0
    # For a fixed input weight we may permute coordinates to make it a prefix.
    # All nonempty operator masks are then checked, including arbitrary overlaps.
    for k in (11, 12, 13):
        for size, scale in ((9, 2), (10, 1)):
            source = {(1 << size) - 1: scale}
            for mask in range(1, 1 << k):
                low, high = projections(apply_operator(mask, source, False))
                if mask.bit_count() >= 2:
                    assert not low and not high
                else:
                    assert all(x % 2 == 0 for x in low.values())
                count += 1
    return count


def check_prefix(k=12):
    """Test the actual raw differences F_prefix - 3*F_previous.

    They include high-order terms. With a translated prefix path the right
    input permutation first brings it back to this same family.
    """
    basis = ((1, 0), (-3, 1))
    # On one bit, verify the two raw output slices before multiplying operators.
    for x, y, z in product(range(2), repeat=3):
        actual = sum(basis[x][i] * basis[y][j] * (1, 3)[i ^ j ^ z]
                     for i, j in product(range(2), repeat=2))
        expected = Q**x * (((3, Q), (1, 3 + H))[x][y] if z else int(x == y))
        assert actual == expected
    count = 0
    for top in combinations(range(k), 10):
        t = sum(1 << i for i in top)
        sources = [{t: 1}] + [{t: 1, t ^ b: 2} for b in bits(t)]
        for source in sources:
            previous = source
            for i in range(k):
                raw = apply_operator((1 << (i + 1)) - 1, source, True)
                diff = {r: raw.get(r, 0) - 3 * previous.get(r, 0)
                        for r in raw.keys() | previous.keys()}
                single = apply_operator(1 << i, source, False)
                assert projections(diff) == projections(single)
                previous = raw
                count += 1
    return count


def span(vectors):
    result = {0}
    for v in vectors:
        if v not in result:
            result |= {w ^ v for w in result}
    return result


def check_affine():
    """Exhaust all nonempty raw output families for each k from 1 to 4."""
    total = full = no_ball = 0
    for k in range(1, 5):
        n = 1 << k
        for mask in range(1, 1 << n):
            family = {i for i in range(n) if mask >> i & 1}
            z0 = min(family)
            # Use the bit n for the zeroth moment, lower bits for the first.
            rows = span(n | z for z in family)
            directions = span(z ^ z0 for z in family)
            assert directions == {v for v in rows if not v & n}
            assert len(rows) == 2 * len(directions)
            has_ball = any(all((center ^ b) in family for b in bits(n - 1))
                           for center in family)
            if has_ball:
                assert len(directions) == n
            if len(directions) == n:
                full += 1
                no_ball += int(not has_ball)
            total += 1
    assert no_ball > 0
    return total, full, no_ball


def convolution(x, y):
    return [sum(w * y[i ^ z] for i, w in enumerate(x)) % MOD for z in range(len(x))]


def moments(w):
    a = b = 0
    for z, x in enumerate(w):
        if x % 2:
            a ^= 1
            b ^= z
    return a, b


def check_weights():
    """All 256 weight parities on three bits, lifted to nontrivial 32-bit words."""
    n = 8
    unit = [1] + [0] * (n - 1)
    probe = [1 << 31] * n  # u^T D_0 for u=2**31 e_0
    rows = [[((mask >> i) & 1) + 2 * (i + 5) * (mask + 7) for i in range(n)]
            for mask in range(1 << n)]
    odd = even = pairs = 0
    for w in rows:
        if moments(w)[0] == 0:
            assert convolution(w, probe) == [0] * n
            even += 1
            continue
        assert convolution(w, probe) == probe
        odd += 1
        # w*w = 1 mod 2. Each iteration squares the error, reaching 32 bits.
        inv = w
        for _ in range(5):
            error = convolution(w, inv)
            inv = convolution(inv, [2 * a - b for a, b in zip(unit, error)])
        assert convolution(w, inv) == unit
        for row in rows:
            a, b = moments(row)
            adjusted = convolution(row, inv)
            assert moments(adjusted) == (a, b ^ (moments(inv)[1] if a else 0))
            pairs += 1
    assert odd == even == 128
    return odd, even, pairs


def check_boundaries():
    # Positive affine dimension does not imply the presence of a unit direction.
    assert span((0, 3)) == {0, 3}
    assert not span((0, 3)).intersection({1, 2})
    # A full affine span does not guarantee a literal radius-one ball.
    path = {0, 1, 3, 7}
    assert len(span(path)) == 8
    assert not any(all((v ^ b) in path for b in (1, 2, 4)) for v in path)
    # The adjacent pair includes a unit-weight row, yet only one direction.
    adjacent = span((8 | 0, 8 | 1))
    assert 8 in adjacent and {v for v in adjacent if v < 8} == {0, 1}
    # Restricting the right side to e_0 invalidates the shift argument.
    u = (-3, 1)
    assert u[0] + 3 * u[1] == 0
    assert (3 * u[0] + u[1]) % MOD != 0
    # Even weights may still give a nonzero task but lose the high-bit probe.
    assert (1 + 3) % MOD and ((1 + 3) << 31) % MOD == 0
    # A coordinate-wise right network can realize every independent output
    # u_i(a)*b_j. Its visible diagonal support stays visible after widening.
    for k, guard in product(range(1, 17), (0, 1, 328)):
        size = sum(comb(k, j) * (1 << k) for j in range(k + 1)
                   if (Q**j << guard) % (MOD << guard))
        assert size == (1 << k) * sum(comb(k, j) for j in range(11))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertion checks")
    print("Adjacent output coefficient cases for k=1..64", check_adjacent())
    print("Operator masks and input layers", check_high_terms())
    print("Raw prefix differences on all 12-bit probes", check_prefix())
    total, full, no_ball = check_affine()
    print("Raw families", total, "full affine span", full, "full without a ball", no_ball)
    odd, even, pairs = check_weights()
    print("Odd invertible rows", odd, "even rows", even, "moment changes", pairs)
    check_boundaries()
    print("Boundary checks passed")
