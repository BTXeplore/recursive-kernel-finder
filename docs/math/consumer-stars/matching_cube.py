"""Exact binary checks of the matching correction in matching.md.

The first edge in a d-dimensional orbit is bit 0. A vertex and its
bit-0 partner share one output coordinate. Bitsets represent columns.
No third-party modules are needed.
"""
from math import comb


def rank(columns):
    basis = {}
    for column in columns:
        while column:
            i = column.bit_length() - 1
            if i not in basis:
                basis[i] = column
                break
            column ^= basis[i]
    return len(basis)


def check(d):
    width = 1 << d
    original, compressed = [], []
    # Eight-set columns compatible with an orbit omit exactly one edge.
    # Edges not in the orbit cannot contribute. Static vertices, if any,
    # must also occur in an eligible input.
    rows = range(width // 2)
    for axis in range(d):
        choices = [v for v in range(width) if not v & (1 << axis)]
        # Evaluate F^T(e_s+e_partner) directly by deleting one axis.
        masks = [sum(1 << s for s in rows
                     if any(((2*s+side) & ~(1 << axis)) == col for side in (0, 1)))
                 for col in choices]
        for v, mask in zip(choices, masks):
            other = v | (1 << axis)
            original.append((1 << v) ^ (1 << other))
            folded = (1 << (v >> 1)) ^ (1 << (other >> 1))
            compressed.append(folded)
            # Delete reference row 0 and add it to every retained x.
            predicted = 0
            if axis != 0:
                for s in rows:
                    if s and mask & (1 << s):
                        predicted ^= (1 << s) | 1
            assert predicted == folded, (d, axis, v)
    before, after = rank(original), rank(compressed)
    assert (before, after) == (width - 1, width//2 - 1)
    print(f"d={d} edges={len(original)} rank={before} folded={after} PASS")


def count(k, p):
    # Classify the clean nine-sets by how many paired edges they meet.
    return sum((2**(d-1) - 1)*comb(p, d)*comb(k-2*p, 9-d) for d in range(1, 10))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("This verifier needs Python assertions.")
    for dimension in range(1, 10):
        check(dimension)
    for k in range(101):
        assert count(k, k//2) == 255*comb(k//2, 9) + (k % 2)*127*comb(k//2, 8)
        for p in range(k//2+1):
            # Weighted choices, counting 2^d, 1 and 0^d respectively.
            total = sum(2**d * comb(p, d)*comb(k-2*p, 9-d) for d in range(10))
            assert 2*count(k, p) == total - 2*comb(k-p, 9) + comb(k-2*p, 9)
    print("matching interpolation, 0<=2p<=k<=100 PASS")
