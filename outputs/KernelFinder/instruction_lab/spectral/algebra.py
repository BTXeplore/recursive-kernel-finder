"""Factor a *family* of integral XOR readers through a common signed quotient.

All rank claims are over Q for the displayed integer lift. Dividing a residue
by a power of two requires the extra bits proved in SpectralLift.lean.
"""
from dataclasses import dataclass

from ..consumer.xor_power import edges


def character(mask, x):
    return 1 - 2*((mask & x).bit_count() & 1)


def walsh(row):
    v = list(row)
    for i, j in edges(len(v).bit_length()-1):
        v[i], v[j] = v[i]+v[j], v[i]-v[j]
    return tuple(v)


def v2(x):
    """Exponent of 2 in a nonzero integer."""
    if not x:
        raise ValueError("zero has no finite valuation")
    return (x & -x).bit_length()-1


def affine_basis(support):
    """RREF of the span of frequency differences, with a canonical origin."""
    origin = min(support, default=0)
    pivots = {}
    for k in sorted(support):
        row = k ^ origin
        for bit in sorted(pivots):
            if row & bit:
                row ^= pivots[bit]
        if row:
            pivot = row & -row
            for bit in pivots:
                if pivots[bit] & pivot:
                    pivots[bit] ^= row
            pivots[pivot] = row
    for bit, row in pivots.items():
        if origin & bit:
            origin ^= row
    return origin, tuple(pivots[i] for i in sorted(pivots))


def image(mask, basis):
    result = 0
    for i, row in enumerate(basis):
        if mask >> i & 1:
            result ^= row
    return result


def project(x, basis):
    return sum(((x & row).bit_count() & 1) << j for j, row in enumerate(basis))


def normalize(row):
    """Reduce a row of rational Walsh coefficients to numerator / 2**shift."""
    transformed = walsh(row)
    rank = len(row).bit_length()-1
    cancel = min([rank] + [v2(x) for x in transformed if x])
    return tuple(x >> cancel for x in transformed), rank-cancel


@dataclass(frozen=True)
class Plan:
    readers: tuple
    phase: int
    basis: tuple
    reduced: tuple
    numerators: tuple
    shifts: tuple

    @property
    def n(self):
        return len(self.readers[0])

    @property
    def q(self):
        return 1 << len(self.basis)

    @property
    def representatives(self):
        pivots = tuple(row & -row for row in self.basis)
        return tuple(image(i, pivots) for i in range(self.q))

    @property
    def kernel(self):
        return tuple(i for i in range(self.n) if project(i, self.basis) == 0)

    @property
    def active(self):
        return tuple(j for j in range(self.q) if any(c[j] for c in self.numerators))

    def widths(self, bits):
        # Sufficient precision per independent spectral channel. Zero means unused.
        return [max([0] + [bits + d - v2(a[j]) for a, d in zip(self.numerators, self.shifts)
                          if a[j]]) for j in range(self.q)]


def plan(readers):
    if not isinstance(readers, (list, tuple)) or not 1 <= len(readers) <= 32:
        raise ValueError("expected 1..32 integer reader rows")
    if not all(isinstance(r, (tuple, list)) for r in readers):
        raise ValueError("expected a matrix of integers")
    n = len(readers[0])
    if not 1 <= n <= 256 or n & (n-1) or any(len(r) != n for r in readers):
        raise ValueError("reader width must be a common power of two up to 256")
    if any(type(x) is not int or abs(x) > 127 for row in readers for x in row):
        raise ValueError("expected integer reader weights from -127 through 127")
    rows = tuple(map(tuple, readers))
    support = {j for row in rows for j, x in enumerate(walsh(row)) if x}
    phase, basis = affine_basis(support)
    pivots = tuple(x & -x for x in basis)
    reps = tuple(image(i, pivots) for i in range(1 << len(basis)))
    reduced = tuple(tuple(character(phase, i)*row[i] for i in reps) for row in rows)
    coeff, shifts = zip(*(normalize(row) for row in reduced))
    result = Plan(rows, phase, basis, reduced, coeff, shifts)
    if {phase ^ image(j, basis) for j in result.active} != support:
        raise ArithmeticError("incorrect spectral support")
    verify(result)
    return result


def verify(p):
    """Check all XOR differences directly, without relying on the butterfly code."""
    if len(p.readers) != len(p.shifts) or not 0 <= p.phase < p.n:
        raise ValueError("invalid decoder")
    for x in range(p.n):
        q = project(x, p.basis)
        sign = character(p.phase, x)
        chars = tuple(character(i, q) for i in range(p.q))
        for r, w, a, d in zip(p.readers, p.reduced, p.numerators, p.shifts, strict=True):
            if len(w) != p.q or len(a) != p.q or not 0 <= d <= len(p.basis):
                raise ValueError("invalid quotient shape or shift")
            if sign*w[q] != r[x] or sign*sum(u*v for u, v in zip(a, chars)) != r[x] << d:
                raise ValueError(f"reader coefficient mismatch at XOR difference {x}")


def execute(p, a, b, bits=32):
    """Evaluate with finite modular products, then perform the certified shift."""
    if type(bits) is not int or not 1 <= bits <= 64:
        raise ValueError("expected 1..64 output bits")

    def pooled(values):
        if len(values) != p.n or any(type(x) is not int for x in values):
            raise ValueError("one integer per group element required")
        out = [0]*p.q
        for i, value in enumerate(values):
            out[project(i, p.basis)] += character(p.phase, i)*value
        return walsh([v % (1 << bits) for v in out])

    left, right = pooled(a), pooled(b)
    products = [x*y % (1 << width) if width else 0
                for x, y, width in zip(left, right, p.widths(bits))]
    result = []
    for row, d in zip(p.numerators, p.shifts):
        z = sum(c*t for c, t in zip(row, products)) % (1 << (bits+d))
        if z % (1 << d):
            raise ArithmeticError("nonintegral decoder")
        result.append(z >> d)
    return result


def lost_bit(p, bits=32):
    """A basis input refuting the same decoder with one guard bit removed."""
    d = max(p.shifts)
    if not d:
        return None
    i = p.shifts.index(d)
    k = min((k for k, x in enumerate(p.readers[i]) if x), key=lambda k: v2(p.readers[i][k]))
    m = v2(p.readers[i][k])
    if bits <= m:
        return None
    value = 1 << (bits-1-m)
    v = value * p.readers[i][k]
    return dict(reader=i, a_index=0, a_value=1, b_index=k, b_value=value, remaining_inputs=0,
                required_bits=bits+d, expected=v % (1 << bits),
                one_bit_short=((v << d) % (1 << (bits+d-1))) >> d)


def describe(p):
    return dict(length=p.n, quotient=p.q, phase=p.phase, masks=list(p.basis),
                rational_rank=len(p.active), support=[p.phase ^ image(j, p.basis) for j in p.active],
                product_bits=p.widths(32), numerators=p.numerators, shifts=p.shifts,
                guard_counterexample=lost_bit(p), can_dispatch=False, can_prune=False,
                scope="rational rank of this integer lift, uint32 reconstruction with guarded exact shifts")
