"""One extra bit, with exact final division by two.

Programs must construct 2*T modulo 2**33 before the right shift. This is a
different grammar from pure uint32 bilinear programs. All products refer to
one fixed partition of the inputs, before any mixing of reduction indices.
"""
from dataclasses import asdict
from hashlib import sha256
from itertools import product, permutations
import json

from instruction_lab.tensor_factors import Factor
from .pencil import scaled_pair


def alternative(row):
    """New integer numerator only when the two-ray pencil needs divisor 2."""
    if len(row) != 8 or any(type(x) is not int or abs(x) > 1 for x in row):
        raise ValueError("expected eight ternary coefficients")
    kind, pair = scaled_pair(row[:4], row[4:])
    if kind == "rational_only" and pair[0] == 2:
        return pair[1]
    return None


def guarded_program(row, word_terms):
    pair = alternative(row)
    if pair is not None:
        return pair
    return tuple(Factor(f.left, f.right, tuple(2*x for x in f.output)) for f in word_terms)


def ring_atoms(p):
    """All rank-at-most-one 2x2x2 tensors modulo a power of two.

    Move powers of two out of either input and into the output. An odd
    coordinate is invertible, so normalize the first odd coordinate to 1.
    """
    if p not in (2, 4, 8, 16):
        raise ValueError("unsupported modulus")
    directions = [(1, i) for i in range(p)] + [(i, 1) for i in range(0, p, 2)]
    atoms = set()
    for u, v in product(directions, repeat=2):
        coeff = [x*y % p for x in u for y in v]
        rows = [tuple(w*c % p for c in coeff) for w in range(p)]
        atoms.update(x+y for x in rows for y in rows)
    return atoms


def orbit(row):
    """Axis permutation, independent coordinate permutations, and separable signs."""
    for perm in permutations(range(3)):
        indices = [sum(((i >> j) & 1) << k for j, k in enumerate(perm)) for i in range(8)]
        for flip, sign, scalar in product(range(8), range(8), (1, -1)):
            yield tuple(scalar*(1-2*((i & sign).bit_count() & 1))*row[index ^ flip]
                        for i, index in enumerate(indices))


def pair_exists(row, p, atoms):
    return any(tuple((2*x-y) % p for x, y in zip(row, atom)) in atoms for atom in atoms)


def verify_table(table):
    """Check upper and lower bounds for every row. No determinant-based rejection."""
    from .discover import SIZE, target
    from .word import word_program

    if len(table) != SIZE:
        raise ValueError("incomplete input table")
    atoms = ring_atoms(16)
    histogram, shorter, pending = [0]*4, [], set()
    checksum = sha256()
    for key, integer in enumerate(table):
        row = target(key)
        word = word_program(row, integer)
        terms = guarded_program(row, word)
        for k, i, j in product(range(2), repeat=3):
            got = sum(f.left[i]*f.right[j]*f.output[k] for f in terms)
            if (got-2*row[4*k+2*i+j]) % (1 << 33):
                raise ArithmeticError("invalid scaled coefficient")
        if len(terms) > 3 or (terms and not any(row)):
            raise ArithmeticError("invalid claimed term count")
        if len(terms) > 1 and tuple(2*x % 16 for x in row) in atoms:
            raise ArithmeticError("one-product lower bound missing")
        if len(terms) == 3:
            pending.add(row)
        if len(terms) < len(word):
            shorter.append(key)
        histogram[len(terms)] += 1
        checksum.update(json.dumps([asdict(f) for f in terms], sort_keys=True).encode()+b"\n")

    small = ring_atoms(8)
    representatives = []
    while pending:
        row = min(pending)
        block = set(orbit(row))
        if not block <= pending:
            raise ArithmeticError("unfinished or inconsistent orbit")
        if pair_exists(row, 16, atoms):
            raise ArithmeticError("modulo 16 failed to exclude two products")
        representatives.append(dict(row=list(row), count=len(block), survives_mod8=pair_exists(row, 8, small)))
        pending.difference_update(block)
    return dict(histogram=histogram, strict_word_shortened=len(shorter),
                first_key=shorter[0], atoms_mod16=len(atoms), excluded=representatives,
                numerator_sha256=checksum.hexdigest(), scope="fixed split, scaled numerator 2T modulo 2^33")


def describe(row):
    fs = alternative(row)
    if fs is None:
        return None
    return dict(products=len(fs), factors=[asdict(f) for f in fs], numerator_bits=33, shift=1,
                required_domain="uint32 with a widened numerator", can_dispatch=False)


def emit(row):
    terms = alternative(row)
    if terms is None:
        raise ValueError("no divisor-two alternative")

    def linear(coefficients, values):
        return " + ".join(f"{x % (1 << 64)}ull*{name}"
                          for x, name in zip(coefficients, values, strict=True) if x) or "0ull"

    body = [f"    p{i} += ({linear(f.left, 'ab')}) * ({linear(f.right, 'cd')});"
            for i, f in enumerate(terms)]
    output = []
    for k in range(2):
        numerator = linear([f.output[k] for f in terms], ("p0", "p1"))
        output.append(f"  out[{k}*n+i] = (unsigned)(({numerator}) >> 1);")
    return """extern "C" __global__ void run(const unsigned* in, unsigned* out, unsigned n, unsigned depth) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned long long p0 = 0, p1 = 0;
  for (unsigned k = 0; k < depth; ++k) {
    const unsigned *base = in + 4*k*n+i;
    const unsigned a=base[0], b=base[n], c=base[2*n], d=base[3*n];
""" + "\n".join(body) + "\n  }\n" + "\n".join(output) + "\n}\n"
