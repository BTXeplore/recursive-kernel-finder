"""Product bounds for tensor powers, without constructing the tensor power.

The lower bound counts independent generators of the image of a flattening
over a power-of-two ring. See README for the group argument and its scope.
"""
from collections import Counter


def valuations(readers, bits):
    """Nonzero Smith entries 2**v of the XOR flattening over Z/(2**bits).

    Pack each row as one Python integer with independent unsigned fields.
    For m <= 2**bits, (m-1) + (m-1)**2 < 2**(2*bits). Thus adding a
    multiple of another row cannot carry between fields before masking.
    """
    n = len(readers[0])
    columns = len(readers)*n
    size = (2*bits+7)//8
    stride = 8*size
    ones = ((1 << (stride*columns))-1)//((1 << stride)-1)
    modulus = 1 << bits
    mask = (modulus-1)*ones
    encoded = [[(v % modulus).to_bytes(size, "little") for v in row] for row in readers]
    rows = [int.from_bytes(b"".join(r[i ^ j] for r in encoded for j in range(n)), "little")
            for i in range(n)]
    result = []
    exponent = 0
    while rows and exponent < bits:
        for i, row in enumerate(rows):
            units = row & ones
            if units:
                break
        else:
            # All remaining entries are even. Divide by two and work modulo m/2.
            rows = [r >> 1 for r in rows if r]
            modulus >>= 1
            mask = (modulus-1)*ones
            exponent += 1
            continue
        # Normalize one odd pivot, then eliminate its column. The pivot row
        # can now be dropped. Clearing its other entries by column operations
        # leaves the rest of the matrix unchanged.
        offset = (units & -units).bit_length()-1
        pivot = rows.pop(i)
        pivot = (pivot * pow((pivot >> offset) % modulus, -1, modulus)) & mask
        rows = [(r + (-(r >> offset) % modulus)*pivot) & mask for r in rows if r]
        result.append(exponent)
    return result


def power_bound(p, power=1, bits=32):
    """Count visible products of invariant factors, truncating at the word width."""
    if type(power) is not int or not 1 <= power <= 64:
        raise ValueError("expected tensor power 1..64")
    if type(bits) is not int or not 1 <= bits <= 64:
        raise ValueError("expected word width 1..64")
    # The quotient deletes only duplicate rows and columns up to sign.
    # Try short fields first for large matrices. The number of nonzero
    # Smith entries cannot exceed the rational rank, so reaching it
    # certifies that no higher valuations are missing.
    rank = len(p.active)
    vals = valuations(p.reduced, min(bits, 4))
    if len(vals) < rank and bits > 4:
        vals = valuations(p.reduced, bits)
    base = Counter(vals)
    profile = {0: 1}
    for _ in range(power):
        new = Counter()
        for i, count in profile.items():
            for j, weight in base.items():
                if i+j < bits:
                    new[i+j] += count*weight
        profile = new
    lower = sum(profile.values())
    # If every diagonal entry vanishes, the entire coefficient tensor is zero.
    upper = rank**power if lower else 0
    if len(vals) > rank or lower > upper:
        raise ArithmeticError("inconsistent flattening and Walsh certificates")
    # With just one output, diagonalizing the matrix is also a construction.
    matrix = len(p.readers) == 1
    if matrix:
        upper = lower
    return dict(power=power, bits=bits, base_valuations=sorted(base.items()),
                lower=lower, upper=upper, exact=lower == upper,
                sufficient_guard_bits=power*max(p.shifts) if upper and not matrix else 0,
                scope="bilinear products with an exact final shift on a widened numerator")
