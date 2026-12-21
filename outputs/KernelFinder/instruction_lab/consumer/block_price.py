"""Costs of the I,J blocks with arbitrary shared extra outputs.

Each input row is one output, with an (X,Y) coefficient pair per block.
All 2L core coordinates are independently required. No cross-block reads.
See BLOCKS.md for the substitution proof, scope and word lifting limits.
"""
from math import gcd
from .word_plan import CONFLICT, compile_block, direction, merge, prefix_count


def _ord2(x):
    return (x & -x).bit_length()-1


def _socle(vectors, bits):
    """Basis of {b in F2^n : 2^(bits-1) b belongs to the input module}."""
    mask = (1 << bits)-1
    rows = [[a & mask for a in v] for v in vectors]
    basis = []
    while rows:
        pivot = min(((_ord2(x), i, j) for i, row in enumerate(rows)
                     for j, x in enumerate(row) if x), default=None)
        if pivot is None:
            break
        e, i, j = pivot
        v = rows.pop(i)
        inv = pow(v[j] >> e, -1, 1 << bits)
        v = [(x*inv) & mask for x in v]
        basis.append([(x >> e) & 1 for x in v])
        for r, row in enumerate(rows):
            if row[j]:
                c = row[j] >> e
                rows[r] = [(x-c*y) & mask for x, y in zip(row, v)]
    return basis


def _two(rows):
    """Whether a list of coordinate pairs spans a plane over Q or F2."""
    u, v = 0, 0
    for x, y in rows:
        if u or v:
            det = u*y-v*x
            if det:
                return True
        else:
            u, v = x, y
    return False


def _line(pairs, bits):
    if bits is None:
        j, x, y = next(((i, x, y) for i, (x, y) in enumerate(pairs) if x or y), (0, 1, 0))
        scale = gcd(x, y)
        return j, [x//scale, y//scale]
    mask = (1 << bits)-1
    e, index, x, y = min(((_ord2((x | y) & mask), j, x & mask, y & mask)
                      for j, (x, y) in enumerate(pairs) if (x | y) & mask),
                     default=(0, 0, 1, 0))
    return index, [x >> e, y >> e]


def _second(pairs, line, bits):
    # Completing a primitive line to a unimodular basis puts the second
    # coordinates in the determinant ideal. Its valuation is Smith e2.
    x, y = line
    mask = (1 << bits)-1
    return min((_ord2(d) for a, b in pairs if (d := (x*b-y*a) & mask)), default=bits)


def price(outputs, bits=None, shift=0, construct=False, details=False):
    """Count field/word products. A positive shift may leave a conditional gap."""
    if bits is not None and (type(bits) is not int or not 1 <= bits <= 64):
        raise ValueError("bits must be an integer in 1..64")
    if type(shift) is not int or shift < 0 or shift.bit_length() > 32 or (shift and bits is None):
        raise ValueError("shift requires word bits and a nonnegative 32-bit integer")
    if type(outputs) is not list or not 1 <= len(outputs) <= 512:
        raise ValueError("supply 1..512 outputs")
    if type(outputs[0]) is not list or not 1 <= len(outputs[0]) <= 64:
        raise ValueError("supply 1..64 blocks")
    count = len(outputs[0])
    for row in outputs:
        if type(row) is not list or len(row) != count:
            raise ValueError("each output needs one coordinate pair per block")
        for pair in row:
            if (type(pair) is not list or len(pair) != 2 or
                    any(type(x) is not int or x.bit_length() > 128 for x in pair)):
                raise ValueError("expected [x,y] with integer magnitudes below 2^128")
    if type(construct) is not bool or (construct and (bits is None or len(outputs)*count > 1024)):
        raise ValueError("construction requires word bits and at most 1024 block observations")
    pair_count = count*len(outputs)*(len(outputs)-1)//2
    if type(details) is not bool or (details and (bits is None or shift or pair_count > 4096)):
        raise ValueError("details require pure words and at most 4096 block-pair checks")
    four, lines, exponents, witnesses = [], [], [], []
    for i, pairs in enumerate(zip(*outputs)):
        j, line = _line(pairs, bits)
        if bits is None:
            full = _two(pairs)
        else:
            e = _second(pairs, line, bits)
            exponents.append(e)
            full = e < bits
        if full:
            four.append(i)
            if bits is None:
                k = next(k for k, (x, y) in enumerate(pairs) if line[0]*y != line[1]*x)
            else:
                mask = (1 << bits)-1
                k = next(k for k, (x, y) in enumerate(pairs) if (line[0]*y-line[1]*x) & mask)
            witnesses.append(dict(block=i, outputs=[j, k]))
        lines.append(None if full else line)
    hi = 3*count+len(four)
    lo = hi
    proof = "field_substitution" if bits is None else "unit_pivots"
    bounds = {proof: lo}
    if shift:
        # Only two batches of input pivots are needed, one per side.
        # The final batch need not preserve an additional base here.
        costs = sorted(exponents[i] for i in four)
        lo = 3*count if bits > shift else 2*count
        for i, e in enumerate(costs):
            required = shift+e if i == 0 else 2*shift+e+costs[i-1]
            if bits > required:
                lo = 3*count+i+1
            else:
                break
        # An integral lift must also pay the output flattening rank.
        vectors = [[x for pair in row for x in pair] for row in outputs]
        bounds = {"output_flattening": 2*count+len(_socle(vectors, bits))}
        if bits > shift:
            bounds["finite_precision"] = lo
        proof = max(bounds, key=bounds.get)
        lo = bounds[proof]
    plan = []
    if construct:
        for i, pairs in enumerate(zip(*outputs)):
            factors, weights = compile_block(bits, [(x, y, 0, 0) for x, y in pairs])
            if len(factors) != 3 + (i in four):
                raise ArithmeticError("line and determinant disagree")
            plan.append(dict(factors=factors, weights=weights))
    cache = None
    if bits is not None and not shift:
        # Each reader must keep its 3L-product plan when only exact product
        # matches are reused. Joint linear recombination removes that constraint.
        counts = [prefix_count(bits, [(x, y, 0, 0) for x, y in pairs]) for pairs in zip(*outputs)]
        if sum(k > 1 for k in counts) != len(four):
            raise ArithmeticError("prefix conflicts disagree with the local projection")
        cache = dict(independent_recompute=3*count*len(outputs), directions_per_block=counts,
                     identical_products_only=3*sum(counts), linear_reuse=hi)
        if details:
            states = [[direction(bits, (x, y, 0, 0)) for x, y in row] for row in outputs]
            edges = []
            for i, row in enumerate(states):
                for j in range(i+1, len(states)):
                    bad = [k for k, (a, b) in enumerate(zip(row, states[j]))
                           if merge(a, b) == CONFLICT]
                    if bad:
                        edges.append(dict(outputs=[i, j], blocks=bad))
            cache.update(directions=states, conflicts=edges)
    return dict(domain="rational" if bits is None else "word", bits=bits, shift=shift,
                blocks=count, lower=lo, upper=hi, exact=lo == hi, proof=proof,
                lower_bounds=bounds, construction_shift=0 if construct else None,
                use_four_in_construction=four, three_term_lines=lines,
                conflict_pairs=witnesses, construction=plan, shared_input_cache=cache,
                second_exponents=exponents, can_dispatch=False, authorizes_speed_claim=False)
