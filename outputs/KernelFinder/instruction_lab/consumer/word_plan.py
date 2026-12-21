"""Mergeable exact pure-word planner for independent 2x2 I,J cores.

A block is a tuple (a,b,c,d) in row-major order. A summary is None (zero),
(n,u,v) for a primitive direction at n bits, or CONFLICT (four products).
All inputs and outputs of compile_block are ordinary Python integers modulo 2**w.
See BLOCKS.md for the cost theorem and streaming contract.
"""
from itertools import product

CONFLICT = (0, 0, 0)
I = (1, 0, 0, 1)
J = (0, 1, 1, 1)


def direction(w, matrix):
    """Canonical normalized direction for one consumer, or None."""
    if w < 1:
        raise ValueError("positive word width required")
    a, b, c, d = matrix
    mask = (1 << w) - 1
    x, y = (a - d + c) & mask, (b - c) & mask
    t = x | y
    if not t:
        return None
    shift = (t & -t).bit_length() - 1
    x, y = x >> shift, y >> shift
    n = w - shift
    modulus = 1 << n
    inv = pow(x if x & 1 else y, -1, modulus)
    return n, x * inv % modulus, y * inv % modulus


def merge(s, t):
    """Identity None, absorbing CONFLICT. Inputs must have the same word width."""
    if s is None:
        return t
    if t is None:
        return s
    if s == CONFLICT or t == CONFLICT:
        return CONFLICT
    if s[0] > t[0]:
        s, t = t, s
    mask = (1 << s[0]) - 1
    if ((s[1] ^ t[1]) | (s[2] ^ t[2])) & mask:
        return CONFLICT
    return t


def summarize(w, matrices):
    state = None
    for matrix in matrices:
        state = merge(state, direction(w, matrix))
        if state == CONFLICT:
            break
    return state


def compile_block(w, matrices):
    """Return product factor pairs and weights, in order I, J, then consumers.

    The output entry of weight row h is sum_j h[j]*(left_j^T x)*(right_j^T y).
    Each consumer matrix must be one 2x2 diagonal block, not a full multi-block table.
    """
    if w < 1:
        raise ValueError("positive word width required")
    matrices = (I, J, *matrices)
    state = summarize(w, matrices)
    modulus = 1 << w
    if state == CONFLICT:
        basis = ((1, 0), (0, 1))
        return tuple(product(basis, repeat=2)), tuple(
            tuple(z % modulus for z in row) for row in matrices
        )
    _, u, v = state or (w, 1, 0)
    det_inv = pow(u*u + u*v - v*v, -1, modulus)

    def column(a, b):
        return (a * det_inv % modulus, b * det_inv % modulus)

    # Columns of H^{-1}, then their sum.
    factors = ((column(-v, u), (0, 1)),
               (column(-u-v, v), (1, 0)),
               (column(-u-2*v, u+v), (1, modulus-1)))
    weights = []
    for a, b, c, d in matrices:
        # H M = [[h, f], [g, -h]].
        h, f, g = v*a+(u+v)*c, v*b+(u+v)*d, -u*a-v*c
        if (h-u*b-v*d) % modulus:
            raise ArithmeticError("incompatible direction")
        weights.append(((f+h) % modulus, (g-h) % modulus, h % modulus))
    return factors, tuple(weights)


def prefix_count(w, matrices):
    """How many distinct full directions are needed by separately optimal readers?"""
    states = {direction(w, matrix) for matrix in matrices}
    states.discard(None)
    # A more precise compatible direction covers every shorter prefix.
    covered = set()
    count = 0
    for n, x, y in sorted(states, reverse=True):
        if (n, x, y) in covered:
            continue
        count += 1
        for b in range(1, n):
            mask = (1 << b)-1
            covered.add((b, x & mask, y & mask))
    return max(count, 1)
