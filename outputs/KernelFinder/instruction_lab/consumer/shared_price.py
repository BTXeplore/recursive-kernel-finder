"""Exact bilinear rank for ONE two-scalar input shared across all blocks.

The two coordinates of every core block are read. A row of extras gives
[A0,A1,B0,B1] at each block for a*A*v + b*B*v. See SHARED.md.
"""
from fractions import Fraction as Q

# K = [[0, e], [1, t]]. Both characteristic polynomials are irreducible over Q.
ACTIONS = {"rotation": (-1, 0), "golden": (1, 1)}


def _unit(n, j):
    return [Q(i == j) for i in range(n)]


def _action(row, e, t, inverse=False):
    for x, y in zip(row[::2], row[1::2]):
        yield from ((e * (y - t*x), x) if inverse else (y, e*x + t*y))


def _add(basis, row):
    v = list(row)
    for j, pivot in basis.items():
        if v[j]:
            v = [x - v[j]*y for x, y in zip(v, pivot)]
    for j, value in enumerate(v):
        if value:
            basis[j] = [x/value for x in v]
            return True
    return False


def _independent(rows):
    basis = {}
    for row in rows:
        _add(basis, row)
    return list(basis.values())


def _inverse(rows):
    n = len(rows)
    a = [row + _unit(n, i) for i, row in enumerate(rows)]
    for j in range(n):
        k = next(k for k in range(j, n) if a[k][j])
        a[j], a[k] = a[k], a[j]
        a[j] = [x/a[j][j] for x in a[j]]
        for i in range(n):
            if i != j and a[i][j]:
                a[i] = [x - a[i][j]*y for x, y in zip(a[i], a[j])]
    return [r[n:] for r in a]


def _strings(rows):
    return [list(map(str, r)) for r in rows]


def _plan(m, w, u, p, c, e, t):
    # Complete a basis over Q[K], first inside U, then W+WK, then the ambient space.
    basis, transform, widths = {}, [], []
    for sources in (u, w, (_unit(m, i) for i in range(m))):
        for row in sources:
            if _add(basis, row):
                kr = list(_action(row, e, t))
                if not _add(basis, kr):
                    raise ArithmeticError("dependent quadratic pair")
                transform.extend((row, kr))
                widths.append(4 if sources is u else 3)
    inv = _inverse(transform)
    coeffs = [[sum(x*y for x, y in zip(r, col)) for col in zip(*inv)] for r in p]
    if any(width == 3 and r[2*i+1] for r in coeffs for i, width in enumerate(widths)):
        raise ArithmeticError("unavailable a-coordinate")
    # Apply the same template independently in each transformed pair. Entries
    # are multipliers on (a,b) and on the transformed coordinates (x,y).
    return dict(transform=_strings(transform), recover_core=_strings(inv), widths=widths,
                products=[[1, 0, 1, 0], [0, 1, 0, 1], [1, e, 1, 1], [1, 0, 0, 1]],
                core_rows=[[1, 1, 0, 0], [-1, t-e, 1, 0]],
                extra_from_core=_strings(c), extra_from_a_transformed=_strings(coeffs))


def price(blocks, outputs, action="rotation", construct=False):
    """Count exact scalar products over Q. No claim about floating point or runtime."""
    if type(blocks) is not int or not 1 <= blocks <= 64:
        raise ValueError("expected 1..64 blocks")
    if type(action) is not str or action not in ACTIONS:
        raise ValueError("unknown quadratic action")
    if type(construct) is not bool or (construct and blocks > 12):
        raise ValueError("factor construction supported up to 12 blocks")
    if type(outputs) is not list or len(outputs) > 128:
        raise ValueError("expected at most 128 extra readouts")
    e, t = ACTIONS[action]
    p, c = [], []
    for row in outputs:
        if type(row) is not list or len(row) != blocks:
            raise ValueError("one four-tuple per block")
        for entry in row:
            if (type(entry) is not list or len(entry) != 4
                    or any(type(x) is not int or x.bit_length() > 32 for x in entry)):
                raise ValueError("expected four signed integer coefficients below 2^32 in magnitude")
        a, b = ([Q(x) for entry in row for x in entry[i:i+2]] for i in (0, 2))
        c.append(list(_action(b, e, t, inverse=True)))
        p.append([x-y for x, y in zip(a, c[-1])])
    m = 2*blocks
    w = _independent(p)
    # Eliminate [W | W] against [WK | 0]. The zero-left rows span U on the right.
    augmented = [r+r for r in w] + [list(_action(r, e, t)) + [Q(0)]*m for r in w]
    u = [r[m:] for r in _independent(augmented) if not any(r[:m])]
    if len(u) % 2:
        raise ArithmeticError("odd quadratic intersection")
    q = len(w) - len(u)//2
    rank = 3*blocks + len(w) - q
    plan = _plan(m, w, u, p, c, e, t) if construct else None
    return dict(domain="rational", action=action, blocks=blocks, coefficient_pairs=1,
                readout_rank=len(w), closure_rank=2*q, intersection_rank=len(u),
                lower=rank, upper=rank, exact=True, construction=plan,
                can_dispatch=False, can_prune=False, authorizes_speed_claim=False)
