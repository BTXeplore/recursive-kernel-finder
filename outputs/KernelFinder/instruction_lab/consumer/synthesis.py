"""Complete shortest-term synthesis in a declared, finite bilinear grammar.

The unit bank enumerates 0..3 terms (4 coordinate products always suffice).
Widening the coefficients can also turn a 4 into a 3. A pair index closes
that last gap. Algebraic bounds never prune measured latency candidates.
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from .discover import MISSING, SIZE, cpu_table, decode, gpu_runner, target
from .expand import bank, enumerate_pairs, infer_limits, unpack
from .pencil import integer_lower_bound, witness_error
from .modular import certificate, reachable
from .word import word_program


def triples(digits, rows, *, cuda=False):
    """Meet in the middle. Return the lexicographically first triple or None."""
    if not rows:
        return []
    if digits.dtype != np.int8 or digits.ndim != 2 or digits.shape[1] != 8 or not len(digits):
        raise ValueError("expected nonempty matrix of atoms")
    if digits.min() < -8 or digits.max() > 8:
        raise ValueError("packed key would not be certified")
    if any(len(row) != 8 or any(x not in (-1, 0, 1) for x in row) for row in rows):
        raise ValueError("expected ternary target keys")
    if cuda:
        import cupy as xp
    else:
        xp = np

    # Every coordinate of atom+atom+atom-target is in [-25,25].
    # A base-64 sum of such signed digits vanishes iff every digit vanishes,
    # by repeated reduction modulo 64. Magnitude is below 2**48.
    weights = xp.asarray([64**i for i in range(8)], dtype=xp.int64)
    values = (xp.asarray(digits)*weights).sum(axis=1, dtype=xp.int64)
    # Use the same row-major ordering on both devices. Include repetitions.
    i, j = xp.triu_indices(len(digits))
    packed, first = xp.unique(values[i]+values[j], return_index=True)
    query = (xp.asarray(rows, dtype=xp.int64)*weights).sum(axis=1)
    required = query[:, None] - values[None, :]
    pos = xp.minimum(xp.searchsorted(packed, required), len(packed)-1)
    equal = packed[pos] == required
    a = equal.argmax(axis=1)
    rank = xp.arange(len(rows))
    pair = first[pos[rank,a]]
    ids = xp.stack((equal[rank,a], a, i[pair], j[pair]), axis=1)
    result = ids.get() if cuda else ids
    return [(int(u),int(v),int(w)) if ok else None for ok,u,v,w in result]


def compile_bank(cuda=False):
    """Synthesize all 3**8 readouts, returning a replayable representative for each."""
    initial = gpu_runner()[0]() if cuda else cpu_table()
    gaps = infer_limits(initial)
    bounds = tuple(max((s[i] for s in gaps), default=1) for i in range(3))
    factors, digits = bank(bounds)
    pairs = enumerate_pairs(digits, cuda)
    unit = [decode(i, int(code)) for i,code in enumerate(initial)]
    selected = [unpack(factors, code) if code != MISSING else unit[i]
                for i,code in enumerate(pairs)]
    todo = [i for i,terms in enumerate(selected) if len(terms)==4]
    found = triples(digits, [target(i) for i in todo], cuda=cuda)
    for i, indices in zip(todo, found, strict=True):
        if indices is not None:
            selected[i] = tuple(factors[j] for j in indices if j)
    proofs = Counter()
    for i,terms in enumerate(selected):
        row = target(i)
        if witness_error(row, terms) is not None:
            raise ArithmeticError(f"invalid factorization for readout {i}")
        if len(terms) != integer_lower_bound(row):
            raise ArithmeticError(f"no matching integer lower bound for readout {i}")
        independent = certificate(row)
        if len(terms) != independent["integer"]:
            raise ArithmeticError(f"modular proof missing for readout {i}")
        proofs[len(terms), 2 if len(terms)==independent["mod2"] else 3] += 1
        if len(terms) > len(unit[i]):
            raise ArithmeticError("lost an old witness")
    words = [word_program(target(i),fs) for i,fs in enumerate(selected)]

    def signature(table):
        digest = sha256()
        for terms in table:
            digest.update(json.dumps([asdict(f) for f in terms], sort_keys=True,
                                     separators=(",", ":")).encode()+b"\n")
        return digest.hexdigest()

    receipt = {
        "engine": "cuda" if cuda else "numpy",
        "scope": "integer identities, primitive left/right vectors, signed output weights",
        "objective": "minimum integer bilinear terms for one fixed input partition",
        "matched_lower_bounds": SIZE,
        "field_sizes": {str(p):list(map(len,reachable(p))) for p in (2,3)},
        "independent_bounds": {f"{r}/mod{p}":v for (r,p),v in sorted(proofs.items())},
        "coefficient_limits": bounds,
        "discovered_gaps": [{"limits": s, "cases": n} for s,n in sorted(gaps.items())],
        "targets": SIZE, "atoms": len(factors)-1,
        "unit_histogram": dict(sorted(Counter(map(len, unit)).items())),
        "widened_histogram": dict(sorted(Counter(map(len, selected)).items())),
        "four_term_rechecks": len(todo),
        "three_term_recoveries": sum(x is not None for x in found),
        "witness_sha256": signature(selected),
        "word": {
            "objective": "minimum uint32 bilinear terms for one fixed input partition",
            "mod4_sizes": list(map(len,reachable(4))),
            "word_only_pairs": sum(len(v)<len(u) for u,v in zip(selected,words,strict=True)),
            "histogram": dict(sorted(Counter(map(len,words)).items())),
            "witness_sha256": signature(words),
        },
    }
    return receipt, unit, selected
