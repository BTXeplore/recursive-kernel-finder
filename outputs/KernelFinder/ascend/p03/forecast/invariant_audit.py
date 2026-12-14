"""Keep equality to v21 separate from independent arithmetic invariants."""
from itertools import product

from .graph import check
from .model import rational

FLAGS = ([True, False], [False, False], [False, True], [True, True])


def cases():
    for m, extreme in product((1, 24, 96, 385, 1711, 4179), (False, True)):
        yield 1, m, extreme
    for k, sizes in enumerate([
        (17, 96, 385, 1537, 3073, 4179),
        (16385, 20000, 32768, 50000),
        range(7),
        [96],
        (20000, 3073, 3072, 1537, 385, 384, 64, 15, 0, 8),
        ([12, 96, 240, 512], [512, 240, 96, 12])
    ], 2):
        for m in sizes:
            yield k, m, None
    for m, flags in product((96, 4179), FLAGS):
        yield 8, m, flags
        yield 9, m, flags
    for steps, eps in product((1, 5, 20, 40), (1e-6, 1e-5, 1e-3)):
        yield 10, steps, eps


def six(v):
    check(len(v) == 6 and all(rational(x) >= 0 for x in v), "expected six finite discrepancies")
    return max(v)


def diagnostics(events):
    residual = {True: [], False: []}
    failed, permutation, norm, growth = [], [], [], []
    for (k, m, v), (expected, size, param) in zip(events, cases(), strict=True):
        check(k == expected and m == size, "invariant case drift")
        if k == 1:
            check(v["extreme"] is param and rational(v["residual"]) >= 0 and
                  type(v["passed"]) is bool, "invalid Sinkhorn evidence")
            check(not v["passed"] or v["residual"] <= 1e-5, "impossible residual verdict")
            if not v["passed"]:
                failed.append([m, param])
            residual[param].append(v["residual"])
        elif k == 2:
            check(len(v["max_abs"]) == 2, "missing permutation comparison")
            permutation.extend(map(six, v["max_abs"]))
        elif 3 <= k <= 6:
            check(v is True, "invariant mismatch")
        elif k == 7:
            check(type(v["delta"]) is int, "missing allocator observation")
            growth.append(v["delta"])
        elif k in (8, 9):
            check(v == param and all(type(b) is bool for b in v), "reader mismatch")
        elif k == 10:
            check(v["eps"] == param, "epsilon drift")
            norm.append(six(v["rel_l2"]))
    return dict(extreme_residual=max(residual[True]), normal_residual=max(residual[False]),
                failed_sinkhorn=failed, max_reorder_error=max(permutation),
                max_relative_l2=max(norm), graph_growth_bytes=growth)


def audit(events):
    d = diagnostics(events)
    return {k: d[k] for k in ("extreme_residual", "normal_residual")}
