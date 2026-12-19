"""Recompute the extra blocks of both.md from the symmetric rank-one columns.

Run with python -I -B -Werror check_both.py. Requires NumPy.
All matrix operations use integers. The scaled weights are multiplied by
eight before reduction, so the difference quotients need no inverse of 2.
"""

from itertools import combinations
from math import comb
from random import Random

import numpy as np


MOD = 256


def subsets(b, size):
    return np.array(
        [sum(1 << x for x in s) for s in combinations(range(b), size)],
        dtype=np.int64,
    )


def contains(rows, columns):
    return ((rows[:, None] & columns[None, :]) == columns[None, :]).astype(np.int64)


def evaluate(size, g):
    """Containment weight of y_I at a set meeting I in j points, j=0,...,size."""
    coefficients = [0] * (size + 1)
    for j in range(size, -1, -1):
        rhs = 1 if j == size else -g * (size - j) * coefficients[j + 1]
        coefficients[j] = rhs * pow(1 - 2 * j * g, -1, MOD) % MOD
    if size == 8:
        coefficients[size] = (1 - 2 * g) % MOD
    return np.array([
        sum(coefficients[j] * comb(i, j) for j in range(i + 1)) % MOD
        for i in range(size + 1)
    ], dtype=np.int64)


def check(b, t, sample=None):
    g = -2 * pow(9 * (1 - 2 * t), -1, MOD) % MOD
    c = (1 - g * (b - 18)) % MOD
    inverse_c = pow(c, -1, MOD)
    pop = np.array([v.bit_count() for v in range(1 << b)], dtype=np.int64)
    ten, nine, eight, seven = (subsets(b, j) for j in (10, 9, 8, 7))
    colors = pop[nine & ((1 << (b // 2)) - 1)] % 2
    big, small = sorted((nine[colors == 0], nine[colors == 1]), key=len, reverse=True)
    nine = np.concatenate((big, small))
    n, m, split = len(ten), len(nine), len(big)
    ident = np.eye(m, dtype=np.int64)
    shear = ident.copy()
    shear[:split] = 0
    shear[split:, :len(small)] = -np.eye(len(small), dtype=np.int64)
    eps = contains(ten, nine)
    f = contains(nine, eight)
    r = f @ f.T
    f7 = contains(eight, seven)
    r8 = f7 @ f7.T

    # Construct the actual columns of the high part before undoing the shear.
    base = np.vstack((np.eye(n, dtype=np.int64), eps.T))
    unit = np.vstack((np.zeros_like(eps), ident))
    shift = -g * np.vstack((eps @ (ident - shear), r))
    short = unit - g * inverse_c * (unit @ r)
    inverse = np.eye(n + m, dtype=np.int64)
    inverse[:n, n:] = -g * (eps @ shear)
    high = inverse @ np.hstack((
        base, (unit + 8 * shift)[:, :split], unit[:, :split], short[:, split:]
    )) % MOD
    y8 = evaluate(8, g)
    ge = y8[pop[ten[:, None] & eight[None, :]]]
    fe = y8[pop[nine[:, None] & eight[None, :]]]
    low = np.vstack((ge, fe[:split], fe[:split], fe[split:])).T

    # Count scalar congruences, including the checks for integrality.
    labels_seen = 0
    tests = 0
    rng = Random(301 * b + t)

    def compare(name, actual, wanted, modulus):
        nonlocal tests
        discrepancy = (actual - wanted) % modulus
        if discrepancy.any():
            row, col = np.argwhere(discrepancy)[0]
            raise AssertionError(
                f"{name}: b={b} t={t} I={label} row={row} col={col} "
                f"difference={discrepancy[row, col]} mod {modulus}"
            )
        tests += discrepancy.size

    left, right = nine[:, None], eight[None, :]
    diff = left ^ right
    union = left | right
    off_diagonal = 1 - np.eye(len(eight), dtype=np.int64)
    highsets = np.concatenate((ten, nine))
    degree = pop[highsets]
    high_diff = highsets[:, None] ^ highsets[None, :]
    high_union = highsets[:, None] | highsets[None, :]
    for size in (2, 3, 4):
        lookup = evaluate(size, g)
        labels = subsets(b, size).tolist()
        if sample is not None:
            labels = rng.sample(labels, sample)
        for label in labels:
            labels_seen += 1
            d = lookup[pop[label & ten]]
            p = lookup[pop[label & nine]]
            weights = np.concatenate((
                8 * g * d, p[:split], ((8 * c - 1) * p)[:split], (8 * c * p)[split:]
            )) % MOD
            # The weighted high-high test uses the same columns as the 8-layer readout.
            high_raw = (high * weights) @ high.T
            corr = (8*g % MOD) * ((f*lookup[pop[label & eight]]) @ f.T)
            if size == 2:
                corr -= (8*g*g*inverse_c % MOD)*((r[:, split:]*p[split:]) @ r[split:])
            inv = inverse[:, n:] % MOD
            high_raw += inv @ (corr % MOD) @ inv.T
            support = ((high_diff & label) == high_diff) & ((high_union & label) == label)
            want = support * np.where(pop[high_union] == 9, 8, np.where(pop[high_union] == 10, 8*g, 0))
            precision = 1 << (26-size-degree[:, None]-degree[None, :])
            compare("weighted high-high", high_raw, want, precision)
            if size == 4:
                continue
            raw = (high * weights) @ low.T
            q108, q98 = raw[:n], raw[n:]
            q88 = (low * weights) @ low.T
            compare("integrality of 10,8 and 9,8", raw, 0, 8)
            compare("integrality of 8,8", q88, 0, 8)

            # Evaluate the target from the local support condition, independently
            # of the projection formulas. The 10-point union vanishes modulo 2.
            supported = ((diff & label) == diff) & ((union & label) == label)
            target98 = supported.astype(np.int64) * np.where(pop[union] == 9, 1, g)
            proj8 = (eight & label) == label
            if size == 3:
                compare("9,8,3", q98, 8 * (target98 + f * proj8), 16)
                continue

            compare("10,8,2", q108, 0, 16)
            # Build the low-cost E_I as the sum over (U,j,i) of both terms.
            extra = np.zeros_like(f)
            for j in (1 << bit for bit in range(b) if label & (1 << bit)):
                i = label ^ j
                eligible = seven[((seven & j) == j) & ((seven & i) == 0)]
                overlap = contains(nine, eligible) @ contains(eight, eligible).T
                extra += overlap * (((left & i) != 0).astype(np.int64) + ((right & i) != 0))
            residual = extra + f * ((b - 9) * proj8 + (pop[right & label] == 1))
            correction = f * proj8 + g * residual
            compare("9,8,2", q98, 8 * (target98 + correction), 32)

            proj7 = (seven & label) == label
            correction88 = r8 * proj8 + r8 * proj8[:, None] - (f7 * proj7) @ f7.T
            target88 = (eight[:, None] ^ eight[None, :]) == label
            compare("8,8,2 off diagonal", q88 * off_diagonal,
                    8 * (target88 + correction88) * off_diagonal, 16)
    mode = "all" if sample is None else "sample"
    print(f"external={b} centers={t} {mode} labels={labels_seen} checks={tests} PASS")


if __name__ == "__main__":
    check(10, 1)
    check(11, 1)
    check(12, 1, sample=4)
    check(11, 2)
    check(12, 7, sample=4)
