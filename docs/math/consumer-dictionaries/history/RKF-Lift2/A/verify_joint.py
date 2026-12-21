"""Verify joint.md in the original 9,10 layers over Z/256.
Run python -I -B -Werror verify_joint.py. Uses the sibling verify.py.
"""
from pathlib import Path
from math import comb
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from verify import masks, contains, byte

g = (-2 * pow(9, -1, 256)) % 256
a = (1 - 2*g) % 256


def lookup(r):
    # All s-subsets of the label have the same coefficient.
    coeff = [0] * (r+1)
    for s in range(r, -1, -1):
        v = 1 if s == r else -g*(r-s)*coeff[s+1]
        coeff[s] = v * pow(1-2*s*g, -1, 256) % 256
    sigma = g*pow(a, -1, 256) % 256 if r == 1 else 0
    coeff[0] = (coeff[0]+sigma) % 256
    if r == 8:
        coeff[r] = a
    table = [byte(sum(coeff[j]*comb(i, j) for j in range(i+1)))
             for i in range(r+1)]
    return np.array(table), sigma


def run(k, full):
    rng = np.random.default_rng(2026+k)
    top, bot = np.array(masks(k, 10)), np.array(masks(k, 8))
    paint = (1 << (k//2)) - 1
    A, B = sorted(([s for s in masks(k, 9) if (s & paint).bit_count()%2 == bit]
                   for bit in range(2)), key=len, reverse=True)
    mid = np.array(A+B)
    n, m, l, b = map(len, (top, mid, A, B))
    I = np.eye(m, dtype=np.uint8)
    J = I.copy()
    J[:l] = 0
    J[l:, :b] = -np.eye(b, dtype=np.uint8)
    eps = contains(top[:, None], mid[None, :])
    F = contains(mid[:, None], bot[None, :])
    R = F @ F.T
    c = (1-g*(k-18)) % 256
    ci = pow(c, -1, 256)
    V = np.vstack((np.eye(n, dtype=np.uint8), eps.T))
    P = np.vstack((np.zeros_like(eps), I))
    Z = P - byte(g*ci)*(P @ R)
    U = byte(-g) * np.vstack((eps @ (I-J), R))
    inv = np.eye(n+m, dtype=np.uint8)
    inv[:n, n:] = byte(-g) * (eps @ J)
    columns = np.hstack((V, (P+8*U)[:, :l], P[:, :l], Z[:, l:]))
    cols = inv @ columns
    alphas = np.array([byte(8*g)]*n+[byte(1)]*l+[byte(8*c-1)]*l+[byte(8*c)]*b)
    proj = R.copy()
    proj[:, :l] = 0
    sets = np.concatenate((top, mid))
    pop = np.array([i.bit_count() for i in range(1 << k)])
    both = sets[:, None] | sets[None, :]
    diff = sets[:, None] ^ sets[None, :]
    powers = np.array([byte(8*pow(g, max(j-9, 0), 256)) for j in range(k+1)])
    size = pop[sets]
    count = hi = 0

    def compare(ans, label):
        support = ((diff & label) == diff) & ((both & label) == label)
        expected = support * powers[pop[both | label]]
        modulus = 1 << np.maximum(5, 26 - size[:, None] - size[None, :] - int(label).bit_count())
        bad = (ans.astype(int)-expected.astype(int)) % modulus
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise AssertionError((k, label, sets[i], sets[j], ans[i,j],
                                  expected[i,j], modulus[i,j]))

    for degree in range(9):
        lookup_p, sigma = lookup(degree)
        labels = masks(k, degree)
        if not full and len(labels)>3:
            labels = rng.choice(labels, 3, replace=False).tolist()
        for label in labels:
            D, p, pm = [lookup_p[pop[label & sets0]] for sets0 in (top, mid, bot)]
            delta = byte(c)*p-byte(sigma)
            weights = np.concatenate((byte(8*g)*D, p[:l], (8*delta-p)[:l], 8*delta[l:]))
            ans = (cols * weights) @ cols.T
            correction = byte(8*g) * ((F * pm) @ F.T)
            correction -= byte(8*g*sigma*ci)*(proj+proj.T)
            if degree <= 2:
                correction -= byte(8*g*g*ci*ci) * ((R[:, l:]*delta[l:]) @ R[l:, :])
            ans += inv[:, n:] @ correction @ inv[:, n:].T
            compare(ans, label)
            count += ans.size
    indexes = range(len(sets)) if full else rng.choice(range(len(sets)), 10, replace=False)
    for i in indexes:
        ans = (cols * (alphas*cols[i])) @ cols.T
        compare(ans, sets[i])
        hi += ans.size
    print(f"k={k}: two high slots {count}, three high slots {hi} PASS", flush=True)


if __name__ == "__main__":
    run(10, True)
    run(11, True)
    run(12, False)
