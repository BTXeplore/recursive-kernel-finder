"""Exact mod 256 checks of the symmetric shear in the original 9,10 layers.

Run with Python -I -B verify.py. All array products use uint8.  We multiply
(5) by 8 before assembling its individual summands.  The expected entries
are obtained independently from the local tensor and not from (3) or (4).
"""
from itertools import combinations
import numpy as np


def masks(k, d):
    return [sum(1 << i for i in x) for x in combinations(range(k), d)]


def contains(x, y):
    return ((x & y) == y).astype(np.uint8)


def byte(x):
    return np.uint8(x % 256)


def run(k, all_labels):
    rng = np.random.default_rng(321 + k)
    g = -2 * pow(9, -1, 256) % 256
    c = (1 - g * (k - 18)) % 256
    top = np.array(masks(k, 10))
    mid = np.array(rng.permutation(masks(k, 9)))
    bot = np.array(masks(k, 8))
    n, m = len(top), len(mid)
    a, b = (m+1)//2, m//2
    I = np.eye(m, dtype=np.uint8)
    J = I.copy()
    J[:a] = 0
    J[a:, :b] = -np.eye(b, dtype=np.uint8)
    assert np.array_equal(J @ J.T, 2 * I[:, a:] @ I[a:])
    eps = contains(top[:, None], mid[None, :])
    F = contains(mid[:, None], bot[None, :])
    R = F @ F.T
    base = np.vstack((np.eye(n, dtype=np.uint8), eps.T))
    x = np.vstack((np.zeros_like(eps), I))
    u = byte(-g)*np.vstack((eps @ (I-J), np.zeros_like(I)))
    atoms = x[:, :a] + 8*u[:, :a]
    inv = np.eye(n+m, dtype=np.uint8)
    inv[:n, n:] = byte(-g) * (eps @ J)
    sets = np.concatenate((top, mid))
    pop = np.array([i.bit_count() for i in range(1 << k)])
    both = sets[:, None] | sets[None, :]
    diff = sets[:, None] ^ sets[None, :]
    powers = np.array([byte(8*pow(g, max(j-9, 0), 256)) for j in range(k+1)])
    size = pop[sets]
    count = examined = critical = 0
    seen = []
    for degree in range(9):
        labels = masks(k, degree)
        if not all_labels and len(labels) > 4:
            labels = rng.choice(labels, 4, replace=False).tolist()
        seen.append(len(labels))
        for label in labels:
            D = contains(top, label)
            p, pm = contains(mid, label), contains(bot, label)
            nweight = (pop[label & ~mid] == 1).astype(np.uint8) - degree * p
            delta = byte(c)*p - byte(g)*nweight
            ans = byte(8*g) * ((base * D) @ base.T)
            ans += (atoms * p[:a]) @ atoms.T
            ans += (x[:, :a] * (8*delta[:a] - p[:a])) @ x[:, :a].T
            ans += (x[:, a:] * (8*delta[a:])) @ x[:, a:].T
            ans[n:, n:] += byte(8*g) * ((F * pm) @ F.T - p[:, None]*R - R*p)
            ans = inv @ ans @ inv.T
            assert np.array_equal(ans, ans.T)
            support = ((diff & label) == diff) & ((both & label) == label)
            expected = support * powers[pop[both | label]]
            # v2 needed for 8 times (6), also force B-B^0 even.
            modulus = 1 << np.maximum(5, 26 - size[:, None] - size[None, :] - degree)
            bad = (ans.astype(int) - expected.astype(int)) % modulus
            if bad.any():
                i, j = np.argwhere(bad)[0]
                raise AssertionError((k, label, sets[i], sets[j],
                                      ans[i,j], expected[i,j], modulus[i,j]))
            if label == 0:
                gap = (ans[:n, :n].astype(int)-expected[:n, :n].astype(int)) % 128
                critical = np.count_nonzero(gap == 64)
            count += 1
            examined += ans.size
    print(f"k={k}, N={n}, M={m}, labels={seen}, total={count},"
          f" entries={examined}, exact v2=32 (empty top)={critical} PASS",
          flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    run(10, True)
    run(11, True)
    run(12, False)
