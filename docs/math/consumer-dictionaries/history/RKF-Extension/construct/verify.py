"""Check the H x H construction at the original 9 and 10 levels.

All products of uint8 arrays are exact in Z/256. We compare eight times
the scaled slice because (8) includes a factor 1/8. Run with Python -B.
"""
from itertools import combinations
import numpy as np


def masks(k, j):
    return [sum(1 << i for i in u) for u in combinations(range(k), j)]


def numerator(v):
    return np.uint8(v % 256)


def inv(x):
    return pow(int(x), -1, 256)


def cols(sets, subset):
    return ((sets & subset) == subset).astype(np.uint8)


def weights(label):
    # Solve the triangular system (3) by descending size.
    residual = {label: 1}
    out = {}
    for level in range(label.bit_count(), -1, -1):
        for s in list(residual):
            if s.bit_count() != level:
                continue
            t = residual[s] * inv(1 - 2 * level * G) % 256
            out[s] = t
            u = s
            while u:
                v = u & (-u)
                residual[s - v] = (residual.get(s - v, 0) - G*t) % 256
                u -= v
    sigma = (G * inv(1 - 2*G)) % 256 if label.bit_count() == 1 else 0
    out[0] = (out[0] + sigma) % 256
    return out, sigma


def check(k, full):
    rng = np.random.default_rng(6543 + k)
    paint = (1 << (k//2)) - 1
    nines = masks(k, 9)
    aa, bb = sorted(
        ([s for s in nines if (s & paint).bit_count()%2 == j] for j in (0, 1)),
        key=len, reverse=True)
    tops = np.array(masks(k, 10))
    mids = np.array(aa + bb)
    lows = np.array(masks(k, 8))
    n, m, a, b = len(tops), len(mids), len(aa), len(bb)
    eps = cols(tops[:, None], mids[None, :])
    F = cols(mids[:, None], lows[None, :])
    R = F @ F.T
    Id = np.eye(m, dtype=np.uint8)
    It = np.eye(n, dtype=np.uint8)
    J = Id.copy()
    J[:a] = 0
    J[a:, :b] = -np.eye(b, dtype=np.uint8)
    K = Id.copy()
    K[:a] = 0
    K[:b, a:] = np.eye(b, dtype=np.uint8)
    assert not (J @ K).any()
    c = (1 - G*(k-18)) % 256
    base = np.vstack([It, eps.T])
    x = np.vstack([np.zeros_like(eps), Id])
    u = numerator(-G) * np.vstack([eps @ (Id-J), R])
    v = numerator(-G) * np.vstack([eps @ (Id-K.T), R])
    w = x - numerator(G*inv(c)) * (x @ R)
    left = np.eye(n+m, dtype=np.uint8)
    right = left.copy()
    left[:n, n:] = numerator(-G) * (eps @ J)
    right[n:, :n] = numerator(-G) * (K @ eps.T)
    bits = np.array([s.bit_count() for s in range(1 << k)])
    allh = np.hstack([tops, mids])
    ab = allh[:, None] | allh[None, :]
    xor = allh[:, None] ^ allh[None, :]
    size = bits[allh]
    # gamma^(union size - 9), if no point occurs in just one axis.
    powtab = np.array([8*pow(G, max(0, j-9), 256) % 256
                       for j in range(k+1)], dtype=np.uint8)
    total = 0
    seen = []
    for degree in range(5):
        labels = masks(k, degree)
        if not full and len(labels) > 6:
            labels = rng.choice(labels, size=6, replace=False).tolist()
        seen.append(len(labels))
        for label in labels:
            y, sigma = weights(label)
            def evaluate(sets):
                z = np.zeros(len(sets), dtype=np.uint8)
                for subset, coefficient in y.items():
                    z += numerator(coefficient) * cols(sets, subset)
                return z
            top, p, pm = map(evaluate, (tops, mids, lows))
            delta = numerator(c) * p - numerator(sigma)
            # (6), (8), (9), multiplied through by 8.
            ans = numerator(8*G) * ((base * top) @ base.T)
            ans += ((x[:, :a] + 8*u[:, :a]) * p[:a]) @ (x[:, :a] + 8*v[:, :a]).T
            ans += (x[:, :a] * (8*delta[:a] - p[:a])) @ x[:, :a].T
            ans += (w[:, a:] * (8*delta[a:])) @ w[:, a:].T
            # (10). Drop the P_y part of the last term when allowed.
            correction = numerator(8*G) * ((F * pm) @ F.T)
            proj = R.copy()
            proj[:, :a] = 0
            correction -= numerator(8*G*sigma*inv(c)) * (proj + proj.T)
            diag = delta[a:] if degree <= 2 else np.zeros(b, dtype=np.uint8)
            correction -= numerator(8*G*G*inv(c)**2) * ((R[:, a:] * diag) @ R[a:, :])
            ans[n:, n:] += correction
            ans = left @ ans @ right
            # Independently reconstruct original XOR entries in the given basis.
            legal = ((xor & label) == xor) & ((ab & label) == label)
            expected = legal * powtab[bits[ab | label]]
            needed = 26 - size[:, None] - size[None, :] - degree
            mod = 1 << np.maximum(0, needed)
            bad = (ans.astype(int) - expected.astype(int)) % mod
            if bad.any():
                i, j = np.argwhere(bad)[0]
                raise AssertionError((k, label, allh[i], allh[j], ans[i,j], expected[i,j], mod[i,j]))
            total += ans.size
    print(f'k={k}  N={n} M={m} A={a} B={b}  labels={seen}  entries={total} PASS',
          flush=True)


def check_low(k):
    # Check (11) independently by an integer bilinear evaluation of the
    # four cases, including all nontrivial color blocks and ordered pairs.
    rng = np.random.default_rng(20261219 + k)
    paint = (1 << (k//2)) - 1
    color = lambda s: (s & paint).bit_count() % 2
    eights = masks(k, 8)
    sevens = masks(k, 7)
    nines = masks(k, 9)
    points = masks(k, 1)
    labels = [0] + points + masks(k, 2)
    x, y = [dict(zip(eights, rng.integers(-17, 18, size=len(eights)).tolist()))
            for _ in range(2)]
    for parity in [0, 1]:
        direct = dict.fromkeys(labels, 0)
        result = direct.copy()
        for s in nines:
            if color(s) != parity:
                continue
            faces = [s-i for i in points if i & s]
            prod = sum(x[u] for u in faces) * sum(y[v] for v in faces)
            diagonal = sum(x[u]*y[u] for u in faces)
            for lab in labels:
                if lab & s == lab:
                    direct[lab] += prod
                    result[lab] += diagonal
        for cw, ca in [(cw, ca) for cw in [0,1] for ca in [0,1]]:
            cb = parity ^ cw ^ ca
            ws = [w for w in sevens if color(w) == cw]
            xx = np.zeros((k, len(ws)), dtype=np.int64)
            yy = np.zeros((len(ws), k), dtype=np.int64)
            for u, w in enumerate(ws):
                for i, p in enumerate(points):
                    if not w & p and color(p) == ca:
                        xx[i, u] = x[w+p]
                    if not w & p and color(p) == cb:
                        yy[u, i] = y[w+p]
                sx = xx[:,u].sum()
                sy = yy[u,:].sum()
                for lab in labels:
                    diff = lab & ~w
                    if not diff:
                        result[lab] += sx*sy - xx[:,u] @ yy[u,:]
                    elif diff.bit_count() == 1:
                        i = diff.bit_length()-1
                        result[lab] += xx[i,u]*(sy-yy[u,i]) + yy[u,i]*(sx-xx[i,u])
            mm = xx @ yy
            for i, p in enumerate(points):
                for j, q in enumerate(points):
                    if i != j:
                        result[p+q] += mm[i,j]
        assert result == direct
    print(f'k={k}  eight-layer double correction, both colors, {len(labels)} labels PASS',
          flush=True)


G = (-2 * inv(9)) % 256
if __name__ == '__main__':
    check(10, True)
    check(11, True)
    check(12, False)
    check_low(11)
    check_low(12)
