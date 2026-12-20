"""Finite checks for README.md. Run python -I -B -Werror check.py (NumPy)."""
from itertools import combinations, permutations
from math import comb
import numpy as np

rng = np.random.default_rng(78013)
p = 32749


def rank(A, modulus=p):
    """Exact elimination over the selected prime field."""
    B = np.asarray(A, dtype=np.int64) % modulus
    r = 0
    for j in range(B.shape[1]):
        nz = r + np.flatnonzero(B[r:, j])
        if not len(nz):
            continue
        B[[r, nz[0]]] = B[[nz[0], r]]
        tail = B[r, j:] * pow(int(B[r, j]), -1, modulus) % modulus
        rows = nz[1:]
        if len(rows):
            B[rows, j:] = (B[rows, j:] - B[rows, j, None]*tail) % modulus
        r += 1
        if r == len(B):
            break
    return r


def inv(A, m):
    n = len(A)
    B = np.hstack((A % m, np.eye(n, dtype=np.int64)))
    for j in range(n):
        q = next(k for k in range(j, n) if
                 (int(B[k, j]) % 2 if m & (m-1) == 0 else int(B[k, j])))
        B[[j, q]] = B[[q, j]]
        row = B[j] * pow(int(B[j, j]), -1, m) % m
        B = (B-B[:, j, None]*row) % m
        B[j] = row
    return B[:, n:]


def alternating(n, start, b):
    T = np.zeros((n, n, n), dtype=np.int64)
    for block in range(b):
        i = start+3*block
        for x, y, z in permutations((i, i+1, i+2)):
            T[x, y, z] = 1 if (y-x) % 3 == 1 else -1
    return T


def model(b):
    n = 6*b+2
    T = alternating(n, 1, b)
    for idx in permutations((0, 0, n-1)):
        T[idx] = 1
    for j in range(1, 3*b+1):
        for idx in permutations((0, j, j+3*b)):
            T[idx] = 1
    return T


def check_lift(b):
    T = model(b)
    n = len(T)
    d = 3*b
    phi = alternating(n, 1, b)
    for _ in range(6):
        # Random legal lifts, keeping a nontrivial 6 bits above the required 32.
        high = rng.integers(-30, 31, size=T.shape)
        lift = T + 2**32*high
        # Compute P via the 2-adic first-order inverse, exact through bit 37.
        # Products in int64 below contain only one power of 2**32 at a time.
        D = T[0]
        R = D @ (high[:, 0, :].T-high[0].T)
        for j in range(n):
            A = lift[:, :, j]
            AP = A + 2**32*(T[:, :, j] @ R)
            delta = (AP-AP.T) % 2**38
            assert not (delta % 2).any()
            assert np.array_equal((delta // 2) % 2, phi[:, :, j] % 2)
            assert np.array_equal(delta % 2**32, (2*phi[:, :, j]) % 2**32)
    assert np.array_equal(T, T.transpose(1, 2, 0))
    # Exhaust the binary pairs on one three-dimensional summand.
    vec = np.array([[(s >> r) & 1 for r in range(3)] for s in range(8)])
    local = phi[1:4, 1:4, 1:4]
    for a in vec:
        for c in vec:
            vals = np.einsum("i,j,ijk->k", a, c, local)
            assert bool((vals % 2).any()) == (rank([a, c], 2) == 2)
    print(f"b={b} lift probes={6*n} binary pairs=64 PASS", flush=True)


def check_triangle(b):
    T = model(b)
    n = len(T)
    zeros = np.zeros((n, n), dtype=np.int64)
    hi = 0
    for rep in range(24):
        x, y, z = rng.integers(-4, 5, size=(3, n))
        x[0] = int(rep % 3 != 0)
        A = T @ z
        B = np.einsum("ijk,j->ik", T, y)
        C = np.einsum("ijk,i->jk", T, x)
        full = np.block([[zeros, A, -B], [-A.T, zeros, C], [B.T, -C.T, zeros]])
        value = rank(full)
        assert value <= 2*(n+b)
        if x[0]:
            P = inv(C.T, p) @ B.T % p
            omega = (A @ P-P.T @ A.T) % p
            assert not ((omega @ x) % p).any()
            assert value == 2*n+rank(omega)
        hi = max(hi, value)
    assert hi == 2*(n+b)
    print(f"b={b} cyclic matrices=24 max_rank={hi} PASS", flush=True)


def wedge_matrix(M, j):
    m, n = M.shape[:2]
    src = list(combinations(range(m), j))
    tgt = {t: r for r, t in enumerate(combinations(range(m), j+1))}
    K = np.zeros((len(tgt)*n, len(src)*n), dtype=np.int64)
    for c, I in enumerate(src):
        for i in range(m):
            if i not in I:
                r = tgt[tuple(sorted((i,)+I))]
                sign = (-1)**sum(h < i for h in I)
                K[r*n:r*n+n, c*n:c*n+n] = sign*M[i]
    return K


def check_koszul():
    T = model(2)
    n = len(T)
    total = 0
    for m in range(1, 8):
        for kind in range(3):
            labels = rng.integers(-3, 4, size=(m, n))
            if kind == 0:
                # Full independent effective labels, nontrivial pivot vector.
                labels[:, 0] = 0
                labels[0, 0] = 1
                labels[1:, 1:7] = np.eye(m-1, 6, dtype=np.int64)
            elif kind == 1:
                # Singular pencil with no u coefficient, any slot orientation.
                labels[:, 0] = 0
            else:
                # Deliberately include zero effective directions.
                labels[:, 0] = 0
                labels[0, 0] = 1
                labels[1::2, 1:7] = 0
            M = np.einsum("hi,ijk->hjk", labels, np.moveaxis(T, kind, 0))
            if kind == 1:
                M = M.transpose(0, 2, 1)
            for j in range(m):
                K = wedge_matrix(M, j)
                r = rank(K)
                assert r <= (n+2)*comb(m-1, j), (m, kind, j, r)
                total += 1
    print(f"b=2 direct Koszul ranks={total} through m=7 PASS", flush=True)


def check_endpoints():
    count = 0
    for b in range(2, 81):
        for l in range(2, 3*b+1):
            for t in range(1, l):
                u = t*(t+1)+(l-t)*(l-t+1)
                v = (l-t+1)*(t+1)
                if t in (1, l-1):
                    assert min(l*u, (1+3*b)*v) <= b*l*v
                else:
                    assert u <= b*v
                count += 1
    print(f"effective degree inequalities={count} PASS", flush=True)


def check_rkf(k):
    # Include the full 10-layer and a deterministic sample of all lower layers.
    masks = [sum(1 << i for i in S) for S in combinations(range(k), 10)]
    N = len(masks)
    for j in range(10):
        masks += [sum(1 << i for i in S)
                  for S in list(combinations(range(k), j))[:3]]
    n = len(masks)
    bits = np.array(masks, dtype=np.int64)
    pop = np.array([i.bit_count() for i in range(1 << k)], dtype=np.int64)
    size = pop[bits]
    # C^t=D*C0, B^t=D*B0, D=diag((-8)^size).
    mult = ((-1)**size * (1 << (34-3*size))) % 256
    normalized = []
    for _ in range(2):
        noise = rng.integers(-40, 41, (n, n))
        normalized.append((np.eye(n, dtype=np.int64)+mult[:, None]*noise) % 256)
    C0, B0 = normalized
    P = inv(C0, 256) @ B0 % 256
    assert not ((P-np.eye(n, dtype=np.int64)) % 16).any()
    phi = alternating(n, 0, N//3)
    S, U = bits[:, None], bits[None, :]
    for j, z in enumerate(bits[:N]):
        union = S | U | z
        valid = union == ((S & U) | ((S | U) & z))
        weight = pop[union]
        repeat = np.maximum(0, size[:, None]+size+10-2*weight)
        A = valid*((-8)**(weight-10))*((-6)**repeat)
        # This is already divided by 2**30. Higher bits are allowed to vary.
        A = (A + 4*phi[:, :, j]+16*rng.integers(-8, 8, (n, n))) % 256
        AP = A @ P % 256
        assert not ((AP-AP.T-8*phi[:, :, j]) % 16).any()
    print(f"RKF k={k} sampled size={n} top labels={N} PASS", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    for blocks in (1, 2, 3):
        check_lift(blocks)
        check_triangle(blocks)
    check_koszul()
    check_endpoints()
    for k in (11, 12):
        check_rkf(k)
