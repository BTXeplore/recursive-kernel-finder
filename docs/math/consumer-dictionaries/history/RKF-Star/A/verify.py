"""Exact congruence tests for the one-center construction. Python + NumPy.
Multiply the scaled table by eight before assembly, then work modulo 256.
"""
from itertools import combinations
from math import comb
import sys
import numpy as np


def masks(k, d):
    return np.array([sum(1 << i for i in s) for s in combinations(range(k), d)], dtype=np.int64)


def inc(x, y):
    return ((x[:, None] & y[None, :]) == y[None, :]).astype(np.uint8)


def byte(a):
    return np.uint8(int(a) % 256)


def inv(a):
    return pow(int(a), -1, 256)


def test(n, exhaustive):
    # n is the number of noncentral points.
    j = 1 << n
    bits = np.array([int(i).bit_count() for i in range(2*j)])
    paint = (1 << (n//2)) - 1
    T, S, Z = [masks(n, r) for r in (10, 9, 8)]
    A, B = sorted((S[bits[S & paint] % 2 == v] for v in (0, 1)),
                  key=len, reverse=True)
    S = np.concatenate((A, B))
    N, M, l, u, v = map(len, (T, S, Z, A, B))
    K = np.concatenate((T, S, S+j))
    low = np.concatenate((Z, Z+j))
    q = len(K)
    g = -2*inv(9) % 256
    a, c = (1-2*g) % 256, (1-(n-18)*g) % 256
    lam = g*inv(c) % 256
    t = (-lam) % 256
    f = inv(1-t)
    b, b1 = c*f % 256, g*f % 256
    eps, F, G = inc(T, S), inc(S, Z), inc(T, Z)
    R = F @ F.T
    I = np.eye(M, dtype=np.uint8)
    J = I.copy()
    J[:u] = 0
    J[u:, :v] = -I[:v, :v]
    C = I-J
    D0 = I - byte(lam)*R
    L0 = np.eye(q, dtype=np.uint8)
    L0[:N, N:N+M] = byte(-g)*(eps @ J)
    L0[:N, N+M:] = byte(-g)*(eps @ C)
    O = np.zeros_like(I)
    z = np.vstack((np.eye(N,dtype=np.uint8), eps.T, np.zeros_like(eps.T)))
    x = np.vstack((np.zeros_like(eps), I, byte(t)*I))
    xb = np.vstack((np.zeros_like(eps), D0, byte(t)*I))
    y = np.vstack((np.zeros_like(eps), D0, I))
    diff = np.vstack((byte(-g)*(eps@C), byte(-b*lam)*R, O))
    cols = np.hstack((z, (x+8*diff)[:, :u], x[:, :u], xb[:, u:], y))
    lx = np.vstack((byte(a)*F.T, byte(a*t)*F.T))
    ly = np.vstack((byte(a)*F.T, byte(a)*F.T))
    lz = np.vstack((byte(a)*G.T, np.zeros_like(G.T)))
    lcols = np.hstack((lz, lx[:, :u], lx[:, :u], lx[:, u:], ly))

    def expected(rows, col, label):
        both = rows[:, None] | col[None, :]
        xor = rows[:, None] ^ col[None, :]
        ok = ((xor & label) == xor) & ((both & label) == label)
        pows = np.array([byte(8*pow(g, max(i-9,0), 256)) for i in range(n+2)])
        return ok*pows[bits[both | label]]

    def check(buf, col, label):
        want = expected(K, col, label)
        need = 26 - bits[K][:, None] - bits[col][None, :] - bits[label]
        assert need.max() <= 8
        mismatch = (buf.astype(int) - want.astype(int)) % (1 << np.maximum(need, 0))
        if mismatch.any():
            r, s = np.argwhere(mismatch)[0]
            raise AssertionError((n, label, K[r], col[s], buf[r,s], want[r,s], need[r,s]))

    seen = [0, 0, 0, 0]
    rng = np.random.default_rng(7878+n)
    for r in range(5):
        labels = masks(n, r)
        if r >= 2 and not exhaustive:
            labels = rng.choice(labels, 4, replace=False)
        for lab in labels:
            for central in (False, True):
                label = int(lab) + central*j
                def proj(sets):
                    return ((sets & lab) == lab).astype(np.uint8)
                sigma = g*inv(a) % 256 if r == 1 else 0
                # In the stronger version Y labels use p=P_I for r>=2.
                if r < 2 or central:
                    scalar = inv(a) if r == 1 else 1
                    D, p, pm = (proj(s)*byte(scalar) for s in (T, S, Z))
                else:
                    coeff = [0]*(r+1)
                    for h in range(r, -1, -1):
                        x0 = 1 if h == r else -g*(r-h)*coeff[h+1]
                        coeff[h] = x0*inv(1-2*h*g) % 256
                    tab = np.array([byte(sum(coeff[h]*comb(i, h) for h in range(i+1)))
                                    for i in range(r+1)])
                    D, p, pm = (tab[bits[s & lab]] for s in (T, S, Z))
                if central:
                    ten = np.zeros_like(D)
                    m, w, w1 = byte(t)*p, byte(t*b)*p, byte(b1)*p
                else:
                    ten = byte(g)*D
                    m, w, w1 = p, byte(b)*p-byte(sigma*f), byte(b1)*p+byte(t*sigma*f)
                weights = np.concatenate((8*ten, m[:u], 8*w[:u]-m[:u], 8*w[u:], 8*w1))
                ans = (cols*weights)@cols.T
                cross = (cols*weights)@lcols.T
                # Replace the A contribution on U,V by xb, up to the retained
                # quadratic difference term of valuation >=5 (zero after x8).
                err = w[:u]-byte(b)*m[:u]
                rr = np.vstack((np.zeros_like(eps), R, O))[:, :u]
                tmp = byte(8*lam)*((rr*err)@x[:,:u].T)
                ans -= tmp+tmp.T
                if r <= 2:
                    ans += byte(8*lam*lam)*((rr*w[:u])@rr.T)
                cross -= byte(8*lam)*((rr*err)@lx[:,:u].T)
                uu = slice(N,N+M)
                vv = slice(N+M,q)
                if not central:
                    add = byte(8*g)*((F*pm)@F.T)
                    if r <= 2:
                        add -= byte(8*lam*lam)*((R*(byte(c)*p-byte(sigma)))@R)
                    add -= byte(16*lam*sigma)*R
                    ans[uu,uu] += add
                elif r == 0:
                    add = byte(8*g*lam)*R
                    ans[uu,vv] += add
                    ans[vv,uu] += add.T
                check(L0 @ ans @ L0.T, K, label)
                seen[0] += q*q
                if r == 1:
                    el = proj(Z)
                    if not central:
                        cross[:N,:l] -= byte(8*g)*((G-eps@C@F)*el)
                        cross[uu,:l] -= 8*((byte(g)*(eps.T@G)+byte(c)*(D0@F))*el - byte(g)*(D0@F))
                        cross[:N,l:] += byte(8*g*t)*((eps@C@F)*el)
                        cross[vv,l:] -= byte(8*g)*(F*el)+byte(8*g*t)*F
                    else:
                        cross[:N,:l] += byte(8*g*t)*((eps@C@F)*el)
                        cross[vv,:l] -= byte(8*g)*(F*el)
                        cross[uu,l:] += byte(8*g*lam)*(R@(proj(S)[:,None]*F))-byte(8*g)*(F*el)
                        cross[vv,l:] -= byte(8*g*(1+t))*(F*el)
                    check(L0 @ cross, low, label)
                    seen[1] += q*len(low)
                if r >= 2:
                    # H in the original nine/ten layers also contains W.
                    if central:
                        cross[uu,l:] -= byte(8*g)*(F*proj(Z))
                    else:
                        cross[vv,l:] -= byte(8*g)*(F*proj(Z))
                    check(L0 @ cross[:,l:], low[l:], label)
                    seen[2] += q*l
                # Independent W,W verification. W coordinates have actual size 9.
                wp = lcols[l:,:]
                ww = (wp*weights) @ wp.T
                local = (byte(g*(1+t))*p if central else byte(g)*p+byte(t*sigma))
                direct = byte(8*a*a) * ((F.T*local) @ F)
                assert np.array_equal(ww, direct)
                if r >= 2:
                    order = r+int(central)
                    if order <= 3:
                        # Subtract the column contribution and supply exactly
                        # the two-exchanged-point labels on adjacent 8-sets.
                        xor = Z[:,None] ^ Z[None,:]
                        ab = Z[:,None] | Z[None,:]
                        tr = ((bits[xor] == 2) & ((xor & lab) == xor)
                              & ((ab & lab) == lab))
                        ww = ww - direct + tr.astype(np.uint8)*byte(8*g)
                    np.fill_diagonal(ww, 8*proj(Z))
                    target = expected(Z+j,Z+j,label)
                    assert not ((ww.astype(int)-target) % (1 << (8-order))).any()
                    seen[3] += l*l
    print(f"k={n+1} main columns={cols.shape[1]} entries KxK, Kx(Z,W), KxW, WxW = {seen} PASS",
          flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    test(10, True)
    test(11, "--full" in sys.argv)
