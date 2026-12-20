"""Exact verification of the two nontrivial block formulas. Requires NumPy."""
import itertools
import random
import numpy as np

def layer(k, r):
    return [sum(1 << i for i in s) for s in itertools.combinations(range(k), r)]

def contains(rows, cols):
    x = np.array(rows, dtype=np.int64)[:, None]
    y = np.array(cols, dtype=np.int64)[None, :]
    return ((x & y) == y).astype(np.int64)

def run(k, seed):
    rand = random.Random(seed)
    T, U, H = [layer(k, r) for r in (10, 9, 8)]
    L = [x for r in range(9) for x in layer(k, r)]
    n, m = len(T), len(U)
    eps, F = contains(T, U), contains(U, H)
    FF = F @ F.T
    indices = list(range(m))
    rand.shuffle(indices)
    J = np.zeros((m, m), dtype=np.int64)
    for aa, bb in zip(indices[::2], indices[1::2]):
        J[bb, aa], J[bb, bb] = -1, 1
    C = np.eye(m, dtype=np.int64) - J
    Z = eps @ C
    ZJ = eps @ J
    # In all checked blocks the required precision is at most 13 bits.
    # Keep the odd unit as its true residue throughout.
    mod = 1 << 13
    g = -2 * pow(9, -1, mod) % mod
    def raw(x, y, I):
        rows = np.array(x, dtype=np.uint64)[:,None]
        cols = np.array(y, dtype=np.uint64)[None,:]
        mask = rows | cols | I
        ok = ((rows & cols) | (cols & I) | (I & rows)) == mask
        size = np.bitwise_count(mask)
        return ok.astype(np.int64) * ((size == 9).astype(np.int64) + g * (size == 10))
    def equal(x, y, bits):
        if bits > 0:
            assert not np.any((x-y) % (1 << bits))
    tests = [0] + layer(k, 1) + layer(k, 2)
    for level in range(3, 9):
        K = layer(k, level)
        tests.extend(rand.sample(K, min(9,len(K))))
    count = 0
    for I in tests:
        r = I.bit_count()
        d = contains(T, [I]).ravel()
        p = contains(U, [I]).ravel()
        pm = contains(H, [I]).ravel()
        tt, tu, uu = raw(T,T,I),raw(T,U,I),raw(U,U,I)
        jpart = (g * (ZJ @ uu)) % mod
        sheared_tu = tu + jpart
        sheared_tt = tt + g * (ZJ @ tu.T + sheared_tu @ ZJ.T)
        # Build the full correction directly from its rank-one data.
        Q = (p[:,None] * FF + FF * p - (F * pm) @ F.T)
        Hmat = uu - g * ((eps.T * d) @ eps) + g * Q
        assert not np.any(Hmat - np.diag(np.diag(Hmat)))
        main = np.vstack((np.eye(n,dtype=np.int64),eps.T))
        main = g * ((main * d) @ main.T)
        main[:n,:n] += 8*g*g*((Z*p) @ Z.T)
        main[:n,n:] -= g*Z*p
        main[n:,:n] -= g*(Z*p).T
        main[n:,n:] += np.diag(np.diag(Hmat)) - g*Q
        equal(sheared_tt,main[:n,:n],3-r)
        equal(sheared_tu,main[:n,n:],4-r)
        equal(uu,main[n:,n:],5-r)
        count += (n+m)**2
        # Each selected label against every low coordinate.
        lhs = raw(T,L,I) + g*(ZJ @ raw(U,L,I))
        union = [R|I for R in L]
        sizes = np.array([x.bit_count() for x in union])
        rhs = g * contains(T,union)
        rhs[:,sizes <= 8] = 0
        rhs[:,sizes == 9] -= g * (Z @ contains(U, [x for x in union if x.bit_count()==9]))
        bits = np.array([max(0,13-r-R.bit_count()) for R in L],dtype=np.int64)
        assert not np.any((lhs-rhs) % (1 << bits))
        count += n*len(L)
    print("k",k,"labels",len(tests),"ordered entries",count,"OK",flush=True)
    return count

if __name__ == "__main__":
    print("total",sum(run(k,101+k) for k in (10,11,12)))
