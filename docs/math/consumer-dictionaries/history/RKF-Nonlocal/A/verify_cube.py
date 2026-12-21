"""Exact binary checks, using only the Python standard library."""
from itertools import combinations

def transpose(rows, width):
    out = [0] * width
    for i, row in enumerate(rows):
        while row:
            bit = row & -row
            out[bit.bit_length() - 1] |= 1 << i
            row ^= bit
    return out

def matmul(a, b):
    out = []
    for row in a:
        x = 0
        while row:
            bit = row & -row
            x ^= b[bit.bit_length() - 1]
            row ^= bit
        out.append(x)
    return out

def rank(rows):
    pivots = {}
    for a in rows:
        while a:
            p = a.bit_length()
            if p not in pivots:
                pivots[p] = a
                break
            a ^= pivots[p]
    return len(pivots)

def monomial(s):
    return sum(1 << i for i in s)

def evaluate(s):
    return sum(1 << point for point in range(512) if point & s == s)

def run():
    basis = [monomial(s) for d in range(5) for s in combinations(range(9), d)]
    L_t = [evaluate(s) for s in basis]
    L = transpose(L_t, 512)
    assert rank(L) == 256
    assert not any(matmul(L_t, L))
    # The dual columns are evaluations of complementary monomials
    # in the variables (1+x_i), followed by a triangular correction.
    dual_t = [sum(1 << x for x in range(512) if x & ~s == 0) for s in basis]
    dual = transpose(dual_t, 512)
    gram = matmul(L_t, dual)
    assert matmul(gram, gram) == [1 << i for i in range(256)]
    R1 = matmul(dual, gram)
    R1_t = transpose(R1, 256)
    mask = (1 << 512) - 1
    SR1_t = [row ^ ((row.bit_count() & 1) * mask) for row in R1_t]
    assert matmul(SR1_t, L) == [1 << i for i in range(256)]
    symp = matmul(SR1_t, R1)
    T = [row >> (i+1) << (i+1) for i, row in enumerate(symp)]
    R = [x ^ y for x, y in zip(R1, matmul(L, T))]
    H = matmul(R, L_t)
    assert all(x ^ y == mask ^ (1 << i)
               for i, (x, y) in enumerate(zip(H, transpose(H, 512))))
    blocks = []
    for i in range(3):
        a = evaluate(1 << i)
        form = matmul([row & a for row in L_t], L)
        assert rank(form) == 70
        blocks.append(form)
    a, b, c = blocks
    t3 = ([u << 256 ^ v << 512 for u, v in zip(c, a)] +
          [u ^ v << 512 for u, v in zip(c, b)] +
          [u ^ v << 256 for u, v in zip(a, b)])
    assert rank(t3) == 250
    print("RM(4,9): dimension", rank(L), "polarization", rank(H))
    print("one form:", rank(a), "three forms:", rank(t3))
    print("probe bound:", 512 + rank(a), "/ 1024")
    print("joint bound:", (1536 + rank(t3)) // 2, "/ 1024")

if __name__ == "__main__":
    run()
