"""Integer bilinear programs for tensor powers of the two trace/cross readouts.

The algorithm uses ranked subset zeta and Moebius inversion. Multiplication
counts refer exclusively to products of left and right linear forms.
"""
from math import comb
from operator import index


def degrees(n):
    n = index(n)
    if n < 0:
        raise ValueError("negative tensor exponent")
    return (1 << n)*(n*n+7*n+8)//8


def width(a,b):
    if not a or len(a) != len(b) or len(a) & (len(a)-1):
        raise ValueError("equal nonempty power-of-two lengths required")
    return len(a).bit_length()-1


def edges(n):
    for i in range(n):
        bit = 1 << i
        for s in range(1 << n):
            if s & bit:
                yield s ^ bit, s


def schoolbook(a,b):
    width(a,b)
    return [sum(index(u)*index(b[k^i]) for i,u in enumerate(a)) for k in range(len(a))]


def rank_three(a,b):
    """Tensor the three-product formula. Count products in the same arithmetic."""
    width(a,b)

    def recurse(x,y):
        m = len(x)//2
        if not m:
            return [x[0]*y[0]]
        p = recurse(x[:m], y[:m])
        q = recurse(x[m:], y[m:])
        r = recurse([x[i]+x[i+m] for i in range(m)], [y[i]+y[i+m] for i in range(m)])
        s = [u+v for u,v in zip(p,q)]
        return s + [u-v for u,v in zip(r,s)]
    return recurse(list(map(index,a)), list(map(index,b)))


def ranked_zeta(values, n):
    # At bit i write g_i = z_i - 1 and z_i = 1 + g_i, where g_i^2 = 1.
    coeff = list(map(index, values))
    for lo, hi in edges(n):
        coeff[lo] -= coeff[hi]
    result = [[0]*(n+1) for _ in coeff]
    for s,v in enumerate(coeff):
        result[s][s.bit_count()] = v
    for lo,hi in edges(n):
        for j in range(lo.bit_count()+1):
            result[hi][j] += result[lo][j]
    return result


def union_program(a,b):
    n = width(a,b)
    left, right = ranked_zeta(a,n), ranked_zeta(b,n)
    poly = [[0]*(2*n+1) for _ in a]
    used = 0
    for v in range(1 << n):
        m = v.bit_count()
        for i in range(m+1):
            # Lower degrees cannot reach a superset with size <= degree.
            for j in range(m-i,m+1):
                poly[v][i+j] += left[v][i]*right[v][j]
                used += 1
    for lo,hi in edges(n):
        for d in range(hi.bit_count(),2*lo.bit_count()+1):
            poly[hi][d] -= poly[lo][d]
    answers = []
    for u,values in enumerate(poly):
        m = u.bit_count()
        answers.append(sum(values[d] << (d-m) for d in range(m,2*m+1)))
    for lo,hi in edges(n):
        answers[lo] += answers[hi]
    if used != degrees(n):
        raise ArithmeticError("unexpected non-scalar product count")
    return answers, used


def count_table(max_n=12):
    rows = []
    for n in range(max_n+1):
        cost = sum(comb(n,m)*comb(m+2,2) for m in range(n+1))
        if cost != degrees(n):
            raise ArithmeticError("counting identity failed")
        rows.append(dict(n=n, span_lower=2**n, by_bit=3**n, ranked=cost,
                         cheaper_in_products="ranked" if cost < 3**n else "by_bit_or_equal"))
    return rows


if __name__ == "__main__":
    for row in count_table():
        print(row)
