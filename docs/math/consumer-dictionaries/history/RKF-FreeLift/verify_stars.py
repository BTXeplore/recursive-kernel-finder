"""核验一个九元背景的三颗全星。运行 python -I -B -S verify_stars.py。

用整数的每一位并行表示一种赋值。前 2**18 位覆盖三个中心各自的
六种方向，附加 27 位单独改变每颗星的每个十层对角元。对角变化
带系数 2，故模 4 时彼此的乘积、与颜色变化的乘积均为零。
这里仅检验局部系数，跨背景秩估计由正文给出。
"""

from itertools import combinations_with_replacement
from typing import NamedTuple


N = 1 << 18
CASES = (1 << N) - 1
ALL = (1 << (N + 27)) - 1
EDGES = ("12", "23", "31")
CENTERS = range(3)
VARS = range(9)  # 变量号 = 3 * 边号 + 中心号


def choices(bit):
    """第 n 个位置记录整数 n 的第 bit 位。"""
    run = 1 << bit
    return (CASES // ((1 << run) + 1)) << run


F = [choices(2 * u) for u in VARS]
R = [choices(2 * u + 1) for u in VARS]


class Z4(NamedTuple):
    lo: int
    hi: int

    def __add__(a, b):
        return Z4(a.lo ^ b.lo, a.hi ^ b.hi ^ (a.lo & b.lo))

    def __neg__(a):
        return Z4(a.lo, a.hi ^ a.lo)

    def __mul__(a, b):
        return Z4(a.lo & b.lo, (a.hi & b.lo) ^ (a.lo & b.hi))


def integer(x):
    return Z4(ALL if x & 1 else 0, ALL if x & 2 else 0)


ZERO = integer(0)
DIM = range(4)


def matrix(entry):
    return [[entry(a, b) for b in DIM] for a in DIM]


I = matrix(lambda a, b: integer(a == b))
O = matrix(lambda a, b: ZERO)


def star(u):
    """B 的坐标顺序为 S+0, S+1, S+2, S。先构造实际有向切片。"""
    i = u % 3

    def entry(a, b):
        if a == 3 or b == 3:
            return integer(-3 * 9 if a == i or b == i else 0)
        if a == b:
            diagonal = 1 << (N + 3 * u + a)
            return integer(9 * 9 if a == i else 0) + Z4(0, diagonal)
        return Z4(0, F[u] if a == i else R[u] if b == i else 0)

    B = matrix(entry)
    # 主元是 B23 的转置。先转置，再从左乘 H^{-1}。
    if EDGES[u // 3] == "23":
        B = list(zip(*B))
    return matrix(lambda a, b: integer(-2 if a == 3 else 1) * B[a][b])


def product(P, Q):
    """矩阵多项式相乘，次数截到二。空元组是常数项。"""
    out = {}
    for m, A in P.items():
        for n, B in Q.items():
            if len(m) + len(n) > 2:
                continue
            key = tuple(sorted(m + n))
            C = out.get(key, O)
            out[key] = matrix(lambda a, b: sum(
                (A[a][j] * B[j][b] for j in DIM), C[a][b]))
    return out


def expansion():
    X, Y, Z = [{(u,): star(u) for u in VARS if u // 3 == p}
               for p in range(3)]
    # B12 (B23^T)^(-1) B31 = H (I+X) (I-Y+Y^2) (I+Z) 至二次。
    # H 在三个十层坐标上为 I。
    inv = {(): I}
    for m, A in Y.items():
        inv[m] = matrix(lambda a, b: -A[a][b])
    inv.update(product(Y, Y))
    return product(product({(): I, **X}, inv), {(): I, **Z})


def colors(m, a, b):
    """由颜色直接预测顶层 (a,b) 的系数，无矩阵乘法。"""
    if not m or a == b:
        return 0
    u = m[0]
    p, i = divmod(u, 3)
    if len(m) == 1:
        return F[u] ^ R[u] if i in (a, b) else 0
    v = m[1]
    q, j = divmod(v, 3)
    if p == q:
        if p != 1:
            return 0
        if i == j:
            return F[u] ^ R[u] if i in (a, b) else 0
        return F[u] ^ R[u] ^ F[v] ^ R[v] if {a, b} == {i, j} else 0
    # 三因子的方向依次为 12,32,31。
    fp, rp = (R[u], F[u]) if p == 1 else (F[u], R[u])
    fq, rq = (R[v], F[v]) if q == 1 else (F[v], R[v])
    if i == j:
        return rp ^ fq if i in (a, b) else 0
    return ALL ^ fp ^ rq if {a, b} == {i, j} else 0


def main():
    P = expansion()
    linear = mixed = triangle = 0
    count = 0
    for degree in range(3):
        for m in combinations_with_replacement(VARS, degree):
            A = P.get(m, O)
            count += 1
            for a in CENTERS:
                for b in CENTERS:
                    diff = A[a][b] + (-A[b][a])
                    bad = diff.lo | (diff.hi ^ colors(m, a, b))
                    if bad:
                        lane = (bad & -bad).bit_length() - 1
                        raise AssertionError((m, a, b, lane))
                    if degree == 1:
                        linear |= diff.hi
                    if degree == 2:
                        u, v = m
                        if u // 3 != v // 3 and u % 3 != v % 3:
                            mixed |= diff.hi
                            if u // 3 == u % 3 and v // 3 == v % 3:
                                triangle |= diff.hi

    survivors = CASES & ~linear
    if survivors.bit_count() != 512 or survivors & ~triangle:
        raise AssertionError("线性条件或三条指定混合系数检验失败")
    print(f"OK: {N} assignments, 27 diagonal tests, {count} monomials, "
          "all 3x3 entries")
    print(f"linear nonzero: {(linear & CASES).bit_count()}")
    print(f"linear zero: {survivors.bit_count()}, "
          f"also all mixed zero: {(survivors & ~mixed).bit_count()}, "
          f"also triangle zero: {(survivors & ~triangle).bit_count()}")


if __name__ == "__main__":
    main()
