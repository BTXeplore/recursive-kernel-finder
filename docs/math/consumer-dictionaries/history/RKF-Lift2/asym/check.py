"""核对六阶块、交数、以及共同奇分母正交化，不调用构造脚本。"""
from itertools import combinations
from math import lcm

from sympy import Matrix, Rational, ZZ, diag, eye, zeros
from sympy.matrices.normalforms import smith_normal_form


def sets(k, d):
    return list(map(frozenset, combinations(range(k), d)))


def ideal_plus_correction(i, s, t):
    """八点固定背景加 s,t。直接乘局部表并计唯一可能的十一元超集。"""
    a = 1
    for x in i | s | t:
        a *= (1, 0, -8, 48)[(x in s) + (x in t) + (x in i)]
    b0 = Rational(a * (-8) ** 8, 2 ** (10 + 16 + len(s) + len(t) + 3))
    return b0 + 2 * int(s | t <= i)


def v2(a):
    a = abs(int(a))
    return (a & -a).bit_length() - 1


def check_smith():
    for c, exponents in enumerate(([], [2, 2], [2, 2, 2, 2, 4, 4])):
        r = 6 - c
        i, j = frozenset(range(3)), frozenset(range(3 - c, r))
        t, u = sets(r, 2), sets(r, 1)
        v = t + u
        k = diag(*([1] * len(t) + [-2] * len(u)))
        x, y = [Matrix([[ideal_plus_correction(z, s, a) for a in v]
                         for s in v]) for z in (i, j)]
        assert x == x.T and y == y.T
        a = (x * k * y - y * k * x) / 2
        sf = smith_normal_form(a, domain=ZZ)
        result = [v2(s) for s in sf.diagonal() if s]
        assert result == exponents, (result, exponents)
        print("交数", c, "非零因子赋值", result)


def check_orthogonalization():
    # 用四层替换十层。对应背景有两个点，奇偶计算和六阶子块不变。
    t, u = sets(6, 4), sets(6, 3)
    v = t + u
    n = len(v)
    k = diag(*([1] * len(t) + [-2] * len(u)))
    z = eye(n)
    z[:len(t), len(t):] = Matrix([[int(s < a) for s in u] for a in t])
    rows = []
    for i in range(n):
        w = z.row(i)
        for h in rows:
            w = w - ((w * k * h.T)[0] / (h * k * h.T)[0]) * h
        rows.append(w)
    l = Matrix.vstack(*[w * lcm(*(int(a.q) for a in w)) for w in rows])
    assert (l * k * l.T).is_diagonal()
    assert (l - z) % 2 == zeros(n)
    for i in sets(6, 3):
        q = diag(*(int(len(s - i) == 2) for s in v))
        p = diag(*(int(len(s - i) >= 2) for s in v))
        c = zeros(n)
        for a, s in enumerate(v):
            for b, r in enumerate(v):
                if len(s - i) == 2 and s - i == r - i:
                    c[a, b] = ideal_plus_correction(i, s & i, r & i) / 2
        assert (2 * (p * l.T * q * l * p - c)) % 4 == zeros(n)
    print("同一整数正交化，四层 k=6 的全部 20 个标签逐项模四通过")


if __name__ == "__main__":
    check_smith()
    check_orthogonalization()
