"""Optional cross-check against the integer Smith form from SymPy (tested with 1.14)."""
from itertools import product
from random import Random

from .bounds import power_bound, valuations
from .algebra import plan, v2


def verify():
    from sympy import ZZ, Matrix
    from sympy.matrices.normalforms import smith_normal_form

    rng = Random(8013)
    checked = 0
    for n in (1, 2, 4, 8, 16):
        for sample in range(70):
            m = rng.randint(1, 4)
            scale = 1 << rng.randrange(5)
            readers = [[scale*rng.randrange(-7, 8) for _ in range(n)] for _ in range(m)]
            if sample % 4 == 0:
                readers = [(row[:max(n//2, 1)]*2)[:n] for row in readers]
            p = plan(readers)
            raw = Matrix([[r[i ^ j] for r in readers for j in range(n)] for i in range(n)])
            diagonal = smith_normal_form(raw, domain=ZZ).diagonal()
            exponents = sorted(v2(int(d)) for d in diagonal if d)
            if len(exponents) != len(p.active):
                raise ArithmeticError("rational rank mismatch")
            for w in (1, 2, 3, 4, 5, 6, 8, 12, 16, 31, 32, 33, 64):
                expected = [v for v in exponents if v < w]
                if valuations(readers, w) != expected or valuations(p.reduced, w) != expected:
                    raise ArithmeticError(f"Smith exponent mismatch at {n}, {sample}, {w}")
                lower = sum(i+j+k < w for i, j, k in product(expected, repeat=3))
                if power_bound(p, 3, w)["lower"] != lower:
                    raise ArithmeticError("tensor cube bound mismatch")
                checked += 1
    return checked


if __name__ == "__main__":
    print("Verified against integer Smith form", verify())
