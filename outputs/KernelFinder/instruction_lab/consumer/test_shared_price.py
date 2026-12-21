"""Recover every coefficient from the constructive upper bound, independently."""
from fractions import Fraction as Q
import random
import unittest

from .shared_price import price


def mv(rows, v):
    return [sum(Q(x)*y for x, y in zip(row, v, strict=True)) for row in rows]


def run(plan, a, b, v):
    u = mv(plan["transform"], v)
    transformed, available = [], []
    for i, width in enumerate(plan["widths"]):
        x, y = u[2*i:2*i+2]
        costs = [(r*a+s*b)*(p*x+q*y) for r, s, p, q in plan["products"][:width]]
        costs += [0]*(4-width)
        transformed.extend(mv(plan["core_rows"], costs))
        available.extend((costs[0], costs[3]))
    z = mv(plan["recover_core"], transformed)
    left = mv(plan["extra_from_core"], z)
    right = mv(plan["extra_from_a_transformed"], available)
    return z + [x+y for x, y in zip(left, right, strict=True)]


def row_rank(rows):
    work = [list(map(Q, row)) for row in rows]
    k = 0
    for j in range(len(work[0])):
        i = next((r for r in range(k, len(work)) if work[r][j]), None)
        if i is not None:
            work[i], work[k] = work[k], work[i]
            for r in range(k+1, len(work)):
                if work[r][j]:
                    t = work[r][j] / work[k][j]
                    work[r] = [x-t*y for x, y in zip(work[r], work[k])]
            k += 1
    return k


def pencil_bound(n, rows, action):
    # Use the ORIGINAL slices, without the quotient, adapted basis or plan.
    e, t = (-1, 0) if action == "rotation" else (1, 1)
    a = [[int(i == j) for i in range(2*n)] for j in range(2*n)]
    b = []
    for x, y in zip(a[::2], a[1::2]):
        b.extend(([e*q for q in y], [p+t*q for p, q in zip(x, y)]))
    a.extend([v for block in row for v in block[:2]] for row in rows)
    b.extend([v for block in row for v in block[2:]] for row in rows)
    # Represent multiplication by M1-lambda M0 on the 1,lambda basis.
    extension = []
    for x, y in zip(a, b):
        extension.append(y + [-e*v for v in x])
        extension.append([-v for v in x] + [v-t*w for w, v in zip(x, y)])
    twice = row_rank(extension)
    if twice % 2:
        raise ArithmeticError("extension rank parity")
    return row_rank([x+y for x, y in zip(a, b)]) + row_rank(a+b) - twice//2


class SharedTests(unittest.TestCase):
    def certify(self, n, rows, action):
        result = price(n, rows, action, True)
        plan = result["construction"]
        self.assertEqual(sum(plan["widths"]), result["lower"])
        self.assertEqual(result["lower"], result["upper"])
        self.assertEqual(result["lower"], pencil_bound(n, rows, action))
        self.assertFalse(result["can_dispatch"])
        for j in range(2*n):
            v = [int(i == j) for i in range(2*n)]
            for a, b in ((1, 0), (0, 1)):
                expected = []
                for x, y in zip(v[::2], v[1::2]):
                    k, l = (-y, x) if action == "rotation" else (y, x+y)
                    expected.extend((a*x+b*k, a*y+b*l))
                expected += [row[j//2][2*b+j%2] for row in rows]
                self.assertEqual(run(plan, a, b, v), expected)
        return result["lower"]

    def test_shared_readers(self):
        n = 4
        x = [[1, 0, 0, 0]]*n
        y = [[0, 1, 0, 0]]*n
        for action in ("rotation", "golden"):
            self.assertEqual(self.certify(n, [], action), 12)
            self.assertEqual(self.certify(n, [x, x], action), 12)
            self.assertEqual(self.certify(n, [x, y], action), 13)
            rows = [[[int(i == j), 0, 0, 0] for i in range(n)] for j in range(n)]
            self.assertEqual(self.certify(n, rows, action), 12)
            rows += [[[0, int(i == j), 0, 0] for i in range(n)] for j in range(n)]
            self.assertEqual(self.certify(n, rows, action), 16)

    def test_mixed_basis(self):
        rng = random.Random(731)
        for n in range(1, 5):
            for d in range(2*n+2):
                rows = [[[rng.randint(-3, 3) for _ in range(4)] for _ in range(n)] for _ in range(d)]
                for action in ("rotation", "golden"):
                    self.certify(n, rows, action)

    def test_invalid(self):
        for args in ((True, []), (65, []), (2, [[]]), (1, [[[0, 0, False, 0]]]),
                     (1, [[[2**32, 0, 0, 0]]]), (1, [], "split"), (13, [], "rotation", True)):
            with self.assertRaises(ValueError):
                price(*args)
