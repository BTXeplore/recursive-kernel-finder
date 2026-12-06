import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from .egraph_rewriter import Add, Mul, Var
from .ground_egraph import bilinear_formulas
from .run_seven_axis import check_export_inventory
from .seven_axis import matmul
from .tensor_factors import (
    DATA, Factor, additions, basis, check_seven_axis_formula, choose, execute,
    matmul_coefficient, mismatch, read_columns, schemes,
)


def reference(a, b):
    x, y, z, w = a
    r, s, t, u = b
    return x*r+y*t, x*s+y*u, z*r+w*t, z*s+w*u


class TensorFactorTests(unittest.TestCase):
    def test_integer_and_binary_programs_against_independent_polynomial(self):
        integer, binary = schemes()["Z"], schemes()["F2"]
        for a, b in product(product((-1, 0, 1), repeat=4), repeat=2):
            self.assertEqual(execute(integer, a, b, 4, "Z"), reference(a, b))
        for a, b in product(product((0, 1), repeat=4), repeat=2):
            target = tuple(v % 2 for v in reference(a, b))
            for terms in (binary, integer):
                self.assertEqual(execute(terms, a, b, 4, "F2"), target)
        a = (2**160, -2**80, 1, 0)
        self.assertEqual(execute(integer, a, a, 4, "Z"), reference(a, a))

    def test_wrong_ring_transpose_and_sign_mutation(self):
        binary = schemes()["F2"]
        self.assertEqual(mismatch(binary, (4, 4, 4), matmul_coefficient, "Z"), (1, 1, 1, 2, 0))
        e = basis(4, 1)
        self.assertEqual(reference(e, e), (0, 0, 0, 0))
        self.assertEqual(execute(binary, e, e, 4, "Z")[1], 2)
        failed = sum(a != b for i,j in product(range(4), repeat=2)
                     for a,b in zip(execute(binary, basis(4,i), basis(4,j), 4, "Z"),
                                    reference(basis(4,i), basis(4,j))))
        self.assertEqual(failed, 24)
        raw = json.loads(DATA.read_text(encoding="utf-8"))["archives"]["Z"]["factors"]
        u, v, wt = raw
        swapped = [wt[0], wt[2], wt[1], wt[3]]
        self.assertEqual(mismatch(read_columns([u, v, swapped]), (4, 4, 4), matmul_coefficient, "Z"),
                         (0, 1, 1, 0, 1))
        u[0][1] *= -1
        self.assertIsNotNone(mismatch(read_columns(raw), (4, 4, 4), matmul_coefficient, "Z"))

    def test_resource_threshold_and_public_matrix_entry(self):
        schemes_by_name = schemes()
        self.assertEqual({n: (len(ts), additions(ts, 4)) for n,ts in schemes_by_name.items()},
                         {"schoolbook": (8,4), "Z": (7,22), "F2": (7,24)})
        for mul, add in product(range(40), range(3)):
            self.assertEqual(choose("Z", mul, add)[0] == "Z", mul > 18*add)
        self.assertNotIn("F2", choose("Z", 19, 1)[1])
        self.assertIn("Z", choose("F2", 19, 1)[1])
        m = ((1, 2), (-3, 4))
        for weights in ((1,1), (18,1), (19,1)):
            self.assertEqual(matmul(m, m, operation_weights=weights), ((-5,10),(-15,10)))
            self.assertEqual(matmul(m, m, operation_weights=weights, domain="F2"), ((1,0),(1,0)))

    def test_scalar_rewrite_checker_rejects_nonlinear_and_wrong_site(self):
        dense, factored, *_ = bilinear_formulas()
        self.assertEqual(len(check_seven_axis_formula(dense)), 4)
        self.assertEqual(len(check_seven_axis_formula(factored)), 1)
        x, y, z, w = map(Var, range(4))
        # x² and x agree on every unit input; outside the bilinear grammar this test alone is unsound.
        invalid = Mul(Add(Mul(x, x), y), Add(z, w))
        for expr in (invalid, Mul(Add(z, y), Add(x, w)), Mul(x, z)):
            with self.assertRaises(ValueError):
                check_seven_axis_formula(expr)
        self.assertNotEqual(2**2, 2)

    def test_malformed_dimensions_and_price_units(self):
        with self.assertRaises(ValueError):
            mismatch([], (2, -1, 4), matmul_coefficient, "Z")
        with self.assertRaises(ValueError):
            mismatch([Factor((1,), (1,), (1,))], (2, 2, 1), matmul_coefficient, "Z")
        with self.assertRaises(TypeError):
            mismatch([Factor((1.5,), (1,), (1,))], (1,1,1), matmul_coefficient, "Z")
        with self.assertRaises(ValueError):
            additions((Factor((2,), (1,), (1,)),), 1)
        with self.assertRaises(ValueError):
            choose("Z", -1, 1)

    def test_export_needs_actual_theorems_and_allowed_axioms(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.ndjson"
            prefix = [{"in": 1, "str": {"pre": 0, "str": "Target"}}]
            def write(records):
                file.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
            write(prefix + [{"thm": {"name": 1}}])
            check_export_inventory(file, {"Target"})
            write(prefix + [{"def": {"name": 1}}])
            with self.assertRaises(ValueError):
                check_export_inventory(file, {"Target"})
            write([{"in": 1, "str": {"pre": 0, "str": "A.B"}}, {"thm": {"name": 1}}])
            with self.assertRaises(ValueError):
                check_export_inventory(file, {"A.B"})
            write(prefix + [{"thm": {"name": 1}}, {"in": 2, "str": {"pre": 0, "str": "extra"}},
                            {"axiom": {"name": 2}}])
            with self.assertRaises(ValueError):
                check_export_inventory(file, {"Target"})


if __name__ == "__main__":
    unittest.main()
