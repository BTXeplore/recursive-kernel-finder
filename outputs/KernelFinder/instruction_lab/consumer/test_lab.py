import json
import unittest
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
from instruction_lab.tensor_factors import execute
from .pencil import two_products, linear_conflict, witness_error
from .discover import cpu_table, analyze, target, key_of, SIZE
from .bench import ROW, programs, emit, compare
from .xor_power import count_table, union_program, schoolbook, rank_three

ROOT = Path(__file__).resolve().parent / "evidence"


class RuleTests(unittest.TestCase):
    def test_all_keys_and_stored_counts(self):
        self.assertTrue(all(key_of(target(k)) == k for k in range(SIZE)))
        expected = json.loads((ROOT/"first-search.json").read_text())
        self.assertEqual(analyze(cpu_table())["groups"], expected["groups"])

    def test_widening_and_timings(self):
        result, plans = programs(False)
        recorded = json.loads((ROOT/"measurements.json").read_text())
        other = recorded["search"]
        self.assertIs(other.pop("cuda_checked"), True)
        result.pop("cuda_checked")
        self.assertEqual(json.loads(json.dumps(result)), other)
        self.assertEqual([len(p) for p in plans.values()], [4,3,2])
        for name, fs in plans.items():
            self.assertEqual(emit(fs), recorded["generated_sources"][name])
            self.assertIsNone(witness_error(ROW, fs))
            for a,b,c,d in product((-2,0,1), repeat=4):
                self.assertEqual(execute(fs,(a,b),(c,d),2,"Z"),(a*c-b*c-b*d,(a+b)*(c+d)))
        for run in recorded["runs"]:
            trials = run["trials"]
            self.assertEqual([r["seed"] for r in trials], [1009,3011,5011])
            base = min(("direct","unit"), key=lambda x:np.median(trials[0]["samples_us"][x]))
            self.assertEqual(base,run["locked_control"])
            for t in trials:
                self.assertTrue(all(sorted(order) == sorted(plans) for order in t["order"]))
                for vs in t["samples_us"].values():
                    self.assertTrue(len(vs)==31 and all(v>0 and np.isfinite(v) for v in vs))
                self.assertEqual(t["vs_control"], compare(t["samples_us"],"wider",base))
            self.assertEqual(run["clears_timing_threshold"], all(t["vs_control"]["median_gain_pct"]>=5
                and t["vs_control"]["faster_fraction"]>=.8 for t in trials[1:]))

    def test_integrality_depends_on_scale(self):
        a,b = (1,0,0,1), (0,1,1,0)
        self.assertEqual(two_products(a,b),("rational_only",None))
        aa,bb = tuple(2*x for x in a), tuple(2*x for x in b)
        tag, fs = two_products(aa,bb)
        self.assertEqual(tag,"integer_pair")
        self.assertIsNone(witness_error(aa+bb, fs))
        self.assertEqual(two_products(a,(2,0,0,2))[0],"dependent")

    def test_fp32_counterexample(self):
        a,b,c,d = map(np.float32,(2**26,1,1,0))
        self.assertEqual(a*d+b*c,1)
        self.assertEqual((a+b)*(c+d)-(a*c+b*d),0)

    def test_linear_constraints(self):
        self.assertEqual(linear_conflict("0.045","1e-5",[1]*4,["1.3e-6"]*4)["status"],"incompatible")
        self.assertEqual(linear_conflict(3,1,[-2,1],[1,0])["status"],"not_refuted")
        with self.assertRaises(ValueError):
            linear_conflict(2,0,[1],[1,1])
        with self.assertRaises(ValueError):
            linear_conflict(2,0,[1],[-1])
        with self.assertRaises(TypeError):
            linear_conflict(.1,0,[1],[1])

    def test_all_basis_inputs(self):
        for n in range(5):
            basis = [[int(i==j) for j in range(2**n)] for i in range(2**n)]
            for i,x in enumerate(basis):
                for j,y in enumerate(basis):
                    self.assertEqual(union_program(x,y)[0],basis[i^j])

    def test_tensor_powers(self):
        for seed in (1009,3011,5011):
            rng = Random(seed)
            for row in count_table(10):
                n = row["n"]
                a,b = ([rng.randrange(-(1<<36),1<<36) for i in range(1<<n)] for _ in range(2))
                val,num = union_program(a,b)
                self.assertEqual(num,row["ranked"])
                self.assertEqual(val,schoolbook(a,b))
                self.assertEqual(val,rank_three(a,b))
        self.assertEqual(next(r["n"] for r in count_table() if r["ranked"]<r["by_bit"]), 6)


if __name__ == "__main__":
    unittest.main()
