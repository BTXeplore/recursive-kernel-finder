import json
from fractions import Fraction as Q
from pathlib import Path
import unittest

from .post import branch_capacity, capacity, price_0731, stochastic_comb


class PostTest(unittest.TestCase):
    def test_graph(self):
        for i in range(85):
            d = price_0731(i)
            self.assertEqual(d["edge"][0], "bridge_" + str(i))
            self.assertEqual(d["edge"][2], "post" if i == 84 else f"bridge_{i+1}")
            self.assertEqual((d["lower"], d["upper"], d["independent_input_comparison"]),
                             (12289, 12289, 16384))
            self.assertEqual(d["max_under_contract"], 14336)
            self.assertIsNone(d["full_model_rank"])
            self.assertIsNone(d["bf16_equivalence"])
            self.assertFalse(d["authorizes_speed_claim"])
        for width in range(1, 8):
            for group in range(width+1):
                d = price_0731(84, width, group, contract="free")
                self.assertTrue(d["dense_crosscheck"])
                self.assertEqual(d["lower"], 3*width+group)
        self.assertEqual(price_0731(groups=2048)["lower"], 14336)
        self.assertEqual(price_0731(groups=4096, contract="free")["lower"], 16384)

    def test_slot_zero(self):
        # Use the physical input-major coefficient layout and check all output channels.
        for a in (Q(-1, 32), 0, Q(1, 32)):
            for b in (Q(-1, 32), 0, Q(1, 32)):
                c = stochastic_comb(a, b)
                for row in (*c, *zip(*c)):
                    self.assertEqual(sum(row), 1)
                    self.assertGreater(min(row), 0)
                for j in range(4):
                    u, v, w, z = [int(i == j) for i in range(4)]
                    for x, y, t in ((u, v, u+w), (w, z, v+z)):
                        residual = [x, y, t, -x-y-t]
                        got = [sum(c[i][s]*residual[i] for i in range(4)) for s in range(4)]
                        core = [a*x+b*y, b*x+(a+b)*y, a*t]
                        self.assertEqual(got, core + [-sum(core)])
                        self.assertTrue(all((r*32).denominator == 1 for r in got))

    def test_inactive_column_contract(self):
        self.assertEqual([capacity(3072, 4096, mode) for mode in ("zero", "third", "all")],
                         [10752, 11264, 12288])
        self.assertEqual(capacity(7, 7), 24)

    def test_quotient_not_count_of_rows(self):
        row = [[1, 0, 0, 0]]
        duplicate = [[2, 0, 0, 0]]
        # The second core coordinate a*v1+b*(v0+v1) adds no quotient direction.
        core = [[0, 1, 1, 1]]
        d = price_0731(3, 1, outputs=[row, duplicate, core])
        self.assertEqual((d["lower"], d["readout_rank"]), (3, 1))
        conflict = [row, [[0, 1, 0, 0]]]
        with self.assertRaises(ValueError):
            price_0731(3, 1, outputs=conflict)
        self.assertEqual(price_0731(3, 1, contract="free", outputs=conflict)["lower"], 4)
        with self.assertRaises(ValueError):
            price_0731(3, 2, groups=0, outputs=[])

    def test_branch_bound(self):
        self.assertEqual([branch_capacity(4, s, True) for s in range(5)], [14, 14, 15, 15, 16])
        self.assertEqual(branch_capacity(4096, 4096, False), 14336)
        self.assertEqual(branch_capacity(4096, 4096, True), 16384)
        with self.assertRaises(ValueError):
            branch_capacity(3, 4, True)

    def test_rejects(self):
        for kw in (dict(bridge=True), dict(bridge=85), dict(width=0), dict(width=4097),
                   dict(groups=True), dict(groups=2049), dict(contract="nearly_stochastic")):
            with self.assertRaises(ValueError):
                price_0731(**kw)
        with self.assertRaises(ValueError):
            stochastic_comb(0.01, 0)
        graph = json.loads((Path(__file__).resolve().parents[1] / "forecast/graph.json").read_bytes())
        graph["namespace"] = "rkf_unknown"
        with self.assertRaises(ValueError):
            price_0731(graph=graph)
