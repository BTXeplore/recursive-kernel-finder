"""Independent reconstruction, exhaustive limits and counterexamples for the seven-axis model."""

import unittest
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from .egraph_rewriter import Add, Mul, RSum, Var, verify_trace
from .ground_egraph import GroundEGraph, bilinear_formulas
from .seven_axis import (
    KEYS, LAYOUTS, LOCALS, Limits, Plan, diagonal_labels, encode, exchange_channels, gram,
    local_cost, matmul, midpoint_packet, midpoint_receive, network_cost, packing_labels, payload_bits, rank_price, receive,
    resources, run_batch, solve, worst_error,
)
from .seven_axis_reference import event_finish, exact_polynomial, exhaustive, full_table, minimax_probe_error, reference_loss
from .whole_model_benders import emit_whole_model_lean_certificates, replay_layer_indices


def elimination_rank(m):
    """Rational pivot elimination, independent of the determinant formula."""
    rows = [list(map(Fraction, row)) for row in m]
    used = 0
    for j in range(2):
        pivot = next((i for i in range(used, 2) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[used], rows[pivot] = rows[pivot], rows[used]
        for i in range(used+1, 2):
            ratio = rows[i][j] / rows[used][j]
            rows[i] = [x-ratio*y for x, y in zip(rows[i], rows[used])]
        used += 1
    return used


class AlgebraicCuts(unittest.TestCase):
    def test_congruence_replays_both_ways_and_rejects_corruption(self):
        dense, factored, proof, _, merges = bilinear_formulas()
        self.assertGreater(merges, 0)
        self.assertTrue(verify_trace(dense, proof, factored))
        self.assertFalse(verify_trace(dense, proof[1:], factored))
        x, y = Var(0), Var(1)
        a, b = Mul(x, y), Mul(y, x)
        l, r = RSum(2, Add(a, x)), RSum(2, Add(b, x))
        g = GroundEGraph((l, r, RSum(1, Add(b, x))))
        self.assertTrue(verify_trace(r, g.explain(r, l), l))
        self.assertIsNone(g.explain(l, RSum(1, Add(b, x))))
        self.assertIsNone(GroundEGraph((dense, factored)).explain(dense, factored))
        x,y,z,w = 1.,float(2**53),1.,-float(2**53)
        self.assertNotEqual((x*z+x*w)+(y*z+y*w),(x+y)*(z+w))  # Binary64 with rounded intermediates.

    def test_gram_rational_rank_and_restriction(self):
        mats = [((a,b),(c,d)) for a,b,c,d in product((-1,0,1), repeat=4)]
        for a in mats:
            rank = elimination_rank(a)
            self.assertEqual(rank_price(a), rank)
            self.assertEqual(elimination_rank(gram(a)), rank)
            for b in mats:
                self.assertLessEqual(rank_price(matmul(a, b)), min(rank, rank_price(b)))
        self.assertEqual(gram(((1,1),(0,0))), ((1,1),(1,1)))
        self.assertEqual(rank_price(((1,1),(1,1))), 1)
        self.assertEqual(rank_price(((1,0),(0,1))), 2)
        for a,b,c,d in product(range(-2,3), repeat=4):
            outer = ((a*c,a*d),(b*c,b*d))
            self.assertLessEqual(elimination_rank(outer), 1)
        # Both inputs have sum 1, but against the first basis vector the identity form separates them.
        self.assertNotEqual(1*1+0*0, 0*1+1*0)

    def test_exchange_channels_and_inadequate_projection(self):
        for a,b,x,y,z,w in product(range(-2,3), repeat=6):
            direct = x*(a*z+b*w) + y*(b*z+a*w)
            self.assertEqual(exchange_channels(a,b,x,y,z,w), 2*direct)
        self.assertEqual(exchange_channels(1,-1,1,0,1,0), 2)
        self.assertEqual(exchange_channels(1,-1,0,1,1,0), -2)  # Same sum, different output.

    def test_diagonal_direct_sum_product_power_and_embedding(self):
        for n,m in product(range(4), repeat=2):
            labels = [(0,i) for i in range(n)] + [(1,i) for i in range(m)]
            self.assertEqual(sum(i == j for i,j in product(labels, repeat=2)), n+m)
            pairs = tuple(product(range(n),range(m)))
            self.assertEqual(sum(x == y for x,y in product(pairs,repeat=2)), n*m)
            self.assertEqual(any(True for _ in permutations(range(m), n)), n <= m)
            for k in range(4):
                codes = tuple(product(range(n), repeat=k))
                rows = {tuple(x == y for y in codes) for x in codes}
                self.assertEqual(len(rows), diagonal_labels(n,k))
                if k:
                    self.assertEqual(n**k <= m**k, n <= m)
        self.assertEqual(3**0, 1**0)  # Positive tensor power is essential for order reflection.
        self.assertEqual((diagonal_labels(3,3)-1).bit_length(), 5)
        self.assertNotEqual(5, 3*(3-1).bit_length())

    def test_packing_bound_and_touching_intervals(self):
        values = tuple(range(0,197,14))  # Receiver probe (7,7) on all reachable unquantized sums.
        for e in (0,1,7,51,52,132):
            labels = packing_labels(values,e)
            greedy_count = len(labels)
            expected = max(n for n in range(len(values)+1)
                           if any(all(b-a > 2*e for a,b in zip(s,s[1:])) for s in combinations(values,n)))
            self.assertEqual(greedy_count, expected)
            self.assertTrue(all(x+e < y-e for x,y in combinations(labels,2)))
        self.assertEqual(packing_labels((0,2),1), (0,))
        self.assertLessEqual(max(abs(1-t) for t in (0,2)), 1)
        self.assertEqual(len({"", "0", "1"}), 3)  # External end framing breaks the fixed-one-bit count.

    def test_sharp_lossy_one_way_tradeoff(self):
        for bits,radius in enumerate((98,49,21,7,0)):
            worst = 0
            for x,y,z,w in product(range(8),repeat=4):
                token = midpoint_packet(bits,x,y)
                self.assertLess(token,2**bits)
                actual = midpoint_receive(bits,token,z,w)
                worst = max(worst,abs(actual-exact_polynomial(x,y,z,w)))
            self.assertEqual(worst,radius)
            self.assertEqual(minimax_probe_error(bits),radius)
        self.assertEqual(midpoint_receive(1,0,7,7),49)
        self.assertEqual(minimax_probe_error(0),98)  # Zero bits cannot satisfy the 52-unit budget.
        with self.assertRaises(ValueError):
            midpoint_receive(4,15,0,0)


class ExecutionAndSearch(unittest.TestCase):
    def test_packet_and_error_over_entire_input_domain(self):
        for q in (1,2,4):
            coded = [encode(q,"sum",x,y) for x,y in product(range(8), repeat=2)]
            alphabet = len(set(coded))
            pairs = tuple(product(range(8//q), repeat=2))
            signatures = {tuple(exact_polynomial(x,y,z,w) for z,w in pairs) for x,y in pairs}
            self.assertEqual(alphabet,len(signatures))
            self.assertEqual(payload_bits(q,"sum"), (alphabet-1).bit_length())
            self.assertGreater(alphabet, 2**(payload_bits(q,"sum")-1))
            self.assertEqual(worst_error(q), reference_loss(q))
            for f,m in (("expanded","raw"),("factored","raw"),("factored","sum")):
                plan = Plan(f,"staged",q,1,"serial","nearL",m)
                worst = 0
                for row in product(range(8), repeat=4):
                    x,y,z,w = row
                    ans = receive(plan,encode(q,m,x,y),z,w)
                    self.assertEqual(ans, exact_polynomial(*(v-v%q for v in row)))
                    self.assertLessEqual(ans, exact_polynomial(*row))
                    worst = max(worst, exact_polynomial(*row)-ans)
                self.assertEqual(worst, worst_error(q))
                self.assertEqual(worst, 196-receive(plan,encode(q,m,7,7),7,7))

    def test_batch_semantics_for_every_compatible_plan(self):
        rows = [(i%8, (i+1)%8, (3*i)%8, (5*i+1)%8) for i in range(13)]
        for entry in full_table():
            if entry.compatible:
                p = entry.plan
                expected = [exact_polynomial(*(v-v%p.step for v in r)) for r in rows]
                self.assertEqual(run_batch(p, rows[:12]), expected[:12])
                self.assertEqual(run_batch(p, rows), expected)  # Final partial tile only affects semantics.
                self.assertEqual(run_batch(p, []), [])

    def test_illegal_codec_cross_term_and_quantization_order(self):
        p = Plan("factored","staged",2,1,"serial","nearL","sum")
        with self.assertRaises(ValueError):
            receive(p,7,0,0)  # Sum of two two-bit codes reaches only 6.
        with self.assertRaises(ValueError):
            receive(Plan("expanded","staged",2,1,"serial","nearL","sum"),1,1,1)
        self.assertEqual(receive(p,encode(2,"sum",1,1),2,2), 0)
        self.assertEqual(((1+1)//2*2)*((2+2)//2*2), 8)
        self.assertEqual(196-144, 52)
        self.assertEqual(12*2+2*12, 48)  # Dropping the residual product would certify too small a budget.

    def test_every_raw_plan_against_independent_resource_and_event_model(self):
        table = full_table()
        self.assertEqual(len({row.plan for row in table}), 576)
        for row in table:
            p = row.plan
            key = p.step,p.tile,p.message
            local = p.formula,p.fusion,p.schedule
            self.assertEqual(resources(key,local)[0],row.bits)
            ticks = local_cost(Limits(row.bits,row.error),key,local)
            self.assertEqual(None if ticks is None else ticks+network_cost(key,p.layout),
                             row.ticks if row.compatible else None)
            self.assertIsNone(local_cost(Limits(row.bits-1,row.error),key,local))
            if row.error:
                self.assertIsNone(local_cost(Limits(row.bits,row.error-1),key,local))

    def test_optimum_and_witness_in_every_resource_chamber(self):
        table = full_table()
        # Each integer legality predicate changes only at one of these levels.
        caps = {0} | {row.bits for row in table if row.compatible}
        errors = {row.error for row in table}
        for cap,error in product(caps,errors):
            h = Limits(cap,error)
            ticks, winners, _ = exhaustive(h)
            result = solve(h)
            self.assertEqual(None if result is None else result[0], ticks)
            if result:
                self.assertIn(result[1], winners)
                self.assertEqual(solve(h), result)
        self.assertIsNone(solve(Limits(7,51)))
        self.assertEqual(solve(Limits(64,51))[0],68)
        self.assertEqual(solve(Limits(64,52))[0],53)

    def test_separator_symmetry_and_slot_counterexamples(self):
        h = Limits(64,0)
        costs = [(v,network_cost(k,l)) for k in KEYS for choice in LOCALS
                 if (v := local_cost(h,k,choice)) is not None for l in LAYOUTS]
        self.assertEqual(min(v for v,_ in costs)+min(w for _,w in costs), 63)
        self.assertEqual(min(v+w for v,w in costs),68)
        key = (1,4,"sum")
        for left,right in (("nearL","nearR"),("wideL","wideR")):
            self.assertEqual(network_cost(key,left),network_cost(key,right))
            # An asymmetric queue delay at the canonical endpoint invalidates the orbit.
            self.assertGreater(network_cost(key,left)+1,network_cost(key,right))
        self.assertEqual(event_finish(3,3,4,2),15)
        self.assertEqual(event_finish(3,3,4,1),21)
        self.assertGreater(3+4, max(3,4))  # Slot 0 would be reused before its first consumer completed.


class LayerWitness(unittest.TestCase):
    def test_membership_totals_and_old_tables(self):
        tiers = {"2": [{"cost": 7, "err": 1}], "4": [{"cost": 3, "err": 2}]}
        options = [tiers["4"], tiers["2"]]
        case = dict(target="tiny", lambda_numerator=0, lambda_denominator=1, error_budget=3,
                    dual_lower_bound_bytes=10, primal_cost_bytes=10, primal_err=3, frontier_by_mult=tiers,
                    layer_mults=[4,2], num_layers=2)
        self.assertEqual(replay_layer_indices(options,[0,0]),(10,3))
        for ids in ([0], [0,0,0], [-1,0], [0,1]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                replay_layer_indices(options,ids)
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"Tiny.lean"
            old = emit_whole_model_lean_certificates([case],file).read_text(encoding="utf-8")
            new = emit_whole_model_lean_certificates([dict(case,chosen_indices=[0,0])],file)
            self.assertEqual(old,new.read_text(encoding="utf-8"))
            for overrides in ({"primal_cost_bytes": 9}, {"primal_err": 2}, {"error_budget": 2}):
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    emit_whole_model_lean_certificates([{**case,"chosen_indices":[0,0],**overrides}],file)


if __name__ == "__main__":
    unittest.main()
