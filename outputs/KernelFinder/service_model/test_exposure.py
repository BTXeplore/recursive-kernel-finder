from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import unittest

from .decode1214 import replay
from .exposure import explain, project
from .paired import grade
from .transcript import audit, predict_total, score


def trial(a, b, tokens=None):
    def request(time):
        return dict(wall_ns=time, first_ns=10, tokens=[5, 223, 4] if tokens is None else tokens)
    return [dict(order="AB" if i%2 else "BA", plain=request(a), guided=request(b)) for i in range(12)]


VALID = dict(precheck=True, postcheck=True, sealed=True, synchronized=True)


class ExposureTests(unittest.TestCase):
    def test_break_even_and_hull(self):
        # Brute-force every point in a small signed lattice, including ties.
        for a, b, c, low, high in product(range(1, 5), range(1, 5), range(1, 5), range(-3, 4), range(-3, 4)):
            args = ([[1, a, b, c]], [low, high])
            if low > high or c+b-a+low <= 0:
                self.assertRaises(ValueError, project, *args)
                continue
            pred = project(*args)
            actual = [Fraction(c, c+b-a+e) for e in range(low, high+1)]
            self.assertEqual([min(actual), max(actual)], list(map(Fraction, pred["speedup_range"])))
            self.assertEqual(pred["conclusion"] == "conditional_faster", min(actual) > 1)
            self.assertEqual(pred["conclusion"] == "conditional_slower", max(actual) < 1)
            self.assertFalse(pred["authorizes_speed_claim"])

    def test_unseen_target_not_used(self):
        prediction = predict_total(400, 4, [50, 20], [200, 196], 6)
        self.assertEqual(prediction["predicted_ns"],
                         {"repeat_rate": "160", "consumer_rate": "392", "absolute": "384"})
        self.assertEqual(prediction["stress_ns"], [360, 408])
        before = deepcopy(prediction)
        self.assertTrue(audit(prediction, 408)["inside_stress"])
        self.assertFalse(audit(prediction, 409)["inside_stress"])
        self.assertEqual(before, prediction)
        self.assertRaises(ValueError, predict_total, 32, 4, [50, 20], [200, 196], 6)

    def test_projection_domain(self):
        rows = [[4, 5, 3, 9], [3, 1, 4, 10]]
        out = project(rows)
        self.assertEqual(out["projected_ns"], 67)
        self.assertEqual(out["strictly_faster_if_error_below_ns"], -1)
        self.assertEqual(out["conclusion"], "unknown")
        self.assertIsNone(out["speedup_range"])
        for invalid in [[], [[1, 1, 2, 0]], [[True, 1, 2, 3]], [[1, 1, 2, 3, 4]]]:
            self.assertRaises(ValueError, project, invalid)
        for invalid in [[0, True], [2, 1], [1, 2.5], [0, 1 << 63]]:
            self.assertRaises(ValueError, project, rows, invalid)

    def test_accounting_is_exact_and_symmetric(self):
        for a, b, c, d in product(range(1, 5), repeat=4):
            cells = [[i, 2] for i in (a, b, c, d)]
            x = explain(cells)
            y = explain([cells[i] for i in (0, 2, 1, 3)])
            m, r = map(Fraction, (x["mixer_contribution_ns"], x["router_contribution_ns"]))
            self.assertEqual(x["isolated_saved_ns"]+m+r, d-2)
            self.assertEqual(m, Fraction(y["router_contribution_ns"]))
            self.assertEqual(x["residual_ns"], a-d)
            self.assertFalse(x["physical_cause_proved"])

    def test_real_boundary_counterexamples(self):
        r = replay()
        a = r["bos"]["attribution"]
        self.assertEqual(a["isolated_saved_ns"], -1880)
        self.assertEqual(a["outer_saved_ns"], 224440)
        self.assertEqual(a["interaction_ns"], -201820)
        self.assertTrue(a["reversed"])
        self.assertEqual(r["historical_budget_failures"], [True, False])
        self.assertEqual([n for n, v in r["heldout"].items() if v["bulk_wins_outer_loses"]], ["31", "64"])
        p = r["proxy_to_bos"]
        self.assertEqual((p["raw_abs_error_ns"], p["calibrated_abs_error_ns"]), (226320, 81800))
        self.assertFalse(p["certified_error_bound"])
        self.assertFalse(r["can_dispatch"])
        frequency = r["frequency"]
        short = [t for t in frequency["timing"] if not t["readers"] and t["mode"] == "graph"]
        self.assertEqual([t["calls"] for t in short if Fraction(t["event_ratio"]) < 1], [1])
        q = frequency["quantization"]
        self.assertTrue(all(x["exact_scale_mismatches"] == 0 for x in q))
        self.assertTrue(any(x["exact_scale_bit_mismatches"] for x in q))
        self.assertFalse(any(x["signed_fix_bit_mismatches"] for x in q))


class PairedTests(unittest.TestCase):
    def test_ties_and_different_metrics(self):
        r = grade(trial(101, 91), VALID)
        self.assertEqual(r["entire_request"]["throughput_ratio"], "101/91")
        self.assertTrue(r["entire_request"]["stable_in_sample"])
        self.assertEqual(r["after_first"]["throughput_ratio"], "91/81")
        self.assertFalse(r["first_token"]["stable_in_sample"])
        self.assertEqual(r["first_token"]["ties"], 12)
        self.assertFalse(grade(trial(88, 88), VALID)["entire_request"]["stable_in_sample"])

    def test_outliers_and_order_effects(self):
        data = trial(100, 95)
        data[0]["guided"]["wall_ns"] = 130
        a = grade(data, VALID)["entire_request"]
        self.assertGreater(Fraction(a["throughput_ratio"]), 1)
        self.assertEqual(a["wins"], 11)
        self.assertFalse(a["stable_in_sample"])
        data = trial(100, 99)
        data[1]["guided"]["wall_ns"] = 25
        data[3]["guided"]["wall_ns"] = 125
        a = grade(data, VALID)["entire_request"]
        self.assertGreater(min(map(Fraction, a["by_order"].values())), 1)
        self.assertFalse(a["stable_in_sample"])

    def test_sharp_uniform_penalty(self):
        for gaps in ([11]*12, [5, 9, -1, 6]*3, [1, 20, 10, 20, 2, 3]*2,
                     [8, 4, 7, 1, 2, 9, 1, 2, 20, 5, 6, 8]):
            data = trial(100, 100)
            for row, gap in zip(data, gaps, strict=True):
                row["plain"]["wall_ns"] += gap
            margin = Fraction(grade(data, VALID)["entire_request"]["strict_penalty_ceiling_ns"])
            for u in (margin-1, margin, margin+1):
                adjusted = [g-u for g in gaps]
                wins = sum(g > 0 for g in adjusted)
                orders = [sum(adjusted[i::2]) for i in (0, 1)]
                drops = [sum(adjusted)-x for x in adjusted]
                self.assertEqual(u < margin, wins >= 10 and min(orders+drops) > 0)

    def test_require_complete_matched_pairs(self):
        data = trial(72, 64)
        for flag in VALID:
            r = grade(data, dict(VALID, **{flag: False}))
            self.assertIsNone(r["entire_request"])
        self.assertRaises(ValueError, grade, data, dict(VALID, sealed=1))
        self.assertRaises(ValueError, grade, data[:-1], VALID)
        for bad in (dict(tokens=[5, 7, 1]), dict(tokens=[5, 223, True]),
                    dict(tokens=[1]), dict(first_ns=64), dict(wall_ns=2.0)):
            changed = deepcopy(data)
            changed[0]["guided"].update(bad)
            self.assertRaises(ValueError, grade, changed, VALID)
        data[0]["order"] = "AB"
        self.assertRaises(ValueError, grade, data, VALID)


class TranscriptTests(unittest.TestCase):
    def setUp(self):
        self.events = json.loads(Path(__file__).with_name("requests1214.json").read_bytes())["signed"]
        self.programs = deepcopy(self.events[0]["programs"])

    def test_fail_closed(self):
        self.assertRaises(ValueError, score, self.events[:-1], self.programs)
        self.assertRaises(ValueError, score, self.events + [self.events[-1]], self.programs)
        self.assertRaises(ValueError, score, self.events, dict(self.programs, bench="0"*64))
        for key, change in [
            ("ready", {"offload": True}), ("ready", {"requests": 22}),
            ("verified", {"reads": 100000}), ("postcheck", {"signature": "b"*64}),
            ("forward", {"scores": "c"*64}), ("pair", {"order": "BA"}),
        ]:
            modified = deepcopy(self.events)
            next(x for x in modified if key in x).update(change)
            self.assertRaises(ValueError, score, modified, self.programs)
        changed = deepcopy(self.events)
        next(x for x in changed if "pair" in x)["results"]["plain"]["steps_ns"][1] += 10**12
        self.assertRaises(ValueError, score, changed, self.programs)

    def test_receipt_detects_hidden_differences(self):
        from .transcript import compare_traces, identity_digest
        cpu = json.loads(Path(__file__).with_name("traces1214.json").read_bytes())["cpu"]
        changed = deepcopy(cpu)
        changed["details"][0][0][0].reverse()
        out = compare_traces(cpu, changed)
        self.assertEqual(out["different_route_sets"], 0)
        self.assertEqual(out["different_route_orders"], 1)
        self.assertTrue(out["same_tokens"])
        self.assertFalse(out["identical_trace"])
        changed["tokens"][1] += 1
        self.assertEqual(compare_traces(cpu, changed)["shared_input_steps"], 2)
        changed["details"][0][0][0] = [0]*6
        self.assertRaises(ValueError, identity_digest, changed)

    def test_complete_archive(self):
        r = replay()["delivery"]
        self.assertEqual(set(r["runs"]), {"base", "signed"})
        cross = r["cpu_vs_signed"]
        self.assertTrue(cross["same_tokens"])
        self.assertEqual(cross["compared_layers"], 200)
        self.assertGreater(cross["different_route_sets"], 0)
        self.assertFalse(cross["identical_trace"])
        self.assertTrue(r["identical_across_runs"])
        self.assertFalse(r["stable_in_both"])
        for key, wins, best in [("base", 5, "absolute"), ("signed", 7, "consumer_rate")]:
            trial = r["runs"][key]
            errors = trial["forecast_test"]["absolute_errors_ns"]
            self.assertEqual(min(errors, key=lambda k: Fraction(errors[k])), best)
            self.assertFalse(trial["forecast_test"]["inside_stress"])
            self.assertEqual(trial["result"]["entire_request"]["wins"], wins)
            self.assertFalse(trial["result"]["entire_request"]["stable_in_sample"])
            self.assertEqual(trial["result"]["requests"], 24)
            self.assertEqual(trial["result"]["tokens_per_request"], 5)
            self.assertEqual(len(trial["logits"]), 5)
            self.assertFalse(trial["forecast"]["error_bound_proved"])
            self.assertFalse(trial["measured_service"])
            self.assertFalse(trial["authorizes_speed_claim"])
