"""Counterexamples and independent checks for the joint model."""

import json
import unittest
from itertools import product
from pathlib import Path

from cerebellum import invoke

from .graph import analyze_batch, compile_batch, trace, verify_trace
from .model import evaluate


def example():
    return json.loads(Path(__file__).with_name("example.json").read_bytes())


def node(name, cost, kind="compute", uses=None, inputs=None):
    return dict(id=name, ns=cost, kind=kind, uses=uses or [name], inputs=inputs or {}, error_units=0)


class EventTests(unittest.TestCase):
    def test_all_small_diamonds_by_feasible_start_times(self):
        # Search legal starts on the original two resources independently.
        for a, b, c, same in product(range(3), range(3), range(3), (False, True)):
            uses = ["a" if same else "b"]
            ops = compile_batch(
                [
                    node("a", a),
                    node("b", b, "communication", uses),
                    node("sink", c, inputs={"a": 1, "b": 1}),
                ]
            )
            expected = min(
                k + c
                for i, j, k in product(range(7), repeat=3)
                if (not same or i + a <= j) and max(i + a, j + b) <= k
            )
            result = analyze_batch(ops, 2)
            self.assertEqual(result["wall_ns"], expected)
            self.assertEqual(result["simultaneous_ns"], 0 if same else min(a, b))

    def test_overlap_union_is_not_saved_time(self):
        # Two collectives overlap each other and compute. The 3 ns compute
        # event has a 3 ns downstream cost on the same critical branch.
        ops = compile_batch(
            [
                node("a", 3),
                node("x", 6, "communication"),
                node("y", 4, "communication"),
                node("p", 3, "host", inputs={"a": 1}),
                node("end", 1, inputs={"p": 1, "x": 1, "y": 1}),
            ]
        )
        r = analyze_batch(ops, 1)
        self.assertEqual((r["wall_ns"], r["communication_union_ns"], r["simultaneous_ns"]), (7, 6, 3))
        self.assertEqual(r["fixed_order_comm_saving_ns"], 0)
        rows, path = trace(ops, 1)
        with self.assertRaises(ValueError):
            verify_trace(ops, 1, rows, [2, 4])  # slack
        with self.assertRaises(ValueError):
            verify_trace(ops, 1, [(a + 1, b + 1) for a, b in rows], path)
        with self.assertRaises(ValueError):
            verify_trace(ops, 1, rows[:-1] + [(5, 6)], path)

    def test_explicit_edges_and_resources(self):
        a = node("a", 2)
        b = node("b", 2, uses=["a"])
        c = node("c", 3, inputs={"a": 1})
        for bad in (
            [],
            [a, a],
            [c, a],
            [a, b],
            [a, dict(b, after=["a"])],
            [dict(a, ns=True)],
            [dict(a, uses=[])],
            [dict(a, uses=["x", "x"])],
            [dict(a, inputs={"@state": -1})],
            [dict(a, per_active_ns=-1)],
        ):
            with self.subTest(case=bad), self.assertRaises(ValueError):
                compile_batch(bad)
        # Host timing-only edges need no value coefficient.
        ops = compile_batch([node("h", 3, "host"), dict(a, after=["h"], per_active_ns=4)])
        self.assertEqual(analyze_batch(ops, 2)["wall_ns"], 13)


class JointTests(unittest.TestCase):
    def test_arrival_reversal_and_guards(self):
        r = invoke("rkf_model_service", example())
        a, b = r["reference"], r["candidate"]
        self.assertEqual((a["wall_ns"], b["wall_ns"]), (20, 27))
        self.assertEqual((a["steps"], b["steps"]), (2, 3))
        self.assertEqual(a["fixed_schedule_comm_saving_ns"], 2)
        self.assertEqual(a["replayed_comm_saving_ns"], -7)
        self.assertEqual(a["lanes"]["full_tokens"], 2)
        self.assertEqual(b["wait_ns"], 8)
        self.assertEqual(b["system"]["area_ns"], b["lanes"]["area_ns"] + 8)
        self.assertEqual(r["equal_output_model_gain"], "-7/27")
        self.assertFalse(r["numerics"]["ideal_verified"])
        for flag in ("can_dispatch", "can_prune", "authorizes_speed_claim", "measured_device_latency"):
            self.assertIs(r[flag], False)

    def test_value_gain_and_strict_margin(self):
        req = example()
        req["contract"]["margin_units"] = [[5, 12], [5]]
        r = evaluate(**req)
        self.assertEqual(r["numerics"]["prefix_by_request"], [1, 1])
        failure = r["numerics"]["first_unresolved"]
        self.assertEqual((failure["reason"], failure["bound"]), ("uncertain_decision", 6))
        self.assertIsNone(r["equal_output_model_gain"])
        req["contract"]["budget_units"] = 5
        self.assertEqual(
            evaluate(**req)["numerics"]["first_unresolved"]["reason"], "insufficient_budget"
        )
        req["contract"]["margin_units"] = 3
        s = evaluate(**req)["candidate_sensitivity"]
        self.assertEqual((s["lower_ns"], s["upper_ns"], s["schedules"]), (19, 27, 2))
        self.assertEqual(evaluate(**req, emission_cap=1)["candidate_sensitivity"]["lower_ns"], 27)

    def test_cannot_upgrade_hash_or_dropped_bound(self):
        req = example()
        for arm in ("reference", "candidate"):
            req[arm]["output_sha256"] = ["a" * 64, "a" * 64]
        op = req["candidate"]["operators"][1]
        del op["error_units"]
        r = evaluate(**req)
        self.assertEqual(r["numerics"]["status"], "observed_equal_only")
        self.assertIsNone(r["equal_output_model_gain"])
        op["error_units"] = 2**63 - 1
        self.assertEqual(
            evaluate(**req)["numerics"]["first_unresolved"]["reason"], "missing_or_overflowing_bound"
        )
        op["error_units"] = 1
        req["candidate"]["output_sha256"][0] = "b" * 64
        r = evaluate(**req)
        self.assertEqual(r["numerics"]["status"], "observed_mismatch")
        self.assertEqual(r["numerics"]["certified_prefix_events"], 0)
        self.assertIsNone(r["equal_output_model_gain"])

    def test_changed_path_and_unknown_contract(self):
        req = example()
        req["candidate"]["chunks"][0] = [2]
        r = evaluate(**req)
        self.assertEqual(r["numerics"]["first_unresolved"]["reason"], "delivery_path_changed")
        self.assertIsNone(r["equal_output_model_gain"])
        del req["contract"]
        self.assertEqual(evaluate(**req)["numerics"]["status"], "unknown")
        with self.assertRaises(ValueError):
            evaluate(**req, emission_cap=1)

    def test_admission_is_not_clairvoyant(self):
        req = example()
        req.update(requests=[dict(tokens=2), dict(tokens=3), dict(tokens=4, arrival_ns=1)], width=1)
        for name in ("reference", "candidate"):
            req[name].update(chunks=[[2], [1, 1, 1], [4]], policy="longest")
        r = evaluate(**req)["candidate"]
        self.assertEqual(r["starts_ns"], [36, 0, 27])
        self.assertEqual((r["tokens"], r["output_events"]), (9, 5))
        req["candidate"]["policy"] = "fifo"
        self.assertEqual(evaluate(**req)["candidate"]["starts_ns"], [0, 9, 36])
        req["candidate"]["policy"] = "packed"
        self.assertEqual(evaluate(**req)["candidate"]["starts_ns"], [37, 10, 1])

    def test_sensitivity_against_all_token_compositions(self):
        req = example()
        del req["contract"]
        req.update(requests=[dict(tokens=3), dict(tokens=3, arrival_ns=10)])
        options = ([3], [1, 2], [2, 1], [1, 1, 1])
        for policy in ("fifo", "longest", "packed"):
            times = []
            for x, y in product(options, repeat=2):
                for key in ("reference", "candidate"):
                    req[key].update(policy=policy, chunks=[x, y])
                r = evaluate(**req)
                times.append(r["candidate"]["wall_ns"])
            s = r["candidate_sensitivity"]
            self.assertEqual((s["lower_ns"], s["upper_ns"]), (min(times), max(times)))
            self.assertTrue(s["exact"])
        # Too many event-count tuples. Keep valid analytic bounds.
        req["requests"][0]["tokens"] = 300
        for key in ("reference", "candidate"):
            req[key]["chunks"][0] = [300]
        r = evaluate(**req)
        self.assertFalse(r["candidate_sensitivity"]["exact"])

    def test_invalid_requests(self):
        req = example()
        for bad in (
            dict(width=True),
            dict(width=0),
            dict(contract={}),
            dict(extra=0),
            dict(candidate=dict(req["candidate"], policy="auto")),
            dict(candidate=dict(req["candidate"], output_sha256=[])),
            dict(candidate=dict(req["candidate"], chunks=[[2, 0], [1]])),
            dict(candidate=dict(req["candidate"], chunks=[[1], [1]])),
        ):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                invoke("rkf_model_service", dict(req, **bad))
