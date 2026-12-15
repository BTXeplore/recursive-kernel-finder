import copy
import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

from cerebellum.agent import invoke
from .counterfactual import forecast
from .flash1214 import replay, transfer
from .launch import grouping, score, solve
from .routing import binary32, compare
from .variants import search


class Periods(unittest.TestCase):
    def test_actual_schedule(self):
        terms = [[50, 1, 0, 48], [-11, 5, 0, 48]]
        cert = invoke("rkf_solve_waves", dict(terms=terms))
        self.assertEqual((48, -5, 346), tuple(cert[k] for k in ("period", "drift", "nonpositive_from")))
        self.assertEqual(cert["isolated_zeros"] + cert["zero_progressions"], [])
        self.assertEqual([grouping(n)["gap"] for n in (48, 49, 345, 346)], [-5, 34, 4, -7])
        self.assertEqual(solve(terms, budget=47)["status"], "unknown")
        self.assertIsNone(solve([[1, 0, 1, 1]])["nonpositive_from"])
        self.assertEqual(solve([[2, 1, 0, 2], [-1, 1, 0, 1]])["zero_progressions"], [[2, 2]])
        for t in ([[1, True, 3, 1]], [[1, 2, 3, 0]], [[1, 0, 0, 500], [0]]):
            with self.assertRaises(ValueError):
                solve(t, budget=5)

    def test_against_exact_fraction_enumeration(self):
        import math
        rng = random.Random(1214)
        for _ in range(100):
            ts = [[rng.randint(-3, 3), rng.randint(-2, 2), rng.randint(-8, 8), rng.randint(1, 5)]
                  for _ in range(3)]
            lo = rng.randint(1, 15)
            r = solve(ts, lo)
            p = r["period"]
            cutoff = r["nonpositive_from"]
            if cutoff is not None and cutoff > lo:
                self.assertGreater(score(ts, cutoff-1), 0)
            for n in range(lo, lo + 3*p):
                g = sum(w * math.ceil(Fraction(a*n+b, q)) for w, a, b, q in ts)
                self.assertEqual(g, score(ts, n))
                self.assertEqual(score(ts, n+p)-g, r["drift"])
                self.assertEqual(g == 0, n in r["isolated_zeros"] or any(
                    n >= start and (n-start) % step == 0 for start, step in r["zero_progressions"]))
                if cutoff is not None and n >= cutoff:
                    self.assertLessEqual(g, 0)


class Route(unittest.TestCase):
    def test_margin_is_strict(self):
        self.assertEqual([binary32(x) for x in [0, 1, 0x80000000, 0x80000001]], [0, 1, 0, -1])
        self.assertEqual(binary32(0x3f800000), 2**149)
        for x in (True, 0x7f800000, 0xffc00001, -1):
            with self.assertRaises(ValueError):
                binary32(x)
        args = dict(reference_bits=[2, 0], candidate_bits=[1, 1], reference_ids=[0],
                    candidate_ids=[1], owners=[0, 1], source=0)
        r = invoke("rkf_audit_route", args)
        self.assertFalse(r["strict_set_certificate"])
        self.assertEqual(r["peer_delta"], 1)
        self.assertTrue(r["tie_at_boundary"])
        with self.assertRaises(ValueError):
            compare(**dict(args, reference_ids=[1]))

    def test_internal_reorder(self):
        r = compare([30, 29, 0], [29, 30, 1], [0, 1], [1, 0], [0, 0, 2], 1)
        self.assertTrue(r["strict_set_certificate"])
        self.assertFalse(r["same_order"] or r["weights_certified"])


class Search(unittest.TestCase):
    def setUp(self):
        self.args = dict(rows=48, cores=48, build="cc.v3", device="910C", workload="probe.1",
                         boundary="consumers", mode="graph", limit=40)

    def test_grid(self):
        space = invoke("rkf_search_hardware", self.args)
        self.assertEqual(len({r["id"] for r in space["next_probes"]}), 40)
        for r in space["next_probes"]:
            p = r["parameters"]
            self.assertEqual(p["tile"]*p["parts"]*p["programs"], 5120*48)
        self.assertFalse(space["can_prune"] or space["can_dispatch"])

    def test_reserve_uses_the_actual_rule_without_relabeling_measurements(self):
        params = dict(self.args, rows=128)
        old = search(**params)
        new = invoke("rkf_search_hardware", dict(params, reserve=5))
        self.assertTrue(old["policy"]["suggest_reuse"])
        self.assertFalse(new["policy"]["suggest_reuse"])
        self.assertEqual(new["policy"]["certificate"]["nonpositive_from"], 394)
        self.assertEqual(new["policy"]["certificate"]["isolated_zeros"], [48])
        self.assertEqual({r["id"] for r in old["next_probes"]},
                         {r["id"] for r in new["next_probes"]})
        self.assertEqual([grouping(i, reserve=5)["suggest_reuse"] for i in (393,394)],
                         [False,True])

    def test_scope_and_negative_override(self):
        a, b = search(**self.args)["next_probes"][:2]
        ok = dict(y=True, h=True, inputs=True, replay=True)
        obs = [dict(id=k["id"], checks=ok, pairs_ns=[[12, 4], [13, 2]]) for k in (a, b)]
        obs.append(dict(id=b["id"], checks=dict(ok,h=False), pairs_ns=[]))
        r = search(**self.args, observations=obs)
        self.assertEqual(r["measured"][0]["paired_ratio"], "19/4")
        self.assertEqual(r["failed_ids"], [b["id"]])
        for key, value in (("device", "alt"), ("build", "v4"), ("workload","other"),
                           ("rows", 49), ("mode", "eager"), ("boundary", "bridge"), ("cores", 24)):
            r = search(**dict(self.args, **{key:value}), observations=obs)
            self.assertEqual((r["out_of_scope"], r["remaining"]), (3,40))
        with self.assertRaises(ValueError):
            search(**self.args, observations=[dict(obs[0],checks=dict(y=True))])


class Delivery(unittest.TestCase):
    def setUp(self):
        self.service = json.loads(Path(__file__).with_name("example.json").read_bytes())
        self.cases = [dict(id="fast", fixed_ns=[60, 3]), dict(id="slow", fixed_ns=[10, 40])]

    def test_paired_scope(self):
        before = copy.deepcopy(self.service)
        r = invoke("rkf_forecast_variants", dict(service=self.service, operator="attention",
                                                  scenarios=self.cases))
        self.assertEqual(r["equal_output_range"], ["15/44", "130/21"])
        self.assertTrue(r["potential_reversal"])
        self.assertFalse(r["faster_in_all_declared_cases"])
        self.assertEqual(before,self.service)
        self.service.pop("contract")
        self.assertIsNone(forecast(self.service, "attention",self.cases)["equal_output_range"])
        with self.assertRaises(ValueError):
            forecast(self.service, "attention",self.cases*2)

    def test_route_contradiction(self):
        s = self.cases[0]
        s["route"] = dict(reference_bits=[2, 0], candidate_bits=[1, 1], reference_ids=[0],
                          candidate_ids=[1], owners=[0, 1], source=0)
        cheap, expensive = [forecast(self.service,"attention",[s],
                             dict(operator="sum",per_peer_ns=x)) for x in (0, 100)]
        self.assertIsNone(expensive["equal_output_range"])
        self.assertEqual(expensive["scenarios"][0]["numerics"], "unknown")
        self.assertLess(Fraction(expensive["speedup_range"][0]), Fraction(cheap["speedup_range"][0]))
        with self.assertRaises(ValueError):
            forecast(self.service, "attention", [s])
        with self.assertRaises(ValueError):
            forecast(self.service, "attention", [dict(s, route={})],
                     dict(operator="sum", per_peer_ns=1))

    def test_rematch(self):
        from .rematch import paired
        q = invoke("rkf_replay_evidence", dict(study="rematch_1214"))
        graph = q["graph"]
        self.assertEqual(q["schedule"]["nonpositive_from"], 394)
        self.assertEqual(q["development_failures"],
                         {"a/random": 5, "a/edge": 5, "a/weight": 3, "b/edge": 5})
        self.assertEqual(q["excluded"], {"interrupted": 16, "cross16": [5]})
        self.assertEqual(graph["separate_control"]["faster"], 128)
        self.assertEqual(graph["separate_assisted"]["faster"], 128)
        paired_result = graph["assisted_over_control"]
        self.assertEqual((paired_result["chips"], paired_result["points"]), (15, 120))
        self.assertEqual(paired_result["faster"], 120)
        self.assertEqual(paired_result["median_x"], 1.177867)
        self.assertEqual(q["eager"]["assisted_over_control"]["faster"], 120)
        self.assertEqual(graph["retry_other_host"]["faster"], 128)
        self.assertEqual(graph["replication"]["faster"], 128)
        self.assertEqual(q["eager"]["replication"]["faster"], 126)
        self.assertEqual(graph["supplementary"]["faster"], 8)
        self.assertFalse(q["measured_service"] or q["universal_equivalence"] or q["can_dispatch"])
        self.assertEqual(q["prior_absolute_residual_ns"], 277980)
        ab = [r["control_vs_assisted"] for r in q["consumer_runs"]]
        self.assertEqual([r["residual_ns"] for r in ab], [-315360, -223040])
        self.assertEqual([r["exceeds_previous_absolute_residual"] for r in ab], [True, False])
        self.assertEqual([r["direction_reversed"] for r in ab], [True, False])
        self.assertFalse(q["proven_error_bound"])
        self.assertEqual(q["forward"]["changed_sets"], [1, 4, 8, 10, 24, 26])
        for block in ([], [[[1, 2]]], [[[1, 0], [2, 3]]]):
            with self.assertRaises(ValueError):
                paired(block, 0, 1, 2)

    def test_archive(self):
        q = invoke("rkf_replay_evidence", dict(study="flash_1214"))
        self.assertEqual(q, replay())
        self.assertEqual(q["route"]["destinations"], [[0,3,9,10],[0,3,8,9,10]])
        self.assertEqual(q["policy_misses"], [47,86,256,336,345,385,512])
        self.assertEqual(q["lost_rounding"]["changed_sets"], [1,4,8,10,24,26])
        self.assertTrue(q["calibration"]["control_vs_assisted"]["direction_reversed"])
        self.assertEqual(q["calibration"]["control_vs_assisted"]["residual_ns"], 277980)
        self.assertFalse(transfer([[10,8,100,98]])["direction_reversed"])
        self.assertEqual(q["ablation"]["vector_tail_wins"], 32)
        self.assertFalse(q["can_dispatch"] or q["authorizes_speed_claim"])
