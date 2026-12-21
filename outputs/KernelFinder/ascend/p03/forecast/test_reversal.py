from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from .model import HISTORY, Work, forecast_e2e
from .reversal import FAST, GLOBAL, SLOW, forecast_reversal, freeze_archive, global_history, replay


ROOT = Path(__file__).resolve().parent


def example(name):
    return json.loads((ROOT / ("reversal_" + name + ".json")).read_bytes())


def box(lo=1, hi=1, low_delivery=1, high_delivery=1):
    return dict(saving_us=[str(100000*(1-hi)), str(100000*(1-lo))],
                length_ratio=[1, 1], residual_ratio=[str(low_delivery), str(high_delivery)])


class ReversalTests(unittest.TestCase):
    def setUp(self):
        self.base = vars(Work(63111, 1000, 100000000, 100, 320))

    def test_existing_bounds_and_limits(self):
        samples = [box(Q(4, 5), Q(6, 5), Q(9, 10), Q(11, 10))]
        old = forecast_e2e(self.base, samples)
        new = forecast_reversal(self.base, samples)
        for key in ("tok_s", "step_us", "baseline_tok_s", "gain", "decision", "guaranteed"):
            self.assertEqual(new[key], old[key])
        for key in ("step_alone_sufficient", "can_dispatch", "can_prune", "authorizes_speed_claim"):
            self.assertIs(new[key], False)

    def test_exact_interior_and_endpoints(self):
        # The endpoints lie on the 1/10 grid. Midpoints see every open cell
        # between adjacent endpoints, including the strict diagonal inequalities.
        ranges = list(combinations_with_replacement([Q(k, 10) for k in range(8, 13)], 2))
        for (a, b), (c, d) in product(ranges, repeat=2):
            result = forecast_reversal(self.base, [box(a, b, c, d)])
            observed = set()
            for q in range(int(20*a), int(20*b)+1):
                for u in range(int(20*c), int(20*d)+1):
                    observed.add(FAST if u < q < 20 else SLOW if u > q > 20 else None)
            self.assertEqual(set(result["possible_reversals"]), observed - {None})
            self.assertEqual(result["reversal_in_every_scenario"], None not in observed)
            self.assertEqual(set(result["forced_reversals"]), observed if None not in observed else set())

    def test_opposite_reversals_are_not_crossed(self):
        x = box(Q(9, 10), Q(9, 10), Q(4, 5), Q(4, 5))
        y = box(Q(11, 10), Q(11, 10), Q(6, 5), Q(6, 5))
        result = forecast_reversal(self.base, [x, y])
        self.assertEqual(list(map(Q, result["tok_s"])), [HISTORY*8/9, HISTORY*12/11])
        self.assertEqual(result["possible_reversals"], [FAST, SLOW])
        self.assertEqual(result["forced_reversals"], [])
        self.assertTrue(result["reversal_in_every_scenario"])
        self.assertEqual(result["same_host_direction"], "inconclusive")
        obs = forecast_reversal(self.base, [x, y], candidate=self.base, frozen_sha256=result["frozen_sha256"])
        self.assertTrue(obs["observed"]["in_rate_hull"])
        self.assertFalse(obs["observed"]["in_rate_union"] or obs["observed"]["in_joint_set"])
        self.assertIsNone(obs["observed"]["reversal"])

    def test_exact_thresholds_and_tied_rate(self):
        eps = Q(1, 10**80)
        old = forecast_reversal(self.base, [box()])
        self.assertEqual(old["decision"], "no_scenario_clears")
        self.assertEqual(old["same_host_direction"], "tie")
        tiny = forecast_reversal(self.base, [box(1-eps, 1-eps)])
        self.assertEqual(tiny["decision"], "all_scenarios_clear")
        self.assertEqual(Q(tiny["tok_s"][0]), HISTORY/(1-eps))
        # Faster steps plus exactly proportional delivery loss leave the rate tied.
        trial = dict(self.base, steps=1250)
        paired = [dict(baseline=self.base, candidate=trial)]
        f = forecast_reversal(self.base, history=paired)
        y = forecast_reversal(self.base, history=paired, candidate=trial, frozen_sha256=f["frozen_sha256"])
        self.assertIsNone(y["observed"]["reversal"])
        self.assertTrue(y["observed"]["in_joint_set"])
        self.assertFalse(y["observed"]["same_host"] or y["observed"]["history"])
        self.assertEqual(Q(y["observed"]["min_delivery_ratio_both_exclusive"]), Q(4, 5))

    def test_rate_match_does_not_certify_the_joint_assumption(self):
        f = forecast_reversal(self.base, [box()])
        scored = forecast_reversal(self.base, [box()], candidate=dict(self.base, steps=1250),
                                   frozen_sha256=f["frozen_sha256"])
        self.assertTrue(scored["observed"]["in_rate_union"])
        self.assertFalse(scored["observed"]["in_joint_set"])

    def test_unusable_inputs(self):
        missing = forecast_reversal(self.base)
        self.assertEqual(missing["decision"], "insufficient_evidence")
        self.assertFalse({"tok_s", "frozen_sha256", "same_host_direction"} & set(missing))
        for kwargs in (dict(scenarios=[{"saving_us": [0, 10]}]),
                       dict(scenarios=[dict(box(), saving_us=[0, 100000])]),
                       dict(scenarios=[dict(box(), residual_ratio=[1, "1e999999"])]),
                       dict(scenarios=[dict(box(), length_ratio=[1, 2])]),
                       dict(scenarios=[box()] * 4097), dict(history=[{"baseline": self.base}]),
                       dict(history=[dict(baseline=self.base, candidate=dict(self.base, tokens=1))]),
                       dict(candidate=self.base), dict(frozen_sha256="0"*64),
                       dict(candidate=self.base, frozen_sha256="0"*64)):
            with self.assertRaises(ValueError):
                forecast_reversal(self.base, **kwargs)
        for bad in (False, 0, -1, 2**256, 3.5):
            with self.assertRaises(ValueError):
                forecast_reversal(dict(self.base, drafts=bad))

    def test_digest_binds_history_baseline_and_joint_boxes(self):
        req = example("observed")
        self.assertEqual(forecast_reversal(**example("example"))["frozen_sha256"], req["frozen_sha256"])
        old = req["history"][0]
        scaled = {k: dict(v, elapsed_us=v["elapsed_us"] * 2) for k, v in old.items()}
        # Same historical ratios but different source counters must invalidate the seal.
        for edit in (dict(history=[scaled, *req["history"][1:]]),
                     dict(baseline=dict(req["baseline"], steps=1111)),
                     dict(candidate=dict(req["candidate"], tokens=1)),
                     dict(scenarios=[box()]), dict(frozen_sha256="0"*64)):
            with self.assertRaises(ValueError):
                forecast_reversal(**dict(req, **edit))

    def test_no_outcomes_needed_before_freeze(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for k in ("g1", "g2"):
                p = Path("evidence", k, "summary.json")
                (root/p).parent.mkdir(parents=True)
                shutil.copyfile(GLOBAL/p, root/p)
            reqs = freeze_archive(root)
            self.assertEqual(len(reqs), 4)
            observed = example("observed")
            observed.pop("candidate")
            self.assertEqual(reqs[0], observed)
            for p in ("evidence/t1/summary.json", "evidence/t2/summary.json", "grade.json"):
                (root/p).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(GLOBAL/p, root/p)
            self.assertEqual(freeze_archive(root), reqs)
            (root/"evidence/t1/summary.json").write_text("{}")
            self.assertEqual(freeze_archive(root), reqs)
            with self.assertRaisesRegex(ValueError, "archive drift t1"):
                replay(root)

    def test_global_witness(self):
        data = replay()
        self.assertEqual((data["reversal_count"], data["both_count"]), (4, 1))
        self.assertFalse(data["acceptance_ok"] or data["stable_throughput"])
        self.assertEqual(data["independent_boot_pairs"], 2)
        rows = [r["observed"] for r in data["rounds"].values()]
        self.assertEqual([r["reversal"] for r in rows], [FAST, SLOW, SLOW, SLOW])
        self.assertEqual([r["steps_saved"] for r in rows], [-43, 107, 51, 98])
        self.assertEqual([r["in_rate_hull"] for r in rows], [True, False, True, False])
        self.assertFalse(any(r["in_rate_union"] for r in rows))
        self.assertEqual(data["total"]["net_us_saved"], 10873000)
        self.assertEqual(Q(data["total"]["rate_ratio"]), Q(327293, 316420))
        for r in [*rows, data["total"]]:
            self.assertEqual(Q(r["step_component_us"]) + Q(r["count_component_us"]), r["net_us_saved"])
            self.assertEqual(Q(r["delivery_ratio"]), Q(r["wall_ratio"]) * Q(r["rate_ratio"]))
            self.assertEqual(r["same_host"] and r["history"],
                             Q(r["delivery_ratio"]) > Q(r["min_delivery_ratio_both_exclusive"]))

    def test_historical_scores_require_reachable_counters(self):
        from cerebellum import invoke
        data = replay()
        self.assertEqual(data["history_scores"], dict(
            scope="conditional_historical_scenarios", projected_points=32, round_count=4,
            rate_points_possible=0, joint_points_possible=0, rate_scorable_rounds=0,
            joint_scorable_rounds=0, rate_hits=None, joint_hits=None, rate_hull_hits=2))
        for req, result in zip(freeze_archive(), data["rounds"].values(), strict=True):
            self.assertEqual(result["frozen_sha256"], req["frozen_sha256"])
            grid = result["history_grid"]
            self.assertEqual(len(grid["points"]), 8)
            for p in grid["points"]:
                self.assertEqual(p["joint_blockers"], ["elapsed_us_nonintegral", "steps_nonintegral"])
            obs = result["observed"]
            self.assertIs(obs["in_rate_union"], False)
            self.assertIs(obs["in_joint_set"], False)
            self.assertIsNone(obs["rate_hit_score"])
            self.assertIsNone(obs["joint_hit_score"])
        self.assertEqual(invoke("rkf_forecast_reversal", example("observed")), data["rounds"]["1/r1"])
        self.assertEqual(invoke("rkf_replay_evidence", {"study": "hot32_global_reversal"}), data)

    def test_joint_projection_for_another_workload(self):
        history = global_history()
        base = dict(history[0]["baseline"], elapsed_us=82000000)
        historical = forecast_reversal(base, history=history)
        self.assertEqual(historical["history_pairs"], 4)
        self.assertEqual(history[0]["baseline"], example("example")["baseline"])
        self.assertEqual(history[0]["candidate"], example("observed")["candidate"])
        reference_rates = [Q(49152 * 10**6, base["elapsed_us"])
                           * Q(row["baseline"]["elapsed_us"], row["candidate"]["elapsed_us"])
                           for row in history]
        self.assertEqual(list(map(Q, historical["tok_s"])), [min(reference_rates), max(reference_rates)])
        self.assertTrue(historical["reversal_in_every_scenario"])
        self.assertEqual(historical["possible_reversals"], [FAST, SLOW])
        self.assertEqual(historical["same_host_direction"], "inconclusive")
        # Adding the unchanged baseline is a union, not an additive bonus.
        with_neutral = forecast_reversal(base, [box()], history=history)
        self.assertEqual(with_neutral["scenario_count"], 5)
        self.assertFalse(with_neutral["reversal_in_every_scenario"])
        self.assertEqual(historical["tok_s"], with_neutral["tok_s"])
        self.assertNotEqual(historical["frozen_sha256"], with_neutral["frozen_sha256"])
