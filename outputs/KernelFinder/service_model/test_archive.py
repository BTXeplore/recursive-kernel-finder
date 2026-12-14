"""Finite-window and old-counter checks, including Gemini's rematch witness."""

import unittest
from fractions import Fraction as Q

from cerebellum import invoke

from .account import compare_time, stratified
from .archive import load
from .calibration import predict
from .occupancy import occupancy


class AccountingTests(unittest.TestCase):
    def test_disconnected_full_windows_and_exact_chunks(self):
        # [0,2) and [8,10) are full. Only these two intervals contribute.
        spans = [(0, 10), (0, 2), (8, 12)]
        emits = [[(2, 1), (6, 8), (10, 1)], [(2, 3)], [(10, 5), (12, 6)]]
        r = occupancy(spans, 2, 12, emits)
        self.assertEqual(r["histogram_ns"], {1: 8, 2: 4})
        self.assertEqual((r["full_ns"], r["full_runs"], r["full_tokens"]), (4, 2, 10))
        self.assertEqual(Q(r["arrivals_per_s"]) * Q(r["mean_sojourn_s"]), Q(16, 12))
        self.assertIsNone(occupancy(spans, 2, 12)["full_tok_s"])
        self.assertIsNone(occupancy(spans, 4, 12, emits)["full_tok_s"])

    def test_nonzero_origin_and_draining(self):
        spans = [(5, 15), (5, 15), (15, 25), (15, 40)]
        emissions = [[(a + t, 20) for t in (2, 4, 6, 8)] + [(b, 20)] for a, b in spans]
        r = occupancy(spans, 2, 40, emissions)
        self.assertEqual((r["full_runs"], r["full_ns"], r["full_tokens"]), (1, 20, 380))
        self.assertEqual(r["histogram_ns"][1], 15)
        for invalid in ([(1, 1)], [(1, 41)], [(-1, 3)], spans * 2):
            with self.assertRaises(ValueError):
                occupancy(invalid, 2, 40)
        with self.assertRaises(ValueError):
            occupancy([(1, 4)], 1, 4, [[(0, 2)]])

    def test_composition_and_strict_simpson(self):
        # Gemini's affine law: same group rates, more low-delivery steps.
        def stats(n):
            groups = {12: (950, 950 * 75000), 2: (n, n * 50000)}
            delivered = 950 * 12 + n * 2
            duration = sum(v for _, v in groups.values())
            return groups, (Q(delivered, 950 + n), Q(duration, 950 + n), Q(delivered, duration))

        a, x = stats(150)
        b, y = stats(250)
        self.assertTrue(all(u > v for u, v in zip(x, y, strict=True)))
        self.assertFalse(stratified(a, b)["strict_reversal"])
        # Within both strata latency drops (3 -> 2, 10 -> 9), pooled mean rises.
        a, b = {1: (9, 27), 2: (1, 10)}, {1: (1, 2), 2: (9, 81)}
        self.assertTrue(stratified(a, b)["strict_reversal"])
        self.assertTrue(stratified(b, a)["strict_reversal"])
        self.assertIsNone(stratified(a, {1: (1, 2)})["strict_reversal"])

    def test_exact_split_including_unmatched_buckets(self):
        r = compare_time((16, 16), (16, 20), {1: (3, 8), 2: (2, 6)}, {1: (2, 9), 3: (1, 7)}, True)
        self.assertEqual(sum(map(Q, r["contributions_ns"].values())), 4)
        self.assertEqual(r["contributions_ns"]["unmatched"], "1")
        self.assertIsNone(r["buckets"]["2"]["cost_ns"])
        with self.assertRaises(ValueError):
            compare_time((16, 3), (16, 20), {1: (3, 8)}, {1: (2, 9)})
        with self.assertRaises(ValueError):
            compare_time((16, 3), (17, 20), {}, {})


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = invoke("rkf_replay_evidence", dict(study="service_0731"))

    def test_historical_counters_are_proxies(self):
        h = self.report["rematch_counter_proxy"]
        self.assertFalse(h["verified_lifetimes"])
        for key, d, w in (("g", 317307, 3345790), ("a", 315679, 3329117), ("b", 319267, 3298867)):
            c = h["counters"][key]
            self.assertEqual((c["elapsed_ns"], c["area_ns"]), (d * 10**6, w * 10**6))
        b = h["ratios"]["b"]
        self.assertTrue(b["faster_per_busy_s_slower_wall"])
        self.assertEqual(Q(b["efficiency_ratio"]) * Q(b["parallelism_ratio"]), Q(b["rate_ratio"]))

    def test_actual_wall_and_coverage(self):
        h = self.report["hot32"]
        self.assertEqual(h["outputs"], "unknown")
        self.assertIsNone(h["client"])
        check = h["timing"]["mean_interval_check"]
        self.assertEqual((check["lower"], check["higher"], check["strict_reversal"]), (16, 5, False))
        p, longest, _ = self.report["post_g2"]
        self.assertEqual(p["client"]["reference"]["full_runs"], 222)
        self.assertTrue(p["client"]["ratios"]["faster_per_busy_s_slower_wall"])
        self.assertIsNone(p["client"]["candidate"]["full_tok_s"])
        self.assertEqual((longest["identical_sequences"], longest["compared_sequences"]), (46, 288))
        for row, expected in ((h, -3339000000), (p, 12364775860), (longest, -7565614090)):
            self.assertEqual(sum(map(Q, row["timing"]["contributions_ns"].values())), expected)
            for key in ("equal_output_model_gain", "operator_times_ns", "communication_overlap_ns"):
                self.assertIsNone(row[key])
        self.assertFalse(self.report["authorizes_speed_claim"])

    def test_rank_window_overstates_full_concurrency(self):
        packed, longest, _ = self.report["post_g2"]
        for clock, missed in (
            (packed["client"]["reference"], 45413130),
            (packed["client"]["candidate"], 35585233760),
            (longest["client"]["candidate"], 49313660),
        ):
            self.assertEqual(clock["underfull_inside_ns"], missed)
            self.assertEqual(clock["rank_window_ns"], missed + clock["full_ns"])

    def test_diagnostic_and_fold_isolation(self):
        r = self.report["queue_prediction"]
        self.assertEqual(len(r["folds"]), 6)
        self.assertFalse(r["independent_hardware_validation"])
        self.assertEqual(r["scores"]["resampled"]["best_policy_hits"], 5)
        self.assertAlmostEqual(r["scores"]["resampled"]["mae_ms"], 1744.796, places=3)
        self.assertAlmostEqual(r["scores"]["policy_mean"]["mae_ms"], 1101.101, places=3)
        hot, q, _ = load()
        self.assertEqual((len(hot), len(q)), (8, 18))
        with self.assertRaisesRegex(ValueError, "contamination"):
            predict(q[:15], int(q[0].key), [64])
