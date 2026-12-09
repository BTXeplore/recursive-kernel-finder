"""CPU regression tests against three public RTX 4060 Laptop archives."""
from pathlib import Path
import unittest
from unittest.mock import patch

from .hardware_feedback_v2 import (
    PairwiseHardwareRanker,
    evaluate_evidence_corpus,
    extract_sass_dependency_graph,
    plan_feature_vector,
    sm89_active_warps,
)


LAB_DIR = Path(__file__).resolve().parent


class TestHardwareFeedbackV2(unittest.TestCase):
    def test_accuracy_needs_at_least_one_comparable_pair(self):
        ranker = PairwiseHardwareRanker()
        samples = [([0.0] * 7, 100.0), ([1.0] * 7, 100.5)]
        self.assertIsNone(ranker.pairwise_accuracy(samples))
        fit = ranker.fit(samples)
        self.assertEqual(fit["pairs"], 0)
        self.assertIsNone(fit["train_pairwise_acc"])

    def test_missing_sass_cannot_be_scored_using_default_costs(self):
        with patch(__package__ + ".hardware_feedback_v2.extract_sass_dependency_graph", return_value={}):
            with self.assertRaisesRegex(ValueError, "lacks decoded SASS"):
                evaluate_evidence_corpus(LAB_DIR / "evidence-3840-gemma")

    def test_sass_dependency_graph_and_sm89_occupancy(self):
        self.assertEqual(sm89_active_warps(48, 256, 0), 40)
        self.assertEqual(sm89_active_warps(30, 256, 0), 48)
        self.assertEqual(sm89_active_warps(59, 256, 0), 32)

        sass_path = LAB_DIR / "evidence-3840-gemma" / "kernels.sass.txt"
        graphs = extract_sass_dependency_graph(sass_path.read_text(encoding="utf-8", errors="replace"), cta_threads=256)
        self.assertEqual(graphs["stage_0_5"]["registers"], 48)
        self.assertEqual(graphs["stage_0_5"]["sm89_active_warps"], 40)
        self.assertEqual(graphs["stage_0_5"]["static_bar"], 3)
        self.assertGreaterEqual(graphs["stage_0_5"]["max_live_r_at_bar"], 25)

        self.assertEqual(graphs["stage_4_5"]["registers"], 30)
        self.assertEqual(graphs["stage_4_5"]["sm89_active_warps"], 48)
        self.assertEqual(graphs["stage_4_5"]["static_bar"], 0)
        self.assertLess(graphs["stage_4_5"]["phased_cp_weighted"], 80)

    def test_l2_sass_reduction_and_paradox_free_dominance_across_corpora(self):
        gemma_dir = LAB_DIR / "evidence-3840-gemma"
        moe_dir = LAB_DIR / "evidence-3840-moe-gate"
        small_dir = LAB_DIR / "evidence-4060"

        gemma = evaluate_evidence_corpus(gemma_dir)
        self.assertTrue(gemma["top1_match"])
        self.assertEqual(gemma["pred_top1"], "stage_0_4/stage_4_5")
        self.assertEqual(gemma["top3_overlap"], 3)
        self.assertGreaterEqual(gemma["spearman_l2_sass"], 0.94)
        self.assertEqual(gemma["winner_falsely_pruned_by_safe_dominates"], [])
        s05 = next(x for x in gemma["ranked_plans"] if x["plan"] == "stage_0_5")
        self.assertTrue(any(c["kind"] == "l2_dual_output_thrash" for c in s05["refutation_cuts"]))

        moe = evaluate_evidence_corpus(moe_dir)
        self.assertTrue(moe["top1_match"])
        self.assertEqual(moe["pred_top1"], "stage_0_4/stage_4_8")
        self.assertEqual(moe["top3_overlap"], 3)
        self.assertGreaterEqual(moe["spearman_l2_sass"], 0.94)
        self.assertEqual(moe["winner_falsely_pruned_by_safe_dominates"], [])

        small = evaluate_evidence_corpus(small_dir)
        self.assertTrue(small["top1_match"])
        self.assertEqual(small["pred_top1"], "stage_0_5")
        self.assertEqual(small["winner_falsely_pruned_by_safe_dominates"], [])

    def test_tpugraphs_pairwise_ranker_cross_benchmark_generalization(self):
        gemma_dir = LAB_DIR / "evidence-3840-gemma"
        moe_dir = LAB_DIR / "evidence-3840-moe-gate"

        gemma = evaluate_evidence_corpus(gemma_dir)
        moe = evaluate_evidence_corpus(moe_dir)
        train_samples = [(plan_feature_vector(x), x["measured_us"]) for x in gemma["ranked_plans"]]
        test_samples = [(plan_feature_vector(x), x["measured_us"]) for x in moe["ranked_plans"]]

        ranker = PairwiseHardwareRanker()
        fit_info = ranker.fit(train_samples, epochs=120, lr=0.2)
        self.assertGreater(fit_info["pairs"], 50)
        oos_acc = ranker.pairwise_accuracy(test_samples)
        self.assertGreaterEqual(oos_acc, 0.85)

if __name__ == "__main__":
    unittest.main()
