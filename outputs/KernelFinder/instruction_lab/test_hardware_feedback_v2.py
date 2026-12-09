"""Unit tests for Hardware Feedback 2.0:
- Unified Google TPU / Ascend 910B3 / Blackhole / SM89 DSM target specs (24 MiB AD107 L2).
- AlphaChip-inspired multi-op 2D Torus placement, Dual-NoC balance, CB Little's Law backpressure.
- Real offline SASS RAW dependency graph + 24 MiB L2 conservation + paradox-free SafeDominates.
- TpuGraphs-style pairwise ranking generalization (Gemma -> MoE-gate out-of-sample).
- Ascend 910B3 G42 Stage-2 6-landmine refutation gate & Ozaki dual-BF16 FP64 parity (< 2e-5).
"""
from pathlib import Path
import unittest

from .combinatorial_solver import (
    emit_g42_stage2_triton_kernel,
    g42_stage2_dual_bf16_reference,
    select_g42_stage2_910b3_config,
)
from .hardware_feedback_v2 import (
    PairwiseHardwareRanker,
    audit_g42_stage2_for_910b3,
    evaluate_evidence_corpus,
    extract_sass_dependency_graph,
    plan_feature_vector,
    sm89_active_warps,
)
from .spatial_noc_router import (
    SpatialFlowSpec,
    SpatialOpSpec,
    optimize_alphachip_placement,
    optimize_multichip_torus_comm,
    torus_directed_dist_1d,
    torus_dist_1d,
)
from .targets import (
    ASCEND_910B3,
    GOOGLE_TPU_V6E,
    NVIDIA_SM89,
    TENSTORRENT_BLACKHOLE,
    dsm_profile,
    get_target,
)


LAB_DIR = Path(__file__).resolve().parent


class TestHardwareFeedbackV2(unittest.TestCase):
    def test_unified_dsm_targets_and_24mib_l2(self):
        # RTX 4060 Laptop (AD107) physical L2 is 24 MiB.
        self.assertEqual(NVIDIA_SM89.l2_bytes, 24 * 1024 * 1024)
        self.assertEqual(get_target("ascend_910b3"), ASCEND_910B3)
        self.assertEqual(get_target("google_tpu_v6e"), GOOGLE_TPU_V6E)
        self.assertEqual(ASCEND_910B3.onchip_fast_bytes, 192 * 1024)
        self.assertEqual(ASCEND_910B3.effective_fast_bytes, 168 * 1024)
        self.assertNotIn("fp32", ASCEND_910B3.mat_native_dtypes)
        self.assertEqual(GOOGLE_TPU_V6E.onchip_fast_bytes, 32 * 1024 * 1024)
        self.assertEqual(GOOGLE_TPU_V6E.interconnect, "2d_torus_ici")

        tpu_dsm = dsm_profile(GOOGLE_TPU_V6E)
        bh_dsm = dsm_profile(TENSTORRENT_BLACKHOLE)
        self.assertTrue(tpu_dsm["is_software_scratchpad"])
        self.assertTrue(bh_dsm["is_software_scratchpad"])
        self.assertEqual(tpu_dsm["tile_align_3d"], [8, 128, 128])
        self.assertEqual(bh_dsm["usable_fast_bytes"], 1408 * 1024)

    def test_alphachip_torus_placement_dual_noc_and_cb_backpressure(self):
        self.assertEqual(torus_dist_1d(0, 9, 10), 1)
        self.assertEqual(torus_directed_dist_1d(0, 9, 10, reverse=False), 9)
        self.assertEqual(torus_directed_dist_1d(0, 9, 10, reverse=True), 1)

        ops = [
            SpatialOpSpec("rms_in", 8, 128 * 1024, dram_intensive=True),
            SpatialOpSpec("gate_proj", 16, 256 * 1024, dram_intensive=True),
            SpatialOpSpec("up_proj", 16, 256 * 1024, dram_intensive=True),
            SpatialOpSpec("down_proj", 16, 256 * 1024, dram_intensive=True),
        ]
        flows = [
            SpatialFlowSpec("rms_in", "gate_proj", 256 * 1024),
            SpatialFlowSpec("rms_in", "up_proj", 256 * 1024),
            SpatialFlowSpec("gate_proj", "down_proj", 256 * 1024),
            SpatialFlowSpec("up_proj", "down_proj", 256 * 1024),
        ]
        rep = optimize_alphachip_placement(ops, flows, chip_w=10, chip_h=12)
        opt = rep["optimized"]
        self.assertTrue(opt["valid"])
        self.assertFalse(opt["overlap_detected"])
        self.assertFalse(opt["out_of_bounds"])
        self.assertTrue(opt["l1_legal"])
        self.assertGreater(rep["score_reduction_ratio"], 1.5)
        self.assertGreater(opt["noc0_peak_bytes"], 0)
        self.assertGreater(opt["noc1_peak_bytes"], 0)

        torus_rows = optimize_multichip_torus_comm()
        galaxy = next(r for r in torus_rows if r["chips"] == 32)
        tpu64 = next(r for r in torus_rows if r["chips"] == 64)
        self.assertEqual(galaxy["torus2d_bidir_latency_steps"], 12)
        self.assertEqual(tpu64["torus2d_bidir_latency_steps"], 16)
        self.assertGreater(galaxy["torus_vs_ring_speedup"], 3.0)
        self.assertGreater(tpu64["torus_vs_ring_speedup"], 4.0)

    def test_sass_dependency_graph_and_sm89_occupancy(self):
        self.assertEqual(sm89_active_warps(48, 256, 0), 40)
        self.assertEqual(sm89_active_warps(30, 256, 0), 48)
        self.assertEqual(sm89_active_warps(59, 256, 0), 32)

        sass_path = LAB_DIR / "evidence-3840-gemma" / "kernels.sass.txt"
        if not sass_path.is_file():
            self.skipTest("archived Gemma SASS corpus not present")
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
        if not (gemma_dir.is_dir() and moe_dir.is_dir() and small_dir.is_dir()):
            self.skipTest("archived evidence corpora not present")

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
        if not (gemma_dir.is_dir() and moe_dir.is_dir()):
            self.skipTest("archived evidence corpora not present")

        gemma = evaluate_evidence_corpus(gemma_dir)
        moe = evaluate_evidence_corpus(moe_dir)
        train_samples = [(plan_feature_vector(x), x["measured_us"]) for x in gemma["ranked_plans"]]
        test_samples = [(plan_feature_vector(x), x["measured_us"]) for x in moe["ranked_plans"]]

        ranker = PairwiseHardwareRanker()
        fit_info = ranker.fit(train_samples, epochs=120, lr=0.2)
        self.assertGreater(fit_info["pairs"], 50)
        oos_acc = ranker.pairwise_accuracy(test_samples)
        self.assertGreaterEqual(oos_acc, 0.85)

    def test_ascend_910b3_g42_stage2_refutation_gate_and_dual_bf16_parity(self):
        # Legacy broken config must be hard-refuted on 3 fatal 910B3 hazards.
        legacy = audit_g42_stage2_for_910b3(
            block_m=32, block_k=512, outputs=24, output_pad=24,
            mode="cube_fp32_dot", bufs=2, pretransposed_w=False,
            rows=64, has_mask_n=False, nd_format_guard=False,
        )
        self.assertFalse(legacy["legal"])
        fatal_kinds = {r["kind"] for r in legacy["refutations"] if r["fatal"]}
        self.assertEqual(fatal_kinds, {"non_pow2_arange", "cube_fp32_unsupported", "ub_capacity_overflow"})

        # Adaptive 910B3 policy must pass hard legality across small & large T.
        for rows in (16, 64, 256, 1024):
            cfg = select_g42_stage2_910b3_config(rows)
            aud = audit_g42_stage2_for_910b3(
                block_m=cfg["block_m"], block_k=cfg["block_k"],
                outputs=cfg["outputs"], output_pad=cfg["output_pad"],
                mode=cfg["mode"], bufs=cfg["bufs"],
                pretransposed_w=cfg["pretransposed_w"], rows=rows,
                has_mask_n=True, nd_format_guard=cfg["nd_format_guard"],
            )
            self.assertTrue(aud["legal"], f"failed for rows={rows}: {aud}")
            self.assertLessEqual(aud["peak_ub_bytes"], ASCEND_910B3.effective_fast_bytes)

        # Emitted Triton-Ascend source must contain all 910B3 hardening guards & both execution routes.
        src = emit_g42_stage2_triton_kernel(block_m=4, block_k=512, outputs=24)
        for token in (
            "OUTPUT_PAD",
            "mask_n",
            "assert_ascend_nd_format",
            "g42_stage2_aiv_fp32_rms_proj_kernel",
            "g42_stage2_fused_rms_proj_kernel",
            "out_dtype=tl.float32",
        ):
            self.assertIn(token, src)

        # Verify Ozaki dual-BF16 Cube reference satisfies < 2e-5 FP64 parity including edge rows.
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        rng = torch.Generator(device="cpu").manual_seed(3011)
        x = torch.randn((8, 20480), generator=rng).bfloat16()
        x[0].fill_(0)
        x[1].fill_(1e-10)
        w = (torch.randn((24, 20480), generator=rng, dtype=torch.float32) * 0.02).contiguous()
        y_dual = g42_stage2_dual_bf16_reference(x, w, eps=1e-20, tm=4, tk=512)
        x64 = x.double()
        y_ref = (x64 @ w.double().T) * torch.rsqrt(x64.square().mean(dim=1, keepdim=True) + 1e-20)
        max_err = float((y_dual.double() - y_ref).abs().max())
        self.assertLess(max_err, 2e-5)


if __name__ == "__main__":
    unittest.main()
