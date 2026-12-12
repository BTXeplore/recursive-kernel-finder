"""Unit tests for DeepInfer megakernel integration (Lean-mirrored schedules,
heterogeneous warpgroup register budgets, Ascend 950DT memory verifier,
lazy shifted cross-sublayer graph rewriting, and three-regime search/pruning).
"""
from pathlib import Path
import unittest

from instruction_lab.deepinfer_megakernel import (
    DEEPINFER_SM100_MEGA_MHC_ROLES,
    SublayerNode,
    deepgemm_max_live_pool_blocks,
    deepgemm_warmup_waves,
    rewrite_lazy_shifted_mhc_graph,
    search_hetero_register_allocations,
    search_megakernel_plans,
    simulate_persistent_l1_l2,
    solve_megamoe_ring_schedule,
    tight_max_live_pool_blocks,
    tight_warmup_waves,
    verify_ascend950_megakernel_memory,
    verify_hetero_register_plan,
)
from instruction_lab.targets import ASCEND_950DT, NVIDIA_SM100, dsm_profile, get_target


class DeepInferMegakernelTests(unittest.TestCase):
    def test_sm100_and_ascend950dt_targets_registered(self):
        self.assertEqual(get_target("nvidia_sm100"), NVIDIA_SM100)
        self.assertEqual(get_target("ascend_950dt"), ASCEND_950DT)
        p_sm100 = dsm_profile(NVIDIA_SM100)
        p_950 = dsm_profile(ASCEND_950DT)
        self.assertIn("fp4_e2m1", p_sm100["mat_native_dtypes"])
        self.assertIn("tmem", p_sm100["memory_spaces"])
        self.assertTrue(p_950["is_software_scratchpad"])
        self.assertEqual(p_950["memory_spaces"]["aic_l1"], 512 * 1024)
        self.assertEqual(p_950["memory_spaces"]["ub"], 256 * 1024)

    def test_tight_warmup_and_ring_buffer_exhaustive_sweep(self):
        # Exhaustively verify Lean theorems across both B1 <= B2 and B1 > B2 regimes
        for m_blocks in (1, 4, 16, 64):
            for clusters in (4, 16, 64):
                for b1 in (4, 12, 16, 24):
                    for b2 in (8, 16, 20):
                        w_dg = deepgemm_warmup_waves(m_blocks, clusters, b1, b2)
                        w_tight = tight_warmup_waves(m_blocks, clusters, b1, b2)
                        self.assertLessEqual(w_tight, w_dg)

                        ring_tight = tight_max_live_pool_blocks(m_blocks, clusters, b1, b2, warmup_waves=w_tight)
                        sim = simulate_persistent_l1_l2(m_blocks, clusters, b1, b2, w_tight, ring_tight)
                        self.assertTrue(sim["deadlock_free"], f"deadlock on M={m_blocks},C={clusters},B1={b1},B2={b2}")
                        self.assertTrue(
                            sim["generation_parity_safe"],
                            f"parity collision on M={m_blocks},C={clusters},B1={b1},B2={b2}",
                        )
                        self.assertLessEqual(sim["exact_peak_live_blocks"], ring_tight)

    def test_deepseek_v41_flash_moe_saves_50pct_warmup_and_ring_memory(self):
        # DeepSeek-V4.1-Flash MoE geometry: H=5120 (B2=20), I=1536 (B1=12), 128-SM SM100 (64 2-CTA clusters)
        rep = solve_megamoe_ring_schedule(
            num_total_m_blocks=64,
            num_sms=128,
            hidden=5120,
            intermediate_hidden=1536,
            block_n=128,
            ctas_per_cluster=2,
            block_m=64,
            elem_bytes=1,
        )
        self.assertEqual(rep["deepgemm_heuristic"]["warmup_waves"], 2)
        self.assertEqual(rep["rkf_lean_tight"]["warmup_waves"], 1)
        self.assertEqual(rep["rkf_lean_tight"]["warmup_waves_saved"], 1)
        self.assertTrue(rep["rkf_lean_tight"]["deadlock_free"])
        self.assertTrue(rep["rkf_lean_tight"]["generation_parity_safe"])
        self.assertGreater(rep["rkf_lean_tight"]["ring_blocks_saved_exact"], 0)
        self.assertGreater(rep["rkf_lean_tight"]["ring_bytes_saved_exact"], 0)

    def test_simulator_detects_intentional_deadlock_and_parity_collision(self):
        # B1=24 > B2=16, M=32, C=16: warmup=0 MUST deadlock!
        bad_deadlock = simulate_persistent_l1_l2(32, 16, 24, 16, warmup_waves=0, ring_blocks=32)
        self.assertFalse(bad_deadlock["deadlock_free"])
        self.assertTrue(len(bad_deadlock["deadlock_witnesses"]) >= 1)

        # Valid warmup, but undersized ring buffer=1 MUST fail generation-parity safety!
        w_ok = tight_warmup_waves(32, 16, 12, 20)
        bad_ring = simulate_persistent_l1_l2(32, 16, 12, 20, warmup_waves=w_ok, ring_blocks=1)
        self.assertTrue(bad_ring["deadlock_free"])
        self.assertFalse(bad_ring["generation_parity_safe"])
        self.assertTrue(len(bad_ring["collision_witnesses"]) >= 1)

    def test_hetero_warpgroup_register_reconfiguration_sm100_vs_sm89(self):
        # Verify exact DeepInfer SM100 Mega-MHC profile: [32, 136, 136, 40, 40, 96] -> 61,440 <= 64,512
        sm100_res = search_hetero_register_allocations(DEEPINFER_SM100_MEGA_MHC_ROLES, target_name="nvidia_sm100")
        self.assertTrue(sm100_res["reconfig_supported"])
        self.assertTrue(sm100_res["feasible"])
        self.assertEqual(sm100_res["recommended_action"], "emit_hetero_megakernel")
        plan = sm100_res["plan"]
        self.assertTrue(plan["legal"])
        self.assertEqual(plan["total_regs"], 61440)
        self.assertFalse(plan["uniform_legal"])  # 136 * 768 = 104,448 > 64,512!
        self.assertEqual(plan["uniform_would_need_regs"], 104448)

        # On SM89 (no hw warpgroup reg reconfig), RKF refuses monolithic hetero kernel and recommends split!
        sm89_res = search_hetero_register_allocations(DEEPINFER_SM100_MEGA_MHC_ROLES, target_name="nvidia_sm89")
        self.assertFalse(sm89_res["reconfig_supported"])
        self.assertFalse(sm89_res["feasible"])
        self.assertEqual(sm89_res["recommended_action"], "split_into_separate_kernels_no_hw_reg_reconfig")

        # Unaligned or overflowing manual allocation is rejected
        bad = verify_hetero_register_plan([("huge", 6, 136, 128)], sm_reg_budget=64512, entry_regs_per_thread=80)
        self.assertFalse(bad["legal"])

    def test_ascend_950dt_mix_memory_and_flag_auditor(self):
        # Legal dual-bank isolated layout (Post <= 256 KiB Bank 0, NewResidual + 2 FN stages in Bank 1)
        ok = verify_ascend950_megakernel_memory(
            l1_post_bytes=200 * 1024,
            l1_new_residual_bytes=64 * 1024,
            l1_fn_stage_bytes=64 * 1024,
            l1_fn_stages=2,
            l0a_bytes=64 * 1024,
            l0b_bytes=64 * 1024,
            l0c_bytes=256 * 1024,
            ub_used_bytes=224 * 1024,
            intra_block_flags=14,
            buffer_ids=28,
        )
        self.assertTrue(ok["legal"])
        self.assertTrue(ok["dual_bank_isolated"])
        self.assertEqual(ok["max_fn_stages_by_capacity"], 3)

        # Exceeding 16 intra-block flags or L1 capacity MUST fail
        bad = verify_ascend950_megakernel_memory(
            l1_post_bytes=200 * 1024,
            l1_new_residual_bytes=128 * 1024,
            l1_fn_stage_bytes=96 * 1024,
            l1_fn_stages=2,
            l0a_bytes=64 * 1024,
            l0b_bytes=64 * 1024,
            l0c_bytes=256 * 1024,
            ub_used_bytes=272 * 1024,
            intra_block_flags=17,
            buffer_ids=33,
        )
        self.assertFalse(bad["legal"])
        self.assertGreaterEqual(len(bad["violations"]), 4)

    def test_lazy_shifted_mhc_graph_rewriter_and_engram_hook_guard(self):
        # 4 layers = 8 sublayers; Layer 1 Attn has an Engram trunk intervention hook; FFNs feed Mega-MoE SymBuffer
        sublayers = [
            SublayerNode(0, "attn", has_engram_hook=False, consumer_has_sym_buffer=False),
            SublayerNode(0, "ffn", has_engram_hook=False, consumer_has_sym_buffer=True),
            SublayerNode(1, "attn", has_engram_hook=True, consumer_has_sym_buffer=False),
            SublayerNode(1, "ffn", has_engram_hook=False, consumer_has_sym_buffer=True),
            SublayerNode(2, "attn", has_engram_hook=False, consumer_has_sym_buffer=False),
            SublayerNode(2, "ffn", has_engram_hook=False, consumer_has_sym_buffer=True),
            SublayerNode(3, "attn", has_engram_hook=False, consumer_has_sym_buffer=False),
            SublayerNode(3, "ffn", has_engram_hook=False, consumer_has_sym_buffer=True),
        ]
        rep = rewrite_lazy_shifted_mhc_graph(sublayers, num_tokens=256, hidden_size=5120, hc_mult=4)
        self.assertTrue(rep["shape_eligible"])
        self.assertEqual(rep["fused_boundaries"], 6)
        self.assertEqual(rep["hook_blocked_boundaries"], 1)
        self.assertEqual(rep["decisions"][0]["mode"], "first_layer_expand_then_pre")
        self.assertEqual(rep["decisions"][2]["mode"], "split_engram_hook_barrier")
        self.assertEqual(rep["decisions"][1]["mode"], "mega_mhc_sym_buffer_direct")
        self.assertTrue(rep["decisions"][1]["pointer_contract_sym_buffer"])
        self.assertGreater(rep["total_hbm_bytes_saved"], 0)
        self.assertGreater(rep["kernel_launch_reduction_pct"], 60.0)

        # Unaligned hidden_size (e.g. 3840 % 1024 != 0) must not fuse into mega_mhc
        unaligned = rewrite_lazy_shifted_mhc_graph(sublayers[:3], num_tokens=64, hidden_size=3840, hc_mult=4)
        self.assertFalse(unaligned["shape_eligible"])
        self.assertEqual(unaligned["fused_boundaries"], 0)

    def test_three_regime_search_and_pruning_ablation(self):
        # SM100 without Engram hook: monolithic & kblock_pipelined survive and rank above split
        sm100 = search_megakernel_plans(num_tokens=256, hidden=5120, intermediate_hidden=1536, target_name="nvidia_sm100")
        self.assertGreater(sm100["search_stats"]["total_candidates"], 200)
        self.assertGreater(sm100["search_stats"]["pruned_candidates"], 0)
        self.assertGreater(sm100["search_stats"]["surviving_candidates"], 0)
        self.assertEqual(sm100["top_candidates"][0]["regime"], "monolithic_mega_mhc_moe")
        self.assertTrue(sm100["top_candidates"][0]["use_pdl"])
        self.assertEqual(sm100["epistemic_status"], "analytical_prior_pending_multiseed_on_device_confirmation")

        # SM100 WITH Engram hook: 100% of monolithic_mega_mhc_moe pruned; falls back to kblock_pipelined_megamoe
        sm100_hook = search_megakernel_plans(
            num_tokens=256, hidden=5120, intermediate_hidden=1536, target_name="nvidia_sm100", has_engram_hook=True
        )
        self.assertIn("engram_hook_blocks_monolithic_mega", sm100_hook["search_stats"]["pruned_by_reason"])
        self.assertTrue(all(c["regime"] != "monolithic_mega_mhc_moe" for c in sm100_hook["top_candidates"]))
        self.assertEqual(sm100_hook["top_candidates"][0]["regime"], "kblock_pipelined_megamoe")

        # SM89: prunes SM100/950DT persistent megakernels & PDL, cleanly picks split_kernels
        sm89 = search_megakernel_plans(num_tokens=256, hidden=5120, intermediate_hidden=1536, target_name="nvidia_sm89")
        self.assertTrue(all(c["regime"] == "split_kernels" and not c["use_pdl"] for c in sm89["top_candidates"]))

        # Ascend 950DT: persistent megakernels survive without PDL
        asc950 = search_megakernel_plans(num_tokens=256, hidden=5120, intermediate_hidden=1536, target_name="ascend_950dt")
        self.assertTrue(all(not c["use_pdl"] for c in asc950["top_candidates"]))
        self.assertEqual(asc950["top_candidates"][0]["regime"], "monolithic_mega_mhc_moe")

    def test_lean_certificate_source_exists_without_sorry(self):
        import re

        lean_file = Path(__file__).resolve().parent / "lean" / "MegaKernelDeadlock.lean"
        self.assertTrue(lean_file.is_file())
        text = lean_file.read_text(encoding="utf-8")
        # Strip block and line comments before checking for `sorry` / `axiom`
        no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
        no_comments = re.sub(r"--[^\n]*", "", no_block)
        self.assertNotRegex(no_comments, r"\bsorry\b")
        self.assertNotRegex(no_comments, r"\baxiom\b")
        for thm in (
            "persistent_l1_l2_deadlock_free",
            "tightWarmupWaves_le_deepgemm",
            "deepseek_v41_tight_warmup_saves_50pct",
            "live_pool_blocks_bounded",
            "ring_slot_no_generation_collision",
            "hetero_reconfig_unlocks_infeasible_uniform",
            "kblock_bitmask_hides_l1_tail",
            "engram_hook_blocks_mega_mhc",
            "lazy_shifted_pointer_contract_saves_hbm",
        ):
            self.assertIn(f"theorem {thm}", text)


if __name__ == "__main__":
    unittest.main()
