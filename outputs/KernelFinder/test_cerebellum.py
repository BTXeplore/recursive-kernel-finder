"""Unit tests for the RKF Cerebellum Core/Lab boundary, Witness DB, 4 primitives, and CLI."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cerebellum import (
    MCP_TOOL_MANIFEST,
    architecture_summary,
    audit_e2e,
    calibrate_hw,
    check_contract,
    check_lab_promotion_gate,
    query_witnesses,
    record_witness,
    search_regime,
    verify_registry_files,
)
from cerebellum.cli import main as cerebellum_cli_main


def _make_plan_record(m: int, base_us: float, cand_a_us: float, cand_b_us: float, mode: str = "graph"):
    """Build a valid `plan_selection.select` record with 3 independent seeds."""
    seeds = [1009, 3011, 5011]
    return {
        "execution_mode": mode,
        "shape": {"row": m},
        "block": 128,
        "validation": {"seeds": seeds},
        "stages": {
            "base": {"reads": ["x"], "writes": ["y"]},
            "aiv": {"reads": ["x"], "writes": ["y"]},
            "cube": {"reads": ["x"], "writes": ["y"]},
        },
        "candidates": {
            "base": {
                "segments": [["s0"], ["s1"]],
                "trials": [{"seed": s, "samples_us": [base_us] * 10} for s in seeds],
            },
            "aiv": {
                "segments": [["s0", "s1"]],
                "trials": [{"seed": s, "samples_us": [cand_a_us] * 10} for s in seeds],
            },
            "cube": {
                "segments": [["s0", "s1"]],
                "trials": [{"seed": s, "samples_us": [cand_b_us] * 10} for s in seeds],
            },
        },
    }


class CerebellumTests(unittest.TestCase):
    def test_core_vs_lab_registry_files_exist(self):
        chk = verify_registry_files()
        self.assertTrue(chk["ok"], msg=f"Missing registered files: {chk}")
        self.assertGreaterEqual(chk["core_count"], 8)
        self.assertGreaterEqual(chk["lab_count"], 5)
        summary = architecture_summary()
        self.assertIn("promotion_law", summary)

    def test_lab_promotion_gate_enforces_completeness_and_ablation(self):
        # Pass: order-only ML prioritizer with real-silicon 35% compile pruning
        good = check_lab_promotion_gate({
            "module": "instruction_lab/surrogate_ranker.py",
            "hardware": "ascend_910c",
            "soundness_preserved": True,
            "completeness_mode": "order_only",
            "independent_seeds": 3,
            "compile_pruned_pct": 35.0,
            "confirmed_speedup_gain_pct": 0.5,
        })
        self.assertTrue(good["promoted"])
        self.assertEqual(good["verdict"], "PROMOTE_TO_CORE")

        # Reject: heuristic lossy pruning breaks completeness law
        lossy = check_lab_promotion_gate({
            "module": "instruction_lab/lossy_pruner.py",
            "hardware": "ascend_910c",
            "soundness_preserved": True,
            "completeness_mode": "heuristic_lossy",
            "independent_seeds": 3,
            "compile_pruned_pct": 60.0,
            "confirmed_speedup_gain_pct": 4.0,
        })
        self.assertFalse(lossy["promoted"])
        self.assertEqual(lossy["verdict"], "KEEP_IN_LAB")
        self.assertTrue(any("completeness_mode" in r for r in lossy["reasons"]))

        # Reject: single seed or synthetic hardware or negligible benefit
        weak = check_lab_promotion_gate({
            "module": "instruction_lab/toy_spectral.py",
            "hardware": "mock",
            "soundness_preserved": True,
            "completeness_mode": "exact",
            "independent_seeds": 1,
            "compile_pruned_pct": 2.0,
            "confirmed_speedup_gain_pct": 0.3,
        })
        self.assertFalse(weak["promoted"])
        self.assertGreaterEqual(len(weak["reasons"]), 3)

    def test_gate_rejects_malformed_or_uncertified_ablation(self):
        good = dict(module="ranker", hardware="RTX 4060", soundness_preserved=True,
                    independent_seeds=2, completeness_mode="order_only", compile_pruned_pct=10)
        self.assertTrue(check_lab_promotion_gate(good)["promoted"])
        for key, value in (("soundness_preserved", "false"), ("soundness_preserved", 1),
                           ("hardware", None), ("module", None), ("independent_seeds", 2.9),
                           ("compile_pruned_pct", float("nan")), ("compile_pruned_pct", 101),
                           ("compile_pruned_pct", 10**350), ("confirmed_speedup_gain_pct", float("inf")),
                           ("independent_seeds", "two"), ("completeness_mode", "pac_certified")):
            with self.subTest(field=key, value=value):
                self.assertFalse(check_lab_promotion_gate({**good, key: value})["promoted"])

    def test_witness_db_catches_910c_ub_cliff_and_records_new_entry(self):
        res = query_witnesses("ascend_910c", fast_mem_bytes=300000, op_tags=["ub", "boundary"])
        self.assertTrue(res["known_target"])
        self.assertGreaterEqual(res["hard_block_count"], 1)
        self.assertEqual(res["hard_blocks"][0]["id"], "ascend_910c_ub_256kib_cliff")

        with tempfile.TemporaryDirectory() as td:
            db_copy = Path(td) / "witnesses.json"
            record_witness({
                "id": "custom_test_cliff",
                "target": "test_chip",
                "kind": "fast_memory_cliff",
                "severity": "hard_cliff",
                "fast_mem_limit_bytes": 16384,
                "summary": "16 KiB test scratchpad ceiling",
            }, db_path=db_copy)
            q = query_witnesses("test_chip", fast_mem_bytes=32768, db_path=db_copy)
            self.assertEqual(q["hard_block_count"], 1)

    def test_check_contract_preserves_residual_and_blocks_violations(self):
        # Valid Plan 2 bit-exact boundary preserving residual `upd`
        good = check_contract({
            "target": "ascend_910c",
            "ssa_graph": {
                "inputs": ["y", "res", "post", "comb", "pre", "w"],
                "outputs": ["upd", "norm"],
                "steps": [
                    {"name": "upd", "uses": ["y", "res", "post", "comb"]},
                    {"name": "cb", "uses": ["upd", "pre"]},
                    {"name": "norm", "uses": ["cb", "w"]},
                ],
                "stages": [
                    (["upd", "cb", "norm"], ["y", "res", "post", "comb", "pre", "w"], ["upd", "norm"]),
                ],
            },
            "closed_seams": ["layer_1_engram", "layer_39_final"],
            "fused_seams": ["layer_0_attn_to_ffn", "layer_2_attn_to_ffn"],
            "precision": {
                "mode": "bit_exact",
                "observed_upd_max_abs": 0.0,
                "observed_out_max_abs": 0.0,
            },
            "fast_mem_bytes": 10240,
            "op_tags": ["boundary", "mhc"],
        })
        self.assertTrue(good["passed"], msg=good)
        self.assertEqual(good["verdict"], "CONTRACT_PASS")

        # Fail-closed: dropped residual consumer + Engram closed seam + UB overflow
        bad = check_contract({
            "target": "ascend_910c",
            "ssa_graph": {
                "inputs": ["y", "res", "post", "comb", "pre", "w"],
                "outputs": ["upd", "norm"],
                "steps": [
                    {"name": "upd", "uses": ["y", "res", "post", "comb"]},
                    {"name": "cb", "uses": ["upd", "pre"]},
                    {"name": "norm", "uses": ["cb", "w"]},
                ],
                "stages": [
                    (["upd", "cb", "norm"], ["y", "res", "post", "comb", "pre", "w"], ["norm"]),
                ],
            },
            "closed_seams": ["layer_1_engram"],
            "fused_seams": ["layer_1_engram"],
            "precision": {"mode": "bit_exact", "observed_upd_max_abs": 1e-4, "observed_out_max_abs": 0.0},
            "fast_mem_bytes": 327680,
            "op_tags": ["ub", "boundary"],
        })
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["verdict"], "CONTRACT_REJECTED_FAIL_CLOSED")
        self.assertGreaterEqual(len(bad["violations"]), 4)

    def test_calibrate_hw_blocks_blackhole_fake_10x12_grid(self):
        # Catch the real Blackhole 10x12 vs 14x10 (empty cols 8,9) topology bug!
        blocked = calibrate_hw(
            "tenstorrent_blackhole",
            observed_probe={"grid_cols": 14, "grid_rows": 10, "empty_cols": [8, 9], "has_l2": False},
            declared_spec={"grid_cols": 10, "grid_rows": 12, "empty_cols": [], "has_l2": True},
        )
        self.assertFalse(blocked["topology_valid"])
        self.assertEqual(blocked["status"], "DRIFT_BLOCKED")
        self.assertEqual(len(blocked["mismatches"]), 4)

        # Calibrated 910C probe matching real Witness DB spec passes cleanly
        ok = calibrate_hw(
            "ascend_910c",
            observed_probe={"aiv_cores_per_die": 48, "fast_mem_bytes": 262144, "hbm_bw_gbs": 1269.3},
        )
        self.assertTrue(ok["topology_valid"])
        self.assertEqual(ok["status"], "CALIBRATED_OK")

    def test_search_regime_coalesces_phase_transition_and_warns_on_eager_decode(self):
        # Mirrors real 910C NPUGraph phase flip: M<=12 Pure-AIV wins, M>=24 Cube-Dot wins
        records = {
            1: _make_plan_record(1, base_us=54.7, cand_a_us=22.7, cand_b_us=34.6, mode="graph"),
            6: _make_plan_record(6, base_us=36.3, cand_a_us=27.5, cand_b_us=33.0, mode="graph"),
            12: _make_plan_record(12, base_us=38.3, cand_a_us=34.8, cand_b_us=37.0, mode="graph"),
            24: _make_plan_record(24, base_us=44.6, cand_a_us=48.0, cand_b_us=33.1, mode="graph"),
            64: _make_plan_record(64, base_us=69.4, cand_a_us=99.0, cand_b_us=44.0, mode="graph"),
        }
        res = search_regime(records, execution_mode="graph")
        self.assertEqual(res["confirmed_wins"], 5)
        self.assertEqual(len(res["warnings"]), 0)
        self.assertEqual(len(res["dispatch_table"]), 2)
        self.assertEqual(res["dispatch_table"][0]["selected"], "aiv")
        self.assertEqual((res["dispatch_table"][0]["m_min"], res["dispatch_table"][0]["m_max"]), (1, 12))
        self.assertEqual(res["dispatch_table"][1]["selected"], "cube")
        self.assertEqual((res["dispatch_table"][1]["m_min"], res["dispatch_table"][1]["m_max"]), (24, 64))

        # Eager-only decode measurement triggers explicit Graph-replay warning
        eager_res = search_regime({24: _make_plan_record(24, 150.0, 120.0, 130.0, mode="eager")}, execution_mode="eager")
        self.assertEqual(len(eager_res["warnings"]), 1)
        self.assertEqual(eager_res["dispatch_table"][0]["selected"],"aiv")
        graph = search_regime({24:_make_plan_record(24,150.,120.,130.,mode="eager")},execution_mode="graph")
        self.assertEqual(graph["dispatch_table"][0]["selected"],"base")
        self.assertFalse(graph["dispatch_table"][0]["all_confirmed"])

    def test_audit_e2e_reproduces_16die_3round_verdicts_and_fail_closed_guards(self):
        self_noise = {"tok0_top5_median": 0.58189, "prefix_chosen_mean": 0.03051}
        arm_a = {
            "formal_jit_delta": 0,
            "peak_hbm_mib": 64797,
            "tiers": {
                "c1": {"tps_rounds": [53.59, 54.73, 53.94], "tpot_med_ms": 18.328, "accept_len": 2.288},
                "c16_4k": {"tps_rounds": [535.14, 554.50, 535.73], "step_rate": 56.74},
                "c16_32k": {"tps_rounds": [278.53, 267.03, 285.60], "step_rate": 45.64},
            },
        }
        arm_d = {
            "formal_jit_delta": 0,
            "peak_hbm_mib": 64891,
            "logits_parity": {
                "tok0_argmax_match_rate": 1.0,
                "tok0_top5_median": 0.47580,
                "prefix_chosen_mean": 0.03077,
            },
            "tiers": {
                "c1": {"tps_rounds": [59.71, 57.24, 55.27], "tpot_med_ms": 17.056, "accept_len": 2.261},
                "c16_4k": {"tps_rounds": [530.96, 557.53, 554.80], "step_rate": 58.07},
                "c16_32k": {"tps_rounds": [280.84, 288.72, 289.13], "step_rate": 46.39},
            },
        }
        res_d = audit_e2e(
            arm_a, arm_d,
            baseline_label="wio1997 2026-11-30 CANN 9.2 G133 16-die (NOT CANN 9.3)",
            self_noise_baseline=self_noise,
        )
        self.assertEqual(res_d["verdict"], "PROMOTED_CONFIRMED", msg=res_d)
        self.assertEqual(res_d["non_overlapping_tier_wins"], 1)
        self.assertAlmostEqual(res_d["tiers"]["c1"]["deconfounded_step_gain_pct"], 8.04, places=1)

        # Arm C: bit-exact kernel with positive deconfounded step gain on all tiers -> BIT_EXACT_SAFE_PR
        arm_c = {
            "formal_jit_delta": 0,
            "peak_hbm_mib": 64754,
            "kernel_bit_exact": True,
            "logits_parity": {
                "tok0_argmax_match_rate": 1.0,
                "tok0_top5_median": 0.53649,
                "prefix_chosen_mean": 0.02542,
            },
            "tiers": {
                "c1": {"tps_rounds": [55.95, 53.57, 59.93], "tpot_med_ms": 17.736, "accept_len": 2.303},
                "c16_4k": {"tps_rounds": [532.61, 585.40, 553.50], "step_rate": 58.57},
                "c16_32k": {"tps_rounds": [271.22, 276.79, 274.06], "step_rate": 46.10},
            },
        }
        res_c = audit_e2e(
            arm_a, arm_c,
            baseline_label="wio1997 2026-11-30 CANN 9.2 G133 16-die (NOT CANN 9.3)",
            self_noise_baseline=self_noise,
        )
        self.assertEqual(res_c["verdict"], "BIT_EXACT_SAFE_PR", msg=res_c)

        # Fail-closed checks: missing baseline_label, JIT leak, or logits drift above self-noise
        bad_arm = dict(arm_d, formal_jit_delta=6, logits_parity={"tok0_argmax_match_rate": 1.0, "prefix_chosen_mean": 0.25})
        res_bad = audit_e2e(arm_a, bad_arm, baseline_label="", self_noise_baseline=self_noise)
        self.assertEqual(res_bad["verdict"], "REJECTED_FAIL_CLOSED")
        self.assertGreaterEqual(len(res_bad["hard_failures"]), 3)

    def test_cli_manifest_architecture_and_witnesses(self):
        self.assertIn("rkf_guide", {t["name"] for t in MCP_TOOL_MANIFEST["tools"]})
        for argv, expected_rc in [
            (["manifest"], 0),
            (["architecture"], 0),
            (["witnesses", "--target", "ascend_910c", "--fast-mem-bytes", "300000"], 2),
        ]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cerebellum_cli_main(argv)
            self.assertEqual(rc, expected_rc)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
