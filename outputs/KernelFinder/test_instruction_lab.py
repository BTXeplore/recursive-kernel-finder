"""Unit tests for Bellman-DP planning, multi-warp PTX codegen, SASS parsing, and Ascend planning."""
import json
from pathlib import Path
import unittest

from instruction_lab.evidence import sass_metrics
from instruction_lab.planner import buffer_shapes, pareto_plan_dp, plan, plan_auto, stage_catalog
from instruction_lab.ptx import emit_module
from instruction_lab.reference import evaluate, make_inputs
from instruction_lab.targets import ASCEND_910C, NVIDIA_SM89, emit_ascend_handoff_plan, stage_resource_profile


HERE = Path(__file__).resolve().parent
GEMMA = json.loads((HERE / "norm_formula.json").read_text(encoding="utf-8"))
MOE_PRE = json.loads((HERE / "instruction_lab" / "moe_norm_gate_formula.json").read_text(encoding="utf-8"))
ARCHIVED_VEC_SASS = (HERE / "instruction_lab" / "window-handoff-evidence"
                     / "vector-724x128" / "vector4-io" / "kernel.sass.txt")


class InstructionLabTests(unittest.TestCase):
    def test_bellman_dp_matches_exhaustive_optima_per_depth(self):
        for recipe in (GEMMA, MOE_PRE):
            sizes = {"row": 16, "feature": 128}
            report, _, all_plans = plan(recipe, sizes, max_plans=256)
            stages_map, metrics = stage_catalog(recipe, report)
            by_name = {s.name: iv for iv, s in stages_map.items()}
            exhaustive_best = {}
            for key, chain in all_plans.items():
                io = sum(metrics[by_name[s.name]]["logical_io_elements"] for s in chain)
                k = len(chain)
                if k not in exhaustive_best or io < exhaustive_best[k]:
                    exhaustive_best[k] = io

            _, _, dp_plans, dp_costs = pareto_plan_dp(recipe, sizes, max_plans=32, top_k_per_depth=2)
            dp_best = {}
            for key, info in dp_costs.items():
                k = info["kernels"]
                io = info["logical_io_elements"]
                if k not in dp_best or io < dp_best[k]:
                    dp_best[k] = io

            self.assertEqual(dp_best, exhaustive_best)
            # Fully split baseline must always be retained when feasible.
            n = len(report["steps"])
            self.assertTrue(any(info["kernels"] == n for info in dp_costs.values()))

    def test_bellman_dp_scales_past_exponential_limit(self):
        # 18 live equations -> 2^17 = 131,072 partitions (exceeds exhaustive budget).
        eqs = [["v0", "rsqrt(mean(x * x, 'feature') + 1e-6)"], ["v1", "x * v0"]]
        for i in range(2, 18):
            prev = f"v{i - 1}"
            if i % 5 == 0:
                eqs.append([f"v{i}", f"rsqrt(mean({prev} * {prev}, 'feature') + 1e-6)"])
            elif i % 5 == 1:
                eqs.append([f"v{i}", f"v{i - 2} * {prev}"])
            else:
                eqs.append([f"v{i}", f"{prev} + skip"])
        big_recipe = {
            "axes": {"row": 1, "feature": 256},
            "inputs": {"x": ["row", "feature"], "skip": ["row", "feature"]},
            "equations": eqs,
            "outputs": ["v7", "v17"],
        }
        report, stages, plans, costs, mode = plan_auto(big_recipe, {"row": 8, "feature": 256}, max_plans=24)
        self.assertEqual(mode, "bellman_dp")
        self.assertLessEqual(len(plans), 24)
        self.assertGreaterEqual(len(plans), 18)
        self.assertTrue(any(c["kernels"] == 1 for c in costs.values()))
        self.assertTrue(any(c["kernels"] == 18 for c in costs.values()))
        self.assertGreater(len(stages), 0)

    def test_reference_numpy_and_pure_python_agree(self):
        for recipe in (GEMMA, MOE_PRE):
            sizes = {"row": 4, "feature": 32}
            report, _, _ = plan(recipe, sizes, max_plans=256)
            shapes = buffer_shapes(recipe, report)
            host = make_inputs(recipe, sizes, seed=1009)
            fast = evaluate(recipe, sizes, shapes, host, pure_python=False)
            slow = evaluate(recipe, sizes, shapes, host, pure_python=True)
            self.assertEqual(set(fast), set(slow))
            for name in fast:
                self.assertEqual(len(fast[name]), len(slow[name]))
                for a, b in zip(fast[name], slow[name]):
                    self.assertAlmostEqual(a, b, places=11)

    def test_multiwarp_vector_fma_ptx_emission(self):
        # Real Gemma (3840) and DeepSeek (5120) widths on block=256 with vector_io + FMA.
        for width, expect_tail in ((3840, True), (4096, False), (5120, False)):
            sizes = {"row": 16, "feature": width}
            report, stages, _ = plan(MOE_PRE, sizes, max_plans=256)
            shapes = buffer_shapes(MOE_PRE, report)
            fused = next(st for st in stages if len(st.equations) == 8)
            elem_only = next(st for st in stages if st.equations == ("g", "m", "y"))
            ptx = emit_module(MOE_PRE, report, shapes, [fused, elem_only], "sm_89",
                              vector_io=True, block=256, use_fma=True)
            self.assertIn(".reqntid 256, 1, 1", ptx)
            self.assertIn("ld.global.v4.f32", ptx)
            self.assertIn("st.global.v4.f32", ptx)
            self.assertIn("fma.rn.f32", ptx)
            self.assertIn("ex2.approx.f32", ptx)
            self.assertIn("tanh.approx.f32", ptx)
            self.assertIn("bar.sync 0;", ptx)
            # Elementwise-only stage must not declare or reference shared memory.
            elem_section = ptx.split(f".visible .entry {elem_only.name}")[1]
            self.assertNotIn("smem", elem_section)
            if expect_tail:
                self.assertIn("selp.f32", ptx)
            else:
                self.assertNotIn("selp.f32", ptx)

    def test_non_multiple_of_32_scalar_ptx(self):
        sizes = {"row": 5, "feature": 67}
        report, stages, _ = plan(GEMMA, sizes, max_plans=32)
        shapes = buffer_shapes(GEMMA, report)
        fused = next(st for st in stages if len(st.equations) == 5)
        ptx = emit_module(GEMMA, report, shapes, [fused], "sm_89", vector_io=False, block=64, use_fma=True)
        self.assertIn(".reqntid 64, 1, 1", ptx)
        self.assertIn("selp.f32", ptx)
        self.assertIn("fma.rn.f32", ptx)

    def test_detailed_sass_metrics_parser(self):
        if not ARCHIVED_VEC_SASS.is_file():
            self.skipTest("archived vector SASS not present")
        metrics = sass_metrics(ARCHIVED_VEC_SASS.read_text(encoding="utf-8"))
        self.assertIn("stage_0_5", metrics)
        m = metrics["stage_0_5"]
        self.assertEqual(m["registers"], 26)
        self.assertEqual(m["frame_size_bytes"], 0)
        self.assertEqual(m["static_ldg_128"], 4)
        self.assertEqual(m["static_stg_128"], 2)
        self.assertEqual(m["static_ldg_total"], 4)
        self.assertEqual(m["static_stg_total"], 2)
        self.assertEqual(m["static_local_spill_ops"], 0)

    def test_ascend_910c_planning_export(self):
        sizes = {"row": 724, "feature": 3840}
        report, _, plans = plan(GEMMA, sizes, max_plans=32)
        shapes = buffer_shapes(GEMMA, report)
        split_key = "stage_0_3/stage_3_5"
        asc = emit_ascend_handoff_plan(GEMMA, report, plans[split_key], shapes, ASCEND_910C)
        self.assertEqual(asc["execution_status"], "planning_only_no_ascend_npu")
        self.assertEqual(asc["target"]["name"], "ascend_910c")
        self.assertEqual(len(asc["handoffs"]), 1)
        self.assertEqual(asc["handoffs"][0]["crossing_tensors"], ["r"])
        self.assertEqual(asc["handoffs"][0]["slots"], 2)
        steps_by_name = {s["name"]: s for s in report["steps"]}
        nv_prof = stage_resource_profile(plans[split_key][0], steps_by_name, shapes, sizes, NVIDIA_SM89)
        self.assertGreater(nv_prof["logical_io_bytes"], 0)

    def test_dashboard_builder_generates_offline_html(self):
        from tempfile import TemporaryDirectory
        from instruction_lab.build_dashboard import build, collect_data

        data = collect_data()
        self.assertIn("generated_at", data)
        self.assertIn("FP4E2M1.lean", data["lean"])
        with TemporaryDirectory(prefix="dash-test-") as tmp:
            out_file = Path(tmp) / "dashboard.html"
            path, size = build(out_file)
            self.assertTrue(path.is_file())
            self.assertGreater(size, 10000)
            html = path.read_text(encoding="utf-8")
            self.assertIn("Recursive Kernel Finder", html)
            self.assertIn("E2M1 FP4", html)
            self.assertIn("搜索复盘", html)

    def test_search_keeps_p95_gate_for_fast_median(self):
        from instruction_lab.search_loop import paired, qualifies

        baseline = [10.0] * 31
        self.assertTrue(qualifies(paired(baseline, [9.0] * 31)))
        self.assertFalse(qualifies(paired(baseline, [9.0] * 28 + [11.0] * 3)))
        with self.assertRaises(ValueError):
            paired(baseline, [9.0] * 30)

    def test_tenstorrent_blackhole_target_spec(self):
        from instruction_lab.targets import TENSTORRENT_BLACKHOLE, get_target

        spec = get_target("tenstorrent_blackhole")
        self.assertEqual(spec, TENSTORRENT_BLACKHOLE)
        self.assertEqual(spec.onchip_fast_bytes, 1536 * 1024)
        sizes = {"row": 724, "feature": 3840}
        report, _, plans = plan(GEMMA, sizes, max_plans=32)
        shapes = buffer_shapes(GEMMA, report)
        steps_by_name = {s["name"]: s for s in report["steps"]}
        prof = stage_resource_profile(plans["stage_0_5"][0], steps_by_name, shapes, sizes, TENSTORRENT_BLACKHOLE)
        self.assertTrue(prof["fits_onchip_single_row"])
        self.assertGreaterEqual(prof["recommended_tile_rows"], 16)

    def test_disassembly_witness_compression_pareto_and_cache_reuse(self):
        from tempfile import TemporaryDirectory
        from instruction_lab.witness_feedback import WitnessFeedbackStore

        sched_dir = Path(__file__).resolve().parent / "instruction_lab" / "evidence-3840-gemma" / "schedules"
        if not (sched_dir / "scalar_b128" / "kernels.sass.txt").is_file():
            self.skipTest("archived 3840 Gemma schedule SASS corpus not present")

        store = WitnessFeedbackStore("nvidia_sm89")
        for tag, cta in (("scalar_b128", 128), ("vec4_b128", 128), ("vec4_fma_b128", 128),
                         ("scalar_b256", 256), ("vec4_b256", 256), ("vec4_fma_b256", 256)):
            store.ingest_sass_file(sched_dir / tag / "kernels.sass.txt", schedule_tag=tag, cta_threads=cta)
        pareto = store.compute_stage_pareto_pruning()
        self.assertGreater(store.compression_ratio(), 20.0)
        self.assertGreaterEqual(len(pareto), 4)

        with TemporaryDirectory(prefix="witness-test-") as tmp:
            cache_file = store.save(Path(tmp) / "cache.json")
            reloaded = WitnessFeedbackStore.load(cache_file)
            rec, cert = reloaded.lookup("stage_0_5", "scalar_b128", 128)
            self.assertIsNotNone(rec)
            self.assertIsNotNone(cert)
            self.assertEqual(cert["kind"], "pareto_dominated")
            self.assertEqual(reloaded.stats["cache_hits"], 1)

            lean_file = reloaded.emit_lean_certificates(Path(tmp) / "Certs.lean", namespace="TestCerts")
            lean_text = lean_file.read_text(encoding="utf-8")
            self.assertIn("dominates_composeSeq_right", lean_text)
            self.assertIn("loopRepeat_legal", lean_text)

    def test_witness_feedback_prunes_spill_stage_in_bellman_dp(self):
        from instruction_lab.witness_feedback import DisasmWitness, WitnessFeedbackStore, loop_repeat, witness_legal

        sizes = {"row": 64, "feature": 256}
        store = WitnessFeedbackStore("nvidia_sm89", recipe=GEMMA, sizes=sizes,
                                     schedules=[("spilling_test", 256)])
        # The only permitted schedule for this problem spills.
        bad = DisasmWitness(
            regs_per_thread=160, cta_threads=256, fast_bytes=0, frame_bytes=64,
            spill_ops=12, static_ldg=48, static_stg=24, static_vec128=0,
            static_bar=3, total_insns=600,
        )
        good_a = DisasmWitness(
            regs_per_thread=40, cta_threads=256, fast_bytes=1024, frame_bytes=0,
            spill_ops=0, static_ldg=12, static_stg=4, static_vec128=16,
            static_bar=2, total_insns=140,
        )
        store.ingest_witness("stage_0_5", "spilling_test", bad)
        store.ingest_witness("stage_0_4", "vec4_fma_b256", good_a)
        self.assertTrue(store.is_stage_all_pruned("stage_0_5"))
        self.assertTrue(witness_legal(store.hw, loop_repeat(4, good_a)))

        cal = store.calibrate_loop_round([
            {"witness": good_a, "measured_us": 120.0, "logical_io_elements": 100000},
            {"witness": bad, "measured_us": 240.0, "logical_io_elements": 100000},
        ])
        self.assertEqual(cal["rounds"], 1)
        self.assertGreater(cal["reg_pressure_weight"], 0.0)

        _, _, plans, _, mode = plan_auto(GEMMA, sizes, max_plans=16, witness_store=store)
        self.assertEqual(mode, "bellman_dp")
        self.assertNotIn("stage_0_5", plans)
        self.assertIn("stage_0_4/stage_4_5", plans)

    def test_joint_quantization_fusion_phase_transition_and_pareto(self):
        from tempfile import TemporaryDirectory
        from instruction_lab.joint_planner import (
            emit_joint_lean_certificates,
            estimate_hessian_sensitivity,
            joint_lagrangian_sweep,
            joint_pareto_dp,
        )

        sizes = {"row": 724, "feature": 3840}
        hess = estimate_hessian_sensitivity(GEMMA, sizes, num_samples=4, seed=1009)
        # Auto Hessian must naturally identify `r` (rsqrt scale) as more sensitive than `t`.
        self.assertGreater(hess["r"], hess["t"])

        rep_sm89 = joint_pareto_dp(GEMMA, sizes, target_name="nvidia_sm89", hessian_map=hess, tile_rows=2)
        self.assertGreater(rep_sm89["stats"]["phase_transition_unlocks"], 0)
        self.assertGreater(rep_sm89["stats"]["pareto_pruned_states"], 0)
        frontier = rep_sm89["frontier"]
        self.assertGreaterEqual(len(frontier), 2)
        # Strict 2D Pareto ordering: hw_cost ascending, err strictly descending.
        for a, b in zip(frontier, frontier[1:]):
            self.assertLessEqual(a["hw_cost"], b["hw_cost"])
            self.assertLess(b["err"], a["err"])

        # Lagrangian sweep winners must always be members of the 2D Pareto frontier.
        frontier_ids = {p["plan_id"] for p in frontier}
        sweep = joint_lagrangian_sweep(rep_sm89, lambdas=(0, 64, 1024, 65536))
        for pick in sweep:
            self.assertIn(pick["plan_id"], frontier_ids)
        self.assertLessEqual(sweep[0]["hw_cost"], sweep[-1]["hw_cost"])
        self.assertGreaterEqual(sweep[0]["err"], sweep[-1]["err"])

        # Tenstorrent Blackhole native BFP4 must unlock 1-kernel fusion at 64 tile rows.
        rep_tt = joint_pareto_dp(GEMMA, sizes, target_name="tenstorrent_blackhole", hessian_map=hess, tile_rows=64)
        self.assertEqual(rep_tt["frontier"][0]["plan_id"], "stage_0_5:bfp4")
        self.assertEqual(rep_tt["frontier"][0]["kernels"], 1)

        with TemporaryDirectory(prefix="joint-lean-") as tmp:
            lean_out = emit_joint_lean_certificates(rep_sm89, Path(tmp) / "JointTest.lean", namespace="JointTest")
            text = lean_out.read_text(encoding="utf-8")
            self.assertIn("paretoDom_add_right", text)
            self.assertIn("lagrangian_respects_paretoDom", text)

    def test_integer_dual_bounds_and_display_rounding(self):
        from instruction_lab.combinatorial_solver import lagrangian_dual_certificate

        base = 2**53 + 3
        blocks = [[{"cost": base, "err": 3}, {"cost": base + 2, "err": 0}]]
        dual = lagrangian_dual_certificate(blocks, error_budget=1, primal_cost=base + 2)
        self.assertEqual((dual["lambda_numerator"], dual["lambda_denominator"]), (2, 3))
        self.assertEqual(dual["dual_lower_bound"], base + 2)
        self.assertTrue(dual["zero_gap_global_optimum"])

        blocks = [[{"cost": base, "err": 0}, {"cost": base + 1, "err": 0}]]
        dual = lagrangian_dual_certificate(blocks, error_budget=0, primal_cost=base + 1)
        self.assertEqual(dual["dual_lower_bound"], base)
        self.assertEqual(dual["certified_duality_gap_pct"], 0.0)
        self.assertFalse(dual["zero_gap_global_optimum"])

        empty_cost = lagrangian_dual_certificate([[{"cost": 0, "err": 0}]], 0, primal_cost=0)
        self.assertTrue(empty_cost["zero_gap_global_optimum"])

    def test_suffix_pruning_and_dual_match_exhaustive_small_pipelines(self):
        from fractions import Fraction
        from itertools import combinations, product
        from random import Random
        from instruction_lab.combinatorial_solver import branch_and_bound_pipeline, lagrangian_dual_certificate

        rng = Random(3011)
        for _ in range(40):
            blocks = [[{"cost": rng.randrange(30), "err": rng.randrange(8)}
                       for _ in range(rng.randint(1, 4))] for _ in range(rng.randint(1, 4))]
            budget = rng.randrange(17)
            feasible = [sum(o["cost"] for o in plan) for plan in product(*blocks)
                        if sum(o["err"] for o in plan) <= budget]
            bnb = branch_and_bound_pipeline(blocks, budget)
            dual = lagrangian_dual_certificate(blocks, budget)
            if not feasible:
                self.assertEqual(bnb["status"], "infeasible")
                self.assertEqual(dual["dual_status"], "unbounded_infeasible")
                continue
            self.assertTrue(bnb["proved_optimal"])
            self.assertEqual(bnb["optimal_cost"], min(feasible))
            self.assertLessEqual(bnb["optimal_err"], budget)

            # A finite dual maximum is attained at zero or at a per-block line intersection.
            multipliers = {Fraction(0)}
            for block in blocks:
                for a, b in combinations(block, 2):
                    if a["err"] != b["err"]:
                        lam = Fraction(b["cost"] - a["cost"], a["err"] - b["err"])
                        if lam >= 0:
                            multipliers.add(lam)

            def value(lam):
                return sum(min(o["cost"] + lam * o["err"] for o in block) for block in blocks) - lam * budget

            best = max(map(value, multipliers))
            self.assertEqual(dual["dual_status"], "maximized")
            self.assertEqual(value(Fraction(dual["lambda_numerator"], dual["lambda_denominator"])), best)
            self.assertEqual(dual["dual_lower_bound"], -(-best.numerator // best.denominator))
            self.assertLessEqual(dual["dual_lower_bound"], min(feasible))
            capped = lagrangian_dual_certificate(blocks, budget, steps=0)
            self.assertLessEqual(capped["dual_lower_bound"], min(feasible))

    def test_certificate_requires_proved_optimum_and_normal_ptx_constants(self):
        from instruction_lab.combinatorial_solver import branch_and_bound_pipeline, lagrangian_dual_certificate
        from instruction_lab.pipeline_certificates import render_case
        from instruction_lab.ptx import immediate

        blocks = [[{"cost": c, "err": e} for c, e in ((0, 5), (3, 2), (6, 0))] for _ in range(6)]
        capped = branch_and_bound_pipeline(blocks, error_budget=12, max_expansions=0)
        self.assertFalse(capped["proved_optimal"])
        dual = lagrangian_dual_certificate(blocks, 12, primal_cost=capped["optimal_cost"])
        with self.assertRaisesRegex(ValueError, "did not prove optimality"):
            render_case("nvidia_sm89", [], capped, dual)
        infeasible = branch_and_bound_pipeline(blocks, error_budget=-1)
        with self.assertRaisesRegex(ValueError, "did not prove optimality"):
            render_case("nvidia_sm89", [], infeasible, {"dual_status": "unbounded_infeasible"})

        self.assertEqual(immediate(1.0), "0f3f800000")
        self.assertEqual(immediate(0.0), "0f00000000")
        for value in (1e-50, -1e-40, 10**400, 1e39):
            with self.assertRaises(ValueError):
                immediate(value)

    def test_contraction_tiling_branch_and_bound_and_lagrangian_duality(self):
        import itertools
        import torch
        from instruction_lab.combinatorial_solver import (
            ContractionOp,
            branch_and_bound_pipeline,
            emit_g42_stage2_triton_kernel,
            g42_stage2_tiled_reference,
            lagrangian_dual_certificate,
            solve_contraction_tiling,
        )

        # 1. Contraction tiling & Hong-Kung lower bound admissibility on Ascend 910C & Blackhole.
        g42 = ContractionOp("g42_mhc", m=4096, n=24, k=20480, hessian_a=12, hessian_b=30)
        res_asc = solve_contraction_tiling(g42, "ascend_910c")
        res_tt = solve_contraction_tiling(g42, "tenstorrent_blackhole")
        for res in (res_asc, res_tt):
            self.assertGreater(len(res["frontier"]), 0)
            for item in res["all_feasible"]:
                self.assertLessEqual(item["onchip_bytes"], item["cap_bytes"])
                self.assertLessEqual(item["cold_lb_bytes"], item["capacity_lb_bytes"])
                self.assertLessEqual(item["capacity_lb_bytes"], item["traffic_bytes"])

        # 2. Exact A* Branch-and-Bound matches exhaustive brute-force global optimum AND obeys weak duality.
        blocks = [
            [{"cost": 100, "err": 50}, {"cost": 140, "err": 20}, {"cost": 220, "err": 5}],
            [{"cost": 80,  "err": 40}, {"cost": 120, "err": 15}, {"cost": 190, "err": 2}],
            [{"cost": 90,  "err": 60}, {"cost": 130, "err": 25}, {"cost": 200, "err": 4}],
            [{"cost": 70,  "err": 30}, {"cost": 110, "err": 10}, {"cost": 170, "err": 1}],
        ]
        budget = 65
        brute_best = min(
            (sum(o["cost"] for o in combo), sum(o["err"] for o in combo))
            for combo in itertools.product(*blocks)
            if sum(o["err"] for o in combo) <= budget
        )
        bnb = branch_and_bound_pipeline(blocks, error_budget=budget)
        self.assertTrue(bnb["proved_optimal"])
        self.assertEqual(bnb["optimal_cost"], brute_best[0])
        self.assertLessEqual(bnb["optimal_err"], budget)

        dual = lagrangian_dual_certificate(blocks, error_budget=budget, primal_cost=bnb["optimal_cost"])
        self.assertLessEqual(dual["dual_lower_bound"], bnb["optimal_cost"])
        self.assertGreaterEqual(dual["certified_duality_gap_pct"], 0.0)

        # 3. G42 Stage-2 zero-materialization K-tiled numerical parity vs exact FP64 + Triton kernel emission.
        rng = torch.Generator(device="cpu").manual_seed(1009)
        x = torch.randn((8, 20480), generator=rng).bfloat16()
        x[0].fill_(0)
        w = (torch.randn((24, 20480), generator=rng, dtype=torch.float32) * 0.02).contiguous()
        y_s2 = g42_stage2_tiled_reference(x, w, eps=1e-20, tm=4, tk=512)
        x64 = x.double()
        y_ref = (x64 @ w.double().T) * torch.rsqrt(x64.square().mean(dim=1, keepdim=True) + 1e-20)
        self.assertLess(float((y_s2.double() - y_ref).abs().max()), 2e-5)

        src = emit_g42_stage2_triton_kernel(block_m=32, block_k=512)
        self.assertIn("g42_stage2_fused_rms_proj_kernel", src)
        self.assertIn("tl.dot", src)

    def test_block_float_shared_exponent_and_tile32_calibration(self):
        from instruction_lab.combinatorial_solver import (
            ContractionOp,
            matrix_bytes,
            solve_contraction_tiling,
            tile_onchip_bytes,
        )
        from instruction_lab.joint_planner import packed_bytes

        # Tenstorrent BFP4/BFP8 32x32 tile sizes (+64 B shared exponents) & OCP MXFP4 (+32 B E8M0 scales).
        self.assertEqual(packed_bytes(32 * 32, "bfp4"), 576)
        self.assertEqual(packed_bytes(32 * 32, "bfp8"), 1088)
        self.assertEqual(packed_bytes(32 * 32, "fp4_e2m1"), 544)
        self.assertEqual(matrix_bytes(32, 32, 4, scale_group=16, tile_align=32), 576)
        self.assertEqual(matrix_bytes(32, 32, 8, scale_group=16, tile_align=32), 1088)
        # G42 N=24 pads up to 32 columns on Tenstorrent 32x32 tile architecture.
        self.assertEqual(
            matrix_bytes(24, 32, 8, scale_group=16, tile_align=32),
            matrix_bytes(32, 32, 8, scale_group=16, tile_align=32),
        )

        # Calibrated Blackhole L1 boundary: BFP8xBFP8@(512,512,512) overflows 1.5 MiB by 32 KiB; BFP4xBFP8 still fits.
        bfp8_512 = tile_onchip_bytes(512, 512, 512, 8, 8, 32, bufs=1, scale_a=16, scale_b=16, tile_align=32)
        bfp4_bfp8_512 = tile_onchip_bytes(512, 512, 512, 4, 8, 32, bufs=1, scale_a=16, scale_b=16, tile_align=32)
        self.assertEqual(bfp8_512, 1605632)
        self.assertGreater(bfp8_512, 1572864)
        self.assertEqual(bfp4_bfp8_512, 1474560)
        self.assertLessEqual(bfp4_bfp8_512, 1572864)

        # Calibrated SM89 SMEM boundary: MXFP4xFP8@(128,64,128) overflows 48 KiB by 512 B due to E8M0 scales.
        mxfp4_128 = tile_onchip_bytes(128, 64, 128, 4, 8, 32, bufs=1, scale_a=32, scale_b=0, tile_align=1)
        self.assertEqual(mxfp4_128, 49664)
        self.assertGreater(mxfp4_128, 49152)

        # Verify solver rejects tk=512 on Blackhole Attn_Q_Proj BFP8xBFP8 and selects tk=256.
        q_op = ContractionOp("Attn_Q_Proj", 1024, 3840, 3840, hessian_a=18, hessian_b=24)
        res_q = solve_contraction_tiling(q_op, "tenstorrent_blackhole", ("bfp8",), ("bfp8",))
        self.assertEqual(res_q["frontier"][0]["tile"]["tk"], 256)
        self.assertLessEqual(res_q["frontier"][0]["onchip_bytes"], 1572864)

    def test_v2_egraph_rewrite_and_maxplus_double_buffer_scheduler(self):
        from tempfile import TemporaryDirectory
        from instruction_lab.combinatorial_solver import ContractionOp
        from instruction_lab.egraph_rewriter import (
            Add,
            Inv,
            Mul,
            RSum,
            Var,
            emit_egraph_lean_certificates,
            saturate_and_extract,
            verify_trace,
        )
        from instruction_lab.maxplus_scheduler import overlap2, serial2, solve_maxplus_contraction

        # 1. E-Graph saturation automatically fuses dual K-reductions + hoists invariant scale out.
        start = Add(
            RSum(20480, Mul(Mul(Var(0), Inv(0)), Var(1))),
            RSum(20480, Mul(Mul(Var(0), Inv(0)), Var(2))),
        )
        res = saturate_and_extract(start, max_states=1200, max_depth=8)
        self.assertLess(res["best_cost"], res["start_cost"])
        self.assertGreater(res["cost_reduction_pct"], 40.0)
        self.assertTrue(verify_trace(start, res["trace"], res["best_expr"]))
        self.assertEqual(res["best_expr"].kind, "mul")  # inv_rms hoisted outside rsum!

        with TemporaryDirectory(prefix="egraph-lean-") as tmp:
            cert = emit_egraph_lean_certificates([{"name": "demo", "result": res}], Path(tmp) / "Cert.lean")
            text = cert.read_text(encoding="utf-8")
            self.assertIn("verifyTrace_sound", text)
            self.assertIn("hoistScaleOut", text)

        # 2. Max-Plus algebra identities + real chip double-buffer crossover.
        self.assertEqual(overlap2(16, 100, 90), 1690)
        self.assertEqual(serial2(16, 100, 90), 3040)
        self.assertLess(overlap2(16, 100, 90), serial2(16, 100, 90))

        q_op = ContractionOp("Attn_Q_Proj", 1024, 3840, 3840)
        mp_tt = solve_maxplus_contraction(q_op, "tenstorrent_blackhole", "bfp8", "bfp8")
        self.assertEqual(mp_tt["winner_bufs"], 2)
        self.assertGreater(mp_tt["double_vs_serial_cycle_speedup"], 1.5)
        self.assertLessEqual(mp_tt["winner"]["onchip_bytes"], 1572864)

        g42_op = ContractionOp("G42_MHC_Proj", 4096, 24, 20480)
        mp_sm89 = solve_maxplus_contraction(g42_op, "nvidia_sm89", "bf16", "fp32")
        # On 48 KiB SM89, G42 is so memory-bound that shrinking tm for bufs=2 loses to bufs=1.
        self.assertEqual(mp_sm89["winner_bufs"], 1)

    def test_v3_treewidth_80layer_benders_and_v4_spatial_comm(self):
        from tempfile import TemporaryDirectory
        from instruction_lab.spatial_noc_router import (
            emit_spatial_lean_certificates,
            optimize_multichip_comm,
            optimize_spatial_layout,
        )
        from instruction_lab.whole_model_benders import (
            emit_whole_model_lean_certificates,
            solve_branching_dag_fpt,
            solve_whole_model_80l,
        )

        # 1. Treewidth FPT parallel branch join matches exact brute-force Pareto frontier.
        ba = [{"cost": 100, "err": 40}, {"cost": 150, "err": 15}, {"cost": 160, "err": 20}]
        bb = [{"cost": 80,  "err": 30}, {"cost": 120, "err": 10}, {"cost": 130, "err": 12}]
        fpt = solve_branching_dag_fpt(ba, bb, separator_cost=20, separator_err=2)
        self.assertEqual(fpt["raw_join_pairs"], 9)
        self.assertEqual(fpt["fpt_pruned_pairs"], 4)
        self.assertGreaterEqual(fpt["frontier_size"], 3)
        for a, b in zip(fpt["frontier"], fpt["frontier"][1:]):
            self.assertLessEqual(a["cost"], b["cost"])
            self.assertLess(b["err"], a["err"])

        # 2. 80-layer heterogeneous Benders + Lagrangian Dual achieves <0.1% gap & auto-protects edge layers.
        res80 = solve_whole_model_80l("tenstorrent_blackhole", num_layers=80)
        self.assertEqual(res80["total_contractions"], 640)
        self.assertLessEqual(res80["dual_lower_bound_bytes"], res80["primal_cost_bytes"])
        self.assertLess(res80["certified_duality_gap_pct"], 0.1)
        self.assertLessEqual(res80["primal_err"], res80["error_budget"])
        self.assertTrue(res80["auto_layer_bit_profile"]["edge_layers_auto_protected"])
        self.assertEqual(
            res80["auto_layer_bit_profile"]["layer_0_avg_bits"],
            res80["auto_layer_bit_profile"]["layer_last_avg_bits"],
        )

        with TemporaryDirectory(prefix="v3v4-lean-") as tmp:
            p80 = emit_whole_model_lean_certificates([res80], Path(tmp) / "W80.lean")
            self.assertIn("checkWholeModelDual_sound", p80.read_text(encoding="utf-8"))

            # 3. V4 spatial 2D NoC layout + 32-chip Galaxy AllReduce.
            lay = optimize_spatial_layout(num_cores=16, chip_w=10, chip_h=12, offset_x=1, offset_y=2)
            self.assertEqual(lay["best_layout"]["layout"], "rect_4x4_at_1_2")
            self.assertTrue(lay["best_layout"]["bijection_safe"])
            self.assertGreater(lay["span_reduction_vs_scattered"], 2.5)
            ps = emit_spatial_lean_certificates(lay, Path(tmp) / "Sp.lean")
            self.assertIn("sharded_offset_grid_safe", ps.read_text(encoding="utf-8"))

            comm = optimize_multichip_comm()
            galaxy = next(r for r in comm if r["chips"] == 32)
            self.assertEqual(galaxy["ring_latency_steps"], 62)
            self.assertEqual(galaxy["mesh2d_latency_steps"], 20)
            self.assertGreater(galaxy["hop_reduction"], 3.0)


if __name__ == "__main__":
    unittest.main()
