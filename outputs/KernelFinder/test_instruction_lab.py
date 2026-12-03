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


if __name__ == "__main__":
    unittest.main()
