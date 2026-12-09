"""Exact finite-grid and public CLI regressions for operand-level precision search."""
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from instruction_lab import combinatorial_solver
from instruction_lab.combinatorial_solver import (
    DEFAULT_BUFFERS, ContractionOp, TileSpec, contraction_grid, tile_onchip_bytes, tiled_traffic_bytes,
)
from instruction_lab.joint_planner import DTYPES
from instruction_lab.precision_search import build_precision_frontier, fp4_budget_plans, select_precision_plan
from instruction_lab.targets import get_target
from instruction_lab.whole_model_benders import solve_whole_model_80l


FINDER = Path(combinatorial_solver.__file__).resolve().parents[1] / "finder.py"
TARGET = "nvidia_sm89"
FORMATS = ("fp32", "bf16")
OPERATORS = (
    ContractionOp("left-sensitive-B", 17, 31, 8, hessian_a=1, hessian_b=20),
    ContractionOp("right-sensitive-A", 17, 31, 8, hessian_a=20, hessian_b=1),
)


def raw_stage(op, target_name, formats_a, formats_b):
    """Enumerate every tile, without the solver's capacity-strip or Pareto cuts."""
    target = get_target(target_name)
    scores = {}
    for da, db in product(formats_a, formats_b):
        a, b = DTYPES[da], DTYPES[db]
        error = op.hessian_a * a.err_unit + op.hessian_b * b.err_unit
        packing = dict(scale_a=a.scale_group, scale_b=b.scale_group, tile_align=target.tile_align)
        for tm, tn, tk, bufs in product(*contraction_grid(op), DEFAULT_BUFFERS):
            tile = TileSpec(tm, tn, tk, bufs)
            used = tile_onchip_bytes(tm, tn, tk, a.bits, b.bits, op.bits_c, bufs, **packing)
            if used <= target.onchip_fast_bytes:
                cost = tiled_traffic_bytes(op, tile, a.bits, b.bits, **packing)
                scores[da, db, tile] = (cost, error)
    return scores


def brute_chain(stages):
    # Equal score pairs have identical continuations in this independent-stage model.
    scores = {(sum(c for c, _ in chain), sum(e for _, e in chain))
              for chain in product(*(set(table.values()) for table in stages))}
    return sorted((c, e) for c, e in scores if not any(
        (cc, ee) != (c, e) and cc <= c and ee <= e for cc, ee in scores))


def finder(*args):
    with TemporaryDirectory() as tmp:
        completed = subprocess.run(
            [sys.executable, "-B", str(FINDER), "--state", tmp, "precision", *args],
            cwd=tmp, capture_output=True, text=True,
        )
    if completed.returncode:
        raise AssertionError(completed.stderr)
    return json.loads(completed.stdout)


class PrecisionSearchTest(unittest.TestCase):
    def test_fp4_coverage_against_raw_tiles(self):
        formats = ("fp32", "bf16", "fp4_e2m1")
        choices = []
        for op in OPERATORS:
            stage = raw_stage(op, TARGET, formats, formats)
            choices.append({(cost, error, op.k * (op.m * (a == "fp4_e2m1") + op.n * (b == "fp4_e2m1")))
                            for (a, b, _), (cost, error) in stage.items()})
        schedules = {tuple(map(sum, zip(*chain))) for chain in product(*choices)}
        budgets = [-1, 0, 192, 2100, 4032]
        for cap in sorted({0, min(c for c, _, _ in schedules), max(c for c, _, _ in schedules)}):
            rows = fp4_budget_plans(OPERATORS, TARGET, budgets, cap,
                                    allowed_dtypes_a=formats, allowed_dtypes_b=formats)["results"]
            for budget, row in zip(budgets, rows, strict=True):
                answer = min(((-f, c, e) for c, e, f in schedules if c <= cap and e <= budget), default=None)
                if answer is None:
                    self.assertEqual(row["status"], "infeasible")
                else:
                    self.assertEqual((-row["fp4_elements"], row["cost"], row["err"]), answer)
                    self.assertEqual(row["input_elements"], sum(op.k * (op.m + op.n) for op in OPERATORS))

    def test_fp4_cli_keeps_choices_dominated_in_two_dimensions(self):
        strict, relaxed = finder("--target", TARGET, "--error-budget", "558", "4821",
                                 "--maximize-fp4-within-bytes", "8483602432")["results"]
        self.assertEqual(strict["fp4_elements"], 0)
        self.assertEqual((relaxed["fp4_elements"], relaxed["input_elements"], relaxed["cost"], relaxed["err"]),
                         (121896960, 210862080, 7970660352, 4820))

    def test_complete_frontier_matches_exhaustive_grid_and_replays(self):
        stages = [raw_stage(op, TARGET, FORMATS, FORMATS) for op in OPERATORS]
        expected = brute_chain(stages)
        frontier = build_precision_frontier(OPERATORS, TARGET, allowed_dtypes_a=FORMATS, allowed_dtypes_b=FORMATS)
        self.assertEqual([(row["cost"], row["err"]) for row in frontier], expected)
        for row in frontier:
            picks = row["ops"]
            self.assertEqual([p["op"] for p in picks], [op.name for op in OPERATORS])
            scores = [stage[pick["dtype_a"], pick["dtype_b"], TileSpec(**pick["tile"])]
                      for stage, pick in zip(stages, picks, strict=True)]
            self.assertEqual(scores, [(p["traffic_bytes"], p["err"]) for p in picks])
            self.assertEqual(tuple(map(sum, zip(*scores))), (row["cost"], row["err"]))
        for budget in range(max(e for _, e in expected) + 2):
            best = select_precision_plan(frontier, budget)
            cost = min(c for c, e in expected if e <= budget)
            self.assertEqual(best["cost"], cost)
            self.assertLessEqual(best["err"], budget)

        # Same geometry, opposite Hessian profiles. Both input roles must stay independent.
        picks = select_precision_plan(frontier, 4)["ops"]
        self.assertEqual([(p["dtype_a"], p["dtype_b"]) for p in picks], [("bf16", "fp32"), ("fp32", "bf16")])

    def test_asymmetric_format_constraints_and_infeasible_budget_via_cli(self):
        stage = raw_stage(OPERATORS[0], TARGET, ("bf16",), ("fp32",))
        min_cost = min(c for c, _ in stage.values())
        min_error = min(e for _, e in stage.values())
        frontier = build_precision_frontier(
            [OPERATORS[0]], TARGET, allowed_dtypes_a=("bf16",), allowed_dtypes_b=("fp32",),
        )
        self.assertIsNone(select_precision_plan(frontier, min_error - 1))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "operators.json"
            path.write_text(json.dumps([asdict(OPERATORS[0])]), encoding="utf-8")
            report = finder("--target", TARGET, "--ops", str(path), "--dtype-a", "bf16",
                            "--dtype-b", "fp32", "--error-budget", str(min_error), str(min_error - 1))
        best, infeasible = report["results"]
        self.assertEqual((best["error_budget"], best["status"], best["cost"], best["err"]),
                         (min_error, "optimal", min_cost, min_error))
        self.assertEqual([(p["dtype_a"], p["dtype_b"]) for p in best["ops"]], [("bf16", "fp32")])
        self.assertEqual((infeasible["error_budget"], infeasible["status"]), (min_error - 1, "infeasible"))

    def test_empty_format_domain_and_unsupported_device_format(self):
        self.assertEqual(build_precision_frontier(OPERATORS, TARGET, allowed_dtypes_a=()), [])
        self.assertEqual(build_precision_frontier(OPERATORS, TARGET, allowed_dtypes_b=()), [])
        self.assertIsNone(select_precision_plan([], 100))
        with self.assertRaises(ValueError):
            build_precision_frontier(OPERATORS, TARGET, allowed_dtypes_b=("bfp4",))
        frontier = build_precision_frontier(OPERATORS, TARGET, allowed_dtypes_a=FORMATS, allowed_dtypes_b=FORMATS)
        self.assertIsNone(select_precision_plan(frontier, -1))

    def test_default_atlas_keeps_non_scalarizable_precision_winner(self):
        result, = finder("--target", TARGET, "--error-budget", "478")["results"]
        self.assertEqual((result["status"], result["cost"], result["err"]), ("optimal", 7772536832, 478))
        self.assertEqual(len(result["ops"]), 8)
        for pick in result["ops"][5:7]:
            self.assertEqual((pick["dtype_a"], pick["dtype_b"]), ("fp8_e4m3", "bf16"))

    def test_whole_model_returns_replayable_precision_runs(self):
        from instruction_lab.pipeline_certificates import ATLAS_LAYER

        result = solve_whole_model_80l(TARGET, num_layers=6)
        indices = []
        cost = error = 0
        for run in result["precision_runs"]:
            scale = run["sensitivity_multiplier"]
            tier = result["frontier_by_mult"][str(scale)]
            self.assertEqual(len(tier), 277)
            row = tier[run["frontier_index"]]
            for op, choice in zip(ATLAS_LAYER, run["ops"], strict=True):
                self.assertEqual(choice["op"], op.name)
                self.assertEqual(choice["err"], scale * (op.hessian_a * DTYPES[choice["dtype_a"]].err_unit
                                                         + op.hessian_b * DTYPES[choice["dtype_b"]].err_unit))
            self.assertEqual(row["cost"], sum(op["traffic_bytes"] for op in run["ops"]))
            self.assertEqual(row["err"], sum(op["err"] for op in run["ops"]))
            cost += run["layers"] * row["cost"]
            error += run["layers"] * row["err"]
            indices.extend([run["frontier_index"]] * run["layers"])
        self.assertEqual(indices, result["chosen_indices"])
        self.assertEqual((cost, error), (result["primal_cost_bytes"], result["primal_err"]))
        self.assertEqual(result["proved_optimal"], cost == result["dual_lower_bound_bytes"])


if __name__ == "__main__":
    unittest.main()
