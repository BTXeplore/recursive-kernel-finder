"""Check the production periodic dispatch against RKF's full ranked grid search."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from . import combinatorial_solver as solver
from .periodic_dispatch_benchmark import decision
from .pipeline_certificates import ATLAS_LAYER


PROJECTION = next(op for op in ATLAS_LAYER if op.name == "Attn_Q_Proj")
BF16 = ("bf16",)


class PeriodicDispatchTest(unittest.TestCase):
    def compare(self, op, target="nvidia_sm89", inputs_a=BF16, inputs_b=BF16,
                buffers=solver.DEFAULT_BUFFERS, expected_pairs=1):
        args = (op, target, inputs_a, inputs_b, buffers)
        result = solver.solve_contraction_tiling(*args)
        grid = solver.solve_contraction_tiling(*args, use_periodic_dispatch=False)
        self.assertEqual(result["stats"]["periodic_dtype_pairs"], expected_pairs)
        self.assertEqual(grid["stats"]["periodic_dtype_pairs"], 0)
        if expected_pairs == 0:
            self.assertEqual(result, grid)
        else:
            self.assertEqual(decision(result), decision(grid))
            self.assertLess(result["stats"]["evaluated_tiles"], grid["stats"]["evaluated_tiles"])
        return result

    def test_sharp_threshold_reversal_and_tie(self):
        fixtures = [
            (97, 97, 64, 75_678_720), (144, 48, 128, 123_863_040),
            (145, 96, 64, 128_025_600), (1024, 64, 96, 802_160_640),
            (1025, 96, 64, 812_467_200), (1152, 64, 96, 902_430_720),
        ]
        for m, tm, tn, traffic in fixtures:
            with self.subTest(m=m):
                result = self.compare(replace(PROJECTION, m=m), expected_pairs=int(m >= 145))
                best = result["frontier"][0]
                self.assertEqual(best["tile"], {"tm": tm, "tn": tn, "tk": 64, "bufs": 1})
                self.assertEqual(best["traffic_bytes"], traffic)

    def test_row_grid_and_all_residue_classes(self):
        # The row grid includes M up to 512, so it changes on each small query.
        for m in (*range(145, 512 + 192), 1_000_000, 10**22 + 1):
            with self.subTest(m=m):
                self.compare(replace(PROJECTION, m=m))

    def test_mixed_formats_full_frontier_and_native_default(self):
        op = replace(PROJECTION, hessian_a=77, hessian_b=1)
        self.compare(op, inputs_a=None, inputs_b=None)
        self.compare(op, inputs_a=("bf16", "fp32"), inputs_b=("fp8_e4m3", "bf16"))
        self.compare(op, inputs_a=("fp32",), expected_pairs=0)
        self.compare(op, inputs_b=("fp8_e4m3",), expected_pairs=0)

    def test_outside_the_model_falls_back(self):
        for changed in ({"m": 143}, {"n": 3839}, {"k": 3841}, {"bits_c": 16}):
            with self.subTest(changed=changed):
                self.compare(replace(PROJECTION, **changed), expected_pairs=0)
        for target in ("ascend_910c", "tenstorrent_blackhole"):
            with self.subTest(target=target):
                self.compare(PROJECTION, target=target, expected_pairs=0)
        sm89 = solver.get_target("nvidia_sm89")
        for changed in ({"onchip_fast_bytes": 49_153}, {"onchip_fast_bytes": 49_151},
                        {"onchip_fast_bytes": 44_000}, {"tile_align": 32}):
            with self.subTest(changed=changed), patch.object(
                solver, "get_target", return_value=replace(sm89, **changed)
            ):
                self.compare(PROJECTION, expected_pairs=0)
        for changed in ({"scale_group": 32}, {"bits": 8}):
            bf16 = replace(solver.DTYPES["bf16"], **changed)
            with self.subTest(changed=changed), patch.dict(solver.DTYPES, {"bf16": bf16}):
                self.compare(PROJECTION, expected_pairs=0)

    def test_nondefault_buffers(self):
        self.compare(PROJECTION, buffers=(1,))
        self.compare(PROJECTION, buffers=(3, 1))
        for buffers in ((2,), (), (0, 1)):
            with self.subTest(buffers=buffers):
                self.compare(PROJECTION, buffers=buffers, expected_pairs=0)

    def test_changed_candidate_grids_fall_back(self):
        rows, cols, depths = solver.contraction_grid(PROJECTION)
        changed_grids = [
            ([x for x in rows if x != 64], cols, depths),
            (rows, sorted([*cols, 72]), depths),
            (rows, cols, [32, *depths]),
        ]
        for grid in changed_grids:
            with self.subTest(grid=grid), patch.object(solver, "contraction_grid", return_value=grid):
                self.compare(PROJECTION, expected_pairs=0)
        # The enlarged grid actually changes the winner, even at M >= 145.
        op = replace(PROJECTION, m=160)
        rows, cols, depths = solver.contraction_grid(op)
        grid = (sorted([*rows, 80]), sorted([*cols, 80]), depths)
        with patch.object(solver, "contraction_grid", return_value=grid):
            result = self.compare(op, expected_pairs=0)
        self.assertEqual(result["frontier"][0]["tile"], {"tm": 80, "tn": 80, "tk": 64, "bufs": 1})


if __name__ == "__main__":
    unittest.main()
