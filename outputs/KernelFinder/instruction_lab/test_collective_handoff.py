"""Token layout, guarded selection, rounding witnesses and a two-rank CPU backend replay."""

import importlib.util
import struct
import tempfile
import unittest
from datetime import timedelta
from itertools import product
from pathlib import Path

from .collective_handoff import (
    AffineMixBudget,
    PLANS,
    TokenPartition,
    choose_handoff,
    pad_rows,
)
from .seven_axis import prepare_token_handoff


def gloo_rank(rank, rendezvous):
    import torch
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        for n in (1, 2, 3, 8, 15):
            x = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
            # Each rank contributes (rank+1)*x. Global side information depends on the token.
            side = torch.arange(n, dtype=torch.float32).reshape(n, 1)
            full = 9 * x + side
            indices = torch.arange(n).tensor_split(2)[rank]
            # tensor_split balances remainders; here two ranks coincide with ceiling-sized chunks.
            chunk = (n + 1) // 2
            for layout, candidates in PLANS.items():
                for name in candidates:
                    costs = {p: 2 for p in candidates}
                    costs[name] = 1
                    selected, run = prepare_token_handoff(
                        n,
                        layout,
                        costs,
                        lambda a, b: 3 * a + b,
                        row_invariant=True,
                        equivalent_reduction=True,
                        replica_agreement=True,
                    )
                    assert selected == name
                    local_kernel = name not in (
                        "allreduce_full",
                        "allreduce_full_slice",
                    )
                    sides = pad_rows(side[indices], chunk) if local_kernel else side
                    actual = run((rank + 1) * x, sides)
                    expected = full if layout == "replicated" else full[indices]
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    # Reuse the same compiled executor with fresh partials and new side tensors.
                    actual = run((rank + 1) * x, sides + 7)
                    torch.testing.assert_close(actual, expected + 7, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class TokenHandoffTest(unittest.TestCase):
    def test_ownership_and_padding(self):
        for n, ranks in product(range(1, 48), range(1, 10)):
            rows = list(range(n))
            chunk, rem = divmod(n, ranks)
            chunk += bool(rem)
            padded = rows + [None] * (chunk * ranks - n)
            for rank in range(ranks):
                p = TokenPartition(n, ranks, rank)
                expected = [
                    v
                    for v in padded[rank * chunk : (rank + 1) * chunk]
                    if v is not None
                ]
                self.assertEqual(rows[p.start : p.start + p.valid], expected)
                self.assertEqual(p.chunk, chunk)
            self.assertLess((chunk - 1) * ranks, n)

    def test_numerical_contracts(self):
        costs = {
            "allreduce_full_slice": 3,
            "allreduce_slice_local": 2,
            "scatter_local": 1,
        }
        for local, equal in product((False, True), repeat=2):
            expected = (
                "allreduce_full_slice"
                if not local
                else "scatter_local"
                if equal
                else "allreduce_slice_local"
            )
            self.assertEqual(
                choose_handoff(
                    "owned", costs, row_invariant=local, equivalent_reduction=equal
                ),
                expected,
            )
        tied = dict.fromkeys(PLANS["owned"], 7)
        self.assertEqual(
            choose_handoff(
                "owned", tied, row_invariant=True, equivalent_reduction=True
            ),
            "allreduce_full_slice",
        )
        for costs in (
            {"scatter_local": 1},
            {"allreduce_full": 1},
            {"allreduce_full_slice": 0},
            {"allreduce_full_slice": True},
        ):
            with self.assertRaises(ValueError):
                choose_handoff(
                    "owned", costs, row_invariant=True, equivalent_reduction=True
                )

    def test_repeatability_is_independent_of_equivalence(self):
        same_reduce = {"allreduce_full": 4, "allreduce_slice_local_gather": 2}
        for agreement in (False, True):
            chosen = choose_handoff(
                "replicated", same_reduce, row_invariant=True,
                equivalent_reduction=False, replica_agreement=agreement,
            )
            self.assertEqual(
                chosen, "allreduce_slice_local_gather" if agreement else "allreduce_full"
            )
        costs = {"allreduce_full": 2, "scatter_local_gather": 1}
        self.assertIsNone(
            choose_handoff(
                "replicated",
                costs,
                row_invariant=True,
                equivalent_reduction=False,
                repeatable_plans={"scatter_local_gather"},
            )
        )
        self.assertEqual(
            prepare_token_handoff(
                1,
                "replicated",
                costs,
                None,
                row_invariant=True,
                equivalent_reduction=True,
                repeatable_plans=set(),
            ),
            (None, None),
        )
        self.assertEqual(
            choose_handoff(
                "replicated",
                costs,
                row_invariant=True,
                equivalent_reduction=False,
                repeatable_plans=set(costs),
            ),
            "allreduce_full",
        )

    def test_affine_budget_at_boundary(self):
        costs = {"allreduce_full": 8, "scatter_local_gather": 3}
        for budget in (3, 4):
            profile = AffineMixBudget(2, 1, 1, 1, budget)
            actual = choose_handoff(
                "replicated", costs, row_invariant=True, equivalent_reduction=profile
            )
            worst = max(
                abs(gain * x + a - (gain * y + b))
                for gain, x, y, a, b in product(range(-2, 3), repeat=5)
                if abs(x - y) <= 1 and abs(a) <= 1 and abs(b) <= 1
            )
            self.assertEqual(worst, 4)
            self.assertEqual(
                actual, "scatter_local_gather" if worst <= budget else "allreduce_full"
            )
        with self.assertRaises(ValueError):
            AffineMixBudget(2, -1, 1, 1, 4)

    def test_counterexamples(self):
        # An independent IEEE binary32 -> BF16 RNE conversion on exact small integers.
        def bf(x):
            (word,) = struct.unpack("<I", struct.pack("<f", x))
            word = (word + 0x7FFF + ((word >> 16) & 1)) & 0xFFFF0000
            return struct.unpack("<f", struct.pack("<I", word))[0]

        self.assertEqual((bf(bf(256 + 1) - 256), bf(256 + bf(1 - 256))), (0, 1))
        per_batch = lambda xs: [sum(xs)] * len(xs)
        self.assertNotEqual(per_batch([2, 3]), per_batch([2]) + per_batch([3]))

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "requires torch.distributed"
    )
    def test_backend(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        with tempfile.TemporaryDirectory(prefix="rkf-token-gloo-") as folder:
            path = Path(folder, "store").resolve()
            mp.spawn(gloo_rank, (path.as_uri(),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
