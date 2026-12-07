"""Untuned exports, rejection witnesses and the distributed decision rule."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from .prefix_graph import bind_readers, discover, export_readers, inspect_file


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class PrefixTests(unittest.TestCase):
    def test_graph_ownership_and_saved_export(self):
        import torch

        rows, sizes, ranks = (13, 9, 15), (5, 18, 3, 9), (1, 2, 0, 1)
        for shared in (False, True):
            exported = export_readers(rows, sizes, shared_sort=shared)
            d, r = bind_readers(exported, ranks, (0, 0, 0))
            self.assertEqual(r.rows, rows)
            self.assertEqual(tuple((x.k, x.rank) for x in d.readers), tuple(zip(sizes, ranks)))
            with tempfile.TemporaryDirectory() as path:
                path = Path(path) / "retrieval.pt2"
                torch.export.save(exported, path)
                self.assertEqual(inspect_file(path)["regions"][0]["rows"], rows)

    def test_independent_form_and_distinct_score_identities(self):
        import torch

        class Retrieval(torch.nn.Module):
            def forward(self, left, right):
                a = torch.cat((left, right))
                b = torch.cat((right, left))
                ia = torch.sort(a, dim=0, stable=True, descending=True).indices
                ib = torch.argsort(b, stable=True, descending=True)
                x, y = ia.narrow(0, 0, 2), ia[:5]
                return a[x], a[y], ib[:3], ib[:1]

        x = torch.arange(7, dtype=torch.float32)
        ep = torch.export.export(Retrieval(), (x, x.clone()))
        regions, rejected = discover(ep)
        self.assertFalse(rejected)
        self.assertEqual([tuple(p.k for p in r.readers) for r in regions], [(2, 5), (3, 1)])
        self.assertEqual(regions[0].shards, regions[1].shards[::-1])

    def test_completed_row_dots_retain_the_shared_query_boundary(self):
        import torch

        ep = export_readers((37, 21), (3, 5), shared_sort=True, features=8)
        region, = discover(ep)[0]
        self.assertEqual((region.row_inputs, region.shared_query), (("shards_0", "shards_1"), "query"))
        self.assertNotEqual(region.row_inputs, region.shards)

        class PartialDots(torch.nn.Module):
            def forward(self, a, b, q):
                first = (a @ q) + (b @ q)
                scores = torch.cat((first, b @ q))
                order = scores.argsort(descending=True, stable=True)
                return order[:2], order[:4]

        matrix, q = torch.ones(6, 8), torch.ones(8)
        partial = torch.export.export(PartialDots(), (matrix, matrix.clone(), q))
        self.assertEqual(discover(partial)[0], ())

    def test_reject_partial_scores_ties_full_observer_and_non_prefixes(self):
        import torch

        class Unsafe(torch.nn.Module):
            def __init__(self, mode):
                super().__init__()
                self.mode = mode

            def forward(self, a, b, c):
                scores = torch.cat((a + b if self.mode == "partial" else a, c))
                if self.mode == "topk":
                    return scores.topk(1).indices, scores.topk(2).indices
                if self.mode == "mutation":
                    a.add_(1)
                order = torch.argsort(scores, stable=True, descending=self.mode != "ascending")
                first = order[1:2] if self.mode == "offset" else order[:1]
                return (first, order[:2], scores) if self.mode == "live" else (first, order[:2])

        a, b = torch.tensor([6., 0., 5.]), torch.tensor([0., 6., 5.])
        self.assertEqual((a + b).argmax().item(), 2)
        self.assertEqual({a.argmax().item(), b.argmax().item()}, {0, 1})
        for mode in ("partial", "topk", "ascending", "live", "offset", "mutation"):
            with self.subTest(mode=mode):
                graph = torch.export.export(Unsafe(mode), (a.clone(), b.clone(), a.clone()))
                self.assertEqual(discover(graph)[0], ())

    def test_packed_order_and_paired_tail_gate(self):
        import torch
        from .distributed_prefix import check_scores, order_keys
        from .prefix_bench import compare

        for invalid in ([1.5], [64], [False]):
            with self.assertRaises(ValueError):
                check_scores(invalid)
        size = (2**24) // 127
        ids = torch.tensor([size - 1, 0, 3, 2], dtype=torch.float32)
        scores = torch.tensor([-63, 63, 62, 62], dtype=torch.float32)
        keys = order_keys(scores, ids, size)
        self.assertEqual(keys.tolist(), [(s + 63) * size + size - 1 - i
                                         for s, i in zip(scores.int().tolist(), ids.int().tolist())])
        self.assertEqual(keys.argsort(descending=True).tolist(), [1, 3, 2, 0])
        good = [{"dense_shared": [80, 100], "rkf_tree": [90, 75]}] * 15
        self.assertTrue(compare(good, "dense_shared")["passes"])
        self.assertFalse(compare(good[:2], "dense_shared")["passes"])
        bad_tail = [*good[:-1], {"dense_shared": [80, 100], "rkf_tree": [70, 200]}]
        self.assertFalse(compare(bad_tail, "dense_shared")["passes"])
