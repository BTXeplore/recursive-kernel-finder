"""Untuned exports, rejection witnesses and the distributed decision rule."""

import importlib.util
import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import median

from .prefix_graph import bind_readers, discover, export_readers, inspect_file


class ReceiptTest(unittest.TestCase):
    def test_replay_two_studies_from_rank_samples_and_frozen_output_hashes(self):
        evidence = Path(__file__).with_name("evidence")
        receipts = json.loads(gzip.decompress((evidence / "distributed-prefix-gloo8.json.gz").read_bytes()))
        fixture = json.loads((evidence / "offline-20261207/fixture-224351.json").read_bytes())
        frozen = [(x["seed"], x["reader_sha256"]) for x in fixture["inputs"]]
        for study, packet in receipts["studies"].items():
            self.assertEqual(len(packet["runs"]), 2)
            controls = ["dense_shared", "local_shared"]
            if study == "with_root_control":
                controls.append("root_shared")
            for run in packet["runs"]:
                self.assertEqual((run["backend"], run["world_size"], run["status"]), ("gloo", 8, "complete"))
                archived = run["cases"]["archive"]["verified_inputs"]
                self.assertEqual([(x["seed"], x["reader_sha256"]) for x in archived], frozen)
                for case in run["cases"].values():
                    confirmed = True
                    self.assertEqual(len({p["input_seed"] for p in case["phases"]}), 3)
                    for phase in case["phases"]:
                        rounds = phase["rounds_rank_us"]
                        self.assertEqual(len(rounds), 15)
                        for order, row in zip(phase["arm_orders"], rounds, strict=True):
                            self.assertCountEqual(order, [*controls, "rkf_tree"])
                            self.assertEqual(list(row), order)
                            self.assertTrue(all(len(samples) == 8 and all(math.isfinite(t) and t > 0
                                                for t in samples) for samples in row.values()))
                        times = {arm: [max(row[arm]) for row in rounds] for arm in rounds[0]}
                        if phase["phase"] == "screen":
                            best = min([*controls, "rkf_tree"], key=lambda arm: median(times[arm]))
                            self.assertEqual(case["screen_choice"], best)
                            confirmed = best == "rkf_tree"
                            continue
                        for arm in controls:
                            tree, other = times["rkf_tree"], times[arm]
                            gains = [(b - a) / b for a, b in zip(tree, other, strict=True)]
                            stats = phase["vs_control"][arm]
                            self.assertEqual(stats["paired_median_reduction"], median(gains))
                            wins = sum(g > 0 for g in gains)
                            self.assertEqual(stats["wins"], wins)
                            # Nearest-rank p95 of 15 samples is their maximum.
                            passes = median(gains) >= 0.05 and wins >= 12 and max(tree) <= max(other)
                            self.assertEqual(stats["passes"], passes)
                            confirmed &= passes
                    self.assertEqual(case["decision"], "tree_confirmed" if confirmed else "retain_shared_control")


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
