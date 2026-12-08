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
from . import frozen_prefix


class FrozenPolicyTest(unittest.TestCase):
    def test_invalid_lock_cannot_silently_start_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock.json"
            for malformed in (None, {}, [], {"policy": {"schema": "unknown"}}):
                path.write_text(json.dumps(malformed))
                with self.assertRaises(ValueError):
                    frozen_prefix.read_policy(path, "incorrect")

    def test_published_arguana_holdout_replays_the_frozen_decision(self):
        evidence = Path(__file__).parent / "evidence" / "frozen-prefix-arguana"
        lock = json.loads((evidence / "policy.json").read_bytes())
        audit = json.loads((evidence / "audit.json").read_bytes())
        train, test = (json.loads(gzip.decompress((evidence / name).read_bytes()))
                       for name in ("calibration.json.gz", "holdout.json.gz"))
        policy = lock["policy"]
        self.assertEqual(frozen_prefix.fingerprint(policy), audit["policy_sha256"])
        self.assertEqual(lock["sha256"], test["cases"]["scores"]["policy_sha256"])
        self.assertEqual(lock["sha256"], audit["policy_sha256"])
        self.assertEqual(frozen_prefix.fingerprint(train), policy["calibration_sha256"])
        self.assertEqual(test["status"], "complete")
        case = test["cases"]["scores"]
        self.assertEqual(case["target_sha256"], policy["target_sha256"])
        self.assertEqual(case["dataset_sha256"], audit["holdout_dataset_sha256"])
        controls = tuple(policy["controls"])
        arms = (*controls, "rkf_tree", "selected")
        train_times = [frozen_prefix.samples(r["rounds_rank_us"], arms[:-1], train["world_size"],
                                             policy["rounds"]) for r in train["cases"]["scores"]["requests"]]
        self.assertEqual(frozen_prefix.locked_choice(train_times), (policy["selected"], policy["baseline"]))
        totals = dict.fromkeys(arms, 0.0)
        ids = [row["request_id"] for row in case["requests"]]
        self.assertEqual(len(set(ids)), audit["heldout_requests"])
        self.assertEqual(len(ids), audit["heldout_requests"])
        self.assertTrue(set(ids).isdisjoint(policy["calibration_requests"]))
        for row in case["requests"]:
            self.assertEqual(len(row["reader_sha256"]), 4)
            times = frozen_prefix.samples(row["rounds_rank_us"], arms, test["world_size"], policy["rounds"])
            for arm in arms:
                totals[arm] += median(times[arm])
        self.assertEqual(totals, audit["sums_of_request_p50_us"])
        self.assertEqual(min(controls, key=totals.get), audit["posthoc_best_single_control"])
        self.assertEqual(case["heldout"]["fallback_requests"], len(ids) if policy["selected"] in controls else 0)

    def test_tree_can_only_displace_every_calibration_control(self):
        def observation(root, tree):
            return {a: [v]*10 for a,v in zip(frozen_prefix.ARMS, (20,15,root,tree), strict=True)}
        self.assertEqual(frozen_prefix.locked_choice([observation(10,8)]), ("rkf_tree","root_shared"))
        self.assertEqual(frozen_prefix.locked_choice([observation(10,8),observation(10,11)]),
                         ("root_shared","root_shared"))
        self.assertEqual(frozen_prefix.locked_choice([observation(18,16)]), ("local_shared","local_shared"))

    def test_incomplete_timing_cannot_drop_a_control_or_rank(self):
        row = {a:[2.0,3.0] for a in frozen_prefix.ARMS}
        self.assertEqual(frozen_prefix.samples([row]*10,frozen_prefix.ARMS,2,10)["root_shared"],[3.]*10)
        for invalid in (dict(row,root_shared=[2]), dict(row,root_shared=[2,math.nan]),
                        {k:v for k,v in row.items() if k!="root_shared"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                frozen_prefix.samples([invalid]*10,frozen_prefix.ARMS,2,10)

    def test_reject_overlap_shape_drift_and_unbound_metric(self):
        from copy import deepcopy
        env = dict(backend="gloo",world_size=2,ranks=[{},{}],clock="max-rank",sources_sha256={})
        report = {**env,"rounds_per_phase":10}
        data = {"source":"example","inputs":[{"request_id":"new"}]}
        pol = dict(schema="rkf-frozen-prefix-v1", metric=frozen_prefix.METRIC,
                   controls=list(frozen_prefix.CONTROLS),selected="rkf_tree",baseline="root_shared",
                   deployment=env,source="example",rounds=10,rows_per_rank=256,calibration_rows_per_rank=128,
                   target_sha256="graph",calibration_requests=["old"])
        def lock(q):
            return {"sha256":frozen_prefix.fingerprint(q),"policy":q}
        frozen_prefix.check_policy(lock(pol),report,data,256,"graph")
        for changes in ({"metric":"mean enqueue latency"},{"controls":["local_shared"]},
                        {"calibration_requests":["new"]},{"rows_per_rank":512},{"target_sha256":"other"}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                frozen_prefix.check_policy(lock({**pol,**changes}),report,data,256,"graph")
        corrupt = deepcopy(lock(pol)); corrupt["policy"]["selected"]="local_shared"
        with self.assertRaises(ValueError):
            frozen_prefix.check_policy(corrupt,report,data,256,"graph")

    def test_external_ids_and_byte_contract(self):
        item = {"scores":[0]*128, "values":[255]*128, "request_id":"a"}
        def check(second):
            return frozen_prefix.checked_inputs({"source":"test","inputs":[item,second]},2)
        self.assertEqual(check(dict(item,request_id="b")),64)
        for bad in [item,dict(item,request_id="b",scores=[1.5]*128),
                    dict(item,request_id="b",values=[256]*128)]:
            with self.assertRaises(ValueError):
                check(bad)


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
