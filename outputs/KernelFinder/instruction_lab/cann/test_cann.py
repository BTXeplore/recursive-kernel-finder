import json
from pathlib import Path
import tempfile
import unittest

from .benchmark import model_counterexample, run
from .adversaries import witnesses
from .decoder import replay
from .partition import partition
from .certificates import generate
from .fixtures import matrix, residual
from .ir import Graph, Tensor
from .multi import proposals
from .records import DATA, digest, read, rows, write_json
from .search import RegionSearch
from .topology import recover


class CannOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = read(DATA / "profiles.json")
        cls.multi = cls.profiles["MultiAddRmsNormDynamicQuant"]["variants"]

    def test_repeatable_corpus_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            write_json(dest / "profiles.json", self.profiles)
            got = run(dest)
            reference = read(DATA / "benchmark.json")
            for key in reference.keys() - {"sum_per_case_median_ms"}:
                self.assertEqual(reference[key], got[key], key)
            self.assertEqual(list(rows(dest / "benchmark-cases.jsonl.gz")), list(rows(DATA / "benchmark-cases.jsonl.gz")))
            self.assertEqual(generate(dest), generate())
        self.assertEqual(got["illegal_accepted"], 0)
        self.assertEqual(got["unseen_legal_regions"], got["unseen_discovered_regions"])

    def test_counterexamples_and_source_guards(self):
        w = model_counterexample()
        self.assertEqual((w["graph_x"], w["kernel_order_x"]), (0.0, 1.0))
        self.assertNotEqual(w["same_fp32_additions"]["source_order"], w["same_fp32_additions"]["normal_kernel_order"])
        cases = [(residual(1, 1, None), "Ascend910B", "addition_order_and_rounding"),
                 (residual(0, 1, (1, 2, 4)), "Ascend910_93", "replacement_loses_view_shape"),
                 (residual(0, 1, None, epsilon=1e-3), "Ascend910B", "epsilon_transfer_unverified"),
                 (residual(0, 1, None), "unknown", "platform")]
        for g, soc, reason in cases:
            m, = proposals(g, self.multi, soc)
            self.assertIn(reason, m["rejections"])
        g = residual(0, 2, None)
        base, = proposals(g, self.multi, "Ascend910B")
        self.assertEqual(base["abi_order"], list(range(6)))
        self.assertEqual(base["vendor_status"], "unresolved_kernel_equivalence")
        g.observe(*g.outputs, "r.1")
        leaked, = proposals(g, self.multi, "Ascend910B")
        self.assertIn("missing_rstd", leaked["rejections"])
        g = residual(0, 0, None, dtype="f32")
        self.assertIn("descriptor", proposals(g, self.multi, "Ascend910B")[0]["rejections"])
        g = residual(0, 1, None)
        g.emit("third", "add", "r.0", "res")
        self.assertIn("normalized_fanout", proposals(g, self.multi, "Ascend910B")[0]["rejections"])

    def test_cycle_and_budget(self):
        t = Tensor((2,), "f16")
        g = Graph({"x": t, "w": t})
        a, = g.emit("a", "add", "x", "w")
        b, = g.emit("b", "mul", a, "w")
        c, = g.emit("c", "add", a, b)
        g.observe(c)
        engine = RegionSearch(g)
        self.assertIsNone(engine.certify({0, 2}))
        # A non-convex intermediate can grow into a legal larger region.
        plans, stats = engine.enumerate()
        self.assertTrue(stats["complete"])
        self.assertIn((0, 1, 2), plans)
        self.assertFalse(engine.enumerate(budget=1)[1]["complete"])
        rec = g.record()
        rec["nodes"][1]["control_edges"] = ["a"]
        with self.assertRaises(ValueError):
            Graph.from_record(rec)

    def test_mixed_width_dp_and_precision_controls(self):
        audit = witnesses()
        self.assertEqual(audit["MatMulBiasAdd"]["store_before_bias"], 0)
        self.assertEqual(audit["MatMulBiasAdd"]["bias_before_store"], 1)
        self.assertNotEqual(audit["MulAddN"]["wide_product_then_sum"], audit["MulAddN"]["rounded_product_then_sum"])
        self.assertGreater(audit["AddLayerNorm"]["different_features"], 0)
        nonzero = audit["MultiAddRmsNormDynamicQuant"]["quantized_cancellation"][1]
        self.assertGreater(nonzero["source_order"]["scale"], 0)
        self.assertEqual(nonzero["source_order"]["q"], [0, 127, 0, 0])
        self.assertEqual(nonzero["public_accumulation_order"]["q"], [127, 64, 0, 0])
        g = residual(1, 2, None)
        regions, _ = RegionSearch(g).enumerate()
        plans = partition(g, regions)
        whole, = [r for r in plans.values() if r["kernels"] == 1]
        full = regions[tuple(range(len(g.nodes)))]
        self.assertEqual(whole["logical_io_bytes"], sum(g.values[p].nbytes for p in (*full.reads, *full.writes)))
        self.assertEqual(partition(g, {}), {})

    def test_holdout_coverage_and_snapshot_hashes(self):
        profiles = {p["family"] for p in self.profiles.values()}
        self.assertEqual(len(profiles), 3)
        for repo, pin in read(DATA / "pins.json").items():
            snap = read(DATA / f"{repo}-source.json")
            self.assertEqual(pin["commit"], snap["commit"])
            self.assertEqual(sum(snap["status"].values()), snap["tracked"])
            for tag, sha in snap["artifacts"].items():
                self.assertEqual(digest((DATA / f"{repo}-{tag}.jsonl.gz").read_bytes()), sha)
            for tag, index in (("issue-pages", "issues"), ("discussions", "comments")):
                rec = read(DATA / f"{repo}-{tag}.json")
                self.assertEqual(digest((DATA / f"{repo}-{index}.jsonl.gz").read_bytes()), rec["index_sha256"])
        obligations = list(rows(DATA / "rule-obligations.jsonl.gz"))
        self.assertEqual(len(obligations), sum(read(DATA / "coverage.json")["source_declarations"].values()))
        self.assertTrue(all(not r["checked_vendor_equivalence"] for r in obligations))

    def test_do_not_join_unrelated_dsl_chains(self):
        item = {"topology_fragments": [
            {"op": "declare_node", "args": [{"ref": "a"}, {"literal": "Add"}], "span": [1, 1, ""], "chain": [1, 10]},
            {"op": "declare_output", "args": [{"ref": "a"}], "span": [3, 3, ""], "chain": [20, 35]},
        ]}
        self.assertEqual([s["status"] for s in recover(item)], ["unresolved", "unresolved"])

    def test_frozen_decoder_activations(self):
        external = read(DATA / "decoder-probe.json")
        self.assertEqual(external["unresolved"], [])
        self.assertEqual(len(external["cases"]), 6)
        for case in external["cases"]:
            r = replay(case)
            self.assertTrue(r["within_predeclared_tolerance"])
            self.assertTrue(r["boundary_matches_oracle"])
