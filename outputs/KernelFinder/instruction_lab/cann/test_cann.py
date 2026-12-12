import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from . import device_model
from .benchmark import model_counterexample, run
from .adversaries import witnesses
from .decoder import replay
from .partition import partition
from .certificates import generate
from .fixtures import matrix, residual
from .ir import Graph, Tensor
from .multi import proposals
from .records import DATA, digest, read, rows, write_json
from .search import EdgeRegion, RegionSearch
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


class MathPrimitiveInference(unittest.TestCase):
    """Route A primitives: elementwise math, row/column normalization and HF32 annotation."""

    def one(self, op, shape=(2, 4), dtype="f16", **attrs):
        g = Graph({"x": Tensor(shape, dtype)})
        ref, = g.emit("y", op, "x", **attrs)
        return g.observe(ref)

    def test_elementwise_math_preserves_descriptor(self):
        for op in ("sigmoid", "exp"):
            g = self.one(op, dtype="f32")
            self.assertEqual(g.nodes[0].outputs, (Tensor((2, 4), "f32"),))
            self.assertEqual(Graph.from_record(g.record()).nodes[0].outputs, g.nodes[0].outputs)
            # Elementwise math has no tunable attribute and keeps no hidden width.
            with self.assertRaisesRegex(ValueError, "elementwise"):
                self.one(op, epsilon=1e-6)
            two = Graph({"x": Tensor((2, 4), "f16")})
            with self.assertRaisesRegex(ValueError, "elementwise"):
                two.emit("y", op, "x", "x")
            with self.assertRaisesRegex(ValueError, "floating"):
                self.one(op, dtype="i8")
        scalar = Graph({"x": Tensor((), "f32")})
        scalar.emit("s", "sigmoid", "x")
        scalar.emit("e", "exp", "s.0")
        self.assertEqual(scalar.values["e.0"], Tensor((), "f32"))

    def test_row_and_column_normalization(self):
        g = Graph({"x": Tensor((2, 4), "f16")})
        r, = g.emit("r", "normalize_rows", "x", epsilon=1e-6)
        c, = g.emit("c", "normalize_cols", r, epsilon=1e-6)
        g.observe(c)
        self.assertEqual((g.values[r], g.values[c]), (Tensor((2, 4), "f16"), Tensor((2, 4), "f16")))
        self.assertEqual(Graph.from_record(g.record()).nodes[1].attrs, {"epsilon": 1e-6})
        # The normalized axis must exist: rows need a feature axis, columns an outer axis.
        with self.assertRaisesRegex(ValueError, "feature axis"):
            Graph({"x": Tensor((), "f32")}).emit("r", "normalize_rows", "x", epsilon=1e-6)
        with self.assertRaisesRegex(ValueError, "outer axis"):
            Graph({"x": Tensor((4,), "f16")}).emit("c", "normalize_cols", "x", epsilon=1e-6)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "normalization"):
                g.emit("bad", "normalize_rows", "x", epsilon=bad)
        with self.assertRaisesRegex(ValueError, "normalization"):
            g.emit("missing", "normalize_rows", "x")
        with self.assertRaisesRegex(ValueError, "normalization"):
            g.emit("extra", "normalize_rows", "x", epsilon=1e-6, dtype="f32")
        with self.assertRaisesRegex(ValueError, "floating"):
            Graph({"x": Tensor((2, 4), "i8")}).emit("r", "normalize_rows", "x", epsilon=1e-6)

    def test_matmul_hf32_precision_annotation(self):
        g = Graph({"x": Tensor((2, 4), "f16"), "w": Tensor((4, 3), "f16")})
        plain, = g.emit("plain", "matmul", "x", "w")
        annotated, = g.emit("annotated", "matmul", "x", "w", hf32_bits=13)
        self.assertEqual((g.values[plain], g.values[annotated]),
                         (Tensor((2, 3), "f16"), Tensor((2, 3), "f16")))
        g.observe(annotated)
        roundtrip = Graph.from_record(g.record())
        self.assertEqual(roundtrip.nodes[1].attrs, {"hf32_bits": 13})
        for bad in (0, -1, 1.5, True, "13", None):
            with self.assertRaisesRegex(ValueError, "HF32"):
                g.emit("bad", "matmul", "x", "w", hf32_bits=bad)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            g.emit("bad", "matmul", "x", "w", hf32_bits=13, rounding="nearest")
        # The annotation is only a precision marker; shape and dtype rules stay unchanged.
        with self.assertRaisesRegex(ValueError, "matrix product"):
            g.emit("bad", "matmul", "x", "x", hf32_bits=13)
        with self.assertRaisesRegex(ValueError, "floating"):
            Graph({"x": Tensor((2, 4), "i8"), "w": Tensor((4, 3), "i8")}).emit(
                "y", "matmul", "x", "w", hf32_bits=13)

    def test_softmax_rows_preserves_descriptor(self):
        g = self.one("softmax_rows", dtype="f16")
        self.assertEqual(g.nodes[0].outputs, (Tensor((2, 4), "f16"),))
        self.assertEqual(Graph.from_record(g.record()).nodes[0].op, "softmax_rows")
        with self.assertRaisesRegex(ValueError, "elementwise"):
            self.one("softmax_rows", epsilon=1e-6)
        with self.assertRaisesRegex(ValueError, "feature axis"):
            self.one("softmax_rows", shape=())
        with self.assertRaisesRegex(ValueError, "floating"):
            self.one("softmax_rows", dtype="i8")


class EdgeNotesAndCostModel(unittest.TestCase):
    """Boundary edge annotations and the calibrated device-time model."""

    @staticmethod
    def annotated_record(device_ns=None, fusible=True):
        g = Graph({"x": Tensor((2, 4), "f16")})
        a, = g.emit("a", "add", "x", "x")
        b, = g.emit("b", "add", a, "x")
        record = g.observe(b).record()
        record["edge_notes"] = {
            "x": {"producer": "attention", "fusion_saves_bytes_per_row": 1024,
                  "device_ns": device_ns, "fusible": fusible},
            "b.0": {"consumer": "router", "fusion_saves_bytes_per_row": 2048,
                    "device_ns": device_ns, "fusible": fusible},
        }
        return record

    def test_edge_notes_roundtrip_and_region_metadata(self):
        record = self.annotated_record()
        g = Graph.from_record(record)
        self.assertEqual(g.edge_notes["x"]["producer"], "attention")
        self.assertEqual(g.record(), record)
        regions, _ = RegionSearch(g).enumerate()
        full = regions[(0, 1)]
        self.assertIsInstance(full, EdgeRegion)
        self.assertEqual([edge[0] for edge in full.boundary_edges], ["b.0", "x"])
        self.assertEqual([edge[1] for edge in full.boundary_edges], ["consumer", "producer"])
        self.assertEqual(full.fusible_edges(), full.boundary_edges)
        # Graphs without notes keep the historical region payload used by pinned evidence.
        plain = Graph.from_record({key: value for key, value in record.items() if key != "edge_notes"})
        plain_region = RegionSearch(plain).enumerate()[0][(0, 1)]
        self.assertNotIsInstance(plain_region, EdgeRegion)
        self.assertNotIn("boundary_edges", asdict(plain_region))
        self.assertEqual(plain.record(), {key: value for key, value in record.items() if key != "edge_notes"})

    def test_edge_notes_validation_rejects_unsupported_schemas(self):
        record = self.annotated_record()

        def rejected(mutate):
            broken = deepcopy(record)
            mutate(broken)
            with self.assertRaises(ValueError):
                Graph.from_record(broken)

        rejected(lambda r: r["edge_notes"]["x"].update(latency_us=1))
        rejected(lambda r: r["edge_notes"]["x"].update(fusion_saves_bytes_per_row=-1))
        rejected(lambda r: r["edge_notes"]["x"].update(fusion_saves_bytes_per_row=1.5))
        rejected(lambda r: r["edge_notes"]["x"].update(fusion_saves_bytes_per_row=True))
        rejected(lambda r: r["edge_notes"]["x"].update(device_ns="5"))
        rejected(lambda r: r["edge_notes"]["x"].update(device_ns=True))
        rejected(lambda r: r["edge_notes"]["x"].update(fusible=1))
        rejected(lambda r: r["edge_notes"]["x"].update(consumer="router"))
        rejected(lambda r: r["edge_notes"]["x"].pop("fusion_saves_bytes_per_row"))
        rejected(lambda r: r["edge_notes"].update({"z": r["edge_notes"]["x"]}))
        rejected(lambda r: r["edge_notes"].update({"a.0": {**r["edge_notes"]["b.0"],
                                                           "consumer": "router"}}))
        rejected(lambda r: r["edge_notes"].update(bogus=[]))

    def test_device_model_prediction_and_overrides(self):
        self.assertEqual(device_model.predict_us(0, 0), 0.0)
        self.assertAlmostEqual(device_model.predict_us(0, 3), 60.0)
        self.assertAlmostEqual(device_model.predict_us(909_500_000, 1), 1020.0)
        self.assertAlmostEqual(device_model.predict_us(1e9, 0, 1000.0, 0.0, 1.0), 1000.0)
        selected = device_model.parameters()
        self.assertEqual((selected["kind"], selected["bandwidth_gbps"], selected["launch_us"],
                          selected["efficiency"]), ("calibrated", 1070.0, 20.0, 0.85))
        self.assertIn("not a measurement", selected["note"])
        overridden = device_model.resolve({"bandwidth_gbps": 2000.0, "launch_us": 0.0, "efficiency": 0.5})
        self.assertEqual((overridden["bandwidth_gbps"], overridden["launch_us"], overridden["efficiency"]),
                         (2000.0, 0.0, 0.5))
        for bad in (lambda: device_model.predict_us(-1, 0),
                    lambda: device_model.predict_us(0, 1.5),
                    lambda: device_model.predict_us(1, 0, 0.0),
                    lambda: device_model.predict_us(1, 0, 1070.0, 20.0, 1.5),
                    lambda: device_model.parameters(efficiency=1.5),
                    lambda: device_model.resolve({"latency_us": 5.0})):
            with self.assertRaises(ValueError):
                bad()
