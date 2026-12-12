"""End-to-end search, native checker, scope and independent numerical controls."""
import json
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import device_model
from .admission import Body, checker, replay, wire_graph
from .admission_study import composition, region_request
from .fixtures import products, residual
from .ir import Graph, Tensor
from .lowerings import P03_BRIDGE, P03_FAMILY, certified_search, nominations, propose_regions
from .records import DATA, digest, encoded, read, write_json
from .search import RegionSearch


def numpy_values(inputs, program):
    """Separate dense-array interpreter for the mixed graph in this test."""
    values = {(0, j): x for j, x in enumerate(inputs)}
    for i, node in enumerate(program, 1):
        args = [values[tuple(p)] for p in node["inputs"]]
        desc = node["outputs"][0]
        op = node["op"]
        if op == "view":
            outputs = [args[0].reshape(desc["shape"])]
        elif op == "cast":
            outputs = [args[0].astype({"f16": np.float16, "f32": np.float32}[desc["dtype"]])]
        elif op == "add":
            outputs = [np.add(*args)]
        elif op == "mul":
            outputs = [np.multiply(*args)]
        elif op == "quant_rows":
            weighted = args[0].astype(np.float32) * args[1].astype(np.float32)
            scale = np.max(abs(weighted), axis=-1) / np.float32(127)
            q = np.rint(weighted / np.where(scale == 0, 1, scale)[..., None]).astype(np.int8)
            outputs = [q, scale]
        else:
            raise ValueError(op)
        values.update({(i, j): out for j, out in enumerate(outputs)})
    return values


def primitive_graph():
    """Minimal route-A stage: HF32 matmul marker, sigmoid/exp and Sinkhorn row/column axes."""
    g = Graph({"x": Tensor((2, 4), "f16"), "w": Tensor((4, 3), "f16")})
    m, = g.emit("m", "matmul", "x", "w", hf32_bits=13)
    s, = g.emit("s", "sigmoid", m)
    e, = g.emit("e", "exp", s)
    r, = g.emit("r", "normalize_rows", e, epsilon=1e-6)
    c, = g.emit("c", "normalize_cols", r, epsilon=1e-6)
    p, = g.emit("p", "softmax_rows", c)
    return g.observe(p)


def identity_stage(g):
    """Whole-graph identity proposal: the original ordered program as one candidate stage."""
    graph, ports = wire_graph(g)
    parent = {p: i for i, n in enumerate(g.nodes) for p in n.ports()}
    group = set(range(len(g.nodes)))
    reads = tuple(dict.fromkeys(p for i in sorted(group) for p in g.nodes[i].inputs
                                if parent.get(p) not in group))
    body = Body(g, reads)
    local = {p: p for p in reads}
    for n in g.nodes:
        refs = body.emit(n.op, [local[p] for p in n.inputs], n.attrs)
        local.update(zip(n.ports(), refs))
    live = g.outputs
    stage = {"id": "identity", "group": [i + 1 for i in sorted(group)],
             "imports": [ports[p] for p in reads], "body": body.code,
             "slots": [[k, local[p]] for k, p in enumerate(live)],
             "bindings": [[ports[p], k] for k, p in enumerate(live)]}
    return graph, stage


def projection_sinkhorn_graph():
    """Route-A replacement chain in executed order, with small extents for byte accounting."""
    g = Graph({"x": Tensor((4, 8), "f16"), "w": Tensor((8, 3), "f16")})
    m, = g.emit("m", "matmul", "x", "w", hf32_bits=13)
    s, = g.emit("s", "sigmoid", m)
    e, = g.emit("e", "exp", s)
    r, = g.emit("r", "normalize_rows", e, epsilon=1e-6)
    c, = g.emit("c", "normalize_cols", r, epsilon=1e-6)
    return g.observe(c)


def projection_sinkhorn_rounds(rounds):
    """The projection/Sinkhorn chain with an arbitrary Sinkhorn round count."""
    g = Graph({"x": Tensor((4, 8), "f16"), "w": Tensor((8, 3), "f16")})
    m, = g.emit("m", "matmul", "x", "w", hf32_bits=13)
    s, = g.emit("s", "sigmoid", m)
    value, = g.emit("e", "exp", s)
    for round_ in range(rounds):
        row, = g.emit(f"row{round_}", "normalize_rows", value, epsilon=1e-6)
        value, = g.emit(f"col{round_}", "normalize_cols", row, epsilon=1e-6)
    return g.observe(value)


def boundary_graph(device_ns=None, fusible=True):
    """The projection/Sinkhorn chain quoted between annotated producer/consumer edges."""
    g = Graph({"x": Tensor((4, 8), "f16"), "w": Tensor((8, 3), "f16")})
    m, = g.emit("m", "matmul", "x", "w", hf32_bits=13)
    s, = g.emit("s", "sigmoid", m)
    e, = g.emit("e", "exp", s)
    r, = g.emit("r", "normalize_rows", e, epsilon=1e-6)
    y, = g.emit("y", "normalize_cols", r, epsilon=1e-6)
    record = g.observe(y).record()
    record["edge_notes"] = {
        "x": {"producer": "attention", "fusion_saves_bytes_per_row": 16384,
              "device_ns": device_ns, "fusible": fusible},
        "y.0": {"consumer": "moe_router", "fusion_saves_bytes_per_row": 32768,
                "device_ns": device_ns, "fusible": fusible},
    }
    return Graph.from_record(record)


class LeanAdmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = read(DATA / "profiles.json")
        cls.binary = checker()

    def test_math_primitives_reach_admission(self):
        graph, stage = identity_stage(primitive_graph())

        def request(*patches):
            return {"version": 1, "capacityBytes": None, "graph": graph, "patches": list(patches)}

        admitted, = replay(request(stage), self.binary)["results"]
        self.assertEqual((admitted["status"], admitted["reason"]),
                         ("admitted", "exact_flat_port_semantics"))
        self.assertGreater(admitted["materialized_bytes"], 0)

        def changed(label):
            variant = deepcopy(stage)
            variant["id"] = label
            return variant

        # The optional natural is semantic: the HF32 width and epsilon must not move silently.
        hf32, epsilon, opaque, zero_hf32 = (changed(n) for n in
                                            ("hf32", "epsilon", "opaque", "zero-hf32"))
        hf32["body"][0]["epsilonBits"] += 1
        epsilon["body"][3]["epsilonBits"] += 1
        opaque["body"][1]["op"] = "opaque_vendor_kernel"
        zero_hf32["body"][0]["epsilonBits"] = 0
        missing, sneaky, softmax_attribute = (changed(n) for n in
                                              ("missing-epsilon", "sigmoid-attribute", "softmax-attribute"))
        missing["body"][3]["epsilonBits"] = None
        sneaky["body"][1]["epsilonBits"] = 13
        softmax_attribute["body"][5]["epsilonBits"] = 13
        rows = replay(request(hf32, epsilon, opaque, zero_hf32, missing, sneaky,
                              softmax_attribute), self.binary)["results"]
        self.assertEqual([(r["status"], r["reason"]) for r in rows],
                         [("unproved", "ordered_semantics_unproved"),
                          ("unproved", "ordered_semantics_unproved"),
                          ("unproved", "unsupported_operation_or_arity"),
                          ("rejected", "invalid_hf32_bits"),
                          ("rejected", "missing_epsilon"),
                          ("rejected", "unexpected_attribute"),
                          ("rejected", "unexpected_attribute")])

    def test_route_a_regions_get_an_ordered_stage(self):
        g = projection_sinkhorn_graph()
        ids = tuple(range(len(g.nodes)))
        regions, stats = RegionSearch(g).enumerate()
        self.assertTrue(stats["complete"])
        request, origins, _ = nominations(g, regions, self.profiles)
        ordered = [p for p in request["patches"] if p["id"].startswith("RKF/ordered/")]
        self.assertIn("RKF/ordered/" + "-".join(map(str, ids)), {p["id"] for p in ordered})
        self.assertEqual({origins[p["id"]]["strategy"] for p in ordered}, {"ordered"})
        checked = replay({"version": 1, "capacityBytes": None, "graph": request["graph"],
                          "patches": ordered}, self.binary)
        self.assertEqual(len(checked["results"]), len(ordered))
        self.assertEqual({r["status"] for r in checked["results"]}, {"admitted"})

    def test_projection_sinkhorn_family_is_admitted(self):
        g = projection_sinkhorn_graph()
        ids = tuple(range(len(g.nodes)))
        regions, _ = RegionSearch(g).enumerate()
        self.assertIn(ids, regions)
        request, origins, refused = nominations(g, regions, self.profiles)
        self.assertEqual(refused, [])
        family = [p for p in request["patches"] if origins[p["id"]]["profile"] == P03_FAMILY]
        self.assertEqual(len(family), 1)
        stage, = family
        self.assertEqual(stage["group"], [i + 1 for i in ids])
        self.assertEqual(origins[stage["id"]]["variant"], "linear5")
        checked = replay({"version": 1, "capacityBytes": None, "graph": request["graph"],
                          "patches": [stage]}, self.binary)
        admitted, = checked["results"]
        self.assertEqual((admitted["status"], admitted["reason"]),
                         ("admitted", "exact_flat_port_semantics"))
        # Fused stage bytes are the cut imports plus each SSA result once; a per-node plan
        # reads and writes every intermediate, so the fused stage must be strictly smaller.
        fused = sum(g.values[p].nbytes for p in (*regions[ids].reads,
                    *(p for i in ids for p in g.nodes[i].ports())))
        unfused = sum(sum(g.values[p].nbytes for p in (*g.nodes[i].inputs, *g.nodes[i].ports()))
                      for i in ids)
        self.assertEqual(admitted["materialized_bytes"], fused)
        self.assertLess(fused, unfused)

    def test_projection_sinkhorn_family_requires_the_whole_chain(self):
        g = Graph({"x": Tensor((4, 8), "f16"), "w": Tensor((8, 3), "f16")})
        m, = g.emit("m", "matmul", "x", "w", hf32_bits=13)
        s, = g.emit("s", "sigmoid", m)
        e, = g.emit("e", "exp", s)
        r, = g.emit("r", "normalize_rows", e, epsilon=1e-6)
        g.observe(r)
        regions, _ = RegionSearch(g).enumerate()
        request, origins, _ = nominations(g, regions, self.profiles)
        self.assertEqual([p for p in request["patches"]
                          if origins[p["id"]]["profile"] == P03_FAMILY], [])
        # The order-preserving fallback still keeps the primitive chain admissible.
        self.assertTrue([p for p in request["patches"] if p["id"].startswith("RKF/ordered/")])

    def test_full_bridge_family_matches_five_rounds(self):
        g = projection_sinkhorn_rounds(5)
        ids = tuple(range(len(g.nodes)))
        regions, _ = RegionSearch(g).enumerate(max_nodes=len(ids), budget=10000)
        self.assertIn(ids, regions)
        request, origins, _ = nominations(g, regions, self.profiles)
        bridge = [p for p in request["patches"]
                  if origins[p["id"]]["profile"] == P03_BRIDGE and p["group"] == [i + 1 for i in ids]]
        self.assertEqual(len(bridge), 1)
        stage, = bridge
        self.assertEqual(origins[stage["id"]]["variant"], "rounds05")
        admitted, = replay({"version": 1, "capacityBytes": None, "graph": request["graph"],
                            "patches": [stage]}, self.binary)["results"]
        self.assertEqual((admitted["status"], admitted["reason"]),
                         ("admitted", "exact_flat_port_semantics"))
        fused = sum(g.values[p].nbytes for p in (*regions[ids].reads,
                    *(p for i in ids for p in g.nodes[i].ports())))
        self.assertEqual(admitted["materialized_bytes"], fused)

    def test_full_bridge_family_ignores_unsupported_round_counts(self):
        # Exact round-count variants keep the search selective; an unmatched count must not crash.
        g = projection_sinkhorn_rounds(21)
        ids = tuple(range(len(g.nodes)))
        regions = {ids: RegionSearch(g).certify(set(ids))}
        request, origins, _ = nominations(g, regions, self.profiles)
        self.assertEqual([p for p in request["patches"]
                          if origins[p["id"]]["profile"] == P03_BRIDGE], [])
        self.assertTrue([p for p in request["patches"] if p["id"].startswith("RKF/ordered/")])

    def test_unmeasured_boundary_blocks_fusion_candidates(self):
        g = boundary_graph(device_ns=None)
        regions, stats = RegionSearch(g).enumerate()
        self.assertTrue(stats["complete"])
        request, origins, _ = nominations(g, regions, self.profiles)
        # Boundary notes are search metadata only; they never enter the Lean wire format.
        self.assertNotIn("edge_notes", request["graph"])
        blocked = {p["id"] for p in request["patches"] if origins[p["id"]].get("unproven")}
        self.assertTrue(blocked)
        out = certified_search(g, regions, self.profiles)
        self.assertEqual(out["status"], "checked")
        self.assertTrue(out["admitted"])
        self.assertTrue(out["unproven"])
        self.assertEqual({entry["reason"] for entry in out["unproven"]}, {"unmeasured_boundary"})
        self.assertEqual({entry["id"] for entry in out["unproven"]}, blocked)
        # A boundary-crossing candidate never reaches admission.
        self.assertFalse({entry["id"] for entry in out["admitted"]} & blocked)
        self.assertTrue(all(not entry["boundary_edges"] for entry in out["admitted"]))
        predicted = [entry["predicted_us"] for entry in out["admitted"]]
        self.assertEqual(predicted, sorted(predicted))
        self.assertEqual(out["model"]["kind"], "calibrated")
        self.assertIn("not a measurement", out["model"]["note"])
        self.assertIn("bandwidth_gbps", out["model"])

    def test_measured_boundary_admits_discounted_fusion(self):
        g = boundary_graph(device_ns=4000.0)
        regions, _ = RegionSearch(g).enumerate()
        out = certified_search(g, regions, self.profiles)
        self.assertEqual(out["status"], "checked")
        self.assertEqual(out["unproven"], [])
        family = next(entry for entry in out["admitted"] if entry["profile"] == P03_FAMILY)
        saved = (16384 + 32768) * 4  # bytes saved per row times the four rows in the graph
        self.assertEqual(family["fusion_saved_bytes"], saved)
        self.assertEqual(family["bytes_moved"], max(0, family["materialized_bytes"] - saved))
        self.assertEqual(family["launches"], 1)
        self.assertAlmostEqual(family["predicted_us"],
                               device_model.predict_us(family["bytes_moved"], 1), places=6)
        ordered = [entry for entry in out["admitted"] if entry["profile"] == "RKF"]
        self.assertTrue(ordered)
        self.assertTrue(all(entry["launches"] == len(entry["nodes"]) for entry in ordered))
        predicted = [entry["predicted_us"] for entry in out["admitted"]]
        self.assertEqual(predicted, sorted(predicted))
        self.assertEqual(min(predicted), family["predicted_us"])

    def test_non_fusible_boundary_notes_keep_candidates_provable(self):
        g = boundary_graph(device_ns=None, fusible=False)
        regions, _ = RegionSearch(g).enumerate()
        out = certified_search(g, regions, self.profiles)
        self.assertEqual(out["unproven"], [])
        self.assertTrue(out["admitted"])
        self.assertTrue(any(entry["boundary_edges"] for entry in out["admitted"]))
        self.assertTrue(all(entry["fusion_saved_bytes"] == 0 for entry in out["admitted"]))

    def test_composed_numeric_replay_and_shared_view(self):
        g = composition()
        req, origins = region_request(g, self.profiles, tuple(range(5)))
        patch_, = req["patches"]
        self.assertEqual([x["rule"] for x in origins[patch_["id"]]["rewrites"]], ["bias_before_view", "quant_before_view"])
        self.assertEqual(replay(req, self.binary)["results"][0]["status"], "admitted")
        live = {tuple(p) for p, _ in patch_["bindings"]}
        self.assertEqual(live, {(2, 0), (3, 0), (5, 0), (5, 1)})
        rng = np.random.default_rng(31)
        for scale in (0, 1, 8):
            xs = [(scale * rng.standard_normal(x.shape)).astype(np.float16) for x in g.inputs.values()]
            actual = numpy_values(xs, req["graph"]["nodes"])
            target = numpy_values([actual[tuple(p)] for p in patch_["imports"]], patch_["body"])
            slots = dict(patch_["slots"])
            for source, slot in patch_["bindings"]:
                a, b = actual[tuple(source)], target[tuple(slots[slot])]
                self.assertEqual((a.shape, a.dtype, a.tobytes()), (b.shape, b.dtype, b.tobytes()))

    def test_cli_roundtrip_partition_and_tampering(self):
        cwd = Path(__file__).resolve().parents[2]
        def finder(*args):
            complete = subprocess.run([sys.executable, "finder.py", "cann", *map(str, args)],
                                      cwd=cwd, capture_output=True, check=True)
            return json.loads(complete.stdout)
        with TemporaryDirectory() as tmp:
            graph, evidence = Path(tmp) / "g.json", Path(tmp) / "q.json"
            write_json(graph, composition().record())
            out = finder("search", graph, "--partition", "--emit-check", evidence)
            admissions = out["rkf_lowerings"]
            self.assertEqual(admissions["status"], "checked")
            repeat = finder("check", evidence)
            self.assertEqual(repeat["request_sha256"], admissions["request_sha256"])
            self.assertEqual(repeat["request_sha256"], digest(encoded(read(evidence))))
            ids = {p["id"] for p in admissions["admitted"]}
            self.assertEqual(ids, {p["id"] for p in repeat["results"] if p["status"] == "admitted"})
            plans = [p["verified_alternatives_per_stage"] for p in out["partitions"].values()]
            self.assertTrue(any(sum(bool(opts) for opts in plan) >= 2 for plan in plans))
            self.assertTrue(all(i in ids for plan in plans for opts in plan for i in opts))
            tampered = read(evidence)
            tampered["graph"]["nodes"][0]["effects"] = ["store"]
            with self.assertRaisesRegex(ValueError, "unexpected_protocol_fields"):
                replay(tampered, self.binary)

    def test_missing_checker_keeps_regions_but_publishes_no_program(self):
        g = composition()
        regions, complete = RegionSearch(g).enumerate()
        for problem, status in [(FileNotFoundError(), "checker_unavailable"), (RuntimeError("build failed"), "checker_error")]:
            with patch("instruction_lab.cann.lowerings.check", side_effect=problem):
                out = certified_search(g, regions, self.profiles)
            self.assertEqual(out["status"], status)
            self.assertGreater(out["pending"], 0)
            self.assertEqual(out["admitted"], [])
        self.assertTrue(complete["complete"])
        self.assertIn(tuple(range(len(g.nodes))), regions)

    def test_priority_preserves_unbudgeted_coverage_and_port_order(self):
        # Independent product branches may be scheduled in reverse topological enumeration.
        record = products(4).record()
        record["nodes"][:-1] = record["nodes"][:-1][::-1]
        for g in (Graph.from_record(record), residual(3, 2, (1, 2, 4)), composition()):
            k = len(g.nodes)
            groups, stats = propose_regions(g, self.profiles, k, 10000)
            self.assertTrue(stats["complete"])
            engine = RegionSearch(g)
            exhaustive, _ = engine.enumerate(mode="exhaustive", max_nodes=k)
            guided, info = engine.enumerate(max_nodes=k, preferred=groups)
            self.assertTrue(info["complete"])
            self.assertEqual(guided, exhaustive)
            if "p3.0" in g.values:
                self.assertIn(tuple(range(k)), groups)
                req, _ = region_request(g, self.profiles)
                self.assertEqual(replay(req, self.binary)["results"][0]["status"], "admitted")

    def test_changing_row_width_does_not_nominate_a_general_rewrite(self):
        g = Graph({"x": Tensor((2, 4), "f16")})
        v, = g.emit("v", "view", "x", shape=(4, 2))
        q, s = g.emit("q", "quant_rows", v)
        g.observe(q, s)
        regions, _ = RegionSearch(g).enumerate()
        req, _, _ = nominations(g, regions, self.profiles)
        self.assertEqual(req["patches"], [])


if __name__ == "__main__":
    unittest.main()
