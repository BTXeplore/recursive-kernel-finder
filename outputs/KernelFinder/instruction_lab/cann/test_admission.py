"""End-to-end search, native checker, scope and independent numerical controls."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .admission import checker, replay
from .admission_study import composition, region_request
from .fixtures import products, residual
from .ir import Graph, Tensor
from .lowerings import certified_search, nominations, propose_regions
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


class LeanAdmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = read(DATA / "profiles.json")
        cls.binary = checker()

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
