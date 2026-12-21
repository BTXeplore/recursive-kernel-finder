"""Offline fixtures for the frozen 0731 reader projection."""
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import unittest

from ..forecast.graph import parse
from .ports import describe, successor


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[4] / "docs" / "math" / "global-compatibility" / "evidence"
FORECAST = HERE.parent / "forecast"
CSV_SHA256 = "666c6b66725855b5ca438163e5fcde254a121de77ef7c988c110e4b7cf93e317"


def read(label="g1"):
    return json.loads((EVIDENCE / label / "graph.json").read_bytes())


def synthetic(last):
    """Two distinct final tuples parse to the same summary. Never execute this AST."""
    lines = ["d = torch.ops.vllm.dsa_forward(initial, x)"]
    for i, side in enumerate("AB"*40 + "ACACA"):
        lines.append("b = torch.ops.rkf_synthetic.mhc_bridge(x,h,p,c,fn,scale,base,w,"
                     f"4,20,1e-6,1e-6,{side == 'A'},{side == 'C'})")
        lines.extend(f"{v} = b[{j}]" for j, v in enumerate(("h", "p", "c", "y")))
        if side == "A":
            lines.extend(["fp = b[4]", "m = torch.ops.vllm.moe_forward_shared(y,fp,y)",
                          "first = m[0]", "second = m[1]",
                          "shared = torch.ops.vllm.maybe_all_reduce_shared_expert(first)",
                          "total = torch.ops.vllm.xmd_c75_full_add(shared,second)",
                          "x = torch.ops.vllm.maybe_all_reduce_tensor_model_parallel(total)"])
        else:
            if side == "C":
                lines.append(f"aux{i} = b[5]")
            lines.append("d = torch.ops.vllm.dsa_forward(y,x)")
    lines.extend(["z = torch.ops._C_ascend.npu_hc_post(x,h,p,c)", f"return (z,aux81,aux83,{last})"])
    return "def forward():\n    " + "\n    ".join(lines)


class PortTests(unittest.TestCase):
    def test_frozen_ports_and_digests(self):
        original = read()
        result = describe(original)
        self.assertEqual(original, read())
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(result["graph_sha256"], "1c4b11643ea1403d15eb401816f0a4f3ea2bf3542b1fd948be675e60684d0133")
        self.assertEqual(result["topology_sha256"], "a637511a9a3623c3e8c71dd9e8ef877f532237f8208f78ff56d6ff1289cd7b3d")
        self.assertEqual(result["ports_sha256"], CSV_SHA256)
        buf = io.StringIO(newline="")
        buf.write("source,slot_or_output,destination,argument_or_return_index\n")
        csv.writer(buf, lineterminator="\n").writerows(result["edges"])
        self.assertEqual(sha256(buf.getvalue().encode()).hexdigest(), CSV_SHA256)
        self.assertEqual((result["rank_count"], result["call_count"], result["edge_count"]), (8, 301, 686))
        self.assertEqual(result["site_counts"], {"A": 43, "B": 40, "C": 2})
        self.assertEqual(result["calls"], {"bridge": 85, "attention": 43, "post": 1,
                                          "moe": 43, "shared": 43, "add": 43, "tp": 43})
        self.assertEqual(result["conditional_collective_sites"], 86)
        self.assertIsNone(result["measured_collectives"])
        self.assertIsNone(result["physical_traffic_bytes"])
        self.assertFalse(result["complete_use_def"] or result["can_prune"] or
                         result["can_dispatch"] or result["authorizes_speed_claim"])

    def test_slot_ports_and_fanout(self):
        graph = describe(read())
        edges = graph["edges"]
        args = {(dst, arg): (src, slot) for src, slot, dst, arg in edges}
        self.assertEqual(len(args), len(edges))
        self.assertEqual(args["bridge_0", 0], ("attention_init", "out1"))
        self.assertEqual(args["return", 1], ("bridge_81", 5))
        self.assertEqual(args["return", 2], ("bridge_83", 5))
        for i in range(85):
            b = f"bridge_{i}"
            dest = "post" if i == 84 else f"bridge_{i+1}"
            self.assertEqual(successor(i), dest)
            self.assertEqual(graph["slot0_successors"][i], dest)
            self.assertEqual([args[dest, j] for j in (1, 2, 3)], [(b, 0), (b, 1), (b, 2)])
            if i % 2 == 0:
                self.assertEqual([args[f"moe_{i}", j] for j in range(3)], [(b, 3), (b, 4), (b, 3)])
                self.assertEqual(args[dest, 0], (f"tp_{i}", "value"))
            else:
                self.assertEqual(args[dest, 0], (f"attention_{i}", "out1"))
                self.assertEqual(args[f"attention_{i}", 0], (b, 3))
        reads = Counter((src, slot) for src, slot in args.values() if src.startswith("bridge_"))
        self.assertEqual(sum(reads.values()), graph["bridge_reads"])
        self.assertEqual(len(reads), graph["distinct_bridge_slots"])
        self.assertEqual(Counter(reads.values()), {1: 342, 2: 43})
        self.assertEqual(graph["bridge_slot_demands"], [85, 85, 85, 128, 43, 2])
        self.assertEqual(graph["bridge_operand_bytes_per_equal_row"], 4561552)
        self.assertEqual(graph["bridge_outputs_bytes_per_equal_row"], 4209296)
        self.assertEqual(len(graph["slot0_successors"]), 85)
        for bad in (True, False, "1", -1, 85, 0.0, None):
            with self.assertRaises(ValueError):
                successor(bad)

    def test_archived_exports(self):
        legacy = json.loads((FORECAST / "graph.json").read_bytes())
        self.assertEqual(describe(legacy)["namespace"], "mk_p0_3")
        for graph in [legacy, *(read(k) for k in ("g1", "g2", "t1", "t2")),
                      *(json.loads((FORECAST / "rematch" / "evidence" / label / "graph.json").read_bytes())
                        for label in ("a1", "b1"))]:
            result = describe(graph)
            self.assertTrue(result["archive_match"])
            self.assertEqual(result["ports_sha256"], CSV_SHA256)
        self.assertNotEqual(describe(read())["rank_table_sha256"], describe(read("t1"))["rank_table_sha256"])

    def test_reject_false_contracts(self):
        for edit in (lambda g: g.update(complete_use_def=True),
                     lambda g: g.update(namespace="rkf_alt"),
                     lambda g: g.update(namespace="rkf_row2"),
                     lambda g: g.update(namespace="rkf_bad.1"),
                     lambda g: g["topology"].update(contract={"exclusive": True}),
                     lambda g: g["topology"].update(aux_indices=[81., 83]),
                     lambda g: g["topology"].update(aux_indices=[83, 81]),
                     lambda g: g["topology"].update(sides="AB"*42 + "A"),
                     lambda g: g["topology"]["order"].__setitem__(2, "attention"),
                     lambda g: g["topology"]["order"].pop(),
                     lambda g: g["backbone_sha256"].pop("7"),
                     lambda g: g["backbone_sha256"].update({"8": "0"*64}),
                     lambda g: g["backbone_sha256"].update({"1": "x"*64}),
                     lambda g: g["backbone_sha256"].update({"1": "1"*64}),
                     lambda g: g["backbone_sha256"].update({"1": g["backbone_sha256"]["2"]}),
                     lambda g: g["backbone_sha256"].update({"1": g["backbone_sha256"]["2"],
                                                          "2": g["backbone_sha256"]["1"]})):
            graph = read()
            edit(graph)
            with self.assertRaises(ValueError):
                describe(graph)
        other = read("t1")
        del other["namespace"]
        with self.assertRaises(ValueError):
            describe(other)

    def test_equal_topology_does_not_imply_exclusive_readers(self):
        def project(src):
            # Per-rank comments distinguish the source fingerprints.
            ranks = {str(i): sha256((src + f"\n# rank {i}").encode()).hexdigest() for i in range(8)}
            return describe(dict(namespace="rkf_synthetic", backbone_sha256=ranks,
                                 topology=parse(src, "rkf_synthetic")))

        a, b = project(synthetic("y")), project(synthetic("fp"))
        self.assertNotEqual(a["graph_sha256"], b["graph_sha256"])
        self.assertEqual(a["edges"], b["edges"])
        self.assertFalse(a["archive_match"] or b["archive_match"] or b["complete_use_def"])
        with self.assertRaisesRegex(ValueError, "MoE readers"):
            project(synthetic("fp").replace("shared(y,fp,y)", "shared(y,y,y)", 1))
