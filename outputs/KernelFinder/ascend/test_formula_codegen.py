"""Exhaustive small DAG and ABI tests. No compiler or Ascend card is required."""
from itertools import combinations, permutations
import json
from pathlib import Path
import unittest

from .dag import choose, extensions, normalize
from .formula_codegen import generate
from .validate_formula import reference
from formula import derive

HERE = Path(__file__).resolve().parent


def example(name):
    return json.loads((HERE / "examples" / (name + ".json")).read_text(encoding="utf-8"))


class Schedules(unittest.TestCase):
    def test_all_5_node_forward_graphs_against_independent_oracle(self):
        pairs = list(combinations(range(5), 2))
        orders = list(permutations(range(5)))
        for mask in range(1 << len(pairs)):
            edges = [(i, j) for h, (i, j) in enumerate(pairs) if mask >> h & 1]
            steps = [{"name": j, "uses": [a for a, b in edges if b == j]} for j in range(5)]
            oracle = {p for p in orders if all(p.index(i) < p.index(j) for i, j in edges)}
            got = list(extensions(steps))
            self.assertEqual(len(got), len(oracle))
            self.assertEqual(set(got), oracle)

    def test_all_boundaries(self):
        recipe = example("broadcast")
        self.assertEqual(choose(recipe, max_kernels=2)[2]["count"], 12)
        seen = set()
        for i in range(24):
            _, ir, plan = choose(recipe, index=i)
            self.assertEqual(plan["count"], 24)
            available = set(recipe["inputs"])
            wanted = set(recipe["outputs"])
            uses = {s["name"]: s["uses"] for s in ir["steps"]}
            seen.add(tuple(s["nodes"] for s in plan["stages"]))
            for stage in plan["stages"]:
                self.assertLessEqual(set(stage["reads"]), available)
                local = set(stage["reads"])
                for name in stage["nodes"]:
                    self.assertLessEqual(set(uses[name]), local)
                    local.add(name)
                self.assertLessEqual(set(stage["writes"]), local)
                available.update(stage["writes"])
            self.assertLessEqual(wanted, available)
        self.assertEqual(len(seen), 24)
        for order in ("dependency", "source"):
            self.assertEqual(choose(recipe, order=order)[2]["count"], 8)
        for opts in (dict(limit=23), dict(max_kernels=0), dict(index=24), dict(index=-1)):
            with self.assertRaises(ValueError):
                choose(recipe, **opts)

    def test_validation_precedes_code_generation(self):
        for expr in ("z", "q", "x.__dict__", "eval(x)", "sum(x, 'missing')", "1e40"):
            recipe = example("broadcast")
            recipe["equations"][2][1] = expr
            with self.assertRaises(ValueError):
                generate(recipe)
        recipe = example("broadcast")
        recipe["equations"].append(["never", "out + never"])
        with self.assertRaises(ValueError):
            normalize(recipe)

    def test_identity_and_untrusted_names(self):
        src, meta = generate(example("identity"))
        self.assertEqual(len(meta["slots"]), 4)
        self.assertEqual(meta["stages"][0]["nodes"], ())
        self.assertEqual(meta["count"], 1)
        self.assertIn("DataCopyPad", src)
        r = dict(axes={"namespace": 4}, inputs={"template": ["namespace"]},
                 equations=[["int", "-template"]], outputs=["int"])
        self.assertNotIn("template.GetValue", generate(r)[0])
        self.assertEqual(derive(r)["steps"][0]["axes"], ["namespace"])

    def test_reference(self):
        import numpy as np
        r = example("broadcast")
        src, plan = generate(r, sizes={"j": 19}, index=4)
        self.assertEqual(src.count("<<<"), 3)
        x, out = reference(r, plan, 42)
        z = x["x"].astype(float).T @ x["y"].astype(float).T
        p = z.mean(axis=1) + x["bias"]
        np.testing.assert_allclose(out["a"], 1 / np.sqrt(1 + (z*z).mean()))
        np.testing.assert_allclose(out["p"], p)
        np.testing.assert_allclose(out["out"], np.tanh(z+p[:, None])/(1+np.exp(-x["g"])), rtol=1e-6)
        self.assertEqual(out["x"].shape, (5, 3))

    def test_interleaved_branches_make_topology_matter(self):
        recipe = dict(axes={"n": 10}, inputs={"x": ["n"], "y": ["n"]},
                      equations=[["a", "x+1"], ["b", "y+1"], ["c", "a*a"], ["d", "b*b"]],
                      outputs=["c", "d"])
        best = choose(recipe, max_stage_nodes=2)[2]
        source = choose(recipe, order="source", max_stage_nodes=2)[2]
        self.assertEqual(best["logical_port_bytes"], 160)
        self.assertEqual(source["logical_port_bytes"], 320)
        self.assertGreater(best["count"], best["feasible"])
        with self.assertRaises(ValueError):
            choose(recipe, max_stage_nodes=2, max_kernels=1)

    def test_ideal_dp_matches_enumeration(self):
        pairs = list(combinations(range(4), 2))
        names = "abcd"
        for mask in range(1 << len(pairs)):
            equations = [[x, "+".join(["v"+x]+[names[i] for h, (i, j) in enumerate(pairs)
                                                    if j == t and mask >> h & 1])]
                         for t, x in enumerate(names)]
            r = dict(axes={"m": 3, "n": 4}, inputs={"va": ["m"], "vb": ["n"], "vc": [], "vd": ["m"]},
                     equations=equations, outputs=list(names)+["va"])
            for width in (1, 2, 3, 4):
                opts = dict(max_stage_nodes=width, max_kernels=4 if width == 1 else 3)
                a = choose(r, **opts)[2]
                b = choose(r, solver="ideals", **opts)[2]
                for key in ("count", "feasible", "logical_port_bytes"):
                    self.assertEqual(a[key], b[key], (mask, width, key))
        with self.assertRaises(ValueError):
            choose(r, solver="ideals", work_limit=1)

    def test_large_exact_count(self):
        from math import factorial
        names = ["y"+str(i) for i in range(12)]
        recipe = dict(axes={}, inputs={"x": []}, outputs=names, equations=[[n, "x+1"] for n in names])
        src, d = generate(recipe, solver="ideals")
        self.assertEqual(d["orders"], factorial(12))
        self.assertEqual(d["count"], factorial(12)*(2**11))
        self.assertEqual(d["ideals"], 4096)
        self.assertEqual(d["logical_port_bytes"], 52)
        self.assertEqual(src.count("<<<"), 1)

    def test_device_receipts_match_current_code(self):
        records = [json.loads(line) for line in
                   (HERE / "examples/evidence/910b1.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 18)
        norm = json.loads((HERE.parent / "norm_formula.json").read_text(encoding="utf8"))
        schemes = [(example("broadcast"), 4, {}), (norm, 0, {"row": 3}), (example("edges"), 3, {}),
                   (example("identity"), 0, {}), (example("broadcast"), 0, {}), (example("fork"), 0, {})]
        for i, (recipe, index, overrides) in enumerate(schemes):
            _, plan = generate(recipe, sizes=overrides, index=index)
            for n, seed in enumerate((1009, 3011, 5011)):
                row = records[3*i+n]
                self.assertEqual((row["seed"], row["device"], row["index"], row["source"]),
                                 (seed, "Ascend910B1", index, plan["source_sha256"]))
                self.assertEqual(set(row["errors"]), set(recipe["outputs"]))
                self.assertTrue(all(0 <= v <= 2e-5 for v in row["errors"].values()))

    def test_constants_and_dead_code(self):
        r = dict(axes={}, inputs={}, equations=[["x", "1.25"], ["unused", "-1"]], outputs=["x"])
        src, plan = generate(r)
        self.assertIn("1.25f", src)
        self.assertEqual(plan["stages"][0]["nodes"], ("x",))
        self.assertEqual(plan["slots"][0]["shape"], [])
        self.assertEqual(generate(r), (src, plan))
