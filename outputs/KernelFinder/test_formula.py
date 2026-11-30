import itertools
import json
from pathlib import Path
import random
import unittest

from formula import derive


GEMMA = json.loads(Path(__file__).with_name("norm_formula.json").read_text(encoding="utf-8"))


def coordinates(axes, dims):
    return itertools.product(*(range(dims[a]) for a in axes))


def decoded(report, name, point):
    result = set()
    for source, masks in report["output_reads"][name].items():
        axes = report["input_axes"][source]
        for coords in coordinates(axes, report["axis_sizes"]):
            cell = dict(zip(axes, coords))
            if any(all(cell[a] == point[a] for a in mask) for mask in masks):
                result.add((source, coords))
    return result


class FormulaTests(unittest.TestCase):
    def test_real_formula_all_cells(self):
        for rows, cols in ((1, 1), (2, 3), (3, 4)):
            out = derive(GEMMA, {"row": rows, "feature": cols})
            self.assertEqual(out["reduction_depth"], {"r": 1, "y": 2})
            self.assertEqual([(e["axis"], e["group_axes"]) for e in out["reductions"]],
                             [("feature", ["row"])] * 2)
            for i, j in itertools.product(range(rows), range(cols)):
                point = {"row": i, "feature": j}
                xs = {("x", (i, k)) for k in range(cols)}
                self.assertEqual(decoded(out, "r", point), xs | {("w1", (j,)), ("skip", (i, j))})
                self.assertEqual(decoded(out, "y", point), xs | {("w2", (j,))}
                                 | {("w1", (k,)) for k in range(cols)}
                                 | {("skip", (i, k)) for k in range(cols)})

    def test_cuts_and_dead_values(self):
        recipe = {**GEMMA, "equations": [*GEMMA["equations"], ["unused", "sum(x, 'row')"]]}
        out = derive(recipe, {"row": 724})
        cuts = out["cuts"]
        self.assertEqual([c["suffix_needs"] for c in cuts], [["s"], ["u"], ["r"], ["r", "t"]])
        self.assertEqual([c["outputs_already_produced"] for c in cuts], [[], [], ["r"], ["r"]])
        self.assertEqual(cuts[0]["shared_input_elements"], 724 * 3840)
        self.assertEqual(cuts[0]["crossing_elements"], 724)
        n = 724 * 3840
        self.assertEqual([c["extra_logical_access_elements_vs_fused"] for c in cuts],
                         [n + 2 * 724, 2 * n, n, n + 2 * 724])
        self.assertEqual(out["minimum_cuts_after"], {"crossing_elements": ["s"],
                         "extra_logical_access_elements_vs_fused": ["r"]})
        self.assertEqual([e["in"] for e in out["reductions"]], ["s", "t"])
        reduced = derive({**recipe, "outputs": ["y"]})
        self.assertTrue(all(c["outputs_already_produced"] == [] for c in reduced["cuts"]))
        self.assertEqual(reduced["cuts"][2]["extra_logical_access_elements_vs_fused"], 2 * 3840)

    def test_external_output_without_suffix_users(self):
        recipe = {"axes": {"i": 4}, "inputs": {"x": ["i"]},
                  "equations": [["early", "x + 1"], ["late", "x - 1"]], "outputs": ["early", "late"]}
        cut, = derive(recipe)["cuts"]
        self.assertEqual(cut["outputs_already_produced"], ["early"])
        self.assertEqual(cut["suffix_needs"], [])
        self.assertEqual(cut["extra_logical_access_elements_vs_fused"], 4)

    def test_cross_is_not_whole_matrix(self):
        recipe = {"axes": {"i": 3, "j": 4}, "inputs": {"x": ["i", "j"]},
                  "equations": [["y", "sum(x, 'i') + sum(x, 'j')"]], "outputs": ["y"]}
        out = derive(recipe)
        self.assertEqual(out["reduction_depth"]["y"], 1)
        self.assertEqual(out["output_reads"]["y"]["x"], [["i"], ["j"]])
        self.assertEqual(decoded(out, "y", {"i": 2, "j": 1}),
                         {("x", (i, j)) for i in range(3) for j in range(4) if i == 2 or j == 1})

    def test_matrix_product(self):
        recipe = {"axes": {"i": 2, "j": 3, "k": 4}, "inputs": {"a": ["i", "k"], "b": ["k", "j"]},
                  "equations": [["z", "sum(a * b, 'k')"]], "outputs": ["z"]}
        out = derive(recipe)
        for i, j in itertools.product(range(2), range(3)):
            self.assertEqual(decoded(out, "z", {"i": i, "j": j}),
                             {("a", (i, k)) for k in range(4)} | {("b", (k, j)) for k in range(4)})

    def test_generated_graphs_against_concrete_tagged_cells(self):
        # Execute finite tensors of tagged elements. Each primitive unions the tags it touches.
        rng = random.Random(2441)
        dims = {"i": 2, "j": 3, "k": 2}
        inputs = {"a": ["i", "j"], "b": ["j", "k"], "c": ["k"], "d": []}
        for case in range(100):
            shapes = inputs.copy()
            cells = {name: {p: {(name, p)} for p in coordinates(axes, dims)} for name, axes in inputs.items()}
            equations = []
            parents = {}
            for step in range(7):
                name = f"v{step}"
                a, b = rng.choices(list(shapes), k=2)
                if shapes[a] and rng.randrange(2):
                    axis = rng.choice(shapes[a])
                    axes = [k for k in shapes[a] if k != axis]
                    equations.append([name, f"mean({a}, '{axis}')"])
                    parents[name] = {a}
                    cells[name] = {p: set() for p in coordinates(axes, dims)}
                    for p, tags in cells[a].items():
                        key = tuple(v for k, v in zip(shapes[a], p) if k != axis)
                        cells[name][key].update(tags)
                else:
                    axes = [k for k in dims if k in shapes[a] or k in shapes[b]]
                    equations.append([name, f"{a} + {b}"])
                    parents[name] = {a, b}
                    cells[name] = {}
                    for p in coordinates(axes, dims):
                        point = dict(zip(axes, p))
                        cells[name][p] = (cells[a][tuple(point[k] for k in shapes[a])]
                                          | cells[b][tuple(point[k] for k in shapes[b])])
                shapes[name] = axes
            outputs = [v for v, _ in equations]
            report = derive({"axes": dims, "inputs": inputs, "equations": equations, "outputs": outputs})
            for name in outputs:
                for p, tags in cells[name].items():
                    self.assertEqual(decoded(report, name, dict(zip(shapes[name], p))), tags, (case, name, p))
            # Independently account for each stage reading external operands and writing live results.
            exported = set(rng.sample(outputs, 3))
            sliced = derive({"axes": dims, "inputs": inputs, "equations": equations, "outputs": sorted(exported)})
            steps = [s["name"] for s in sliced["steps"]]
            def io(stage, required):
                reads = set().union(*(parents[v] for v in stage)) - stage
                return sum(len(cells[v]) for v in reads) + sum(len(cells[v]) for v in stage & required)
            fused_io = io(set(steps), exported)
            for index, cut in enumerate(sliced["cuts"], 1):
                left, right = set(steps[:index]), set(steps[index:])
                crossing = left & set().union(*(parents[v] for v in right))
                self.assertEqual(set(cut["suffix_needs"]), crossing)
                self.assertEqual(cut["extra_logical_access_elements_vs_fused"],
                                 io(left, exported | crossing) + io(right, exported) - fused_io)

    def test_invalid_and_passthrough(self):
        for expr in ("x[0]", "unknown + x", "mean(x, 'absent')", "foo(x)", "1e999"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                derive({**GEMMA, "equations": [["r", expr]], "outputs": ["r"]})
        for override in ({"missing": 2}, {"row": 0}):
            with self.assertRaises(ValueError):
                derive(GEMMA, override)
        out = derive({**GEMMA, "equations": [], "outputs": ["x"]})
        self.assertEqual(out["output_reads"]["x"], {"x": [["row", "feature"]]})


if __name__ == "__main__":
    unittest.main()
