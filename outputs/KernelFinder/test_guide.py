"""Public navigation must find existing implementations without starting an experiment."""
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from cerebellum import guide, demo, invoke
from cerebellum.maintenance import check_index, check_modules, implementation_files
from cerebellum.topics import TOPICS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class GuideTests(unittest.TestCase):
    def test_find_task_and_entry(self):
        queries = {
            "自动发现": "boundaries", "联合融合边界": "boundaries",
            "反汇编": "feedback", "通信": "communication", "精度": "precision",
            "张量渐近谱": "tensor", "依赖": "dependencies", "consumer.readout": "rewrite",
            "verify_interfaces": "dependencies", "DeepSeek": "models", "MFlashKV": "memory",
            "outputs/KernelFinder/cerebellum/feedback.py": "feedback", "quantization": "precision",
            "instruction_lab/collective_handoff.py": "communication", "Gloo": "communication",
            "instruction_lab.cann.budget_search": "cann", "PTX": "codegen",
        }
        for query, key in queries.items():
            with self.subTest(query=query):
                hit = invoke("rkf_guide", {"query": query})["detail"]
                self.assertEqual(hit["id"], key)
                self.assertTrue(hit["scope"] and hit["entries"] and hit["tests"])
        self.assertFalse(guide("zzz-unused-topic")["matches"])
        self.assertGreater(len(guide("rkf_replay_evidence")["matches"]), 1)
        shared = guide("rkf_plan_readout")
        self.assertIsNone(shared["detail"])
        self.assertEqual({row["id"] for row in shared["matches"]}, {"rewrite", "codegen"})
        self.assertIn("instruction_lab/seven_axis.py", guide("search")["detail"]["lab"])
        self.assertIn("instruction_lab/tensor_factors.py", guide("tensor")["detail"]["core"])

    def test_coverage_and_drift(self):
        result = check_index()
        self.assertTrue(result["ok"], result)
        files = implementation_files(HERE)
        renamed = replace(TOPICS[0], entries=("formula:renamed_derive", *TOPICS[0].entries[1:]))
        errors = check_modules((renamed, *TOPICS[1:]), files | {"instruction_lab/forgotten.py"})
        self.assertEqual(len(errors), 2)
        self.assertIn("missing entry formula:renamed_derive", errors[0])
        self.assertEqual(errors[1], "unmapped module instruction_lab/forgotten.py")

    def test_every_example(self):
        results = {}
        for topic in guide()["matches"]:
            key = topic["id"]
            request = guide(key)["detail"]["demo"]
            with self.subTest(key=key):
                rec = invoke(**request)
                self.assertFalse(rec["can_dispatch"])
                self.assertEqual(rec["topic"], key)
                self.assertTrue(rec["result"])
                results[key] = rec["result"]
        self.assertEqual(results["dependencies"]["cuts"][0]["outputs_already_produced"], ["r"])
        self.assertEqual(len(results["search"]["plans"]), 16)
        self.assertEqual(results["memory"]["evidence"], "in_memory_byte_replay")
        self.assertEqual(results["proof"]["status"], "incompatible")
        self.assertEqual(results["feedback"]["decision"], "retain_control")
        self.assertEqual(results["models"]["decision"], "retain_v21")
        self.assertEqual(results["rewrite"]["chosen"]["minimum"], 2)
        self.assertFalse(results["codegen"]["compiled"])
        self.assertIn("rkf_run", results["codegen"]["source"])

    def test_communication_contract_changes_choice(self):
        from instruction_lab.collective_handoff import choose_handoff
        report = demo("communication")
        self.assertEqual(report["evidence"], "synthetic_timings")
        args = report["example"]["arguments"]
        self.assertEqual(report["result"]["rejected"], {"scatter_local": ["equivalent_reduction"]})
        for equivalent, repeated, choice in [
            (False, None, "allreduce_slice_local"), (True, None, "scatter_local"), (True, [], None)
        ]:
            data = dict(args, equivalent_reduction=equivalent)
            if repeated is not None:
                data["repeatable_plans"] = repeated
            self.assertEqual(invoke("rkf_choose_handoff", data)["choice"], choice)
            self.assertEqual(choose_handoff(**data), choice)
        args["equivalent_reduction"] = dict(max_abs_gain=2, sum_error=3, reference_roundoff=1,
                                            candidate_roundoff=1, output_budget=7)
        self.assertEqual(invoke("rkf_choose_handoff", args)["choice"], "allreduce_slice_local")
        args["equivalent_reduction"]["output_budget"] = 8
        self.assertEqual(invoke("rkf_choose_handoff", args)["choice"], "scatter_local")
        self.assertFalse(demo("communication")["example"]["arguments"]["equivalent_reduction"])

    def test_domains_and_budget(self):
        self.assertIn("F2", demo("tensor")["result"]["excluded"])
        f2 = invoke("rkf_compare_factors", dict(domain="F2", mul_weight=20, add_weight=1))
        self.assertIn("F2", f2["valid"])
        prec = demo("precision")["result"]
        self.assertIn("proxy", prec["error_model"])
        self.assertLessEqual(prec["results"][1]["cost"], prec["results"][0]["cost"])
        for row in prec["results"]:
            self.assertLessEqual(row["err"], row["error_budget"])

    def test_bad_arguments(self):
        for name, args in [
            ("guide", {"query": "x" * 161}), ("guide", {"path": "../../"}),
            ("demo", {"topic": "../models"}), ("demo", {"topic": "ai", "file": "readme"}),
            ("plan_precision", dict(target="nvidia_sm89", budgets=[10], operators=[])),
            ("plan_precision", dict(target="nvidia_sm89", budgets=[True], operators=[])),
            ("derive", {"recipe": dict(axes={}, inputs={}, equations=[["x", "a+"]], outputs=["x"])}),
            ("compare_factors", dict(domain="fp32", mul_weight=10, add_weight=1)),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                invoke("rkf_" + name, args)

    def test_no_kernel_imports_during_discovery(self):
        script = ("from cerebellum import guide, invoke\nimport sys\n"
                  "assert guide()['matches'] == invoke('rkf_guide', {})['matches']\n"
                  "assert not {'instruction_lab', 'ascend', 'numpy', 'torch', 'cupy', 'sqlite3'} & sys.modules.keys()")
        subprocess.run([sys.executable, "-B", "-S", "-c", script], cwd=HERE, check=True)

    def test_launcher_preserves_paths_and_state(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            entry = [sys.executable, "-B", "-S", str(ROOT/"rkf.py")]
            cmd = entry + ["guide", "communication", "--json"]
            doc = json.loads(subprocess.check_output(cmd, cwd=folder))
            self.assertEqual(doc["detail"]["example"]["name"], "rkf_choose_handoff")
            self.assertEqual(list(folder.iterdir()), [])
            req = doc["detail"]["example"]
            (folder/"args.json").write_text(json.dumps(req["arguments"]))
            call = entry + ["call", req["name"], "--json", "args.json"]
            self.assertEqual(json.loads(subprocess.check_output(call, cwd=folder)), invoke(**req))
            legacy = entry + ["finder", "--state", "no-db", "derive", "--size", "row=9"]
            self.assertEqual(json.loads(subprocess.check_output(legacy, cwd=folder))["axis_sizes"]["row"], 9)
            self.assertFalse((folder/"no-db").exists())
