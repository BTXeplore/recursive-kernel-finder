"""Adversarial checks for constrained plans, paired selection and evidence reuse."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from formula import order_recipe
from formula_cuda import lower
from instruction_lab.planner import plan_auto, buffer_shapes
from instruction_lab.reference import evaluate, make_inputs
from instruction_lab.plan_audit import audit
from instruction_lab.witness_feedback import WitnessFeedbackStore, DisasmWitness
from plan_selection import select


GEMMA = json.loads(Path(__file__).with_name("norm_formula.json").read_text())
SIZES = {"row": 2, "feature": 64}


class Limits(unittest.TestCase):
    def test_auto_cap_applies_to_exhaustive_and_dp(self):
        for maximum, budget, expected in [(1, 1, 1), (2, 5, 5), (2, 4, 4), (3, 11, 11)]:
            _, stages, plans, costs, _ = plan_auto(GEMMA, SIZES, budget, maximum)
            self.assertEqual(len(plans), expected)
            self.assertEqual(set(plans), set(costs))
            self.assertEqual(set(stages), {s for chain in plans.values() for s in chain})
            self.assertTrue(all(len(chain) <= maximum for chain in plans.values()))
        for kw in [dict(max_plans=0), dict(max_kernels=0), dict(launch_penalty_elements=-1)]:
            with self.assertRaises(ValueError):
                plan_auto(GEMMA, SIZES, **kw)

    def test_dependency_order_preserves_shared_producers_and_outputs(self):
        source = {**GEMMA, "inputs": {"x": ["row", "feature"]},
                  "equations": [["a", "x * x"], ["b", "a + x"], ["c", "a - x"],
                                ["d", "b * x"], ["e", "c * x"], ["dead", "x + x"]],
                  "outputs": ["d", "e"]}
        ordered = order_recipe(source, "dependency")
        self.assertEqual([name for name, _ in ordered["equations"]], list("abdce"))
        self.assertEqual(len(source["equations"]), 6)
        host = make_inputs(source, SIZES, 1009)
        answers = []
        for r in (source, ordered):
            report, _, plans, _, _ = plan_auto(r, SIZES)
            self.assertEqual(len(plans), 16)
            self.assertEqual(len(lower(r, SIZES)[-1]), 16)
            answers.append(evaluate(r, SIZES, buffer_shapes(r, report), host))
        for key in source["outputs"]:
            self.assertEqual(list(answers[0][key]), list(answers[1][key]))
        with self.assertRaises(ValueError):
            order_recipe({**source, "equations": [["a", "a + x"]]}, "dependency")

    def test_bound_cache_and_replaced_witness(self):
        bad = DisasmWitness(120, 256, 0, 64, 2, 4, 1, 1, 2, 100)
        good = DisasmWitness(40, 256, 0, 0, 0, 1, 1, 1, 1, 40)
        stage = "stage_0_5"
        for store in (WitnessFeedbackStore(), WitnessFeedbackStore(recipe=GEMMA, sizes=SIZES),
                      WitnessFeedbackStore(recipe=GEMMA, sizes=SIZES, schedules=[("a", 256), ("b", 256)])):
            store.ingest_witness(stage, "a", bad)
            self.assertIn(stage, plan_auto(GEMMA, SIZES, witness_store=store)[2])
        store.ingest_witness(stage, "b", bad)
        with TemporaryDirectory() as temp:
            tmp = store.save(Path(temp) / "cache.json")
            store = WitnessFeedbackStore.load(tmp)
        self.assertNotIn(stage, plan_auto(GEMMA, SIZES, witness_store=store)[2])
        self.assertFalse(store.matches(GEMMA, SIZES, "ascend_910c"))
        self.assertIn(stage, plan_auto(GEMMA, SIZES, witness_store=store, dtype_bits=16)[2])
        changed = deepcopy(GEMMA)
        changed["equations"][2][1] = "u - skip"
        for r, sizes in [(changed, SIZES), ({**GEMMA, "outputs": ["y"]}, SIZES),
                         (GEMMA, {**SIZES, "row": 1}), (GEMMA, {**SIZES, "feature": 128})]:
            self.assertIn(stage, plan_auto(r, sizes, witness_store=store)[2])
        store.ingest_witness(stage, "a", good)
        self.assertIsNone(store.lookup(stage, "a", 256)[1])
        self.assertIn(stage, plan_auto(GEMMA, SIZES, witness_store=store)[2])

    def test_archived_pair_and_budget_replay(self):
        results = audit()
        self.assertEqual(results["4070ti_cuda"]["control"], "stage_0_1/stage_1_5")
        self.assertEqual(len(results), 5)
        self.assertEqual(results["4060_cuda"]["selected"], "stage_0_4/stage_4_5")
        for result in results.values():
            self.assertEqual(result["budgets"][2]["best_in_subset_gap_pct"], 0)
            self.assertEqual(result["budgets"][0]["status"], "uncontested")


class Selection(unittest.TestCase):
    def record(self):
        def candidate(segments, first, held):
            return {"segments": segments, "trials": [
                {"seed": 1, "samples_us": [first] * 5}, {"seed": 2, "samples_us": [held] * 5}]}
        return {"shape": SIZES, "block": 32, "validation": {"seeds": [1, 2]},
                "stages": {k: {"reads": [], "writes": []} for k in ("abc", "a", "b", "c", "ab", "bc")},
                "candidates": {"abc": candidate([list("abc")], 5, 9.8),
                               "a/bc": candidate([["a"], list("bc")], 7, 10),
                               "ab/c": candidate([list("ab"), ["c"]], 8, 3),
                               "a/b/c": candidate([["a"], ["b"], ["c"]], 20, 30)}}

    def test_frozen_control_and_subset_without_anchors(self):
        r = self.record()
        decision = select(r)
        self.assertEqual(decision["status"], "retained_baseline")
        self.assertEqual(decision["selected"], "a/bc")
        self.assertGreater(decision["selected_vs_split"][0]["median_gain_pct"], 60)
        del r["candidates"]["abc"], r["candidates"]["a/b/c"]
        self.assertEqual(select(r)["status"], "baseline_selected")
        del r["candidates"]["ab/c"]
        self.assertEqual(select(r)["status"], "uncontested")
        self.assertFalse(select(r)["confirmation"])

    def test_corrupt_samples_and_missing_pairs_rejected(self):
        for value in [0, float("nan"), float("inf"), -1, True]:
            r = self.record()
            r["candidates"]["ab/c"]["trials"][0]["samples_us"][2] = value
            with self.assertRaises(ValueError):
                select(r)
        for mutate in [lambda t: t.pop(), lambda t: t.append(t[0]), lambda t: t[0]["samples_us"].pop()]:
            r = self.record()
            mutate(r["candidates"]["abc"]["trials"])
            with self.assertRaises(ValueError):
                select(r)


class DeviceContracts(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_device_ties_and_reader_corruption(self):
        import torch
        from instruction_lab.npu_scout_runner import _rank_prefix, _hash_reader_port, _ports_match

        scores, ids = _rank_prefix(torch.tensor([5., 4., 5.]), torch.tensor([2, 0, 1]), 2, 3)
        self.assertEqual(ids.tolist(), [1, 2])
        expected = [_hash_reader_port([(1, 5, (3, 0)), (2, 5, (-1, -3))])]
        ports = {0: (ids, scores, torch.tensor([3, -1]), torch.tensor([0, -3]))}
        self.assertTrue(_ports_match(ports, expected, [0]))
        ports[0][2][0] = 0
        self.assertFalse(_ports_match(ports, expected, [0]))
        self.assertFalse(_ports_match({}, expected, [0]))

    def test_incomplete_e2e_evidence_never_promoted(self):
        from cerebellum import audit_e2e
        a = {"tiers": {"a": {"tps_rounds": [5, 6], "step_rate": 7}}, "formal_jit_delta": 0}
        b = {"tiers": {"a": {"tps_rounds": [7, 8], "step_rate": 9}}, "formal_jit_delta": 0,
             "peak_hbm_mib": 1000, "logits_parity": {"prefix_chosen_mean": 0.0,
                                                     "tok0_top5_median": 0.0, "tok0_argmax_match_rate": 1}}
        for key in b:
            incomplete = {k: v for k, v in b.items() if k != key}
            self.assertEqual(audit_e2e(a, incomplete, baseline_label="native")["verdict"], "REJECTED_FAIL_CLOSED")
        b["tiers"]["b"] = b["tiers"]["a"]
        self.assertEqual(audit_e2e(a, b, baseline_label="native")["verdict"], "REJECTED_FAIL_CLOSED")
