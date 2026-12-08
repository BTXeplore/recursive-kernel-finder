"""Check that reusing moves after eviction preserves concrete suffixes."""

import unittest

from .budget_replay import Ledger
from .budget_search import FactoredScheduleDAG, Model, ScheduleDAG, budget_sweep
from .budget_study import LIMIT
from .cut_study import observe, suffix_values, value
from .fixtures import residual
from .search import RegionSearch


class CutStateTest(unittest.TestCase):
    def setUp(self):
        self.g = residual(2, 2, (1, 5, 17), shape=(5, 17))
        self.regions = RegionSearch(self.g).enumerate()[0]
        self.model = Model(self.g, self.regions, [], "persistent")

    def test_every_suffix_witness_and_all_budget_values(self):
        raw = ScheduleDAG(self.model, LIMIT)
        expected = suffix_values(raw)
        actual = FactoredScheduleDAG(self.model, LIMIT)
        tables, _ = actual.frontiers()
        self.assertEqual(set(tables), set(expected))
        ledger = Ledger(self.g, [])
        for state, points in expected.items():
            with self.subTest(state=state):
                self.assertEqual(tuple((p, c) for c, p, _ in tables[state].points), points)
                for point in tables[state].points:
                    plan = actual.plan(point, state=state)
                    current = state
                    for step in plan["stages"]:
                        current = ledger.check(current, step)
                    self.assertEqual(current, raw.end)
                    self.assertEqual(sum(m["traffic_bytes"] for m in plan["stages"]), point[0])
                    self.assertEqual(max((m["peak_bytes"] for m in plan["stages"]), default=0), point[1])

    def test_no_same_cut_complete_value_equivalence(self):
        raw = ScheduleDAG(self.model, LIMIT)
        result = observe(raw, True)
        self.assertEqual((result["interfaces"], result["all_budget_value_classes"]), (17, 17))
        self.assertEqual(result["fixed_budget_value_classes"]["544"], 11)
        dense = (1, (("n1.0", "dense"),))
        padded = (1, (("n1.0", "rows32"),))
        points = suffix_values(raw)
        self.assertEqual([value(points[s], 448)[0] for s in (dense, padded)], [2012, 1672])
        self.assertEqual([value(points[s], 734)[0] for s in (dense, padded)], [992, 1332])

    def test_spill_uses_logical_bytes_and_global_copy_status(self):
        # n1.0 is a 5x17 FP16 tensor. A padded resident copy occupies 320 bytes,
        # but evicting it writes the same 170 logical bytes as the dense layout.
        for public, charge in ((False, 170), (True, 0)):
            graph = residual(2, 2, (1, 5, 17), shape=(5, 17))
            if public:
                graph.observe(*graph.outputs, "n1.0")
            regions = RegionSearch(graph).enumerate()[0]
            dag = FactoredScheduleDAG(Model(graph, regions, [], "persistent"), LIMIT)
            ledger = Ledger(graph, [])
            empty = (1, ())
            for layout in ("dense", "rows32"):
                incoming = (1, (("n1.0", layout),))
                with self.subTest(public=public, layout=layout):
                    self.assertIn((empty, charge), dag.choices[incoming])
                    self.assertTrue(dag.outgoing[empty])
                    for move_id in dag.outgoing[empty]:
                        move = dag.moves[move_id]
                        cost = move.traffic + charge
                        step = dag.plan((cost, move.peak, (move_id,)), state=incoming)["stages"][0]
                        self.assertEqual(step["traffic_bytes"], cost)
                        self.assertEqual(step["peak_bytes"], move.peak)
                        self.assertEqual(ledger.check(incoming, step), move.target)

    def test_incomplete_and_duplicate_queries(self):
        for complete in (False, True):
            kwargs = dict(complete=complete, errors=(17, 0), mode="persistent")
            calls = [budget_sweep(self.g, self.regions, [], [734, 351, 734],
                                  factor_evictions=mode, **kwargs) for mode in (False, True)]
            self.assertEqual(calls[0]["results"], calls[1]["results"])
            self.assertEqual([x["capacity_bytes"] for x in calls[1]["results"]], [734, 734, 351, 351, 734, 734])

    def test_subset_reuse_preserves_logical_counts_and_ties(self):
        outputs = self.g.outputs
        (rstd,) = self.g.emit("outside", "cast", "r.1", dtype="f32")
        self.g.observe(*outputs, rstd)
        regs = RegionSearch(self.g).enumerate()[0]
        raw = ScheduleDAG(Model(self.g, regs, [], "persistent"), LIMIT)
        self.assertTrue(any(len(s[1]) >= 2 for s in raw.outgoing))
        caps = sorted({0, *(m.peak for m in raw.moves)})
        args = (self.g, regs, [], caps)
        base = budget_sweep(*args, mode="persistent", complete=True, factor_evictions=False)
        new = budget_sweep(*args, mode="persistent", complete=True)
        self.assertEqual(base["results"], new["results"])
        self.assertEqual(new["transitions"], len(raw.moves))
        self.assertEqual(new["states"], len(raw.outgoing))
        self.assertLess(new["stored_stage_templates"], len(raw.moves))
        self.assertEqual(new["score_extensions"],
                         new["direct_score_extensions"] + new["eviction_score_extensions"])
