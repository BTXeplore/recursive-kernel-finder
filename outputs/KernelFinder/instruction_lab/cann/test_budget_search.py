import argparse
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import __main__ as cli
from .budget_replay import Ledger, logical, numeric, stored, stripes
from .budget_search import Model, ScheduleDAG, budget_sweep
from .budget_study import erased, inputs_for, prepare
from .fixtures import residual
from .records import DATA, read, write_json
from .search import RegionSearch


class CANNBudgetTest(unittest.TestCase):
    def setUp(self):
        self.g = residual(2, 2, (1, 5, 17), shape=(5, 17))
        self.r = RegionSearch(self.g).enumerate()[0]

    def run_budget(self, bs, **options):
        return budget_sweep(self.g, self.r, [], bs, mode="persistent", complete=True, **options)

    def test_no_cut_or_layout_erasure(self):
        dag = ScheduleDAG(Model(self.g, self.r, [], "persistent"), 250000)
        for cap, layout_only, optimal, wrong in [(352, False, 2012, 2182), (734, True, 1332, 1672)]:
            answer = dag.single(cap)[0]
            self.assertEqual(answer["traffic_bytes"], optimal)
            self.assertEqual(erased(dag, cap, layout_only)["traffic_bytes"], wrong)
            Ledger(self.g, []).path(answer, cap)
        root = dag.frontiers()[0][dag.start]
        self.assertEqual(
            root.compare_affine(351, 1, 2012, 0), [(0, 1, "infeasible"), (1, 193, "eq"), (193, None, "lt")]
        )
        for point in root.points:
            numeric(Ledger(self.g, []), dag.plan(point), inputs_for(self.g, True))

    def test_capacity_and_error_queries_are_separate(self):
        bs = [733, 734, 351, 352, 734]
        out = self.run_budget(bs, errors=(0, 5, 100))
        self.assertEqual(out["method"], "suffix_frontier")
        rows = out["results"]
        self.assertEqual(
            [(r["capacity_bytes"], r["error_budget"]) for r in rows],
            [(b, e) for b in bs for e in (0, 5, 100)],
        )
        self.assertEqual([r.get("traffic_bytes") for r in rows[::3]], [1672, 1332, None, 2012, 1332])
        for i in range(0, len(rows), 3):
            self.assertTrue(all(r.get("stages") == rows[i].get("stages") for r in rows[i : i + 3]))
        self.assertEqual(self.run_budget([352], errors=range(16))["method"], "single_capacity_bellman")

    def test_checker_and_limits_do_not_invent_an_optimum(self):
        out = self.run_budget([352, 734], work_limit=1)
        self.assertEqual((out["status"], out["results"]), ("work_limit", []))
        d = ScheduleDAG(Model(self.g, self.r, [], "persistent"), 250000)
        pair_cut = self.run_budget([352, 734], work_limit=len(d.moves))
        self.assertEqual(pair_cut["reason"], "frontier_pair_limit")
        partial = budget_sweep(self.g, self.r, [], [0, 734, 734], complete=False, mode="persistent")
        self.assertEqual(
            [r["status"] for r in partial["results"]],
            ["unknown", "feasible_incomplete", "feasible_incomplete"],
        )
        for bad in ([], [-1], [1.5], [True]):
            with self.assertRaises(ValueError):
                self.run_budget(bad)

    def test_single_and_batched_queries_choose_the_same_physical_witness(self):
        regions, admitted, _ = prepare(self.g, read(DATA / "profiles.json"))
        dag = ScheduleDAG(Model(self.g, regions, admitted, "persistent"), 250000)
        caps = sorted({0, *(move.peak for move in dag.moves)})
        single = [budget_sweep(self.g, regions, admitted, [cap], complete=True, mode="persistent")
                  ["results"][0] for cap in caps]
        for factor in (False, True):
            batch = budget_sweep(self.g, dict(reversed(regions.items())), list(reversed(admitted)),
                                 reversed(caps), mode="persistent", complete=True, factor_evictions=factor)
            self.assertEqual(single, batch["results"][::-1])

        # The preceding stage already peaks at 544. Both final layouts tie at the
        # root, but the rows32 suffix has the smaller local peak.
        row = single[caps.index(544)]
        self.assertEqual((row["traffic_bytes"], row["peak_bytes"]), (1842, 544))
        self.assertEqual(row["stages"][-1]["layout"], "rows32")
        old = dag.forward_reference(544)[0]
        self.assertEqual(old["stages"][-1]["layout"], "dense")
        for plan in (old, row):
            Ledger(self.g, admitted).path(plan, 544)

    def test_dense_abi_padding_and_dirty_state(self):
        g = self.g
        x = np.arange(85, dtype=np.float16).reshape(5, 17)
        stripe = stripes(g, "r.0")
        padded = stored(x, stripe, "rows32")
        self.assertEqual((stripe, padded.shape), ((5, 34, 64), (5, 64)))
        self.assertEqual(logical(padded, g.values["r.0"], "rows32", stripe).tobytes(), x.tobytes())
        padded[0, -1] = 0
        with self.assertRaisesRegex(ValueError, "padding"):
            logical(padded, g.values["r.0"], "rows32", stripe)
        dag = ScheduleDAG(Model(g, self.r, [], "persistent"), 250000)
        led = Ledger(g, [])
        # Forging a port or skipping a writeback must fail even if its numerical tensor has the right shape.
        step = dag.single(734)[0]["stages"][0]
        with self.assertRaisesRegex(ValueError, "entry layout"):
            led.check(dag.start, {**step, "keep_at_entry": [("r.0", "dense")]})
        with self.assertRaisesRegex(ValueError, "byte ledger"):
            led.check(dag.start, {**step, "traffic_bytes": step["traffic_bytes"] - 1})

    def test_wrong_row_view_and_materialized_boundary(self):
        g = residual(1, 0, (10, 4), shape=(5, 8))
        reg = RegionSearch(g).enumerate()[0]
        d = ScheduleDAG(Model(g, reg, [], "persistent"), 250000)
        view = next(i for i, n in enumerate(g.nodes) if n.op == "view")
        self.assertFalse(
            any(m.stage.layout == "rows32" and m.stage.start <= view < m.stage.stop for m in d.moves)
        )
        dense = ScheduleDAG(Model(g, reg, [], "materialized"), 250000)
        self.assertTrue(
            all(not m.keep and not m.target[1] and m.stage.layout == "dense" for m in dense.moves)
        )

    def test_live_rstd_and_dirty_spill_replay(self):
        g = self.g
        outputs = g.outputs
        (rstd,) = g.emit("outside", "cast", "r.1", dtype="f32")
        g.observe(*outputs, rstd)
        dag = ScheduleDAG(Model(g, RegionSearch(g).enumerate()[0], [], "persistent"), 250000)
        led = Ledger(g, [])
        tables, _ = dag.frontiers()
        prefix = {dag.start: ()}
        exercised = set()
        for state, ids in dag.outgoing.items():
            for i in ids:
                m = dag.moves[i]
                path = (*prefix[state], i)
                prefix.setdefault(m.target, path)
                dirty = any(p not in dict(m.keep) and p not in g.outputs for p, _ in state[1])
                for label, use in (("two_live_ports", len(state[1]) >= 2), ("dirty_writeback", dirty)):
                    if not use or label in exercised:
                        continue
                    full = (*path, *tables[m.target].points[0][2])
                    cost = sum(dag.moves[j].traffic for j in full)
                    peak = max(dag.moves[j].peak for j in full)
                    plan = dag.plan((cost, peak, full))
                    led.path(plan, peak)
                    numeric(led, plan, inputs_for(g, True))
                    exercised.add(label)
        self.assertEqual(exercised, {"two_live_ports", "dirty_writeback"})

    def test_finder_command_and_program_identity(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "graph.json"
            write_json(p, self.g.record())
            parser = argparse.ArgumentParser()
            cli.add_arguments(parser)
            args = parser.parse_args(
                [
                    "search",
                    str(p),
                    "--capacity-budgets",
                    "351",
                    "734",
                    "--memory-model",
                    "persistent",
                    "--error-budgets",
                    "0",
                    "9",
                    "--partition",
                    "--soc",
                    "Ascend910B",
                ]
            )
            capture = StringIO()
            with redirect_stdout(capture):
                cli.execute(args)
            out = json.loads(capture.getvalue())
            self.assertEqual(out["rkf_lowerings"]["status"], "checked")
            self.assertTrue(out["partitions"])
            named = {entry["id"] for entry in out["rkf_lowerings"]["admitted"]}
            stage_ids = {s["implementation"] for s in out["budget_search"]["results"][-1]["stages"]}
            self.assertTrue(stage_ids <= named | {"source/ordered", "source/ordered-rows"})
            self.assertEqual(out["budget_search"]["results"][-1]["traffic_bytes"], 1332)


if __name__ == "__main__":
    unittest.main()
