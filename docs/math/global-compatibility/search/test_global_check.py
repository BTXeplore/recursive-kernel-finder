"""CPU tests. Synthetic records live in memory and are never published as device data."""
import json
from copy import deepcopy
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge
import global_check as audit
import compat_0731 as standalone
import transfer
sys.path.pop(0)


def zeros(side):
    return [0.0]*4 + [0.0 if side in "AD" else None, 0.0 if side in "CD" else None]


def fixture(seed, reversal=False):
    rng = random.Random(seed)
    order = list(bridge.ORDER)
    samples = []
    for i in range(-10, 51):
        rng.shuffle(order)
        if i < 0:
            continue
        times = dict.fromkeys(order, 110)
        # med(C/G)=0.5 < med(M/G)=0.7, yet med(C/M)=9/8 in the reversal.
        times.update(gold=100, mirror=[30, 70, 80][i % 3] if reversal else 95,
                     dl2=[40, 50, 90][i % 3])
        samples.append(dict(order=order[:], us=times))
    return dict(seed=seed, m=96, sides=bridge.SIDES, boundary="projection_proxy_85",
                samples=samples, deltas={tag: [zeros(s) for s in bridge.SIDES] for tag in bridge.ORDER[1:]})


class TestCompatibility(unittest.TestCase):
    def test_actual_screen(self):
        base = Path(__file__).resolve().parents[1]
        screen = base/"screen"
        result = audit.audit(screen, lock=base/"LOCK.json")
        self.assertTrue(result["lock_matches"])
        self.assertEqual(result["nominee_after_both_timing_checks"], ["row2"])
        self.assertEqual(result["suites"], dict(edge=100, cover=288, dirty=30, fuzz=109))
        self.assertEqual(result["bytecheck"]["arms"], 10)
        for arm in result["single_arm"].values():
            self.assertEqual(arm["invariants"]["normal_failures"], 0)
            self.assertEqual(arm["invariants"]["extreme_failures"], 6)
        observed = transfer.diagnose(screen)
        self.assertEqual([r["best_among_six"] for r in observed["proxy"]], ["row2", "row2", "row4"])
        cold, hot = (observed["tables"][mode] for mode in ("cold", "hot"))
        self.assertEqual(cold["deleted_round_winners"], dict(dec256=115, row2=10))
        self.assertEqual(hot["deleted_round_winners"], dict(dl1=55, dl2=63, row2=7))
        self.assertEqual(hot["weighted_nominee_minus_winner"], 1825200)
        self.assertEqual(sum(r["nominee_wins"] for r in hot["chain_nominee_minus_winner"]), 153)
        self.assertEqual(cold["weighted_nominee_minus_winner"], 3486000)
        self.assertEqual(sum(r["nominee_wins"] for r in cold["chain_nominee_minus_winner"]), 102)

    def test_recorded_build(self):
        meta = audit.load((bridge.SCREEN/"direct.json").read_bytes())
        controls = audit.load((bridge.SCREEN/"controls.json").read_bytes())
        self.assertEqual(audit.metadata(meta, controls), meta["binaries"])
        # Even coordinated edits to both metadata records must fail the independent frozen hashes.
        for key in ("sources", "binaries"):
            tag = "dl3"
            name = next(iter(meta[key][tag]))
            changed, also_changed = deepcopy(meta), deepcopy(controls)
            changed[key][tag][name] = also_changed[key][tag][name] = "c"*64
            with self.assertRaises(ValueError):
                audit.metadata(changed, also_changed)
        meta["tests"]["bytes3"] = 1
        with self.assertRaises(ValueError):
            audit.metadata(meta)

    def test_service_identity(self):
        # Synthetic in-memory labels only, never substitute these for the optional service evidence.
        binaries = deepcopy(bridge.PINS["binaries"])
        def mapped(path):
            arm = "gold" if path.parent.name.startswith("g") else "row2"
            records = {"graph.json":dict(namespace="mk_p0_3" if arm=="gold" else "rkf_"+arm,
                                         topology=bridge.expected_topology(),
                                         backbone_sha256={str(i):"a"*64 for i in range(8)}),
                       "summary.json":dict(tag=arm), "boot.json":dict(bin=bridge.PINS["binaries"][arm])}
            return json.dumps(records[path.name]).encode()
        with patch.object(Path, "read_bytes", mapped):
            self.assertEqual(audit.service_identity(Path("."), "row2", binaries)["candidate"], "row2")
            with self.assertRaises(ValueError):
                audit.service_identity(Path("."), "other", binaries)
            binaries["row2"] = binaries["gold"]
            with self.assertRaises(ValueError):
                audit.service_identity(Path("."), "row2", binaries)

    def test_bytecases(self):
        data = [dict(rows=m, side=s, arms={t: dict(bits=[True]*6, inputs=True)
                                         for t in standalone.BYTE_TAGS})
                for m in standalone.BYTE_ROWS for s in "ABCD"]
        self.assertEqual(standalone.bytecases(data)["cases_per_arm"], 76)
        for bad in (False, 1):
            data[-1]["arms"]["dl3"]["bits"][5] = bad
            with self.assertRaises(ValueError):
                standalone.bytecases(data)
        data[-1]["arms"]["dl3"]["bits"][5] = True
        data[1]["arms"]["gold"]["inputs"] = False
        with self.assertRaises(ValueError):
            standalone.bytecases(data)

    def test_integer_cost_table(self):
        edges = []
        for i, side in enumerate("ABC"):
            times = {tag: [3.0001]*5 for tag in standalone.EDGE_TAGS}
            times[["dl1", "dl2", "dl3"][i]] = [1.0001]*5
            edges.append(dict(m=96, side=side, profile="normal", graph=True, repeat=1, seed=73223+i,
                              errors={t: zeros(side) for t in bridge.TAGS}, cold=times))
        result = standalone.table(edges)
        self.assertEqual(result["shared_winners"], ["dl1"])
        self.assertEqual(result["independent_cost"], 85*10001)
        self.assertEqual(result["gap"], (40+2)*20000)
        # An optional development checkout allows the independent DP to verify the same input.
        target = bridge.ROOT.parent.parent.parent/"outputs/KernelFinder"
        if (target/"service_model/compatibility.py").is_file():
            sys.path.insert(0, str(target))
            from service_model.compatibility import solve
            sys.path.pop(0)
            answer = standalone.crosscheck(result, solve)
            self.assertEqual(answer["usage"]["UB"], 196096)
            for row in edges:
                row["cold"]["row2"] = row["cold"]["row4"] = [0.9999]*5
            answer = standalone.crosscheck(standalone.table(edges), solve)
            self.assertEqual((answer["optimal_count"], answer["gap"]), (2, 0))
        edges[1]["cold"]["dl2"][3] = 0.12345
        with self.assertRaises(ValueError):
            standalone.table(edges)

    def test_gold_and_direct(self):
        result = bridge.sources()
        self.assertEqual(result["source_reconstruction"]["status"], "skipped")
        self.assertEqual(result["reader_edges_by_slot"], [85,85,85,128,43,2])
        self.assertEqual(result["dl2_M96_skipped_copy_payload_bytes"], 1572864)
        self.assertEqual(set(result["per_worker"]["feasible"]), set(bridge.TAGS))

    def test_common_deployment(self):
        examples = bridge.counterexamples()
        self.assertEqual(examples["pair_choices"], [["dl3"], ["dl2"], ["row4"]])
        self.assertEqual(examples["shared_choice"], [])
        self.assertEqual(examples["triple_overflow"], {"UB":64})
        self.assertEqual(bridge.join([{"dl2"}, {"row4", "dl2"}], [("t", "UB", 512)]*3)["feasible"], ["dl2"])
        with self.assertRaises(ValueError):
            bridge.join([{"dl2"}], [("t", "UB", 256), ("t", "UB", 512)])
        self.assertFalse(bridge.join([{"dl2"}], [("x", "L1", 32)])["feasible"])

    def test_lanes(self):
        # Bare numeric operands only. Adapted directly to the model checked during private reconstruction.
        row = [(0, 0, 16, 4, [1, 1, 0, 4, 4, 1]), (16, 16, 16, 4, [1, 1, 0, 4, 4, 1])]
        col = (0, 32, 32, 2, [1, 1, 1, 4, 8, 8])
        bridge.validate_lanes(row, col)
        with self.assertRaises(ValueError):
            bridge.validate_lanes(row, (0, 32, 32, 2, [1, 1, 1, 3, 8, 8]))
        row[0][-1][2] = 1
        with self.assertRaises(ValueError):
            bridge.validate_lanes(row, col)

    def test_auxiliary_export(self):
        graph = dict(topology=bridge.expected_topology(), backbone_sha256={str(i):"f"*64 for i in range(8)})
        bridge.topology(graph)
        graph["topology"]["aux_indices"] = [81]
        with self.assertRaises(ValueError):
            bridge.topology(graph)

    def test_mirror_reversal(self):
        result = audit.probe([fixture(seed, True) for seed in bridge.SEEDS])
        self.assertTrue(result["frozen"]["proxy_confirmed"])
        self.assertEqual(result["frozen"]["scores"][1]["dl2"]["over_mirror"], "9/8")
        self.assertEqual(result["nominee_beats_mirror_paired"], [False, False])
        self.assertEqual(result["nominee_after_both_timing_checks"], [])

    def test_nominee_frozen(self):
        records = [fixture(seed) for seed in bridge.SEEDS]
        self.assertEqual(audit.probe(records)["nominee_after_both_timing_checks"], ["dl2"])
        for sample in records[1]["samples"]:
            sample["us"].update(dl2=120, dl3=1)
        result = audit.probe(records)
        self.assertEqual(result["frozen"]["nominee"], "dl2")
        self.assertEqual(result["nominee_after_both_timing_checks"], [])

    def test_chain_corruption(self):
        for i, slot, bad in [(83, 5, None), (81, 5, False), (1, 4, 0), (84, 2, 1e-12)]:
            records = [fixture(seed) for seed in bridge.SEEDS]
            records[1]["deltas"]["dl2"][i][slot] = bad
            with self.assertRaises(ValueError):
                audit.probe(records)
        for bad in (True, False, None, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                audit.outputs([0]*5+[bad], "D")
        with self.assertRaises(ValueError):
            audit.load('{"dl2":1,"dl2":2}')

    def test_reject_timing_order(self):
        records = [fixture(seed) for seed in bridge.SEEDS]
        records[0]["samples"][50]["order"].reverse()
        with self.assertRaises(ValueError):
            audit.probe(records)

    def test_frozen_cases(self):
        old = bridge.SCREEN
        for arm in ("mirror", "dl2", "row4"):
            data = audit.rows(old/f"fixed{arm}3/frozen.jsonl")
            self.assertEqual(audit.fixed(data, arm)["timed"], 31)
            inv = audit.rows(old/f"invariant{arm}3/inv.jsonl")
            self.assertEqual(audit.invariants(inv)["probes"], 70)
            inv[0] = inv[1]
            with self.assertRaises(ValueError):
                audit.invariants(inv)

    def test_cases(self):
        records = {}
        for name, seed, cases in audit.suites():
            data = []
            for j, (m, side, profile, graph) in enumerate(cases):
                row = dict(m=m, side=side, profile=profile, seed=seed+j, graph=graph, repeat=1,
                           errors={t: zeros(side) for t in bridge.TAGS})
                if name == "edge":
                    for mode in ("cold", "hot"):
                        row[mode] = {t: [1.0]*5 for t in ("gold", *bridge.TAGS)}
                data.append(row)
            records[name+".jsonl"] = data
        with patch.object(audit, "rows", side_effect=lambda path: records[path.name]):
            self.assertEqual(audit.cases(Path(".")), dict(edge=100, cover=288, dirty=30, fuzz=109))
            records["cover.jsonl"][-1]["errors"]["mirror"][5] = None
            with self.assertRaises(ValueError):
                audit.cases(Path("."))


if __name__ == "__main__":
    unittest.main()
