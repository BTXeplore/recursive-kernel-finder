from copy import deepcopy
from itertools import product
import io
import json
import unittest
from types import SimpleNamespace as Row

from .model import compare_drafts, predict_tail
from .probe import _Delivery
from .shadow import balanced_quartets, certificate, pack
from .trace import account
from ..forecast.study import ROOT, TOKENS, model_rows, pool


def toy():
    # Four waves, 12 concurrent, 128 output events per job, 8 tokens/event.
    rows = []
    for i in range(512):
        cells = [[12*(i//128)+j, 8, int(i%128 == 127)] for j in range(12)]
        rows.append([7+i, i*10, i*11, 96, 0, 12, 84, 84, 12, 0, cells])
    a = dict(total_steps=512, run="r1", drafts=6144, accepted=43008, duration_s=1)
    b = dict(before=[6, 8, 1, 7, 7], after=[518, 49160, 6145, 43015, 43015], rows=rows, run="r1")
    return a, b


class DeliveryTests(unittest.TestCase):
    def test_closed_law(self):
        result = account(*toy())
        self.assertEqual(result["output_events"], 6144)
        self.assertEqual(result["internal_gaps"]+result["pre_tail_vacancy"]+result["tail_vacancy"], 0)
        self.assertEqual(result["tail"]["actual_steps"], 127)
        self.assertEqual(result["tail"]["unconditional_lower"], 127)
        self.assertEqual(result["tail"]["common_rate_steps"], 127)

    def test_tail_sanity(self):
        for cap, n, k in product(range(1, 9), range(1, 23), range(1, 23)):
            r = predict_tail(n, [[n, n]], 1, n+k, cap)
            lo = r["unconditional_lower"]
            self.assertTrue((lo-1)*cap < k <= lo*cap)
            self.assertTrue(lo <= r["per_request_steps"] <= k)
            self.assertIsNone(r["unconditional_upper"])
        self.assertEqual(predict_tail(4, [[8, 1]], target_tokens=8)["unconditional_upper"], 0)
        for invalid in ([], [[9,1]], [[0,0]], [[1,2]], [[1,True]], [[8,1],[8,1]]):
            with self.assertRaises(ValueError):
                predict_tail(1, invalid, 1)

    def test_prefix_has_no_future(self):
        a, b = toy()
        other = deepcopy(b)
        for row in other["rows"][-10:]:
            row[1] *= 2
        x, y = (account(a, t)["tail"] for t in (b, other))
        self.assertNotEqual(x.pop("api_remaining_ns"), y.pop("api_remaining_ns"))
        self.assertEqual(x, y)

    def test_symmetric_wall_decomposition(self):
        from fractions import Fraction as Q
        from .study import compare
        x = account(*toy())
        y = dict(x, wall_us=1_234_567, steps=x["steps"]+1,
                 tail_vacancy=10, pre_tail_vacancy=1, internal_gaps=1)
        forward, back = (compare([a],[b]) for a,b in ((x,y), (y,x)))
        self.assertEqual(sum(map(Q, forward["symmetric_wall_us"].values())), 234_567)
        for k,v in forward["symmetric_wall_us"].items():
            self.assertEqual(Q(v), -Q(back["symmetric_wall_us"][k]))
        with self.assertRaises(ValueError):
            compare([x], [dict(y, tail_vacancy=11)])

    def test_bad_records(self):
        for mutate in (
            lambda t: t["rows"].pop(),
            lambda t: t["rows"][0][10][0].__setitem__(2, 1),
            lambda t: t["rows"][0][10][0].__setitem__(0, 2),
            lambda t: t["rows"][4].__setitem__(2, 0),
            lambda t: t["rows"][0].__setitem__(3, 0),
            lambda t: t["rows"][3].__setitem__(0, 1),
            lambda t: t["after"].__setitem__(2, 42),
            lambda t: t["after"].__setitem__(0, 0),
            lambda t: t["rows"][-1][-1][-1].__setitem__(2, 0),
        ):
            a, b = toy()
            mutate(b)
            with self.assertRaises(ValueError):
                account(a, b)

    def test_loss_tie_for_two_boots(self):
        from .study import score_throughput
        for actual in ([609, 629], [629, 609], [619, 619]):
            guesses = {str(v):str(v) for v in range(599,640)}
            score = score_throughput(guesses, actual)
            for k, values in score["forecasts"].items():
                self.assertEqual(values["within_minimizer_interval"], min(actual) <= int(k) <= max(actual))
                self.assertAlmostEqual(values["mae_tok_s"], sum(abs(int(k)-r) for r in actual)/2)

    def test_rematch_split(self):
        old = model_rows(ROOT/"rematch")[0]
        d = compare_drafts(*(pool(old[k], TOKENS) for k in "gb"))["delta"]
        self.assertEqual((d["steps"], d["drafts"], d["slots_minus_drafts"]), (122, -251, 1715))

    def test_probe_privacy(self):
        stream = io.StringIO()
        probe = _Delivery(stream)
        item = Row(request_id="never-export", new_token_ids=[55555555], finish_reason=0)
        out = Row(timestamp=30, engine_index=0, outputs=[item], scheduler_stats=None)
        probe.record(out, None)
        probe.record(out, Row(num_generation_tokens=1, prompt_token_stats=Row(computed=3)))
        self.assertEqual(json.loads(stream.getvalue())[-1], [[0,1,1]])
        self.assertNotIn("never-export", stream.getvalue())
        self.assertNotIn("55555555", stream.getvalue())
        self.assertEqual(probe.active, {})

    def test_first_token_correction(self):
        from cerebellum import invoke
        args = dict(requests=[[40, 10], [1, 1]], observed_steps=10, capacity=2,
                    target_tokens=40, decode_intervals_ns=[100, 101, 800])
        result = invoke("rkf_predict_tail", args)
        self.assertEqual(result["adaptive_steps"], 9)
        self.assertEqual(result["adaptive_ns"], 909)
        self.assertFalse(result["can_dispatch"] or result["can_prune"])
        self.assertIsNone(predict_tail(1, [[1,1]])["adaptive_steps"])
        self.assertIsNone(predict_tail(2, [[16,2]])["adaptive_steps"])
        with self.assertRaises(ValueError):
            predict_tail(2, [[7,2]], decode_intervals_ns=[1, 2])

    def test_budget_is_not_an_impossibility_proof(self):
        jobs = [3,8,4,7,4,7,3,8]
        self.assertIsNone(balanced_quartets(jobs, 2, 0))
        witness = balanced_quartets(jobs, 2)
        self.assertTrue(certificate(jobs, witness, 2)["optimal"])

    def test_summaries_cannot_recover_tails(self):
        from .witness import witness
        a, b = witness()["examples"]
        self.assertEqual(a["summary"], b["summary"])
        self.assertEqual((a["front"], a["tail"], b["front"], b["tail"]), (1, 11, 11, 1))
        self.assertEqual(a["gaps"], b["gaps"])

    def test_pilot(self):
        from .study import EVIDENCE, verified_estimate
        from .trace import load_boot
        initial = verified_estimate(EVIDENCE)
        self.assertEqual(initial["steps"], [1149, 1068])
        for r in load_boot(EVIDENCE, "g1", "gold"):
            self.assertEqual(r["draft_checks"]["mismatched_iterations"], 0)
            self.assertEqual(r["events_minus_drafts"], 48)
            self.assertEqual(r["internal_gaps"], 0)
            self.assertTrue(pack(r["lifetimes"])["balanced"]["optimal"])

    def test_held_out(self):
        from cerebellum import invoke
        from fractions import Fraction as Q
        result = invoke("rkf_replay_evidence", {"study":"hot32_delivery"})
        self.assertEqual(result["held_out_count"], 6)
        self.assertEqual(result["graphs"]["backbones_matching_rematch"], 32)
        self.assertEqual(len(result["rounds"]), 8)
        gate = result["gates"]
        self.assertFalse(gate["all_four_above_both"] or gate["qualifies_as_uninstrumented_run"])
        self.assertFalse(gate["acceptance_passed"])
        self.assertFalse(result["authorizes_speed_claim"] or result["can_dispatch"] or result["can_prune"])
        for row in result["rounds"].values():
            self.assertEqual(row["draft_checks"]["nonunit_first"], 0)
            self.assertEqual(row["tail"]["at_step"]+row["tail"]["actual_steps"], row["steps"])
        for comparison in [result["paired"], *result["by_boot"]]:
            self.assertEqual(sum(map(Q,comparison["symmetric_wall_us"].values())),
                             comparison["delta"]["wall_us"])

    def test_held_out_attestations(self):
        from pathlib import Path
        import tempfile
        import shutil
        from .study import EVIDENCE, validate_boots, verified_estimate
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"study"
            shutil.copytree(EVIDENCE, p)
            (p/"frozen.json").write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError,"unknown forecast"):
                verified_estimate(p)
            meta = p/"boots.json"
            original = json.loads(meta.read_bytes())
            for mutate in (
                lambda t: t.pop("b2"),
                lambda t: t["b2"].update(dates=t["g1"]["dates"]),
                lambda t: t["b1"].update(bin=t["g1"]["bin"]),
                lambda t: t["g2"]["graphs"]["backbone"].update({"1":"0"*64}),
                lambda t: t["g2"].update(counts_sha256=t["g1"]["counts_sha256"]),
            ):
                bad = deepcopy(original)
                mutate(bad)
                meta.write_text(json.dumps(bad), encoding="utf8")
                with self.assertRaises(ValueError):
                    validate_boots(p)

    def test_packing(self):
        for demand in product(range(1, 5), repeat=4):
            result = pack([(1,n,n) for n in demand], 2)
            proof = result["balanced"]
            opt = min(max(sum(x for x, lane in zip(demand, labels) if lane == i) for i in range(2))
                      for labels in product(range(2), repeat=4))
            self.assertTrue(proof["lower"] <= opt <= proof["achievable"])
            self.assertLessEqual(proof["achievable"], result["longest_first"])
        with self.assertRaises(ValueError):
            certificate([5, 9], [[0],[0]], 2)
