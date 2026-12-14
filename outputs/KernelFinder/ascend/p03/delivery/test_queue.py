from copy import deepcopy
from itertools import permutations
import json
import unittest

from .queue_client import COUNTERS, body, counters_in
from .queue_plans import MODES, ORDERS, WIDTH
from .queue_review import schedule, verify_times
from .shadow import certificate, plan_queue


def fake_times(plan):
    slots = plan["lanes"] or [plan["queue"][j::WIDTH] for j in range(WIDTH)]
    return sorted([job, lane, 10*t+1, 10*t+10, f"{job:064x}"]
                  for lane, jobs in enumerate(slots) for t, job in enumerate(jobs))


class QueueTests(unittest.TestCase):
    def test_registered_queue(self):
        self.assertEqual(set(ORDERS), set(map("".join, permutations(MODES))))
        records = schedule()
        self.assertEqual(len(records), 18)
        for start in range(0, 18, 3):
            group = records[start:start+3]
            self.assertEqual({r["mode"] for r in group}, set(MODES.values()))
            for job in range(48):
                payloads = [json.loads(body(p["seed"], job, p["demand"][job], p["mode"])) for p in group]
                self.assertEqual(len({r.pop("cache_salt") for r in payloads}), 3)
                self.assertEqual(payloads[1:], [payloads[0]]*2)
                self.assertEqual(len(payloads[0]["prompt"]), 128)
            for p in group:
                self.assertEqual(sum(p["demand"]), 8448)
                self.assertEqual(len(verify_times(p, fake_times(p), 40)), 48)
                if p["mode"] == "longest":
                    options = plan_queue(p["demand"], WIDTH)
                    self.assertEqual(options["longest_first_refill_order"], p["queue"])
                    self.assertIsNone(options["automatic_policy"])
                if p["mode"] == "packed":
                    cert = certificate(p["demand"], p["lanes"], WIDTH)
                    self.assertEqual(cert["loads"], [704]*WIDTH)
                    self.assertIs(cert["optimal"], True)

    def test_client_refill_without_network(self):
        from unittest.mock import patch
        from time import perf_counter_ns
        from . import queue_client as client

        class Local:
            def connect(self):
                pass

            def close(self):
                pass

        def response(conn, payload, expected):
            contents = json.loads(payload)
            self.assertEqual(contents["max_tokens"], expected)
            i = int(contents["cache_salt"].split("-")[-1])
            return perf_counter_ns(), f"{i:064x}"

        before = dict.fromkeys(COUNTERS, 0)
        after = dict(before, generation_tokens_total=8448, prompt_tokens_total=6144)
        with patch.object(client, "endpoint", Local), patch.object(client, "request", response), \
                patch.object(client, "sleep"), patch.object(client, "metrics", side_effect=[before,after]*3):
            for plan in schedule()[:3]:
                row = client.run(plan)
                ids = verify_times(plan, row["times"], row["duration_ns"])
                self.assertEqual(ids, [f"{i:064x}" for i in range(48)])

    def test_post_g2_evidence(self):
        from cerebellum import invoke
        from pathlib import Path
        import gzip
        from .queue_review import assess
        report = invoke("rkf_replay_evidence", dict(study="queue_0731"))
        self.assertEqual(len(report["rounds"]), 18)
        for mode in MODES.values():
            r = report["totals"][mode]
            self.assertEqual(r["tokens"], 6*8448)
            self.assertEqual(WIDTH*r["steps"], sum(r[k] for k in
                             ("output_events","internal_gaps","pre_tail_vacancy","tail_vacancy")))
        self.assertFalse(report["can_dispatch"] or report["can_prune"] or report["authorizes_speed_claim"])
        self.assertTrue(all(r["groups"] == 6 and r["comparisons"] == 288 for r in report["comparisons"]))
        by_mode = report["totals"]
        packed, fifo, refill = (by_mode[k] for k in ("packed","fifo","longest"))
        self.assertLess(packed["tail_vacancy"], fifo["tail_vacancy"])
        self.assertGreater(packed["pre_tail_vacancy"], fifo["pre_tail_vacancy"])
        self.assertLess(packed["tok_s"], fifo["tok_s"])
        self.assertGreater(refill["tok_s"], fifo["tok_s"])
        self.assertTrue(all(r["identical"] < r["comparisons"] for r in report["comparisons"]))
        root = Path(__file__).parent/"evidence"
        a = json.loads((root/"queue.jsonl").read_bytes().splitlines()[0])
        b = json.loads(gzip.decompress((root/"queue.json.gz").read_bytes()))["rounds"][0]
        p = schedule()[0]
        assess(p, a, b)
        for mutate in (
            lambda x: x["plan"].update(mode="longest"),
            lambda x: x["counters"].update(generation_tokens_total=1),
            lambda x: x.update(tok_s=x["tok_s"]+1),
            lambda x: x["times"].pop(),
        ):
            altered = deepcopy(a)
            mutate(altered)
            with self.assertRaises(ValueError):
                assess(p, altered, b)

    def test_queue_contract(self):
        def line(k):
            return f'vllm:{k}{{engine="0",model_name="dsv4"}} 1.2e2'
        text = "\n".join(map(line, COUNTERS))
        self.assertEqual(counters_in(text), dict.fromkeys(COUNTERS, 120))
        for bad in (text+"\n"+text, text.replace('engine="0"', 'engine="1"'),
                    text.replace("1.2e2", "1.25"), text.replace("1.2e2", "NaN"),
                    text.split("\n", 1)[1]):
            with self.assertRaises(ValueError):
                counters_in(bad)

    def test_client_engine_boundaries(self):
        from .capture import KEYS
        from .queue_review import assess
        p = schedule()[0]
        before = dict.fromkeys(COUNTERS, 55)
        q = dict(plan=p, duration_ns=40, times=fake_times(p), before=before,
                 after=dict(before), counters=dict.fromkeys(COUNTERS,0), tok_s=1.)
        t = dict(before=[55]*len(KEYS), after=[55]*len(KEYS))
        q["after"]["num_preemptions_total"] = 54
        with self.assertRaisesRegex(ValueError, "counter reset"):
            assess(p,q,t)
        t["before"][0] += 1
        with self.assertRaisesRegex(ValueError, "counter boundary"):
            assess(p,q,t)

    def test_impossible_times(self):
        p = schedule()[0]
        rows = fake_times(p)
        for i, col, v in ((0,0,1), (0,1,14), (0,2,11), (12,2,9), (0,4,"x"), (17,3,41)):
            changed = deepcopy(rows)
            changed[i][col] = v
            with self.assertRaises(ValueError):
                verify_times(p, changed, 40)
        # Lane 0's previous request ends at 12, so job 12 could
        # not have been claimed by the time job 13 is sent at 11.
        rows[0][3] = rows[12][2] = 12
        with self.assertRaises(ValueError):
            verify_times(p, rows, 40)
        packed = schedule()[1]
        with self.assertRaises(ValueError):
            verify_times(packed, fake_times(p), 40)

    def test_unknown_optimum(self):
        from cerebellum import invoke
        args = dict(demand=[9, 6, 1, 9, 12, 8], width=3)
        result = invoke("rkf_plan_queue", args)
        self.assertEqual(result, plan_queue(**args))
        self.assertEqual(result["optimum_interval"], [15, 17])
        self.assertFalse(result["optimum_proved"] or result["can_dispatch"] or result["can_prune"])
        for bad in ([], [0], [1.25], [True], [1]*513):
            with self.assertRaises(ValueError):
                invoke("rkf_plan_queue", dict(demand=bad))

    def test_budgets_are_not_iterations(self):
        from .witness import budget_witness
        x = budget_witness()
        self.assertEqual(x["budgets"], [5, 3, 3, 1])
        self.assertTrue(x["budget_plan"]["optimal"])
        self.assertEqual(x["fixed_actual"]["achievable"], 6)
        self.assertEqual(x["dynamic_actual"]["achievable"], 5)

    def test_subset_bound(self):
        from .shadow import attainable_bound
        from itertools import product
        r = plan_queue([9, 9, 12, 6, 6, 8], 2)
        self.assertEqual((r["work_bound"], r["lower_bound"], r["feasible_units"]), (25,26,26))
        self.assertTrue(r["optimum_proved"])
        # Fall back to a coarser valid divisibility bound on wide costs.
        self.assertEqual(attainable_bound([2, 10**14], 5, 10**14), 6)
        for d in product(range(1,5), repeat=4):
            exact = min(max(sum(v for v,l in zip(d, assignment) if l == lane) for lane in range(2))
                        for assignment in product(range(2), repeat=4))
            r = plan_queue(list(d), 2)
            self.assertTrue(r["lower_bound"] <= exact <= r["feasible_units"])
            if r["optimum_proved"]:
                self.assertEqual(exact, r["feasible_units"])

    def test_strict_step_budget(self):
        from cerebellum import invoke
        base = dict(tokens=63111, steps=1000, elapsed_us=100000000, drafts=20000, accepted=43111)
        for cost, expected in [(100000,999), ("999999/10",1000), ("100000000/3",2)]:
            r = invoke("rkf_forecast_e2e", dict(baseline=base, candidate_step_us=cost))
            self.assertEqual(r["decision"], "insufficient_evidence")
            self.assertEqual(r["strict_budget"]["max_steps_both"], expected)
        for v in (0, -2, "1/0", "1e9999999", True):
            with self.assertRaises(ValueError):
                invoke("rkf_forecast_e2e", dict(baseline=base, candidate_step_us=v))
