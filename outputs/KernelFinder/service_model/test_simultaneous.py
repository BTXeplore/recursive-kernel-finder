"""Cross-check compressed endpoints with the original per-step simulator."""
from collections import Counter
from itertools import chain, product
import json
import unittest

from .graph import compile_batch
from .model import evaluate
from .schedule import simulate
from .sensitivity import envelope


OPS = [dict(id="step", kind="compute", uses=["core"], ns=2, per_active_ns=1, inputs={"@state": 1})]


def execute(policy, arrivals, chunks):
    return simulate(compile_batch(OPS), policy, list(map(sum, chunks)), arrivals, chunks, 2, {})


class SimultaneousTest(unittest.TestCase):
    def test_enumeration(self):
        ops = compile_batch(OPS)
        for policy in ("fifo", "longest", "packed"):
            for width in (1, 2, 4, 6):
                for demand in ([3, 2, 3, 2], [2, 3, 2, 3], [3, 3, 3, 3]):
                    choices = [([1, 2], [2, 1], [1, 1, 1]) if n == 3 else ([2], [1, 1]) for n in demand]
                    arrivals = [11]*4
                    result = envelope(ops, policy, demand, arrivals, [o[0] for o in choices], width, [0]*4, 2)
                    values = [simulate(ops, policy, demand, arrivals, c, width, {})["wall_ns"]
                              for c in product(*choices)]
                    self.assertEqual((result["lower_ns"], result["upper_ns"]), (min(values), max(values)))
                    self.assertTrue(result["exact"])
                    self.assertEqual(result["method"], "simultaneous_arrivals")

    def test_large_and_prefix(self):
        # 48 requests of 1024 tokens, max 8 per delivery. No time from a real device.
        r = envelope(compile_batch(OPS), "fifo", [1024]*48, [0]*48,
                     [[8]*128]*48, 12, [0]*48, 8)
        self.assertEqual(r["event_count_vectors"], str(897**48))
        self.assertEqual((r["lower_ns"], r["upper_ns"]), (14*512, 14*4096))
        self.assertTrue(r["exact"])
        r = envelope(compile_batch(OPS), "longest", [8, 6], [7, 7],
                     [[1, 1, 6], [2, 4]], 2, [2, 1], 8)
        self.assertEqual(r["event_intervals"], [(3, 8), (2, 5)])
        self.assertEqual((r["lower_ns"], r["upper_ns"]), (7+2*4+3, 7+5*4+3*3))

    def test_large_certificate_is_serializable(self):
        result = envelope(compile_batch(OPS), "fifo", [256000000]*512, [0]*512,
                          [[10**6]*256]*512, 12, [0]*512, 10**6)
        value = json.loads(json.dumps(result))["event_count_vectors_hex"]
        self.assertEqual(int(value, 16), (256000000-256+1)**512)

    def test_staggered_shortening_can_lose(self):
        # Shortening A lets B dispatch alone at 5, too early to batch C at 6.
        a = execute("fifo", [0, 5, 6], [[2], [1], [1]])
        b = execute("fifo", [0, 5, 6], [[1, 1], [1], [1]])
        self.assertEqual((a["wall_ns"], b["wall_ns"]), (11, 10))
        r = envelope(compile_batch(OPS), "fifo", [2, 1, 1], [0, 5, 6], [[2], [1], [1]], 2, [0]*3, 2)
        self.assertEqual((r["lower_ns"], r["upper_ns"]), (10, 11))
        self.assertNotEqual(r.get("method"), "simultaneous_arrivals")

    def test_same_work_opposite_winner(self):
        requests = [dict(tokens=t, arrival_ns=a) for t, a in zip([9, 9, 10, 1, 1], [0, 0, 0, 20, 21])]
        worlds = [
            [[1, 8], [1, 4, 4], [1, 2, 2, 5], [1], [1]],
            [[1, 8], [1, 4, 2, 2], [1, 4, 5], [1], [1]],
        ]
        self.assertEqual(*[Counter(chain.from_iterable(w)) for w in worlds])
        for chunks, clocks in zip(worlds, [(25, 26), (26, 25)]):
            a = dict(operators=OPS, policy="fifo", chunks=chunks)
            result = evaluate(requests, 2, a, dict(a, policy="longest"), emission_cap=8)
            for name, wall in zip(("reference", "candidate"), clocks):
                r = result[name]
                self.assertEqual(r["active_batches"], {1: 3, 2: 4})
                self.assertEqual((r["tokens"], r["output_events"], r["steps"]), (30, 11, 7))
                self.assertEqual((r["wall_ns"], r["idle_ns"]), (wall, wall-25))
            self.assertIsNone(result["equal_output_model_gain"])
