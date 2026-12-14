from copy import deepcopy
from itertools import product
import io
import json
import unittest
from types import SimpleNamespace as Row

from .model import compare_drafts, predict_tail
from .probe import _Delivery
from .shadow import certificate, pack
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

    def test_bad_records(self):
        for mutate in (
            lambda t: t["rows"].pop(),
            lambda t: t["rows"][0][10][0].__setitem__(2, 1),
            lambda t: t["rows"][0][10][0].__setitem__(0, 2),
            lambda t: t["rows"][4].__setitem__(2, 0),
            lambda t: t["rows"][0].__setitem__(3, 0),
            lambda t: t["rows"][3].__setitem__(0, 1),
            lambda t: t["after"].__setitem__(2, 42),
            lambda t: t["rows"][-1][-1][-1].__setitem__(2, 0),
        ):
            a, b = toy()
            mutate(b)
            with self.assertRaises(ValueError):
                account(a, b)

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
