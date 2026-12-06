"""Independent small-graph, padding, uncertainty, and decision counterexamples."""

import unittest
from dataclasses import replace
from itertools import product

from .foundry_holdout import predict, score
from .layout_search import (
    Link,
    Op,
    Port,
    Region,
    Time,
    evaluate,
    probe_value,
    receive_bytes,
    search,
    trace_crossings,
)


def exact(value):
    return Time(value, value, value, "exact duration in this test machine model")


def op(name, ins, out_bytes, *, full=6, local=2):
    return Op(
        name,
        tuple(ins),
        (Port(name, out_bytes, "pass"),),
        exact(full),
        None if local is None else exact(local),
        "pass",
        "pass",
        "pass",
    )


class LayoutSearchTest(unittest.TestCase):
    def test_runtime_shape_guard_and_disagreeing_ranks(self):
        shape = [[256] * 21 + [128] * 19 for _ in range(8)]

        def ports(layer, count):
            return {"residual": 40960} if count == 256 else {}

        q = trace_crossings(shape, ports)
        self.assertEqual(
            (len(q["layers"]), q["receive_bytes_per_rank"]), (21, 192675840)
        )
        self.assertFalse(
            trace_crossings(shape, lambda l, n: ports(l, n) if l == 39 else {})[
                "layers"
            ]
        )
        shape[-1][-1] = 256
        with self.assertRaises(ValueError):
            trace_crossings(shape, ports)

    def test_heldout_features_and_abstention(self):
        x = [2, 1, 4, 9, 1]
        tr = [{"x": x, "label": False}]
        self.assertEqual(predict(tr, {"blind": x}), {"blind": False})
        self.assertEqual(predict(tr, {"blind": [2, 1, 4, 8, 1]}), {"blind": None})
        self.assertEqual(
            predict(tr + [{"x": x, "label": True}], {"blind": x}), {"blind": None}
        )
        with self.assertRaises(ValueError):
            predict(tr, {"blind": {"features": x, "measured_win": False}})
        self.assertEqual(
            score(
                {"a": None, "b": False},
                {"a": {"measured": True}, "b": {"measured": None}},
            ),
            {"abstained_on_labeled": 1, "unlabeled": 1},
        )

    def setUp(self):
        self.link = Link(
            "fixture",
            2,
            "pass",
            10**9,
            0,
            10**9,
            "one byte per tick is a hard ingress ceiling in this fixture",
        )
        self.region = Region(
            "fixture",
            2,
            2,
            (op("wide", (), 8), op("narrow", ("wide",), 2)),
            {"narrow": "replicated"},
            "pass",
        )

    def test_bytes_against_explicit_rank_messages(self):
        for n, p, b in product(range(1, 20), range(1, 8), (1, 3, 17)):
            width = len(list(range(0, n, p)))
            chunks = [list(range(i * width, min((i + 1) * width, n))) for i in range(p)]
            for chunk in chunks:
                chunk.extend([None] * (width - len(chunk)))
            for rank in range(p):
                literal = sum(len(x) * b for i, x in enumerate(chunks) if i != rank)
                self.assertEqual(literal, receive_bytes(n, p, b))

    def test_crossing_once_and_liveout(self):
        full = evaluate(self.region, self.link, set())
        truncated = evaluate(self.region, self.link, {"wide", "narrow"})
        immediate = evaluate(self.region, self.link, {"wide"})
        self.assertEqual(
            [p["receive_bytes_per_rank"] for p in (full, truncated, immediate)],
            [0, 2, 8],
        )
        fork = replace(
            self.region,
            ops=self.region.ops + (op("reader", ("wide",), 1, local=None),),
            liveouts={
                "wide": "replicated",
                "narrow": "replicated",
                "reader": "replicated",
            },
        )
        s = evaluate(fork, self.link, {"wide", "narrow"})
        self.assertEqual(s["gathers"], {"wide": 8, "narrow": 2})
        self.assertEqual(s["critical_lower_ns"], 16)
        # Add an unmodified full-layout reader and a separate output from that producer.
        multi = replace(
            self.region,
            ops=(
                replace(
                    self.region.ops[0],
                    outputs=(Port("wide", 8, "pass"), Port("aux", 3, "pass")),
                ),
                self.region.ops[1],
            ),
            liveouts={"aux": "replicated", "narrow": "replicated"},
        )
        self.assertEqual(
            evaluate(multi, self.link, {"wide", "narrow"})["gathers"],
            {"aux": 3, "narrow": 2},
        )

    def test_exhaustive_layouts_match_independent_edge_scan(self):
        nodes = (
            op("p", (), 4),
            op("q", ("p",), 2),
            op("r", ("p",), 3),
            op("s", ("q", "r"), 1),
        )
        for rows in (1, 4, 7):
            region = replace(
                self.region,
                rows=rows,
                ops=nodes,
                liveouts={"s": "replicated", "p": "owned"},
            )
            report = search(region, self.link)
            self.assertEqual(len(report["plans"]), 16)
            for p in report["plans"]:
                local = set(p["owned"])
                crossed = {
                    a
                    for b in nodes
                    if b.name not in local
                    for a in b.inputs
                    if a in local
                }
                if "s" in local:
                    crossed.add("s")
                self.assertEqual(set(p["gathers"]), crossed)
                # Every concrete serial duration in this model satisfies the hard lower bound.
                serial = sum(
                    (o.owned if o.name in local else o.full).estimate_ns for o in nodes
                )
                serial += sum(
                    (rows + 1) // 2 * o.outputs[0].row_bytes
                    for o in nodes
                    if o.name in crossed
                )
                self.assertEqual(serial, p["serial_estimate_ns"])
                self.assertLessEqual(p["elapsed_lower_ns"], serial)
                if p["performance"] == "certified_slower":
                    self.assertGreater(serial, report["incumbent_upper_ns"])

    def test_concurrent_gathers_share_one_receiver(self):
        source = replace(
            op("source", (), 8, full=12, local=1),
            outputs=(Port("one", 8, "pass"), Port("two", 7, "pass")),
        )
        region = replace(
            self.region,
            ops=(source,),
            liveouts={"one": "replicated", "two": "replicated"},
        )
        candidate = search(region, self.link)["plans"][1]
        self.assertEqual(candidate["critical_lower_ns"], 9)
        self.assertEqual(candidate["ingress_lower_ns"], 15)
        self.assertEqual(candidate["elapsed_lower_ns"], 15)
        self.assertEqual(candidate["performance"], "certified_slower")
        # With a faster certified fabric, neither bound exceeds the reference.
        fast = replace(self.link, ingress_ceiling_Bps=2 * 10**9)
        candidate = search(region, fast)["plans"][1]
        self.assertEqual(candidate["elapsed_lower_ns"], 8)
        self.assertEqual(candidate["performance"], "open")

    def test_closed_contract_and_timing_certificates(self):
        with self.assertRaises(ValueError):
            search(replace(self.region, sku="910B1"), self.link)
        with self.assertRaises(ValueError):
            search(self.region, self.link, max_plans=3)
        with self.assertRaises(ValueError):
            replace(self.region, liveouts={"wide": "replicated"})
        with self.assertRaises(ValueError):
            Time(3, 4, 2)
        with self.assertRaises(ValueError):
            replace(self.link, ceiling_certificate="")
        ref = Region(
            "fixture",
            2,
            2,
            (op("p", (), 4, full=6, local=2),),
            {"p": "replicated"},
            "pass",
        )
        self.assertEqual(
            search(ref, self.link)["plans"][1]["performance"], "open"
        )  # bound ties reference
        slow = replace(ref, ops=(op("p", (), 5, full=6, local=2),))
        self.assertEqual(
            search(slow, self.link)["plans"][1]["performance"], "certified_slower"
        )
        noisy = replace(self.link, ingress_ceiling_Bps=None, ceiling_certificate="")
        self.assertEqual(search(slow, noisy)["plans"][1]["performance"], "open")
        options = replace(slow, ops=(replace(slow.ops[0], full=Time(estimate_ns=6)),))
        self.assertIsNone(search(options, self.link)["incumbent_upper_ns"])
        unknown = replace(slow, ops=(replace(slow.ops[0], outputs=(Port("p", 5),)),))
        local = search(unknown, self.link)["plans"][1]
        self.assertEqual(
            (local["math"], local["hardware"], local["performance"]),
            ("unknown", "pass", "unverified"),
        )
        bad = replace(unknown, schedule_feasible="fail")
        self.assertEqual(
            search(bad, self.link)["plans"][1]["performance"], "ineligible"
        )

    def test_probe_can_have_zero_or_negative_net_value(self):
        costs = [[2, 10], [10, 2]]
        self.assertEqual(
            probe_value([1, 1], costs, ["same", "same"], uses=5, experiment_cost=1)[
                "net_numerator"
            ],
            -2,
        )
        self.assertEqual(
            probe_value([1, 1], costs, ["x", "y"], uses=5, experiment_cost=3)[
                "net_numerator"
            ],
            34,
        )
        self.assertEqual(
            probe_value([1, 3], [[2, 3], [5, 7]], [1, 2], uses=100, experiment_cost=0)[
                "value_numerator"
            ],
            0,
        )
        with self.assertRaises(ValueError):
            probe_value([1], [[1, 2], [3, 4]], [1, 2], uses=1, experiment_cost=1)


if __name__ == "__main__":
    unittest.main()
