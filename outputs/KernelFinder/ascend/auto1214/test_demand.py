"""Independent prefix oracle and 1214 proxy controls."""

from fractions import Fraction
from itertools import chain, combinations, permutations
import json
import unittest

from service_model.discover import discover
from .audit import BASE
from .demand import partition, replay
from .layer import PROBES, candidates, select


def _subsets(items):
    for size in range(len(items)+1):
        yield from combinations(items, size)


class DemandTests(unittest.TestCase):
    def test_minimum_prefix_for_every_four_node_dag(self):
        nodes = range(4)
        for edges in _subsets(list(combinations(nodes, 2))):
            deps = [[i for i, j in edges if j == node] for node in nodes]
            for outputs in _subsets(nodes):
                live = set(outputs)
                for _ in nodes:
                    live |= {i for i, j in edges if j in live}
                orders = [order for order in permutations(live)
                          if all(order.index(i) < order.index(j) for i, j in edges if j in live)]
                for cuts in _subsets(nodes):
                    stops = tuple(i for i in cuts if i in live)
                    allowed = [o for o in orders if tuple(i for i in o if i in cuts) == stops]
                    steps = partition(deps, outputs, cuts)
                    actual = tuple(chain.from_iterable(steps))
                    self.assertIn(actual, allowed)
                    legal = [r["nodes"] for r in discover(deps, outputs, cuts)]
                    for block in steps:
                        self.assertIn(block, legal + [[i] for i in stops])
                    # Exactly the work that *every* schedule must have done.
                    for i in stops:
                        forced = set.intersection(*(set(o[:o.index(i)]) for o in allowed))
                        self.assertEqual(set(actual[:actual.index(i)]), forced)

    def test_components_isolation_and_dead_code(self):
        deps = [[], [], [0, 0], [1], [3, 2], [0], [5]]
        self.assertEqual(partition(deps, [4, 4], [6, 4, 4]), [[0, 2], [1, 3], [4]])
        self.assertEqual(partition(deps, [4], [4], isolate=[2]), [[0], [2], [1, 3], [4]])
        self.assertEqual(partition(deps, [], [0]), [])
        # The structural rule needs neither exponential discovery nor recursion.
        chain_deps = [[]] + [[i] for i in range(1500)]
        self.assertEqual(partition(chain_deps, [1500], []), [list(range(1501))])

    def test_invalid_graphs(self):
        for deps, outputs, cuts in (([[0]], [], []), ([[]], [-1], []), ([[]], [], [1])):
            with self.assertRaises(ValueError):
                partition(deps, outputs, cuts)
        with self.assertRaises(TypeError):
            partition([[]], [0], [], isolate=[False])

    def test_archived_controls(self):
        r = replay()
        self.assertFalse(r["can_dispatch"] or r["can_prune"] or r["authorizes_speed_claim"])
        self.assertEqual((r["orders"], r["contiguous_orders"]), (2232, 18))
        normal, blocked = r["normal"], r["no_route_capture"]
        self.assertEqual(normal["retuned"]["steps"], normal["manual"]["steps"])
        self.assertEqual(normal["demand"]["steps"], normal["full"]["steps"])
        for plan, ids, variants, ns in (
            (normal["manual"], [0, 4, 95, 120, 122, 232, 240], 7, "57500909/6"),
            (normal["retuned"], [3, 5, 95, 121, 123, 232, 240], 26, "13050011/6"),
            (normal["contiguous"], [3, 5, 95, 265], 60, "4173541/2"),
            (normal["demand"], [5, 83, 269], 18, "12157129/6"),
            (normal["full"], [5, 83, 269], 270, "12157129/6"),
            (blocked["demand"], [5, 83, 268], 16, "23886172/3"),
            (blocked["isolated"], [5, 83, 120, 263], 19, "20814001/3"),
            (blocked["full"], [5, 231, 234, 240], 261, "40849283/6"),
        ):
            self.assertEqual((plan["ids"], plan["variants"], plan["proxy_ns"]), (ids, variants, ns))

        # Cross-check the counterexample against the separate dynamic program.
        rows = json.loads((BASE/"measurements.json").read_bytes())["calibration"][1+len(PROBES):-1]
        for row, spec in zip(rows, candidates(), strict=True):
            if 9 in spec["nodes"] and spec["capture"]:
                row.update(matched=False, samples=[])
        optimum = select(rows)
        self.assertEqual(optimum["ids"], blocked["full"]["ids"])
        cost = Fraction(optimum["cost"], optimum["denominator"])
        self.assertLess(cost, Fraction(blocked["isolated"]["proxy_ns"]))
        self.assertLess(Fraction(blocked["isolated"]["proxy_ns"]),
                        Fraction(blocked["demand"]["proxy_ns"]))


if __name__ == "__main__":
    unittest.main()
