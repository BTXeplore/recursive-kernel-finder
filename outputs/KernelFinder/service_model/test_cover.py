"""Verify additive optimization by enumerating ordered partitions directly."""

import unittest
from itertools import permutations, product
from math import factorial

if __package__:
    from .cover import optimize
    from .discover import discover
else:
    from cover import optimize
    from discover import discover


def _all_schedules(deps, outputs, barriers, costs):
    live = set(outputs)
    while True:
        extended = live.union(p for i in live for p in deps[i])
        if extended == live:
            break
        live = extended
    price = {
        tuple(row["nodes"]): cost
        for row, cost in zip(discover(deps, outputs, barriers), costs)
        if cost is not None
    }
    for b in live.intersection(barriers):
        price[(b,)] = 0

    # Cut every permutation into contiguous blocks. The ascending tuple
    # keys ensure each ordered partition succeeds in only one permutation.
    for order in permutations(live):
        for cuts in range(1 << max(0, len(order) - 1)):
            blocks = []
            start = 0
            for i in range(1, len(order) + 1):
                if i == len(order) or cuts & (1 << (i - 1)):
                    blocks.append(order[start:i])
                    start = i
            if any(block not in price for block in blocks):
                continue
            stage = {node: i for i, block in enumerate(blocks) for node in block}
            if all(stage[p] <= stage[c] for c in live for p in deps[c]):
                yield sum(price[b] for b in blocks), list(map(list, blocks))


class CoverTest(unittest.TestCase):
    def test_all_four_node_dags_against_ordered_partitions(self):
        edges = [(p, c) for c in range(4) for p in range(c)]
        for bits in product([False, True], repeat=len(edges)):
            deps = [[] for _ in range(4)]
            for use, (p, c) in zip(bits, edges):
                if use:
                    deps[c].append(p)
            for outputs, barriers in (([0, 1, 2, 3], []), ([2, 3], [1])):
                rows = discover(deps, outputs, barriers)
                tied = [len(row["nodes"]) for row in rows]
                sparse = [None if i % 4 == 1 else 1 + (i * 3) % 5
                          for i in range(len(rows))]
                for costs in [tied, sparse]:
                    with self.subTest(deps=deps, outputs=outputs, costs=costs):
                        choices = list(_all_schedules(deps, outputs, barriers, costs))
                        if not choices:
                            with self.assertRaises(ValueError):
                                optimize(deps, outputs, barriers, costs)
                            continue
                        best, steps = min(choices)
                        count = sum(cost == best for cost, _ in choices)
                        self.assertEqual(optimize(deps, outputs, barriers, costs),
                                         {"steps": steps, "cost": best, "count": count})

    def test_cheapest_disjoint_regions_can_form_a_cycle(self):
        deps = [[], [], [0, 1], [0, 1]]
        rows = discover(deps, [2, 3], [])
        # Both pairs are independently legal. Together, 1 -> 2 forces the
        # second before the first and 0 -> 3 forces the reverse.
        pairs = [[0, 2], [1, 3]]
        costs = [1 if row["nodes"] in pairs else None for row in rows]
        self.assertEqual(costs.count(1), 2)
        with self.assertRaises(ValueError):
            optimize(deps, [2, 3], [], costs)
        costs = [7 if len(row["nodes"]) == 1 else cost
                 for row, cost in zip(rows, costs)]
        self.assertEqual(optimize(deps, [2, 3], [], costs),
                         {"steps": [[0], [1, 3], [2]], "cost": 15, "count": 2})

    def test_opaque_dependencies_and_interleavings(self):
        deps = [[], [0, 0], [], [1], [0], [4]]
        self.assertEqual(optimize(deps, [3, 2], [1, 2, 4, 1], [4, 3]),
                         {"steps": [[0], [1], [2], [3]], "cost": 7, "count": 4})

    def test_exact_integer_costs_and_unavailable_regions(self):
        unit = 2 ** 64
        args = ([[], [0]], [1], [])
        self.assertEqual(optimize(*args, [unit, unit, 2 * unit - 1]),
                         {"steps": [[0, 1]], "cost": 2 * unit - 1, "count": 1})
        self.assertEqual(optimize(*args, [None, None, 8]),
                         {"steps": [[0, 1]], "cost": 8, "count": 1})
        with self.assertRaises(ValueError):
            optimize(*args, [None, 1, None])

    def test_count_all_orders_without_materializing_them(self):
        nodes = list(range(13))
        self.assertEqual(optimize([[] for _ in nodes], nodes, [], [1] * 13),
                         {"steps": [[i] for i in nodes], "cost": 13,
                          "count": factorial(13)})

    def test_empty_workload_and_live_limit(self):
        empty = {"steps": [], "cost": 0, "count": 1}
        self.assertEqual(optimize([], [], [], []), empty)
        self.assertEqual(optimize([[], [0]], [], [0], []), empty)
        chain = [[]] + [[i] for i in range(18)]
        barriers = list(range(19))
        self.assertEqual(optimize(chain, [17], barriers, []),
                         {"steps": [[i] for i in range(18)], "cost": 0, "count": 1})
        with self.assertRaises(ValueError):
            optimize(chain, [18], barriers, [])

    def test_invalid_costs(self):
        for costs in ([], [1, 2], [0], [-1]):
            with self.assertRaises(ValueError):
                optimize([[]], [0], [], costs)
        for costs in (None, [True], [1.0], ["1"]):
            with self.assertRaises(TypeError):
                optimize([[]], [0], [], costs)


if __name__ == "__main__":
    unittest.main()
