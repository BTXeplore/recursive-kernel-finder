"""Check reverse discovery against direct subset enumeration and contraction."""

import unittest
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, permutations

if __package__:
    from .discover import discover
else:
    from discover import discover


def _subsets(values):
    for size in range(len(values) + 1):
        yield from combinations(values, size)


def _ordered_dags(n):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for chosen in _subsets(edges):
        deps = [[] for _ in range(n)]
        for parent, child in chosen:
            deps[child].append(parent)
        yield deps


def _oracle(deps, outputs, barriers):
    # Compute liveness by fixed point, independent of the numbering.
    live = set(outputs)
    while True:
        larger = live.union(p for node in live for p in deps[node])
        if larger == live:
            break
        live = larger
    edges = {(p, c) for c in live for p in deps[c]}
    results = []
    for subset in _subsets(sorted(live.difference(barriers))):
        if not subset:
            continue
        region = set(subset)
        components = [{i} for i in region]
        quotient = TopologicalSorter()
        for p, c in edges:
            if p in region and c in region:
                # Merge components only for edges internal to the region.
                a = next(part for part in components if p in part)
                b = next(part for part in components if c in part)
                if a != b:
                    a.update(b)
                    components.remove(b)
            else:
                # Replace the entire region with a single new vertex.
                quotient.add(-1 if c in region else c, -1 if p in region else p)
        if len(components) != 1:
            continue
        try:
            quotient.prepare()
        except CycleError:
            continue
        results.append({
            "nodes": sorted(region),
            "inputs": sorted({p for c in region for p in deps[c]} - region),
            "exports": sorted(region.intersection(outputs) |
                              {p for p, c in edges if p in region and c not in region}),
        })
    return sorted(results, key=lambda row: sum(2 ** i for i in row["nodes"]))


class DiscoveryTest(unittest.TestCase):
    def test_all_ordered_dags_through_four_nodes(self):
        count = 0
        for n in range(5):
            choices = [list(s) for s in _subsets(range(n))]
            for deps in _ordered_dags(n):
                for outputs in choices:
                    for barriers in choices:
                        self.assertEqual(
                            discover(deps, outputs, barriers),
                            _oracle(deps, outputs, barriers),
                            (deps, outputs, barriers),
                        )
                        count += 1
        self.assertEqual(count, 16933)

    def test_all_topological_relabelings(self):
        deps = [[], [], [0], [1, 0], [2], [2, 3], [3, 4, 5]]
        outputs = [2, 6]
        barriers = [3]
        edges = [(p, c) for c, row in enumerate(deps) for p in row]
        expected = _oracle(deps, outputs, barriers)
        checked = 0
        for order in permutations(range(len(deps))):
            index = {old: new for new, old in enumerate(order)}
            if any(index[p] >= index[c] for p, c in edges):
                continue
            shuffled = [[index[p] for p in reversed(deps[i])] for i in order]
            actual = discover(shuffled, [index[6], index[2]], [index[3]])
            restored = [
                {k: sorted(order[i] for i in values) for k, values in row.items()}
                for row in actual
            ]
            self.assertCountEqual(restored, expected)
            checked += 1
        self.assertGreater(checked, 1)

    def test_parallel_path_through_barrier_is_still_a_cycle(self):
        deps = [[], [0], [1], [0, 2]]
        self.assertEqual(discover(deps, [3], [1]), [
            {"nodes": [0], "inputs": [], "exports": [0]},
            {"nodes": [2], "inputs": [1], "exports": [2]},
            {"nodes": [3], "inputs": [0, 2], "exports": [3]},
            {"nodes": [2, 3], "inputs": [0, 1], "exports": [3]},
        ])

    def test_observables_live_outside_uses_and_dead_consumers(self):
        deps = [[], [0, 0], [1], [2], [1], [0]]
        actual = discover(deps, [4, 2, 3, 2], [])
        self.assertEqual(actual, discover(deps, [2, 3, 4], []))
        self.assertIn({"nodes": [0, 1, 2, 3], "inputs": [], "exports": [1, 2, 3]},
                      actual)
        self.assertIn({"nodes": [1, 2], "inputs": [0], "exports": [1, 2]}, actual)
        self.assertFalse(any(5 in row["nodes"] for row in actual))

    def test_disconnected_consumers_can_be_joined_by_an_earlier_parent(self):
        rows = discover([[], [0], [0]], [1, 2], [])
        self.assertNotIn([1, 2], [row["nodes"] for row in rows])
        self.assertIn({"nodes": [0, 1, 2], "inputs": [], "exports": [1, 2]}, rows)

    def test_limit_counts_only_live_selectable_nodes(self):
        chain = [[]] + [[i] for i in range(16)]
        self.assertEqual(len(discover(chain, [15], [])), 136)
        self.assertEqual(len(discover(chain, [16], [16])), 136)
        with self.assertRaises(ValueError):
            discover(chain, [16], [])

    def test_reject_invalid_graphs_even_in_dead_code(self):
        for deps, outputs, barriers in (
            ([[0]], [], []), ([[1], []], [], []), ([[], [-1]], [], []),
            ([[]], [1], []), ([[]], [], [-1]),
        ):
            with self.assertRaises(ValueError):
                discover(deps, outputs, barriers)
        for invalid in (False, 0.0, "0", None):
            with self.assertRaises(TypeError):
                discover([[], [invalid]], [], [])
            with self.assertRaises(TypeError):
                discover([[]], [invalid], [])
            with self.assertRaises(TypeError):
                discover([[]], [], [invalid])


if __name__ == "__main__":
    unittest.main()
