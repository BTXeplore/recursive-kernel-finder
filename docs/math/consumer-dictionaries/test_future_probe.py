"""Blind inverse probes with shared_synthesis.worst_price as the price oracle."""

from functools import lru_cache
from itertools import combinations, product
import unittest

from future_probe import actual_depths, prefix_class, probe, short_class
from shared_synthesis import synthesize, worst_price


def graphs(n):
    for mask in range(1 << (n*n)):
        yield tuple(tuple(j for j in range(n) if mask & (1 << (i*n+j)))
                    for i in range(n))


@lru_cache(maxsize=20000)
def price(graph, depths, h, root):
    return worst_price(graph, depths, h, root=root)


def oracle(graph, groups):
    # Compute actual depths independently from the inverse implementation.
    memberships = [[g for g, mask in enumerate(groups) if mask >> j & 1]
                   for j in range(len(graph))]

    def quote(root, heights, h):
        assert type(heights) is tuple and len(heights) == len(groups)
        depths = tuple(min(heights[g] for g in row) for row in memberships)
        return price(graph, depths, h, root)

    return quote


def bounds(compatible, union):
    result = []
    for rows in zip(*compatible):
        sets = [set(row) for row in rows]
        operation = set.union if union else set.intersection
        result.append(tuple(sorted(operation(*sets))))
    return tuple(result)


class FutureProbeTests(unittest.TestCase):
    def test_value_of_one_longer_measurement(self):
        # Recover the grouping first, then choose the smallest safe strategy.
        from inverse import recover

        weights = recover(3, (0, 1, 1, 2, 1, 1, 2, 2).__getitem__)
        self.assertEqual(weights, {2: 1, 5: 1})
        masks = tuple(sorted(weights))
        bags = tuple(tuple(i for i in range(3) if b & (1 << i)) for b in masks)
        chain = ((1,), (2,), ())
        f = oracle(chain, masks)
        short = short_class(3, masks, f)
        self.assertEqual(short.maximum, ((1,), (0, 2), ()))
        g = oracle(short.maximum, masks)
        candidates = [h for h in graphs(3) if short.contains(h)]
        self.assertEqual(len(candidates), 3)
        self.assertEqual((f(1, (0, 0), 11), g(1, (0, 0), 11)), (15, 16))
        narrowed = [h for h in candidates if oracle(h, masks)(1, (0, 0), 11) == 15]
        self.assertEqual(narrowed, [chain])
        for q in (5, 6, 12, 100):
            u = 1 << (q - 5)
            robust = synthesize(short.maximum, bags, q)
            precise = synthesize(narrowed[0], bags, q)
            self.assertEqual((robust.size(), precise.size()), (17 + 4*u, 17 + 3*u))

    def test_all_graphs_through_three_vertices(self):
        for n in range(1, 4):
            groups = ((1 << n) - 1, 1) + tuple(1 << j for j in reversed(range(n)))
            for graph in graphs(n):
                calls = []
                model = oracle(graph, groups)

                def quote(i, t, h):
                    calls.append((i, t, h))
                    return model(i, t, h)

                self.assertEqual(probe(n, iter(groups), quote), graph)
                self.assertEqual(len(calls), n*n)
                self.assertTrue(all(h == 7 and set(t) <= {0, 5} for _, t, h in calls))

    def test_group_heights_and_sharing_closure(self):
        groups = (3, 6, 6)
        self.assertEqual(actual_depths(3, groups, [5, 2, 4]), (5, 2, 2))
        for d in product(range(3), repeat=3):
            heights = tuple(max(v for i, v in enumerate(d) if b >> i & 1)
                            for b in groups)
            s = actual_depths(3, groups, heights)
            self.assertTrue(all(a <= b for a, b in zip(d, s)))
            self.assertEqual(tuple(max(v for i, v in enumerate(s) if b >> i & 1)
                                   for b in groups), heights)

    def test_short_class_by_enumerating_matches(self):
        for size in range(1, 4):
            for groups in combinations((1, 2, 3), size):
                if not all(any(b & bit for b in groups) for bit in (1, 2)):
                    continue
                signatures = {}
                for graph in graphs(2):
                    signature = tuple(any(b >> j & 1 for j in row)
                                      for row in graph for b in groups)
                    signatures.setdefault(signature, []).append(graph)
                for family in signatures.values():
                    obs = short_class(2, groups, oracle(family[0], groups))
                    self.assertEqual(obs.maximum, bounds(family, union=True))
                    self.assertEqual(obs.forced, bounds(family, union=False))
                    self.assertEqual([g for g in graphs(2) if obs.contains(g)], family)

    def test_prefix_class_by_enumerating_matches(self):
        for groups in ((3,), (3, 2), (3, 1, 2)):
            for last in (6, 7, 11, 17):
                experiments = [((0,) * len(groups), last),
                               (tuple(5 if b == 3 else 1 for b in groups), last)]
                signatures = {}
                for graph in graphs(2):
                    q = oracle(graph, groups)
                    key = tuple(q(i, t, h) for t, limit in experiments
                                for i in range(2) for h in range(1, limit+1))
                    signatures.setdefault(key, []).append(graph)
                for family in signatures.values():
                    obs = prefix_class(2, groups, iter(experiments), oracle(family[0], groups))
                    self.assertEqual(obs.maximum, bounds(family, union=True))
                    self.assertEqual(obs.forced, bounds(family, union=False))
                    self.assertEqual([g for g in graphs(2) if obs.contains(g)], family)

    def test_longer_future_separates_equal_group_hits(self):
        groups = (3, 2)
        left, right = ((1,), ()), ((0, 1), ())
        a, b = oracle(left, groups), oracle(right, groups)
        short = short_class(2, groups, a)
        self.assertEqual(short.maximum, right)
        self.assertEqual(short.forced, left)
        self.assertEqual(short, short_class(2, groups, b))
        for t in product(range(6), repeat=2):
            for h in range(1, 11):
                for i in range(2):
                    self.assertEqual(a(i, t, h), b(i, t, h))
        self.assertEqual((a(0, (0, 0), 11), b(0, (0, 0), 11)), (15, 16))
        obs = prefix_class(2, groups, [((0, 0), 11)], a)
        self.assertEqual(obs.maximum, left)
        self.assertEqual(obs.forced, left)

    def test_all_price_counterexample_on_finite_samples(self):
        groups = (3, 2)
        full = ((0, 1), (0, 1))
        deleted = ((1,), (0, 1))
        for t in product((0, 1, 4, 5, 21), repeat=2):
            m = min(t)
            for i, s in enumerate((t[0], m)):
                for h in (1, 7, 11, 23, 10**6):
                    extra = max(0, (h + 1 - min(s-m, 4)) // (4+m))
                    for graph in (full, deleted):
                        self.assertEqual(oracle(graph, groups)(i, t, h), h + 2 + extra)

    def test_single_root_counterexample_on_finite_samples(self):
        a, b = ((0, 1), (1,)), ((0, 1), (0, 1))
        for s in product((0, 1, 4, 7), repeat=2):
            for h in (1, 7, 11, 100):
                self.assertEqual(price(a, s, h, 0), price(b, s, h, 0))
        self.assertNotEqual(price(a, (0, 5), 7, 1), price(b, (0, 5), 7, 1))

    def test_delayed_separation(self):
        for n in range(2, 7):
            path = tuple((i+1,) for i in range(n-1)) + ((),)
            loop = ((0, 1),) + path[1:]
            for h in (4*n+2, 4*n+3):
                self.assertEqual(price(loop, (0,)*n, h, 0) - price(path, (0,)*n, h, 0),
                                 int(h == 4*n+3))

    def test_validation(self):
        for n, groups in ((0, ()), (1, (True,)), (2, (1,)), (2, (0, 3)), (2, (4,))):
            with self.assertRaises(ValueError):
                probe(n, groups, self.fail)
        for t in ((-1,), (1, 2), (0.5,)):
            with self.assertRaises(ValueError):
                actual_depths(1, (1,), t)
        with self.assertRaises(ValueError):
            probe(1, (1,), lambda i, t, h: 9)
        # Claim a successor in {1} but none in {0,1}.
        with self.assertRaises(ValueError):
            probe(2, (2, 3), lambda i, t, h: 9 + int(not t[0]) * (i+1) + int(not t[1]))
        with self.assertRaises(ValueError):
            prefix_class(1, (1,), [((1,), 2)], lambda i, t, h: h+3)
        with self.assertRaises(ValueError):
            prefix_class(1, (1,), [((1,), 0)], self.fail)


if __name__ == "__main__":
    unittest.main()
