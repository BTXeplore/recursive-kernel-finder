"""Direct comparisons with independent incidence and Bellman calculations."""

from copy import copy
from fractions import Fraction as Q
from itertools import permutations, product
import unittest

from symbolic_ring import Controller
from verify_ring import basis, instance, meet, orbit


def extend(prices, start, h):
    """Read the repeated, shifted Bellman table, with no controller assumptions."""
    if h < len(prices):
        return prices[h]
    cycles, offset = divmod(h - start, len(prices) - 1 - start)
    return prices[start + offset] + cycles * (prices[-1] - prices[start])


def deadlines(depths, stop):
    """Minimum length to force k charges, allowing three-step skips."""
    # For each successive layer, either pay for a skip or force another charge.
    costs, best = [0], [0] + [stop + 1] * (stop // 5)
    for m in range(stop // 3):
        n = depths[m % len(depths)] + 3
        left = [t + 3 for t in costs] + [stop + 1]
        right = [stop + 1] + [t + n for t in costs]
        costs = list(map(min, left, right))
        for k in range(1, min(len(best), len(costs))):
            best[k] = min(best[k], costs[k])
    return [t for t in best[1:] if t <= stop]


class SymbolicRingTests(unittest.TestCase):
    def test_incidence_and_range(self):
        samples = [(2, 5, (2, 2)), (3, Q(16, 3), (3, 2, 2)),
                   (3, Q(17, 3), (3, 3, 2)), (3, Q(567, 100), (3, 3, 3)),
                   (4, Q(11, 2), (3, 3, 2, 2)), (3, None, (5, 5, 5))]
        for r, q, depths in samples:
            graph, expected = instance(depths)
            policy = Controller(r, q)
            current = (0, "C", 0)
            found = {basis(policy.step(current))}
            for i, depth in enumerate(depths):
                self.assertEqual(policy.limit, None if q is None else depth)
                for word in product(range(2), repeat=depth):
                    trial, line = copy(policy), basis(policy.step(current))
                    for j, b in enumerate(word):
                        side = "AB"[j % 2]
                        vertex, check = (i, side, b), (i, "G" + side, b)
                        hit = meet(line, graph[vertex][0])
                        line = basis(hit + graph[check][0])
                        self.assertEqual(basis(trial.step(vertex)), line)
                        found.add(line)
                        probe = copy(trial)
                        bridge = basis(graph[check][0] + graph[((i + 1) % r, "C", 0)][0])
                        self.assertEqual(basis(probe.step(check)), bridge)
                        self.assertEqual(basis(probe.step(check)), bridge)
                        found.add(bridge)
                    if q is not None:
                        for j in range(depth, depth + 4):
                            self.assertEqual(basis(trial.step((i, "AB"[j % 2], j % 2))), line)
                policy.step((i, "A", 0))
                policy.step((i, "GA", 0))
                current = ((i + 1) % r, "C", 0)
                found.add(basis(policy.step(current)))
            self.assertEqual(found, set(expected))
            self.assertEqual(policy.layer, 0)
            self.assertEqual(policy.limit, None if q is None else depths[0])

    def test_exact_prices_for_every_horizon(self):
        for depths, q in [((2, 2), 5), ((3, 2, 2), Q(16, 3)),
                          ((3, 3, 2), Q(17, 3)), ((3, 3, 3), Q(567, 100)),
                          ((3, 3, 2, 2), Q(11, 2)), ((4, 3), Q(13, 2))]:
            calc = Controller(len(depths), q)
            prices, start = orbit(*instance(depths))
            # Compare the whole transient and a common period including drift.
            span = sum(s + 3 for s in depths)
            repeat = len(prices) - 1 - start
            for h in range(max(1, start) + span * repeat + 1):
                self.assertEqual(calc.worst_price(h), extend(prices, start, h))
            self.assertEqual(calc.worst_price(10**80), extend(prices, start, 10**80))
        self.assertEqual(Controller(3, Q(17, 3)).worst_price(3417), 4022)
        self.assertEqual(Controller(3).worst_price(10**80), 10**80 + 2)

    def test_skips_and_order(self):
        for ds in ((6, 2), (3, 3, 2, 2)):
            results = {}
            for depths in sorted(set(permutations(ds))):
                prices, start = orbit(*instance(depths))
                times = deadlines(depths, 100)
                actual = [extend(prices, start, h) for h in range(1, 101)]
                results[depths] = actual
                for h, price in enumerate(actual, 1):
                    self.assertEqual(price, h + 2 + sum(t <= h for t in times))
            self.assertEqual(results[ds], list(map(min, zip(*results.values()))))
            if ds == (6, 2):
                self.assertEqual(deadlines(ds, 20)[0], 8)
            else:
                self.assertEqual(results[ds][10], 14)
                self.assertEqual(results[3, 2, 3, 2][10], 15)

    def test_controller_on_all_paths(self):
        # Run the actual controller on every possible next request. Two
        # histories can merge only with identical program state and exit.
        for depths, q in [((2, 2), 5), ((3, 3, 2), Q(17, 3)),
                          ((3, 3, 2, 2), Q(11, 2))]:
            graph, dictionary = instance(depths)
            model = Controller(len(depths), q)
            states = {None: (model, None, ((0, "C", 0),))}
            recent = {None: 0}
            span = sum(x + 3 for x in depths)
            cache, seen = {}, {}
            for h in range(1, 501):
                next_scores = {}
                for key, value in recent.items():
                    if key not in cache:
                        prev, entry, successors = states[key]
                        transitions = []
                        for v in successors:
                            nxt = copy(prev)
                            exit_line = basis(nxt.step(v))
                            self.assertIn(exit_line, dictionary)
                            req, edges = graph[v]
                            both = meet(req, exit_line)
                            cost = (4 - len(both) if entry is None
                                    else 2 - len(meet(entry, both)))
                            out = (tuple(getattr(nxt, k) for k in nxt.__slots__), exit_line)
                            states[out] = nxt, exit_line, edges
                            transitions.append((out, cost))
                        cache[key] = transitions
                    for out, cost in cache[key]:
                        next_scores[out] = max(value + cost, next_scores.get(out, -1))
                recent = next_scores
                price = max(recent.values())
                self.assertEqual(price, model.worst_price(h))
                signature = (h % span, frozenset((k, v - price) for k, v in recent.items()))
                if signature in seen:
                    h0, start = seen[signature]
                    self.assertEqual(price - start, (h - h0) // span * (span + len(depths)))
                    break
                seen[signature] = h, price
            else:
                self.fail("controller did not repeat its normalized costs in 500 steps")

    def test_streaming_and_boundaries(self):
        with self.assertRaises(TypeError):
            Controller(3, 5.67)
        with self.assertRaises(ValueError):
            Controller(1)
        with self.assertRaises(ValueError):
            Controller(3, Q(499, 100))
        calc = Controller(3, Q(17, 3))
        with self.assertRaises(ValueError):
            calc.step((0, "A", 0))
        calc.step((0, "C", 0))
        calc.step((0, "A", 1))
        with self.assertRaises(ValueError):
            calc.step((0, "GA", 0))
        self.assertEqual(calc.step((0, "B", 0)), ((0, 4, 0, 30), (30, 8, 0, 30)))
        for i in range(20000):
            calc.step((0, "AB"[i % 2], i % 2))
        self.assertEqual((calc.depth, calc.d), (3, 180))
        # Compiling this case cannot allocate a table of layers or main words.
        large = Controller(10**80, 10**60)
        self.assertEqual(large.worst_price(10**60), 10**60 + 3)
        self.assertEqual(large.limit, 10**60 - 3)


if __name__ == "__main__":
    unittest.main()
