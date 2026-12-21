"""Compare the shared-tree strategy with incidence geometry and full Bellman DP."""

from copy import copy
from fractions import Fraction
import unittest

from shared_controller import Controller
from shared_synthesis import synthesize
from test_shared_synthesis import maxcut_graph
from verify_ring import basis, meet, orbit, point, violation


def instance(successors, groups, depths):
    """Build the graph and all small trees directly from the coordinates."""
    n = len(depths)
    scale = 1
    while scale <= 10 * (n + len(groups)):
        scale *= 2
    seeds = [Fraction(1, 2) + Fraction(k, scale)
             for k in range(1, n + len(groups) + 1)]
    graph, dictionary = {}, set()

    def pair(first, second, p, q, after):
        exits = (first, second, *after)
        graph[first] = p, exits
        graph[second] = q, exits
        line = basis(p + q)
        dictionary.add(line)
        return line

    for i, row in enumerate(successors):
        u, v = point(2, 2 * seeds[i], 0), point(3, 3 * seeds[i], 0)
        z = point(2, 10 + i, 0)
        labels = [g for g, group in enumerate(groups) if i in group]
        start = pair((i, "C", 0), (i, "C", 1), u, v,
                     [(i, "D", g) for g in labels])
        pair((i, "K", 0), (i, "K", 1), z, point(2, 0, 0),
             [(j, "C", 0) for j in row])
        actions = [("D", g, seeds[n + g] / seeds[i], 7, seeds[n + g], "A")
                   for g in labels]
        for b in (0, 1):
            actions.extend([("A", b, b, 6, b, "B"), ("B", b, 5 - b, -1, b, "A")])
        for kind, k, x, px, py, side in actions:
            guard = i, "G" + kind, k, 0
            pair(guard, (i, "G" + kind, k, 1), point(px, py, 0), z, [(i, "K", 0)])
            request = basis(point(x, 0, 0) + point(x, 1, 0))
            graph[i, kind, k] = request, ((i, side, 0), (i, side, 1), guard)

        frontier = {start}
        for k in range(depths[i]):
            kind = "D" if k == 0 else ("A" if k % 2 else "B")
            exits = set()
            for line in frontier:
                for label in labels if k == 0 else (0, 1):
                    hit = meet(line, graph[i, kind, label][0])
                    guard = graph[i, "G" + kind, label, 0][0]
                    exits.add(basis(hit + guard))
            dictionary.update(exits)
            frontier = exits
    return graph, tuple(sorted(dictionary))


def plan_prices(successors, depths, horizons):
    """Enumerate the four timing choices of Lemma G.4 by available steps."""
    extra = []
    for budget in range(horizons):
        row = []
        for i, s in enumerate(depths):
            best = int(budget >= s + 2)
            for j in successors[i]:
                if budget >= 4:
                    best = max(best, extra[budget - 4][j])
                if budget >= s + 4:
                    best = max(best, 1 + extra[budget - s - 4][j])
            row.append(best)
        extra.append(row)
    return [h + 2 + row[0] for h, row in enumerate(extra, 1)]


class SharedControllerTests(unittest.TestCase):
    def replay(self, ctrl, graph, dictionary, stop):
        """Explore every controller transition using exact intersections."""
        states = {None: (ctrl, None)}
        transitions, emitted = {}, set()
        queue = [None]
        while queue:
            key = queue.pop()
            old, incoming = states[key]
            transitions[key] = []
            legal = graph[key[0]][1] if key else ((0, "C", 0),)
            self.assertEqual(old.next_vertices, frozenset(legal))
            for v in legal:
                i, kind, k = v[:3]
                trial = copy(old)
                points = trial.step(v)
                self.assertTrue(all(type(x) is int for p in points for x in p))
                self.assertTrue(all(p[3] > 0 for p in points))
                outgoing = basis(points)
                request = graph[v][0]
                if kind in ("A", "B", "D"):
                    hit = meet(incoming, request)
                    self.assertEqual(len(hit), 1)
                    guard = graph[i, "G" + kind, k, 0][0]
                    expected = (incoming if old.depth == old.depths[i]
                                else basis(hit + guard))
                else:
                    expected = basis(graph[v[:-1] + (0,)][0] + graph[v[:-1] + (1,)][0])
                self.assertEqual(outgoing, expected)
                emitted.add(outgoing)
                both = meet(request, outgoing)
                cost = 4 - len(both) if incoming is None else 2 - len(meet(incoming, both))
                # Vertex, prefix depth and exact line determine future outputs.
                child = v, trial.depth, outgoing
                if child not in states:
                    states[child] = trial, outgoing
                    queue.append(child)
                transitions[key].append((child, cost))
        self.assertEqual(emitted, set(dictionary))
        frontier, prices = {None: 0}, []
        for _ in range(stop):
            new = {}
            for state, cost in frontier.items():
                for child, fee in transitions[state]:
                    new[child] = max(new.get(child, -1), cost + fee)
            frontier = new
            prices.append(max(frontier.values()))
        return prices

    def test_all_branches_and_bellman(self):
        cases = [
            (((0,),), ((0,),), (0,)),
            (((1,), ()), ((0, 1), (0,), (1,)), (1, 2)),
            (((0, 1), (0,)), ((0, 1), (0,), (0, 1), (1,)), (2, 3)),
            (((1,), (2,), (0,)), ((0,), (1,), (2,)), (2, 2, 5)),
            (((1,), (0,)), ((0,), (1,)), (6, 0)),
        ]
        for successors, groups, depths in cases:
            with self.subTest(depths=depths):
                graph, dictionary = instance(successors, groups, depths)
                n, d = len(depths), sum(map(len, groups))
                trees = sum(2 ** max(depths[i] for i in group) - 1 for group in groups)
                self.assertEqual(len(graph), 16 * n + 3 * d)
                self.assertEqual(len(dictionary), 1 + 5 * n + d + trees)
                ctrl = Controller(successors, groups, depths)
                expected = plan_prices(successors, depths, 100)
                self.assertEqual(self.replay(ctrl, graph, dictionary, 100), expected)
                # Bellman can choose any exit on every step, even the last.
                prices, start = orbit(graph, dictionary)
                period = len(prices) - 1 - start
                gain = prices[-1] - prices[start]
                for h, value in enumerate(expected, 1):
                    cycles = max(0, (h - start) // period)
                    self.assertEqual(prices[h - cycles * period] + cycles * gain, value)
                if depths == (2, 2, 5):
                    self.assertEqual(violation(prices, start, 7), 11)
                if depths == (0,):
                    self.assertIsNone(violation(prices, start, 4))

    def test_actual_shared_depth_and_extra_lines(self):
        successors, groups = ((1,), (0,)), ((0, 1),)
        graph, dictionary = instance(successors, groups, (0, 2))
        # The tree stored for entry 1 is also available from entry 0.
        self.assertEqual(dictionary, instance(successors, groups, (2, 2))[1])
        # Include a partial deeper level and an arbitrary out-of-plane line.
        deeper = instance(successors, groups, (3, 3))[1]
        partial = next(line for line in deeper if line not in dictionary)
        extra = basis(point(0, 0, 1) + point(1, 0, 1))
        prices, _ = orbit(graph, dictionary + (partial, extra))
        self.assertEqual(prices[1:], plan_prices(successors, (2, 2), len(prices) - 1))

    def test_synthesis_to_execution(self):
        successors, groups = ((1,), ()), ((0, 1), (1,))
        plan = synthesize(successors, groups, 6)
        self.assertEqual((plan.depths, plan.size()), ((2, 1), 18))
        graph, dictionary = instance(successors, groups, plan.depths)
        self.assertEqual(len(dictionary), plan.size())
        ctrl = Controller(successors, groups, plan.depths)
        self.assertEqual(self.replay(ctrl, graph, dictionary, 100),
                         plan_prices(successors, plan.depths, 100))
        self.assertIsNone(violation(*orbit(graph, dictionary), 6))

    def test_triangle_range(self):
        # At q=5 we can exhaust the actual lines even for the 724-vertex graph.
        successors, groups = maxcut_graph(3, [(0, 1), (1, 2), (2, 0)])
        plan = synthesize(successors, groups, 5)
        graph, dictionary = instance(successors, groups, plan.depths)
        self.assertEqual((len(graph), len(dictionary)), (724, 358))
        ctrl = Controller(successors, groups, plan.depths)
        self.assertEqual(self.replay(ctrl, graph, dictionary, 25),
                         plan_prices(successors, plan.depths, 25))

    def test_frozen_and_large_depth(self):
        ctrl = Controller(((0,),), ((0,),), (96,))
        ctrl.step((0, "C", 0))
        ctrl.step((0, "D", 0))
        for k in range(95):
            line = ctrl.step((0, "AB"[k % 2], k % 2))
        for k in range(95, 2000):
            self.assertEqual(ctrl.step((0, "AB"[k % 2], k % 2)), line)
        self.assertEqual(ctrl.depth, 96)
        large = Controller(((),), ((0,),), (10**80,))
        large.step((0, "C", 0))
        large.step((0, "D", 0))
        self.assertEqual(large.depth, 1)

    def test_validation_and_nonzero_root(self):
        for args in [(((),), (), (0,)), (((),), ((),), (1,)),
                     (((1,),), ((0,),), (1,)), (((), ()), ((0, 1),), (1, 2)),
                     (((),), ((0,),), (-1,)), (((),), ((0,),), (True,))]:
            with self.assertRaises(ValueError):
                Controller(*args)
        ctrl = Controller(iter(((), (0,))), iter(((0, 1),)), iter((0, 1)), root=1)
        for bad in [(0, "C", 0), (True, "C", 0), (1, "C", 0.0), (1, "C", [])]:
            with self.assertRaises(ValueError):
                ctrl.step(bad)
        ctrl.step((1, "C", 0))
        ctrl.step((1, "D", 0))
        for bad in [(1, "GD", 0, 1), (1, "B", 0), (1, "K", 0), (1, "GA", 0, 0)]:
            with self.assertRaises(ValueError):
                ctrl.step(bad)
        ctrl.step((1, "GD", 0, 0))
        ctrl.step((1, "GD", 0, 1))
        ctrl.step((1, "K", 0))
        ctrl.step((1, "K", 1))
        with self.assertRaises(ValueError):
            ctrl.step((1, "C", 0))
        entry = ctrl.step((0, "C", 0))
        self.assertEqual(ctrl.step((0, "D", 0)), entry)


if __name__ == "__main__":
    unittest.main()
