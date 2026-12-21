"""Independent small-instance enumeration and the two hardness constructions."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import ceil
from random import Random
import unittest

from shared_synthesis import synthesize


def brute(adj, bags, q, root=0):
    # Enumerate simple walks from the root. A repeated vertex closes a cycle.
    # Nonpositive cycles are removable, so no credit iteration is required.
    def good(d):
        def visit(i, excess, seen):
            if i in seen:
                return excess <= seen[i]
            if excess + max(0, q - 2 - d[i]) > 3:
                return False
            path = {**seen, i: excess}
            weight = max(-4, q - 4 - d[i])
            return all(visit(j, excess + weight, path) for j in adj[i])
        return visit(root, 0, {})

    def cost(d):
        return 1 + 5*len(adj) + sum(len(b)-1 + 2**max(d[i] for i in b) for b in bags)

    return min(cost(d) for d in product(range(ceil(q)+1), repeat=len(adj)) if good(d))


def maxcut_graph(n, edges):
    degree = [sum(i in e for e in edges) for i in range(n)]
    copies = 4*max(degree) + 1
    adj = [[0]]
    for _ in range(n):
        c = len(adj)
        adj[0].append(c)
        adj.extend([[0, c+1, c+3, c+4], [c+2], [c], [c], [c]])
    bags = [(i,) for i in range(len(adj)) for _ in range(copies)]
    for i, j in edges:
        bags.extend([(5*i+2, 5*j+3), (5*i+3, 5*j+2)])
    return adj, bags


def independent_graph(n, edges, q):
    """Private copies only. Auxiliary nodes have mandatory self-loops."""
    delta = ceil(q)-q
    adj = [[] for _ in range(n)]

    def chain(length, begins, ends):
        for _ in range(length-1):
            v = len(adj)
            adj.append([v])
            for u in begins:
                adj[u].append(v)
            begins = [v]
        for u in begins:
            adj[u].extend(ends)

    for i, j in edges:
        length = ceil(1/(2*delta))
        chain(length, [i], [j])
        chain(length, [j], [i])
    chain(ceil(1/delta), range(n), range(n))
    bags = [(i,) for i in range(n)]
    bags.extend((i,) for i in range(n, len(adj)) for _ in range(n+1))
    return adj, bags


class SynthesisTests(unittest.TestCase):
    def check_plan(self, adj, bags, q, root, plan):
        p, d = plan.credit, plan.depths
        self.assertLessEqual(p[root], 3)
        for i, row in enumerate(adj):
            self.assertGreaterEqual(p[i], max(0, q-2-d[i]))
            self.assertGreaterEqual(d[i], 0)
            self.assertLessEqual(d[i], ceil(q))
            for j in row:
                self.assertGreaterEqual(p[i]-p[j], max(-4, q-d[i]-4))
        self.assertEqual(plan.size(), 1 + 5*len(adj) +
                         sum(len(b)-1 + 2**max(d[i] for i in b) for b in bags))

    def test_against_independent_oracle(self):
        rng = Random(2401)
        for n in (1, 2, 3):
            for trial in range(60):
                q = (4, 5, 6, Q(9, 2), Q(19, 4), Q(22, 3))[trial % 6]
                root = rng.randrange(n)
                adj = [set(j for j in range(n) if rng.randrange(4) == 0) for _ in range(n)]
                for i in range(n-1):
                    adj[(i+root) % n].add((i+root+1) % n)
                bags = [(i,) for i in range(n) for _ in range(rng.randrange(1, 4))]
                if trial // 6 % 2:
                    bags += [tuple(rng.sample(range(n), rng.randint(1, n))) for _ in range(4)]
                if trial // 6 == 9:
                    bags = [tuple(range(n))]
                expected = brute(adj, bags, q, root)
                for force in (True, False):
                    p = synthesize(adj, bags, q, root, search=force)
                    self.check_plan(adj, bags, q, root, p)
                    self.assertEqual(p.size(), expected, (adj, bags, q, root, force))

    def test_prefix_and_bit_length(self):
        adj, bags = [[1], [0]], [(0,)]*16 + [(1,)]
        p = synthesize(adj, bags, 6)
        self.assertEqual((p.depths, p.credit, p.size()), ((1, 3), (3, 2), 51))
        q = 10**80
        huge = synthesize(adj, bags, q)
        self.assertEqual(huge.depths, (q-5, q-3))
        self.assertEqual(huge.explored, 1)
        self.assertEqual(huge.coefficient, 20 << (q-5-huge.shift))

    def test_shared_triangle(self):
        adj, bags = maxcut_graph(3, [(0, 1), (1, 2), (2, 0)])
        self.assertEqual(16*len(adj) + 3*sum(map(len, bags)), 724)
        for q in (5, 100):
            p = synthesize(adj, bags, q)
            self.check_plan(adj, bags, q, 0, p)
            self.assertEqual(p.size(), 87 + (271 << (q-5)))
            self.assertEqual(p.backend, "shared-cut")

    def test_fractional_independent_sets(self):
        edges = list(combinations(range(3), 2))
        for mask in range(8):
            graph = [e for j, e in enumerate(edges) if mask & (1 << j)]
            alpha = max(sum(x) for x in product((0, 1), repeat=3)
                        if all(not (x[i] and x[j]) for i, j in graph))
            for q in (Q(13, 3), Q(9, 2), Q(19, 4), Q(298, 3)):
                adj, bags = independent_graph(3, graph, q)
                p = synthesize(adj, bags, q)
                b = ceil(q)-4
                self.assertEqual(p.size(), 1 + 5*len(adj) + (len(bags) << b)
                                 - (alpha << (b-1)))
                self.check_plan(adj, bags, q, 0, p)

    def test_tradeoff_against_geometry(self):
        from shared_controller import Controller
        from test_shared_controller import instance, plan_prices
        from verify_ring import orbit, violation
        from shared_synthesis import minimum_plans, worst_price, best_for_horizon

        adj = ((1,), (2,), (0, 1))
        groups = [(0,)]*3 + [(1,)]*3 + [(2,)]
        plans = list(minimum_plans(adj, groups, 5))
        self.assertEqual({p.depths for p in plans}, {(0, 1, 2), (1, 0, 2)})
        for plan in plans:
            graph, dictionary = instance(adj, groups, plan.depths)
            self.assertEqual((len(graph), len(dictionary), plan.size()), (69, 29, 29))
            prices, start = orbit(graph, dictionary)
            self.assertIsNone(violation(prices, start, 5))
            period = len(prices)-1-start
            gain = prices[-1]-prices[start]
            for h in [*range(1, 101), 10**30]:
                k = max(0, (h-start)//period)
                self.assertEqual(worst_price(adj, plan.depths, h), prices[h-k*period]+k*gain)
            ctrl = Controller(adj, groups, plan.depths)
            self.assertEqual(ctrl.depths, plan.depths)
        for h, d in [(3, (1, 0, 2)), (28, (0, 1, 2))]:
            self.assertEqual(best_for_horizon(adj, groups, 5, h).depths, d)
        for adj, depths in [(((1,), ()), (0, 0)), (((1,), (0,)), (8, 0))]:
            self.assertEqual([worst_price(adj, depths, h) for h in range(1, 101)],
                             plan_prices(adj, depths, 100))

    def test_invalid(self):
        for adj, bags, q in [([[0], [1]], [(0,), (1,)], 5),
                             ([[0]], [()], 5), ([[0]], [(0,)], 5.0),
                             ([[1]], [(0,)], 5), ([[0]], [(0,)], 1)]:
            with self.assertRaises(ValueError):
                synthesize(adj, bags, q)


if __name__ == "__main__":
    unittest.main()
