"""Independent shortest paths over product/decoder choices and hostile certificates."""
import itertools
import json
import random
import unittest
from collections import deque

from .representation import demo, execute, synthesize, verify


def matrix(mask, rows, cols):
    return [[(mask >> (i * cols + j)) & 1 for j in range(cols)] for i in range(rows)]


def brute_costs(rows, cols):
    """BFS over all reachable (first, cache) coefficient pairs, allowing prepayment."""
    atoms = [sum(v << (i * cols) for i in range(rows) if (u >> i) & 1)
             for u in range(1, 1 << rows) for v in range(1, 1 << cols)]
    updates = [(a * x, a * y) for a in atoms for x, y in [(0, 1), (1, 0), (1, 1)]]
    costs = {(0, 0): 0}
    queue = deque(costs)
    while queue:
        first, saved = queue.popleft()
        for dx, dy in updates:
            pair = first ^ dx, saved ^ dy
            if pair not in costs:
                costs[pair] = costs[first, saved] + 1
                queue.append(pair)

    def optimum(a, readers):
        possible = {}
        for t in range(1 << (rows * cols)):
            extra = max(min(costs[b, 0], costs[b ^ t, 0]) for b in readers)
            possible[t] = costs[a, t] + extra
        best = min(possible.values())
        return best, {t for t, cost in possible.items() if cost == best}

    return optimum


class Representation(unittest.TestCase):
    def test_shared_basis_characterization(self):
        # For A=I, decode all possible caches directly from every shortest
        # decomposition, without using the solver or matrix rank.
        def product(a, b, n):
            x, y = matrix(a, n, n), matrix(b, n, n)
            return sum((sum(x[i][k]*y[k][j] for k in range(n)) % 2) << (n*i + j)
                       for i in range(n) for j in range(n))

        for n, count in ((2, 8), (3, 58)):
            identity = sum(1 << (n*i+i) for i in range(n))
            atoms = [sum(v << (n*i) for i in range(n) if (u >> i) & 1)
                     for u in range(1, 1 << n) for v in range(1, 1 << n)]
            together = set()
            for terms in itertools.combinations(atoms, n):
                saved = {0}
                result = 0
                for term in terms:
                    result ^= term
                    saved |= {s ^ term for s in saved}
                if result == identity:
                    together.update(itertools.product(saved, repeat=2))
            projections = [p for p in range(1 << (n*n)) if product(p, p, n) == p]
            self.assertEqual(len(projections), count)
            self.assertEqual(together, {(p, q) for p, q in itertools.product(projections, repeat=2)
                                        if product(p, q, n) == product(q, p, n)})
            self.assertIn((1, 0), together)
            self.assertIn((3, 0), together)
            self.assertNotIn((1, 3), together)

    def test_unique_hidden_value_and_every_input(self):
        result = json.loads(json.dumps(demo()))
        self.assertEqual(result["cache"], matrix(17, 3, 3))
        self.assertEqual((result["cost"], result["no_cache_cost"], result["examined_shared"]),
                         (4, 5, 512))
        self.assertFalse(result["can_dispatch"])
        self.assertFalse(result["authorizes_speed_claim"])
        for a, b, c, x, y, z in itertools.product((0, 1), repeat=6):
            for i, out in enumerate((a*z ^ b*y, a*x ^ b*z, (a ^ c)*x ^ b*y)):
                self.assertEqual(execute(result, [a, b, c], [x, y, z], i),
                                 dict(first=a*x ^ b*y ^ c*z, cache=a*x ^ b*y, reader=out))
        # Every B has rank two. Enumerate T with B+T an actual rank-one atom.
        atoms = {sum(v << (3 * i) for i in range(3) if (u >> i) & 1)
                 for u in range(1, 8) for v in range(1, 8)}
        self.assertEqual({t for t in range(512) if all(b ^ t in atoms for b in (20, 33, 81))},
                         {17})

    def test_all_two_by_two_with_two_readers(self):
        oracle = brute_costs(2, 2)
        space = range(16)
        for a in space:
            for goals in itertools.combinations_with_replacement(space, 2):
                best, optima = oracle(a, goals)
                first = matrix(a, 2, 2)
                readers = [matrix(b, 2, 2) for b in goals]
                result = synthesize(first, readers)
                self.assertEqual(result["cost"], best)
                self.assertIn(result["cache"], [matrix(t, 2, 2) for t in optima])
                self.assertTrue(verify(first, readers, result))

    def test_rectangular_and_zero(self):
        rng = random.Random(97)
        for rows, cols in [(1, 3), (2, 3), (3, 2), (3, 1)]:
            oracle = brute_costs(rows, cols)
            for _ in range(50):
                a, *goals = [rng.randrange(1 << (rows * cols)) for _ in range(6)]
                first = matrix(a, rows, cols)
                readers = [matrix(b, rows, cols) for b in goals]
                result = synthesize(first, readers)
                self.assertEqual(result["cost"], oracle(a, goals)[0])
                self.assertTrue(verify(first, readers, result))
        zero = synthesize([[0]], [[[0]]])
        self.assertEqual(zero["cost"], 0)
        self.assertEqual(execute(zero, [1], [1], 0), dict(first=0, cache=0, reader=0))

    def test_accepts_a_different_optimal_prepaid_program(self):
        first, readers = [[0]], [[[1]]]
        result = synthesize(first, readers)
        self.assertEqual(result["prefix"]["products"], [])
        result["cache"] = [[1]]
        result["prefix"] = dict(products=[[[1], [1]]], output=[0], save=[1])
        result["branches"] = [dict(use_cache=1, products=[])]
        self.assertTrue(verify(first, readers, result))

    def test_rejects_correct_but_suboptimal(self):
        first, readers = [[1]], [[[1]]]
        result = synthesize(first, readers)
        result["branches"] = [dict(use_cache=0, products=[[[1], [1]]])]
        result.update(cost=2, upper=2, lower=2)
        with self.assertRaisesRegex(ValueError, "strictly cheaper"):
            verify(first, readers, result)

    def test_tampering(self):
        first, readers = [[1]], [[[1]]]
        for changes in (dict(domain="real"), dict(can_dispatch=True), dict(upper=True),
                        dict(examined_shared=1), dict(no_cache_cost=3), dict(cache=[[0]]),
                        dict(extra=0), dict(branches=[]), dict(branches=[{}]),
                        dict(branches=[dict(use_cache=0, products=[])]),
                        dict(prefix=dict(products=[[[True], [1]]], output=[1], save=[1])),
                        dict(prefix=dict(products=[[[0], [1]]], output=[1], save=[1]))):
            result = synthesize(first, readers)
            result.update(changes)
            with self.assertRaises(ValueError):
                verify(first, readers, result)

    def test_invalid_inputs(self):
        for first in ([], [[]], None, [1], [[0], []], [[True]], [[1.0]], [[-1]],
                      [[2]], [[0] * 17]):
            with self.assertRaises(ValueError):
                synthesize(first, [[[0]]])
        for readers in ([], [[[1, 0]]], [[[1]]] * 65, None, [[[False]]]):
            with self.assertRaises(ValueError):
                synthesize([[1]], readers)
        for left, right, index in (([0], [1], -1), ([0], [1], 1), ([0], [0], False),
                                   ([True], [1], 0), ([1], [1, 1], 0)):
            with self.assertRaises(ValueError):
                execute(synthesize([[1]], [[[1]]]), left, right, index)
