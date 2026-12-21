"""Exact checks of the signed-graph reduction and its inverse."""
from fractions import Fraction
from itertools import combinations, product
import unittest

from shared_synthesis import synthesize, worst_price
from signed_price import gadget, read_pair, recover_signs, residual


def penalty(vertices, weights, signs):
    """Brute force over states of the requested modules only."""
    active = [(e, w) for e, w in weights.items() if set(e) <= vertices]
    return min(sum(w for (i, j), w in active if x[i] ^ x[j] != signs[i, j])
               for bits in product((0, 1), repeat=len(vertices))
               for x in [dict(zip(vertices, bits))])


def switches(n, signs):
    """Explicitly enumerate the switch orbit in insertion order."""
    return {tuple(s ^ a[i] ^ a[j] for (i, j), s in signs.items())
            for a in product((0, 1), repeat=n)}


def relaxed_modules(b):
    """Allow all triples satisfying the local cycles, with cheapest leaves."""
    # Exponents are at most 4 after shifting and have nonnegative sum.
    for t in range(max(-b, -4), 5):
        for u in range(max(-b, -8), 5):
            for v in range(max(-b, -t-u), 5):
                x, y = 1 << (b+u), 1 << (b+v)
                private = (1 << (b+t)) + 2*(1 << max(0, b-t)) + x + y
                yield private, x, y


class SignedTests(unittest.TestCase):
    def test_rounding(self):
        # Even allow leaf depths to exceed q in the algebraic lower bound.
        base = 1 << 96
        checked = 0
        for t in range(-96, 5):
            for u in range(-96, 5):
                for v in range(max(u, -t-u), 5):
                    checked += 1
                    x, y = 1 << (96+u), 1 << (96+v)
                    private = (1 << (96+t)) + 2*(1 << (96-t)) + x + y
                    inc = max(0, base//2 - x) + max(0, base - y)
                    gap = private - 9*base//2 - 2*inc
                    self.assertGreaterEqual(gap, 0)
                    self.assertEqual(gap == 0, (t, u, v) in ((1, -1, 0), (2, -1, -1)))
        self.assertEqual(checked, 252)

    def test_triangle_geometry_and_cut(self):
        from test_shared_controller import instance
        weights = dict.fromkeys(combinations(range(3), 2), 1)
        adj, groups = gadget(3, weights, weights)
        self.assertEqual((len(adj), len(groups), sum(map(len, groups))), (16, 22, 28))
        small = synthesize(adj, groups, 5)
        graph, dictionary = instance(adj, groups, small.depths)
        self.assertEqual((len(graph), len(dictionary), small.size()), (340, 126, 126))
        plan = synthesize(adj, groups, 100)
        self.assertEqual(plan.size(), 1544949169028154583074107031639)
        self.assertEqual(plan.size() - (87 + (38 << 95)), 1 << 95)
        self.assertEqual(residual(plan.size(), 3, 3, 100, 1), 1)
        for i, row in enumerate(adj):
            p, s = plan.credit[i], plan.depths[i]
            self.assertGreaterEqual(p, max(0, 98-s))
            for j in row:
                self.assertGreaterEqual(p-plan.credit[j], max(-4, 96-s))
        self.assertLessEqual(plan.credit[0], 3)

    def test_loop_tie_outside_simple_graphs(self):
        # A cut self-loop uses two copies of {X,Y}, and counts twice in degree.
        adj, groups = gadget(1, {}, {})
        groups.extend([(2, 3), (2, 3)])
        self.assertEqual(synthesize(adj, groups, 6).size(), 63)
        depths = [2, 4, 1, 1, 0, 0]
        credit = [2, 2, 4, 3, 4, 4]
        for i, row in enumerate(adj):
            self.assertGreaterEqual(credit[i] + depths[i], 4)
            for j in row:
                self.assertGreaterEqual(credit[i]-credit[j], max(-4, 2-depths[i]))
        self.assertEqual(33 + sum(1 << max(depths[i] for i in g) for g in groups), 63)

    def test_triangle_independent_lower_bound(self):
        # No potential constraints here, so this is a relaxation of G.2.
        unit = 1 << 95
        modules = [row for row in relaxed_modules(96) if row[0] <= 19*unit]
        self.assertEqual(len(modules), 73)
        checked = ties = 0
        for state in product(modules, repeat=3):
            cost = 2*unit + sum(p for p, _, _ in state)
            if cost > 39*unit:
                continue
            checked += 1
            for (_, x, y), (_, z, t) in combinations(state, 2):
                cost += max(x, t) + max(y, z)
            self.assertGreaterEqual(cost, 39*unit)
            ties += cost == 39*unit
        self.assertEqual((checked, ties), (27973, 6))

    def test_four_vertices(self):
        edges = list(combinations(range(4), 2))
        subsets = [frozenset(i for i in range(4) if mask >> i & 1) for mask in range(16)]
        orbits, bare, observed = set(), set(), set()
        count = 0
        for code in product((-1, 0, 1), repeat=len(edges)):
            count += 1
            signs = {e: s for e, s in zip(edges, code) if s >= 0}
            weights = dict.fromkeys(signs, 1)
            table = {v: penalty(v, weights, signs) for v in subsets}
            queries = []

            def quote(vertices):
                queries.append(vertices)
                return table[vertices]

            recovered = recover_signs(4, weights, quote)
            orbit = switches(4, signs)
            self.assertIn(tuple(recovered[e] for e in signs), orbit)
            # |orbit|=2^(n-c), hence |orbit|*2^(query count)=2^m.
            self.assertEqual(len(orbit) << len(queries), 1 << len(signs))
            self.assertEqual(len(queries), len(set(queries)))
            orbits.add((tuple(signs), min(orbit)))
            bare.add(tuple(table.values()))
            observed.add((tuple(signs), tuple(table.values())))
        self.assertEqual((count, len(orbits), len(observed), len(bare)),
                         (729, 108, 108, 13))

    def test_split_chord_disconnected(self):
        # The fundamental cycle 3-1-0-2-4 has chord 1-2.
        edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (5, 6)]
        weights = {e: Fraction(i+1, 3) for i, e in enumerate(edges)}
        for bits in product((0, 1), repeat=len(edges)):
            signs = dict(zip(edges, bits))
            asked = []

            def quote(vertices):
                asked.append(vertices)
                return penalty(vertices, weights, signs)

            got = recover_signs(8, weights, quote)
            self.assertEqual(asked, [{0, 1, 2}, {1, 2, 3, 4}])
            self.assertIn(tuple(got[e] for e in edges), switches(8, signs))

    def test_induced_raw_prices(self):
        weights = {(0, 1): 1, (0, 2): 2, (1, 2): 1, (1, 3): 1, (2, 3): 2}
        signs = {(0, 1): 1, (0, 2): 0, (1, 2): 0, (1, 3): 1, (2, 3): 1}

        def quote(vertices):
            ids = {v: i for i, v in enumerate(sorted(vertices))}
            w, s = {}, {}
            for (i, j), a in weights.items():
                if i in ids and j in ids:
                    w[ids[i], ids[j]] = a
                    s[ids[i], ids[j]] = signs[i, j]
            adj, groups = gadget(len(ids), w, s, copies=3)
            raw = synthesize(adj, groups, 6).size()
            return residual(raw, len(ids), sum(w.values()), 6, 3)

        got = recover_signs(4, weights, quote)
        self.assertIn(tuple(got[e] for e in weights), switches(4, signs))

    def test_pinned_edge(self):
        # Lower bound via independent cycle relaxation, upper bound via G.4.
        q = 6
        b, unit = q-4, 1 << (q-5)
        w, copies = 2, 1
        for sign in (0, 1):
            adj, groups = gadget(2, {(0, 1): w}, {(0, 1): sign}, copies)
            totals = []
            delta = 1 + 5*len(adj) + 2*w
            for bit in (0, 1):
                modules = list(relaxed_modules(b))
                lower = min(a + c + w*(max(x, t) + max(y, z) if sign else
                                        max(x, z) + max(y, t))
                            for a, x, y in modules if x >= 2*unit
                            for c, z, t in modules if (t if bit else z) >= 2*unit)
                self.assertEqual(lower, (18 + w*(3 + (bit != sign)))*unit)
                depths = [b]
                for s in (0, bit):
                    depths.extend((b+1, b-s, b-1+s, b-1, b-1))
                total = delta + sum(1 << max(depths[i] for i in g) for g in groups)
                self.assertEqual(total, delta + 2*unit + lower)
                totals.append(total)
                for start in (2, 7+bit):
                    self.assertEqual(worst_price(adj, depths, b+2, start), b+4)
                    other = start + 1 if start in (2, 7) else start - 1
                    self.assertEqual(worst_price(adj, depths, b+2, other), b+5)
            self.assertEqual(read_pair(*totals, q), (sign, w))
        self.assertIsNone(read_pair(100, 100, q))

    def test_invalid(self):
        for bad in ({(1, 1): 1}, {(1, 0): 1}, {(0, 3): 1}, {(0, 1): 0}):
            with self.assertRaises(ValueError):
                recover_signs(3, bad, lambda _: 0)
        tri = dict.fromkeys(combinations(range(3), 2), 1)
        with self.assertRaises(ValueError):
            recover_signs(3, tri, lambda _: 2)
        with self.assertRaises(ValueError):
            read_pair(100, 101, 6)


if __name__ == "__main__":
    unittest.main()
