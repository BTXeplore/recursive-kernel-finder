"""Exhaustive oracle with literal sets of vectors, independent of cut recursion."""
from functools import lru_cache
from itertools import combinations, product
from random import Random
import unittest

import core_planes as raw
from cuts import (Frontier, certify, check_schedule, core_choice, cut_bound,
                  meet, schedule, span)


@lru_cache(None)
def spaces(d):
    return tuple(sorted({raw.span(xs) for i in range(d+1)
                         for xs in combinations(range(1, 1 << d), i)},
                        key=lambda s: (len(s), sorted(s))))


def rows(space):
    return tuple(sorted(space - {0}))


def dim(space):
    return len(space).bit_length()-1


@lru_cache(None)
def buy(source, need, leave):
    # Each missing independent row may be bought directly. Allow purchases
    # unrelated to today's output and every subspace as the next cache.
    return dim(raw.span(source | need | leave))-dim(source)


@lru_cache(None)
def legal(d, k):
    return tuple(s for s in spaces(d) if dim(s) <= k)


def optimum(d, costs, stages):
    for w, k in stages:
        costs = {b: min(c+buy(a, w, b) for a, c in costs.items()) for b in legal(d, k)}
    return min(costs.values())


@lru_cache(None)
def initial_prices():
    # Inspect every representable preimage in the actual eight-dimensional
    # slice space. This makes no assumption of a six-product initial plan.
    atoms = {v*m for v in range(1, 16) for m in (1, 16, 17)}
    preimages = []
    for space in spaces(4):
        h = frozenset(x for x in range(256) if raw.quotient(x) in space)
        if raw.span(atoms & h) == h:
            preimages.append((space, dim(h)))
    return {a: min(c for space, c in preimages if a <= space) for a in spaces(4)}


def pack(stages):
    return [(span(rows(w)), k) for w, k in stages]


class TestCuts(unittest.TestCase):
    def check_fixed(self, d, start, stages):
        t, seq = span(rows(start)), pack(stages)
        oracle = optimum(d, {start: 0}, stages)
        f = Frontier.start(t)
        for w, k in seq:
            f = f.append(w, k)
            self.assertLessEqual(len(f.terms), min(d//2, k)+1)
        self.assertEqual(f.value(), oracle)
        self.assertEqual(cut_bound(t, seq)[0], oracle)
        self.assertEqual(check_schedule(t, seq, schedule(t, seq)), oracle)
        return f

    def test_all_two_dimensional(self):
        seen, normalized = {}, {}
        # Every start subspace and three stages of arbitrary demands and capacities.
        for start, *stages in product(spaces(2), *[list(product(spaces(2), range(3)))]*3):
            f = self.check_fixed(2, start, stages)
            signature = tuple(f.value(rows(s)) for s in spaces(2))
            self.assertEqual(seen.setdefault(signature, f), f)
            gaps = tuple(x-f.value() for x in signature)
            self.assertEqual(normalized.setdefault(gaps, f.incremental()), f.incremental())

    def test_mixed_demands(self):
        rng = Random(39)
        for a, b in product(spaces(4), repeat=2):
            self.assertEqual(raw.span(meet(rows(a), rows(b))), a & b)
        for _ in range(300):
            seq = [(rng.choice(spaces(3)), rng.randrange(4)) for _ in range(6)]
            self.check_fixed(3, rng.choice(spaces(3)), seq)

    def test_free_choice_of_core(self):
        prices = initial_prices()
        rng = Random(3904)
        for _ in range(120):
            cases = [rng.choice(spaces(4)) for _ in range(4)]
            k = rng.randrange(5)
            seq = [(s, rng.randrange(5)) for s in cases]
            optimal = optimum(4, {t: c for t, c in prices.items() if dim(t) <= k}, seq)
            self.assertEqual(certify(2, k, pack(seq))["total"], optimal)
            self.assertEqual(core_choice(2, pack(seq)), core_choice(2, [(w, 0) for w, _ in pack(seq)]))

    def test_joint_count_and_promise(self):
        for n in (1, 2, 3):
            x = tuple(1 << (2*i) for i in range(n))
            y = tuple(v << 1 for v in x)
            for m in (1, 2, 4, 8):
                for order, cost in (((x, y)*m, n*(m+3)), ((x,)*m+(y,)*m, 4*n)):
                    self.assertEqual(certify(n, n, [(w, n) for w in order])["total"], cost)
        # Two individually free next requests cannot both be free in one slot.
        f = Frontier.start().append((1, 2), 1)
        self.assertEqual([f.value(u) for u in ((), (1,), (2,), (1, 2))], [2, 2, 2, 3])
        self.assertFalse(any({1, 2} <= c for c in legal(2, 1)))

    def test_one_line_can_hide_a_pair(self):
        f = Frontier.start().append((1, 2, 4), 2)
        a, b = f.append((1,), 3), f.append((2,), 3)
        for row in range(8):
            self.assertEqual(a.value((row,)), b.value((row,)))
        self.assertEqual((a.value((1, 4)), b.value((1, 4))), (3, 4))
        self.assertEqual(schedule((), [((1, 2), 1), ((3,), 0)])[0][1], (3,))

    def test_state_count(self):
        from states import close, count
        for d in range(5):
            self.assertEqual(close(d)[0], [count(d, k) for k in range(d+1)])
        self.assertEqual([count(4, k) for k in range(5)], [1, 67, 273, 339, 340])
        self.assertEqual(count(8, 8), 5168396976)

    def test_sharp_flag_length_and_recovery(self):
        f = Frontier.start()
        for i in range(1, 9):
            f = f.append((1 << (2*i-2), 1 << (2*i-1)), i)
            self.assertEqual([(a, len(s)) for a, s in f.terms],
                             [(i-j, 2*j) for j in range(i+1)])
        f = Frontier.start().append((1, 2), 1).append((4, 8), 2)
        self.assertEqual(recover(f, 4), f.terms)

    def test_empty_and_bad(self):
        self.assertEqual(certify(2, 0, [])["total"], 6)
        self.assertEqual(Frontier.start((1,)).append((), 0).value((1,)), 1)
        with self.assertRaises(ValueError):
            certify(1, 1, [((4,), 0)])
        with self.assertRaises(ValueError):
            check_schedule((), [((1,), 1)], [((), (1,))])
        with self.assertRaises(ValueError):
            check_schedule((), [((1,), 0)], [((1,), (1,))])


def recover(f, d):
    """Use only the function values on one-stage probes, not f.terms."""
    table = {u: f.value(rows(u)) for u in spaces(d)}
    h = [max(v for u, v in table.items() if dim(u) == i) for i in range(d+1)]
    terms = []
    for i in reversed(range(d+1)):
        if (i == 0 or h[i] > h[i-1]) and (i == d or h[i] == h[i+1]):
            outside = set().union(*(u for u, v in table.items() if dim(u) == i and v == h[i]))
            terms.append((h[i]-d, span(set(range(1 << d))-outside)))
    return tuple(terms)


if __name__ == "__main__":
    unittest.main()
