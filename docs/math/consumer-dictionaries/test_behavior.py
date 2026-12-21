"""Check exact costs, value signatures, exit compatibility and the finite closure."""
from itertools import product
import unittest

from behavior import closure
from verify_ring import basis, perp


def table(states, w):
    return tuple(tuple(len(basis(s+w+t)) - len(s) for t in states) for s in states)


def fixtures():
    e = [tuple(int(i == j) for i in range(4)) for j in range(4)]
    left = [basis((e[0], e[i])) for i in (1, 2, 3)]
    right = [basis((e[i], tuple(x + 2*y for x, y in zip(e[j], e[k]))))
             for i, j, k in ((1, 2, 3), (2, 3, 1), (3, 1, 2))]
    requests = [(), basis(tuple(e))] + [basis((e[0],)+s) for s in right]
    return left, right, requests, basis((e[0],))


def separate_small_trees(matrices, height):
    """Independent recursion. One or two children at each branching point."""
    values = {(0,)*len(matrices[0])}
    for _ in range(height):
        future = {tuple(max(a, b) for a, b in zip(v, w))
                  for v, w in product(values, repeat=2)}
        for matrix in matrices:
            for g in future:
                out = tuple(min(c+x for c, x in zip(row, g)) for row in matrix)
                values.add(out)
    return values


class BehaviorTests(unittest.TestCase):
    def test_sixty_prices(self):
        left, right, requests, probe = fixtures()
        for states, span, common in [(left, 4, 1), (right, 3, 0)]:
            self.assertEqual(len(basis(sum(states, ()))), span)
            self.assertEqual(len(perp(basis(sum(map(perp, states), ())))), common)
        for w in requests:
            self.assertEqual(table(left, w), table(right, w))
            self.assertEqual([len(basis(w+t)) for t in left], [len(basis(w+t)) for t in right])
        self.assertEqual(list(map(min, table(left, probe))), [0]*3)
        self.assertEqual(list(map(min, table(right, probe))), [1]*3)
        ms = [table(left, w) for w in requests]
        result = closure(ms)
        self.assertEqual((result.cycle_at, result.period), (6, 1))
        self.assertEqual(len(set().union(*result.layers)), 4)
        self.assertEqual(len(result.scenarios), 20)
        self.assertEqual(result, closure([table(right, w) for w in requests]))
        self.assertEqual(result.prices(), ((0,), (1,), (2,)))

    def test_price_equivalence_does_not_allow_common_exit(self):
        left, _, requests, shared = fixtures()
        result = closure([table(left, shared), table(left, requests[1])])
        self.assertEqual(result.prices(), ((0, 1, 2),))
        self.assertEqual(result.partition(), ((0,), (1,), (2,)))
        self.assertFalse(result.common((0, 1)))
        self.assertEqual(result.period, 2)
        trivial = closure([table(left, requests[1])])
        self.assertEqual(trivial.partition(), ((0, 1, 2),))

    def test_finite_tree_reference(self):
        left, _, requests, _ = fixtures()
        ms = [table(left, w) for w in requests]
        result = closure(ms)
        actual = separate_small_trees(ms, 4)
        for vec in actual:
            a = max(vec)
            if a >= len(result.layers):
                a = result.cycle_at + (a-result.cycle_at) % result.period
            self.assertIn(tuple(x-max(vec) for x in vec), result.layers[a])
        self.assertEqual({tuple(x-max(v) for x in v) for v in actual},
                         set().union(*result.layers))

    def test_unrealizable_padding(self):
        a = ((1, 2, 2), (1, 1, 2), (2, 3, 2))
        b = ((3, 3, 3), (2, 1, 1), (3, 2, 2))
        result = closure((a, b))
        self.assertEqual(set().union(*result.layers),
                         {(0, 0, 0), (0, -2, -1), (-1, -2, 0), (-1, -1, 0)})
        self.assertEqual((result.cycle_at, result.period), (8, 1))

    def test_zero_and_preconditions(self):
        self.assertEqual(closure([((0,),)]).period, 1)
        for bad in [[], [((5,),)], [((0, 2), (3, 1))], [((2, 0), (0, 2))]]:
            with self.assertRaises(ValueError):
                closure(bad)


if __name__ == "__main__":
    unittest.main()
