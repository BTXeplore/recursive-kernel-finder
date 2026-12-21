"""Independent verification of the permanent materialization quotient."""
from itertools import product
import unittest

from inverse import price
from retention import closed, from_free_tests, states, transition


class RetentionTests(unittest.TestCase):
    def test_all_three_port_families(self):
        for bits in range(128):
            w = {b: b + 1 for b in range(1, 8) if bits & (1 << (b - 1))}
            table = [price(w, a) for a in range(8)]
            free = lambda a, i: table[a | (1 << i)] == table[a]
            basis = from_free_tests(3, free)
            expected = set()
            for b in w:
                others = [x for x in w if x != b and (x & b) == x]
                if any(not any(x & (1 << i) for x in others)
                       for i in range(3) if b & (1 << i)):
                    expected.add(b)
            self.assertEqual(basis, expected)
            self.assertEqual(states(3, w), states(3, dict.fromkeys(basis, 1)))
            canonical = [closed(3, w, a) for a in range(8)]
            self.assertEqual(states(3, w), set(canonical))
            for a, b in product(range(8), repeat=2):
                equal = all(table[a | c] - table[a] == table[b | c] - table[b]
                            for c in range(8))
                self.assertEqual(canonical[a] == canonical[b], equal)
                self.assertEqual(transition(3, w, canonical[a], b),
                                 (table[a | b] - table[a], canonical[a | b]))

    def test_hidden_union(self):
        w = {1: 2, 2: 3}
        other = {1: 1, 2: 1, 3: 7}
        self.assertNotEqual(price(w, 1), price(other, 1))
        self.assertEqual(states(2, w), states(2, other))
        for a in range(4):
            self.assertEqual(closed(2, w, a), closed(2, other, a))

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            from_free_tests(2, lambda a, i: a == 0)
        with self.assertRaises(ValueError):
            transition(2, {1: 0}, 1, 2)
        with self.assertRaises(ValueError):
            transition(2, {1: 1}, True, 2)
        with self.assertRaises(ValueError):
            closed(2, {4: 1}, 3)


if __name__ == "__main__":
    unittest.main()
