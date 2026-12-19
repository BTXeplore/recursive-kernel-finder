"""Independently enumerate small LRU alphabets and check the archived-key study."""
from itertools import combinations
import unittest

from .cache_state import lru_count, lru_key, replay, study


class CacheStateTests(unittest.TestCase):
    def test_all_reader_subsets(self):
        # study checks equality of whole partitions, not just their cardinality.
        for n in range(1, 6):
            for capacity in range(1, 5):
                for size in range(n+1):
                    for readers in combinations(range(n), size):
                        result = study(tuple(range(n)), readers, capacity)
                        self.assertEqual(result["lru_semantic"], 1)
                        self.assertLessEqual(result["frozen_classes"], result["lru_priced"])
                        depth = len(result["lru_depths"])-1
                        self.assertEqual(depth, min(size, capacity) if n > capacity else min(size, 1))

    def test_count_without_machine_enumeration(self):
        from math import perm
        self.assertEqual(lru_count(200, 200, 8), sum(perm(200, i) for i in range(9)))
        self.assertEqual(lru_count(10, 3, 10), 8)
        self.assertEqual(lru_count(10, 0, 3), 1)
        self.assertRaises(ValueError, lru_count, 1, 2, 3)

    def test_dormant_keys_still_take_space(self):
        readers = ("A", "B")
        self.assertEqual(lru_key(("A",), readers, 2), lru_key(("A", "X"), readers, 2))
        self.assertNotEqual(lru_key(("A",), readers, 2), lru_key(("X", "A"), readers, 2))
        self.assertEqual(lru_key(("A", "B"), readers, 2), lru_key(("B", "A"), readers, 2))
        for cache, keys, cap in [(("A", "A"), readers, 2), ((), ("A", "A"), 1),
                                 (("A", "B"), readers, 1), ((), readers, False)]:
            with self.assertRaises(ValueError):
                lru_key(cache, keys, cap)

    def test_archived_routes_and_shortest_eviction(self):
        result = replay()
        counts = result["classes_per_layer"]
        self.assertEqual([r["frozen_classes"] for r in counts], [2, 4, 7, 11, 16])
        self.assertEqual([r["lru_priced"] for r in counts], [2, 6, 13, 21, 26])
        self.assertEqual(counts[-1]["lru_depths"], [1, 16, 26])
        witness = result["example"]
        self.assertEqual(witness["actions"], ["r2", "r0"])
        self.assertEqual(witness["values"], [0, 1])
        self.assertEqual(witness["left_cache"], witness["right_cache"][::-1])
        self.assertFalse(result["authorizes_speed_claim"] or result["can_dispatch"])

