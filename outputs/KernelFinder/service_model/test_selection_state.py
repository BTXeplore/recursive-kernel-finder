"""Use complete integer sorts, independent of both the machine and the decoder."""

from itertools import product
import unittest

from .selection_state import _probe_lower_bound, advance, decode, replay, thresholds


def _reference(scores):
    return sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))[0]


class TopOneTests(unittest.TestCase):
    def test_sharding_and_reader_change_the_minimum(self):
        report = replay()
        self.assertEqual((report["histories"], report["futures"], report["probes"]), (125, 27, 7))
        for mode, classes, repairs in (("rows", (7, 13), 13), ("features", (27, 81), 81)):
            for reader, count in zip(("id", "id_score"), classes):
                result = report[mode][reader]
                self.assertEqual((result["classes"], result["bits"]), (count, (count-1).bit_length()))
                self.assertEqual(result["repair_classes"], repairs)
                example = result["local_counterexample"]
                if mode == "rows":
                    self.assertIsNone(example)
                    continue
                self.assertEqual(result["minimum_probes"], 7 if reader == "id" else 3)
                left, right = example["left"], example["right"]
                self.assertEqual(_reference(left), _reference(right))
                outputs = []
                for x in (left, right):
                    output = _reference([a+b for a, b in zip(x, example["future"], strict=True)])
                    outputs.append(list(output) if reader == "id_score" else [output[0]])
                self.assertEqual(example["outputs"], outputs)
                self.assertNotEqual(*outputs)

    def test_all_bounded_features(self):
        # Include B=0, B>=L and a single ID. Check sharpness by comparing
        # distinct profiles with distinct complete future signatures.
        for n, high, bound in product(range(1, 5), range(4), range(4)):
            futures = list(product(range(bound+1), repeat=n))
            profiles, scored, signatures = set(), set(), set()
            for x in product(range(high+1), repeat=n):
                profile = thresholds(x, bound)
                profiles.add(profile)
                scored.add((profile, max(x)))
                winners = []
                for z in futures:
                    expected = _reference([a+b for a, b in zip(x, z, strict=True)])
                    row, gain = decode(profile, z, bound)
                    self.assertEqual((row, max(x)+gain), expected)
                    winners.append(row)
                signatures.add(tuple(winners))
            self.assertEqual(len(profiles), len(signatures))
            if high > bound:
                count = n*(bound+1)**(n-1)
                self.assertEqual(len(profiles), count)
                self.assertEqual(len(scored), (bound+1)**n+(high-bound)*count)
            else:
                self.assertEqual(len(profiles), (high+1)**n-high**n)
                self.assertEqual(len(scored), (high+1)**n)

    def test_disjoint_probe_witnesses(self):
        for n, bound in product(range(2, 5), range(1, 4)):
            actions = dict(enumerate(product(range(bound+1), repeat=n)))
            self.assertEqual(_probe_lower_bound(n, bound, actions, False), n*bound+1)
            self.assertEqual(_probe_lower_bound(n, bound, actions, True), n)
        # Remove the only future making the last ID beat a gap B-1.
        missing = {0: (0, 0), 1: (1, 0), 2: (1, 1)}
        for score in (False, True):
            self.assertRaises(ValueError, _probe_lower_bound, 2, 1, missing, score)

    def test_tie_at_bound_and_beyond(self):
        # A tied earlier ID wins. The equally close later ID cannot win.
        key = thresholds([3, 5, 3], 2)
        self.assertEqual(key, (2, 0, 3))
        self.assertEqual(decode(key, [2, 0, 2], 2), (0, 0))
        self.assertEqual(decode(key, [0, 0, 2], 2), (1, 0))
        self.assertEqual(thresholds([0, 3, 1], 2), thresholds([0, 4, 0], 2))
        self.assertNotEqual(thresholds([0, 3, 1], 3), thresholds([0, 4, 0], 3))

    def test_recursive_update(self):
        # Observe the same result after two incremental updates, a single
        # combined update, or a fresh encoding of the exact accumulated scores.
        for first, second, remaining in product(range(3), repeat=3):
            bound = first+second+remaining
            for x in product(range(3), repeat=3):
                key = thresholds(x, bound)
                for y in product(range(first+1), repeat=3):
                    middle, a = advance(key, y, bound, first)
                    xy = [u+v for u, v in zip(x, y)]
                    self.assertEqual(middle, thresholds(xy, bound-first))
                    self.assertEqual(a, max(xy)-max(x))
                    for z in product(range(second+1), repeat=3):
                        end, b = advance(middle, z, bound-first, second)
                        yz = [u+v for u, v in zip(y, z)]
                        self.assertEqual((end, a+b), advance(key, yz, bound, first+second))
                        xyz = [u+v for u, v in zip(xy, z)]
                        self.assertEqual(end, thresholds(xyz, remaining))
                        self.assertEqual(a+b, max(xyz)-max(x))

    def test_domain(self):
        for x in ([], [False], [1.0], [-1]):
            self.assertRaises(ValueError, thresholds, x, 2)
        for bound in (-1, 2.0, True):
            self.assertRaises(ValueError, thresholds, [1], bound)
            self.assertRaises(ValueError, decode, [0], [1], bound)
        for profile in ([0, 0], [1, 2], [0, 4], [False, 1]):
            self.assertRaises(ValueError, decode, profile, [0, 1], 2)
        for future in ([0], [1, 3], [1, -1], [1, True]):
            self.assertRaises(ValueError, decode, [0, 1], future, 2)
        for piece_bound in (0, 3, True):
            self.assertRaises(ValueError, advance, [0, 1], [0, 1], 2, piece_bound)
