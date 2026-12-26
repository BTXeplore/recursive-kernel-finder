"""在本目录运行 python -B -m unittest -v test_automerge。"""

import itertools
import json
import unittest
from copy import deepcopy
from random import Random

if __package__:
    from .automerge import solve, verify
else:
    from automerge import solve, verify


def partitions(n, labels=()):
    if len(labels) == n:
        yield labels
        return
    for color in range(max(labels, default=-1) + 2):
        yield from partitions(n, labels + (color,))


def by_enumeration(rows, tau):
    # 独立枚举分区，直接看每组能否选到合格动作。
    def feasible(labels):
        groups = [[j for j, c in enumerate(labels) if c == color]
                  for color in set(labels)]
        return all(any(all(sign * row[j] <= tau for j in group)
                       for sign in (1, -1)) for row in rows for group in groups)

    return min(len(set(s)) for s in partitions(len(rows[0])) if feasible(s))


def pair(n, i, j):
    row = [0] * n
    row[i], row[j] = 7, -6
    return row


class Tests(unittest.TestCase):
    def check(self, rows, tau, expected):
        cert = json.loads(json.dumps(solve(rows, tau)))
        self.assertTrue(verify(rows, tau, cert))
        labels = cert["labels"]
        self.assertEqual(set(labels), set(range(expected)))
        self.assertEqual(len(cert["actions"]), len(rows))
        losses = [0]
        for row, actions in zip(rows, cert["actions"]):
            self.assertEqual(len(actions), expected)
            for c in range(expected):
                a = [v for v, l in zip(row, labels) if l == c]
                self.assertEqual(actions[c], "g" if max(a) <= -min(a) else "r")
            losses.extend(v if actions[c] == "g" else -v for v, c in zip(row, labels))
        self.assertEqual(max(losses), cert["loss"])
        self.assertLessEqual(max(losses), tau)
        return cert

    def test_boundary_and_ties(self):
        rows = [[4, -4], [99, -4], [-8, 1], [0, 0]]
        cert = self.check(rows, 4, 1)
        self.assertEqual(cert["actions"], [["g"], ["r"], ["g"], ["g"]])
        self.assertEqual(cert["loss"], 4)
        self.check(rows, 3, 2)
        self.check([[0, 1, 0]], 0, 1)
        self.check([[10**100, -10**100]], 0, 2)

    def test_split_replace_merge(self):
        rows = [pair(5, i, i + 1) for i in range(4)]
        original = self.check(rows, 5, 2)
        rows.append(pair(5, 4, 0))
        cycle = self.check(rows, 5, 3)  # 五环，最大团只有两个点
        self.assertEqual(len(cycle["witnesses"]), 5)
        self.assertFalse(verify(rows, 5, original))
        rows[-1] = [0] * 5
        merged = self.check(rows, 5, 2)
        self.assertEqual(original["labels"], merged["labels"])
        self.assertEqual(original["actions"], merged["actions"][:-1])
        self.assertFalse(verify(rows, 5, cycle))

    def test_recolor_old_groups(self):
        # 两条独立边新增一条连接边时，允许拆散原组再合并。
        rows = [pair(4, 0, 1), pair(4, 2, 3)]
        old = self.check(rows, 0, 2)["labels"]
        i = next(j for j in (2, 3) if old[j] == old[0])
        rows.append(pair(4, 0, i))
        new = self.check(rows, 0, 2)["labels"]
        self.assertNotEqual(new[0], new[i])

    def test_tampering_and_nonminimal(self):
        rows = [[3, -2, 0], [5, -4, 1]]
        cert = self.check(rows, 1, 2)
        self.assertEqual(cert["witnesses"], [dict(left=0, right=1, row=1, loss=4)])
        for key, bad in [("labels", [0, 2, 2]), ("actions", []), ("loss", False),
                         ("witnesses", []), ("minimality", None)]:
            self.assertFalse(verify(rows, 1, dict(cert, **{key: bad})))
        fake = deepcopy(cert)
        fake["minimality"]["terms"][0] += 1
        self.assertFalse(verify(rows, 1, fake))
        # 提高阈值后，三色仍可行。提供新图的正确容斥项，其和非零。
        triangle = [pair(3, i, j) for i, j in itertools.combinations(range(3), 2)]
        fake = solve(triangle, 0)
        fake["witnesses"] = []
        fake["minimality"]["terms"] = [-1, 12, -48, 64]
        self.assertFalse(verify(triangle, 6, fake))

    def test_all_four_vertex_graphs_and_random_tables(self):
        edges = [pair(4, i, j) for i, j in itertools.combinations(range(4), 2)]
        for mask in range(64):
            rows = [[0] * 4] + [r for j, r in enumerate(edges) if mask >> j & 1]
            self.check(rows, 0, by_enumeration(rows, 0))
        rng = Random(961)
        for n in range(1, 8):
            for _ in range(8):
                rows = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(5)]
                tau = rng.randrange(6)
                self.check(rows, tau, by_enumeration(rows, tau))

    def test_twelve(self):
        self.check([pair(12, i, j) for i, j in itertools.combinations(range(12), 2)], 0, 12)
        self.check([pair(12, i, (i + 1) % 12) for i in range(12)], 0, 2)

    def test_empty_and_invalid(self):
        self.check([], 0, 0)
        self.check([[], []], 0, 0)
        for rows, tau in [([[1], []], 2), ([[True]], 0), ([[1.0]], 0), ([], -1),
                          ([[1]], True), (None, 1)]:
            with self.assertRaises(ValueError):
                solve(rows, tau)
            self.assertFalse(verify(rows, tau, {}))
        for cert in [None, [], {}, {"labels": [False]}]:
            self.assertFalse(verify([[1]], 1, cert))


if __name__ == "__main__":
    unittest.main()
