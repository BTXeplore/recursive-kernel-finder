"""Cross-check partition refinement by searching the product of two machines."""
from collections import deque
from itertools import combinations, product
from random import Random
import unittest

from cerebellum.agent import invoke
from .sufficient import analyze


def _separate(obs, rows, i, j, priced):
    # BFS by prefix length. Both refusals stop the trace.
    todo = deque([(i, j, [])])
    seen = {(i, j)}
    if obs[i] != obs[j]:
        return []
    while todo:
        x, y, prefix = todo.popleft()
        for action in sorted(rows[x].keys() | rows[y].keys()):
            word = prefix+[action]
            if action not in rows[x] or action not in rows[y]:
                return word
            u, c = rows[x][action]
            v, d = rows[y][action]
            if (priced and c != d) or obs[u] != obs[v]:
                return word
            if (u, v) not in seen:
                todo.append((u, v, word))
                seen.add((u, v))
    return None


class SufficientTests(unittest.TestCase):
    def oracle(self, obs, rows, proposal):
        answer = analyze(obs, rows, proposal)
        for mode in ("semantic", "decision"):
            priced = mode == "decision"
            result = answer[mode]
            ids, repaired = result["class_ids"], result["repair_ids"]
            shortest = None
            for i, j in combinations(range(len(obs)), 2):
                word = _separate(obs, rows, i, j, priced)
                self.assertEqual(ids[i] == ids[j], word is None)
                split = _separate(list(zip(obs, proposal)), rows, i, j, priced)
                self.assertEqual(repaired[i] == repaired[j], split is None)
                if proposal[i] == proposal[j] and word is not None:
                    shortest = len(word) if shortest is None else min(shortest, len(word))
            self.assertEqual(result["sufficient"], shortest is None)
            self.assertEqual(result["updateable"], len(set(repaired)) == len(set(proposal)))
            witness = result["counterexample"]
            if shortest is None:
                self.assertIsNone(witness)
            else:
                a, b = witness["left"], witness["right"]
                self.assertEqual(proposal[a], proposal[b])
                self.assertEqual(len(witness["actions"]), shortest)
                self.assertEqual(witness["actions"], _separate(obs, rows, a, b, priced))

    def test_all_two_state_machines(self):
        # 4 observation assignments and 5 choices for each of four edges.
        choices = [None, [0, 0], [1, 0], [0, 1], [1, 1]]
        for obs in product(range(2), repeat=2):
            for edges in product(choices, repeat=4):
                rows = [{a: e for a, e in zip("ab", edges[i:i+2]) if e} for i in (0, 2)]
                self.oracle(list(obs), rows, [0, 0])

    def test_cycles_costs_and_repairs(self):
        rng = Random(1214)
        for _ in range(150):
            n = rng.randrange(2, 10)
            rows = [{a: [rng.randrange(n), rng.randrange(2)] for a in "abc" if rng.randrange(5)}
                    for _ in range(n)]
            self.oracle([rng.randrange(2) for _ in rows], rows, [rng.randrange(3) for _ in rows])

    def test_predictions_do_not_guarantee_recursive_updates(self):
        report = analyze([0]*4, [{"go": [j, 0]} for j in [2, 3, 2, 3]], [0, 0, 1, 2])
        r = report["decision"]
        self.assertTrue(r["sufficient"])
        self.assertFalse(r["updateable"])
        self.assertEqual(r["fixed_bits"], 0)
        self.assertEqual(r["repair_ids"], [0, 1, 2, 3])
        self.assertEqual(r["update_conflict"], dict(left=0, right=1, action="go", next_labels=[1, 2]))

    def test_long_suffix_and_empty_word(self):
        rows = [{"go": [i+1, 0]} for i in range(255)]+[{}]
        report = analyze([0]*256, rows, [0]+[0]+list(range(1, 255)))["semantic"]
        self.assertEqual(report["class_count"], 256)
        self.assertEqual(report["fixed_bits"], 8)
        self.assertEqual(report["counterexample"]["actions"], ["go"]*255)
        self.assertEqual(report["counterexample"]["reason"], "availability")
        first = analyze([0, 1], [{}, {}], [0, 0])["decision"]["counterexample"]
        self.assertEqual(first["actions"], [])
        self.assertEqual(first["values"], [0, 1])

    def test_demo_and_replay(self):
        report = invoke("rkf_demo", {"topic": "sufficient"})["result"]
        self.assertTrue(report["semantic"]["sufficient"])
        failure = report["decision"]["counterexample"]
        self.assertEqual(failure, dict(left=0, right=1, actions=["load", "use"],
                                       reason="cost", values=[0, 1]))
        self.assertFalse(report["can_dispatch"] or report["can_prune"] or report["authorizes_speed_claim"])
        study = invoke("rkf_replay_evidence", {"study": "sufficient_state"})
        self.assertEqual(study["boundaries"]["normal"]["demand"]["variants"], 18)
        self.assertEqual(study["selection"]["features"]["id"]["classes"], 27)
        self.assertEqual(study["cache"]["layers"], 40)

    def test_invalid_and_optional_fields(self):
        self.assertIsNone(analyze([1], [{}])["semantic"]["sufficient"])
        for obs, rows, summary in [
            ([], [], []), ([0], [], []), ([0], [{}], []), ([0], [{}], [False]),
            ([0]*257, [{}]*257, None), ([True], [{}], None), ([0], [None], None),
            ([0], [{"a": [1, 0]}], None), ([0], [{"a": [0, -1]}], None),
            ([0], [{"a": [0, False]}], None), ([0], [{"a": [0]}], None),
            ([0], [{"": [0, 0]}], None), ([0], [{"a": [0, 2**63]}], None),
            ([0], [{str(i): [0, 0] for i in range(129)}], None),
            ([0]*129, [{str(i): [0, 0] for i in range(128)}]*129, None),
        ]:
            with self.assertRaises(ValueError):
                analyze(obs, rows, summary)
        with self.assertRaises(ValueError):
            invoke("rkf_sufficient_state", dict(observations=[0], transitions=[{}], unknown=True))

