"""Exercise live route changes with an in-memory stand-in for device graphs."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .layer import candidates, NAMES


def fake_plan():
    class Graph:
        def __init__(self, evaluate, spec, env, w):
            self.weights = w
            self.run = lambda env: evaluate(spec, env, w)

        def __call__(self, env):
            return self.run(env)

    spec = spec_from_file_location("ascend.auto1214.executor", Path(__file__).with_name("executor.py"))
    module = module_from_spec(spec)
    with patch.dict("sys.modules", {"ascend.auto1214.runtime": SimpleNamespace(
            Capture=Graph, LOOKUP=NAMES.index("lookup"))}):
        spec.loader.exec_module(module)
    return module.Plan


def plan():
    ids = [5, 83, 269]
    variants = candidates()
    return dict(steps=[[0], [1], [3], [4], [2, 5, 7], [8], [6, 9, 10, 11, 12]],
                ids=ids, selected=[variants[i] for i in ids])


class ExecutionTests(unittest.TestCase):
    def test_route_cache(self):
        log = []
        ids = [4, 3, 0, 1, 6, 7]

        def evaluate(spec, env, w):
            if spec["nodes"] == [3]:
                return {3: env[0]}
            if spec["nodes"] == [2, 5, 7]:
                scores = SimpleNamespace(tolist=lambda: list(ids))
                return {5: (env[4][0], 1), 7: ([scores], 2)}
            self.assertEqual(spec["nodes"], [6, 9, 10, 11, 12])
            slots, experts = env[8]
            self.assertEqual([ids[i] for i in slots], experts)
            log.append(tuple(ids))
            return {6: (1, 2, 3), 12: (env[5][0]+1,)}

        cls = fake_plan()
        first, second = cls(plan(), evaluate), cls(plan(), evaluate)
        cache, w = {}, {}

        def run(token, frozen=True, p=first, weights=w):
            return p.run(cache, frozen, 0, token, 2, weights, lambda t: t*2, lambda x: x)

        self.assertEqual(run(9, False)[-2], 19)
        self.assertEqual(len(cache), 3)
        self.assertEqual(run(4)[-2], 9)
        ids.reverse()
        self.assertRaises(RuntimeError, run, 5)
        self.assertEqual(run(5, False)[-2], 11)
        self.assertEqual(len(cache), 4)
        self.assertRaises(RuntimeError, run, 7, True, second)
        self.assertRaises(RuntimeError, run, 2, True, first, {})
        self.assertEqual(run(5, False, second)[-1], ids)
        self.assertEqual(len(cache), 7)
        self.assertEqual(len(log), 4)

    def test_bad_plan(self):
        cls = fake_plan()
        for field, value in (("ids", [5, 83, -1]), ("selected", []), ("steps", [[1], [3]]),
                             ("steps", [[0], [1], [3], [4]]), ("steps", [[0], [0]])):
            bad = plan()
            bad[field] = value
            self.assertRaises(ValueError, cls, bad, None)
