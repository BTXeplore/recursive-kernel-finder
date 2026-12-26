"""Check exact cover prices and independent order enumeration on synthetic inputs."""
import json
from random import Random
import unittest

from .planner import example, forecast, propose, verify


class PlannerTests(unittest.TestCase):
    def test_three_choices(self):
        problem = example()
        result = json.loads(json.dumps(propose(**problem)))
        self.assertTrue(verify(result, **problem))
        self.assertFalse(result["can_dispatch"])
        self.assertFalse(result["authorizes_speed_claim"])
        self.assertEqual([p["ids"] for p in result["plans"].values()], [[2], [3], [4]])
        self.assertEqual([p["common_cost"] for p in result["plans"].values()], [92, 48, 44])
        self.assertEqual(result["prices"]["B"], [24, 24, 92, 48, 44])
        result["plans"]["A"]["cost"] = True
        with self.assertRaises(ValueError):
            verify(result, **problem)

    def test_order_and_resets(self):
        self.assertEqual(forecast([3, 1, 3, 1], 2)["ordered"], 6)
        self.assertEqual(forecast([3, 3, 1, 1], 2)["ordered"], 4)
        keys = [[1, 2], [1, 2], [2, 1]]
        self.assertEqual(forecast([3, 3, 1, 1], 2, keys)["ordered"], 3)
        self.assertEqual(forecast([3, 3, 1, 1], 4, keys)["ordered"], 2)

    def test_ties_and_gaps(self):
        p = example()
        p.update(deps=[[], []], variants=p["variants"][:2])
        out = propose(**p)
        self.assertEqual(out["plans"]["A"]["count"], 2)
        self.assertEqual(out["plans"]["B"]["ids"], [0, 1])
        self.assertTrue(verify(out, **p))
        p["variants"][1]["nodes"] = [0]
        with self.assertRaises(ValueError):
            propose(**p)

    def test_forbidden_interleaving(self):
        p = example()
        p["deps"] = [[], [0], [1]]
        p["variants"] = [dict(nodes=nodes, key="none", hot=1, setup=0)
                         for nodes in ([0, 2], [1], [0], [2])]
        out = propose(**p)
        self.assertEqual(out["plans"]["B"]["ids"], [2, 1, 3])
        self.assertTrue(verify(out, **p))

    def test_input_checks(self):
        for patch in (dict(lengths=[True]), dict(reset_every=0), dict(deps=[[1], []]),
                      dict(variants=[]), dict(bindings=[[], [0], [1]])):
            with self.assertRaises(ValueError):
                propose(**{**example(), **patch})
        for patch in (dict(nodes=[1, 1]), dict(hot=True), dict(setup=1),
                      dict(key="other"), dict(extra=None)):
            p = example()
            p["variants"][0].update(patch)
            with self.assertRaises(ValueError):
                propose(**p)

    def test_random_orders(self):
        rng = Random(7)
        for n in range(1, 6):
            for _ in range(15):
                deps = [[j for j in range(i) if rng.randrange(2)] for i in range(n)]
                groups = [[i] for i in range(n)] + [
                    sorted(rng.sample(range(n), rng.randint(1, n))) for _ in range(3)]
                variants = [dict(nodes=g, key=rng.choice(["constant", "ordered"]),
                                 hot=rng.randrange(4), setup=rng.randrange(7)) for g in groups]
                args = (deps, variants, [2, 1, 3], 2)
                self.assertTrue(verify(propose(*args), *args))
