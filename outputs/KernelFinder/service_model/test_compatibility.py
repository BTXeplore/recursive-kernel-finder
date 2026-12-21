"""Small independent exhaustive oracle and adversarial join cases."""
import itertools
from pathlib import Path
import json
import random
import unittest
from .compatibility import solve


def brute(tables, capacities):
    options = []
    for path in itertools.product(*(t["rows"] for t in tables)):
        binds = [(k, v) for row in path for k, v in row["bind"].items()]
        if len(dict(binds)) != len(set(binds)):
            continue
        if any(sum(r.get("use", {}).get(k, 0) for r in path) > bound
               for k, bound in capacities.items()):
            continue
        options.append((sum(r["cost"] for r in path), tuple(r["id"] for r in path)))
    return sorted(options)


def table(name, keys):
    return dict(id=name, rows=[dict(id=k, cost=1, bind={"so": k}) for k in keys])


class Compatibility(unittest.TestCase):
    def test_cycle(self):
        tables = [table("pass", "abc"), table("A", "ab"), table("B", "bc"), table("C", "ca")]
        result = solve(tables, {})
        self.assertEqual(result["status"], "incompatible")
        self.assertEqual(result["conflict"], ["A", "B", "C"])
        self.assertTrue(result["inclusion_minimal"])
        for subset in itertools.combinations(tables, 2):
            self.assertEqual(solve(list(subset), {})["status"], "optimal")

    def test_delayed_read(self):
        # A gap in the use of a name does not release its binding.
        tables = [table("first", "a"), {"id": "middle", "rows": [
            dict(id="x", bind={}, cost=0)]}, table("last", "b")]
        self.assertEqual(solve(tables, {})["conflict"], ["first", "last"])
        self.assertEqual(solve([table("empty", "")], {})["conflict"], ["empty"])

    def test_budget(self):
        rows = [table(i, "s") for i in "ABC"]
        for t in rows:
            t["rows"][0]["use"] = {"UB": 192}
        self.assertEqual(solve(rows, {"UB": 512})["conflict"], list("ABC"))
        self.assertEqual(solve(rows, {"UB": 576})["usage"], {"UB": 576})

    def test_graph(self):
        spec = json.loads(Path(__file__).with_name("compatibility.json").read_text())
        result = solve(**spec)
        self.assertEqual((result["cost"], result["independent_cost"], result["gap"]), (9, 7, 2))
        self.assertEqual(result["optimal_count"], 2)
        self.assertEqual(result["bindings"], {"binary": "v21"})
        self.assertFalse(result["can_dispatch"])
        self.assertFalse(result["authorizes_speed_claim"])

    def test_many_optima(self):
        tables = [dict(id=str(i), rows=[dict(id=j, cost=0, bind={}) for j in "az"])
                  for i in range(85)]
        self.assertEqual(solve(tables, {})["optimal_count"], 2**85)

    def test_exhaustive(self):
        g = random.Random(73183)
        for _ in range(320):
            limits = {"u": g.randrange(10), "v": g.randrange(15)}
            tables = [dict(id=str(i), rows=[
                dict(id=str(j), cost=g.randrange(4),
                     bind={k: g.choice("01") for k in "abc" if g.randrange(3) == 0},
                     use={k: g.randrange(3) for k in limits})
                for j in range(g.randrange(1, 5))]) for i in range(g.randrange(1, 7))]
            expected = brute(tables, limits)
            r = solve(tables, limits)
            if expected:
                cost, plan = expected[0]
                self.assertEqual(r["cost"], cost)
                self.assertEqual(tuple(r["choices"].values()), plan)
                self.assertEqual(r["optimal_count"], sum(c == cost for c, _ in expected))
            else:
                self.assertEqual(r["status"], "incompatible")
                core = [t for t in tables if t["id"] in r["conflict"]]
                self.assertTrue(r["inclusion_minimal"])
                self.assertFalse(brute(core, limits))
                for i in range(len(core)):
                    self.assertTrue(brute(core[:i]+core[i+1:], limits))

    def test_bounds(self):
        rows = [dict(id=str(i), rows=[
            dict(id=j, cost=0, bind={str(i): j}) for j in "abcdefgh"]) for i in range(6)]
        rows.append(dict(id="tail", rows=[dict(id="z", cost=0, bind={str(i):"z" for i in range(6)})]))
        self.assertEqual(solve(rows, {})["status"], "unknown")

    def test_invalid(self):
        for change in (dict(cost=True), dict(cost=-1), dict(bind={"x": 3}),
                       dict(use={"missing": 2}), dict(foo=4), dict(interval=[False, 3]),
                       dict(interval=[2, 4]), dict(interval=[1]), dict(interval=None)):
            t = table("one", "a")
            t["rows"][0].update(change)
            with self.assertRaises(ValueError):
                solve([t], {})
        with self.assertRaises(ValueError):
            solve([table("repeat", "a")]*2, {})

    def test_shared_noise_cancels(self):
        tables = [table("base", "x"), table("alternative", "xy")]
        tables[0]["rows"][0].update(bind={}, interval=[0, 10000])
        tables[1]["rows"][1].update(cost=3)
        r = solve(tables, {})["stability"]
        self.assertTrue(r["always_optimal"])
        self.assertEqual(r["worst_regret"], 0)
        tables[1]["rows"][0]["interval"] = [0, 8]
        r = solve(tables, {})["stability"]
        self.assertEqual(r["worst_regret"], 5)
        self.assertEqual(r["rival_choices"]["alternative"], "y")

    def test_independent_corners(self):
        g = random.Random(619)
        for _ in range(35):
            tables = [table(i, "ab") for i in "ABC"]
            rows = [r for t in tables for r in t["rows"]]
            for r in rows:
                r.update(cost=g.randrange(1, 6), interval=[0, g.randrange(5, 10)],
                         use={"u": g.randrange(3)})
                if g.randrange(2):
                    r["bind"] = {}
            cap = {"u": 5}
            res = solve(tables, cap)
            if res["status"] == "incompatible":
                continue
            path = tuple(res["choices"].values())
            worst = 0
            for prices in itertools.product(*(row["interval"] for row in rows)):
                for row, price in zip(rows, prices):
                    row["cost"] = price
                options = brute(tables, cap)
                cost = next(c for c, p in options if p == path)
                worst = max(worst, cost - options[0][0])
            observed = res["stability"]
            self.assertEqual(observed["worst_regret"], worst)
            self.assertEqual(observed["always_optimal"], worst == 0)

    def test_cycle_parity(self):
        def ring(n):
            return [dict(id=str(i), rows=[
                dict(id=str(x), cost=1, bind={str(i): str(x), str((i+1) % n): str(1-x)})
                for x in (0, 1)]) for i in range(n)]
        odd = ring(5)
        bad = solve(odd+[table("independent", "s")], {})
        self.assertEqual(bad["conflict"], list("01234"))
        self.assertTrue(bad["inclusion_minimal"])
        for i in range(5):
            self.assertEqual(solve(odd[:i]+odd[i+1:], {})["optimal_count"], 2)
        self.assertEqual(solve(ring(6), {})["optimal_count"], 2)
