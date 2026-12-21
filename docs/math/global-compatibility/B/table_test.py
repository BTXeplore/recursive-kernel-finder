"""Regression tables for the two leaves of a 3-by-3 star. No external packages."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parents[3] / "outputs"
          / "KernelFinder" / "service_model" / "compatibility.py")
CASES = [(4, 3, 3), (32, 16, 4), (32, 17, 3), (32, 17, 4), (32, 32, 3)]


def load_solver(path):
    spec = spec_from_file_location("rkf_join_local", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.solve


def e(i):
    return tuple(int(i == j) for j in range(3))


def pair(i, a, j, b):
    return tuple(a * x + b * y for x, y in zip(e(i), e(j)))


def modes(w, d):
    """Each triple is (integer left, integer right, weights on I, E01, E02)."""
    assert w >= 4 and w % 2 == 0 and d >= 0
    s, h, mod = 1 << d, 1 << (w // 2), 1 << w
    yield "diag", [(e(i), e(i), (s, 0, 0)) for i in range(3)]
    if d > w // 2:
        for i, label in [(1, "L"), (2, "R")]:
            pool = [(pair(0, 1, i, sign*h), pair(0, h, i, sign),
                     pair(0, s//(2*h), i, sign*(s//2))) for sign in (1, -1)]
            yield label, pool + [(e(3-i), e(3-i), (s, 0, 0))]
    if d >= w:
        yield "joint", [(e(0), (mod, -1, -1), (s//mod, 0, 0))] + [
            (pair(0, 1, i, mod), e(i), pair(0, s//mod, i, s)) for i in (1, 2)]


def table(w, d, budget):
    assert budget >= 3
    out = {"consumers": [{"id": "M1", "rows": []}, {"id": "M2", "rows": []}],
           "capacities": {"extra_terms": budget - 3}}
    s = 1 << d
    for label, pool in modes(w, d):
        assert len(pool) == 3
        for i in range(3):
            extra = int(not any(v[i] for _, _, v in pool))
            assert not (i == 0 and extra)
            terms = pool + ([(e(0), e(i), pair(0, 0, i, s))] if extra else [])
            for a, b in product(range(3), repeat=2):
                x = sum(left[a] * right[b] * c[i] for left, right, c in terms)
                goal = s * int((a == b) if i == 0 else (a == 0 and b == i))
                if i == 0:
                    assert x == goal
                else:
                    assert (x-goal) % (s << w) == 0
            if i:
                out["consumers"][i-1]["rows"].append({
                    "id": label, "cost": extra,
                    "bind": {"basis": label, "shift": str(d), "width": str(w)},
                    "use": {"extra_terms": extra}})
    return out


def brute(data):
    best = None
    count = 0
    for choices in product(*(c["rows"] for c in data["consumers"])):
        bind = set(k for row in choices for k in row["bind"])
        if any(len({r["bind"][k] for r in choices if k in r["bind"]}) > 1 for k in bind):
            continue
        if any(sum(r.get("use", {}).get(k, 0) for r in choices) > n
               for k, n in data["capacities"].items()):
            continue
        price = sum(row["cost"] for row in choices)
        if best is None or price < best:
            best, count = price, 1
        elif price == best:
            count += 1
    return best, count


def check(data, solve):
    result = solve(**data)
    assert result["scope"] == "supplied_rows"
    assert result["can_dispatch"] is False and result["authorizes_speed_claim"] is False
    price, count = brute(data)
    assert result["independent_cost"] == sum(
        min(row["cost"] for row in c["rows"]) for c in data["consumers"])
    if price is None:
        assert result["status"] == "incompatible" and result["inclusion_minimal"]
        names = set(result["conflict"])
        core = [c for c in data["consumers"] if c["id"] in names]
        assert len(names) == len(core) and core
        assert brute(dict(data, consumers=core))[0] is None
        for member in core:
            assert brute(dict(data, consumers=[c for c in core if c != member]))[0] is not None
    else:
        assert result["status"] == "optimal"
        assert (result["cost"], result["optimal_count"]) == (price, count)
        assert result["gap"] == price-result["independent_cost"]
        chosen = [next(r for r in c["rows"] if r["id"] == result["choices"][c["id"]])
                  for c in data["consumers"]]
        assert sum(r["cost"] for r in chosen) == price
        assert all(result["bindings"][k] == v for r in chosen for k, v in r["bind"].items())
        used = sum(r.get("use", {}).get("extra_terms", 0) for r in chosen)
        assert used == result["usage"]["extra_terms"] <= data["capacities"]["extra_terms"]
    return result


def run():
    if not __debug__:
        raise RuntimeError("run without -O")
    args = sys.argv[1:]
    create = "--create" in args
    if create:
        args.remove("--create")
    if len(args) > 1:
        raise SystemExit("usage: table_test.py [--create] [path/to/compatibility.py]")
    solve = load_solver(Path(args[0]) if args else SOURCE)
    for w, d, b in CASES:
        path = HERE / f"join_{w}_{d}_{b}.json"
        expected = table(w, d, b)
        if create:
            with path.open("x", encoding="utf-8", newline="\n") as fp:
                json.dump(expected, fp, indent=2)
                fp.write("\n")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert expected == data
        res = check(data, solve)
        if res["status"] == "incompatible":
            assert set(res["conflict"]) == {"M1", "M2"}
        print(path.name, res["status"], res.get("cost"), res.get("gap"), res.get("optimal_count"))
    total = 0
    for w in (4, 6, 8, 32):
        for d in range(w+2):
            for budget, rev in product((3, 4, 5), (False, True)):
                data = table(w, d, budget)
                if rev:
                    data["consumers"].reverse()
                    for c in data["consumers"]:
                        c["rows"].reverse()
                res = check(data, solve)
                delta = 2 if d <= w//2 else int(d < w)
                assert (res["status"] == "optimal") == (budget >= 3 + delta)
                if "cost" in res:
                    assert res["cost"] == delta and res["optimal_count"] == 1 + int(delta == 1)
                for c in data["consumers"]:
                    local = check(dict(data, consumers=[c]), solve)
                    one = int(d <= w//2)
                    assert (local["status"] == "optimal") == (budget >= 3 + one)
                    if "cost" in local:
                        assert local["cost"] == one
                total += 3
    for d, b, key in [(17, 3, "basis"), (16, 4, "use")]:
        full = table(32, d, b)
        assert check(full, solve)["status"] == "incompatible"
        damaged = deepcopy(full)
        for c in damaged["consumers"]:
            for row in c["rows"]:
                if key == "basis":
                    del row["bind"]["basis"]
                else:
                    del row["use"]
        res = check(damaged, solve)
        assert res["status"] == "optimal"
        if key == "basis":
            assert res["choices"] == {"M1": "L", "M2": "R"}
        else:
            assert res["cost"] == 2 and res["usage"] == {"extra_terms": 0}
        print("omitting", key, "creates a false feasible encoding")
    print(total, "ordered local/global cases passed, plus 5 fixtures and 2 paired mutations")


if __name__ == "__main__":
    run()
