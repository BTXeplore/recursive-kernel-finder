"""Three small CPU proofs. From the repo root: python -I -B -S docs/math/graph-rematch/pruning.py"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "outputs/KernelFinder"))
from instruction_lab.consumer.block_price import price
from instruction_lab.suffix_frontier import SuffixFrontier
from service_model.compatibility import solve


def check(ok):
    if not ok:
        raise ValueError("example drift")


def products():
    x_only, y_only = [[1, 0]], [[0, 1]]
    counts = []
    for rows in ([x_only], [y_only], [x_only, y_only]):
        r = price(rows)
        check(r["exact"] and not r["can_dispatch"])
        counts.append(r["lower"])
    check(counts == [3, 3, 4])
    # A bilinear identity holds everywhere if it holds on every input basis pair.
    recovered = []
    for a, b in ((1, 0), (0, 1)):
        for x, y in ((1, 0), (0, 1)):
            u, v = a*x + b*y, a*y + b*x + b*y
            p, q, t = a*x, b*y, (a+b)*(x+y)
            check((p+q, t-p) == (u, v))
            r, s, z = a*y, b*(x+y), (a+b)*(x+2*y)
            check((z-s-2*r, r+s) == (u, v))
            recovered.append([p, r, v-r-(u-p), u-p])
    check(recovered == [[int(i == j) for j in range(4)] for i in range(4)])
    return dict(product_counts=counts, independent_outputs=recovered)


def compatible(n):
    consumers = [
        dict(id=f"op{i}", rows=[dict(id=layout, cost=1 if i % 2 == j else 3, bind={"layout": layout})
                                for j, layout in enumerate(("a", "b"))])
        for i in range(n)]
    report = solve(consumers, {})
    check(report["status"] == "optimal" and report["independent_cost"] == n and report["cost"] == 2*n
          and report["optimal_count"] == 2 and report["peak_states"] == 2)
    return {k: report[k] for k in ("independent_cost", "cost", "peak_states", "optimal_count")}


def additive(n):
    layers = [[dict(cost=3, err=0), dict(cost=1, err=1)] for _ in range(n)]
    tail = SuffixFrontier.build(layers, n, 10000)
    for budget in range(n+1):
        cost, used, witness = tail.best(budget)
        check(cost == 3*n-2*budget and used == budget == sum(witness) and len(witness) == n)
    return dict(plans=2**n, retained=len(tail.points), comparisons=tail.pairs_scored,
                optimal_at_budget_5=tail.best(5)[0])


if __name__ == "__main__":
    print(json.dumps(dict(**products(), one_layout=compatible(40), additive=additive(40)), indent=2))
