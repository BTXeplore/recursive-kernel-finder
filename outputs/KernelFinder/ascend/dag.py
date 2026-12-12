"""Exact schedules for arbitrary acyclic RKF equation dependencies."""
import ast
from itertools import combinations
from math import prod

from formula import derive, order_recipe


def normalize(recipe):
    """Accept forward references. The validated expression parser still owns the language."""
    if not isinstance(recipe, dict) or not isinstance(recipe.get("equations"), list):
        raise ValueError("expected an equation list")
    pairs = recipe["equations"]
    if any(not isinstance(p, list) or len(p) != 2 or
           any(not isinstance(x, str) for x in p) for p in pairs):
        raise ValueError("expected [name, expression] pairs")
    equations = dict(pairs)
    if len(equations) != len(pairs):
        raise ValueError("duplicate name")
    edges = {}
    for name, src in pairs:
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError as e:
            raise ValueError("invalid expression") from e
        calls = {n.func for n in ast.walk(tree) if isinstance(n, ast.Call)}
        edges[name] = {n.id for n in ast.walk(tree)
                       if isinstance(n, ast.Name) and n not in calls and n.id in equations}
    ordered = []
    seen = set()
    while edges:
        key = next((k for k, deps in edges.items() if deps <= seen), None)
        if key is None:
            raise ValueError("cyclic definitions")
        ordered.append([key, equations[key]])
        seen.add(key)
        del edges[key]
    result = {**recipe, "equations": ordered}
    derive(result)
    return result


def extensions(steps):
    """Iterative ready-set traversal, including the empty order for identity programs."""
    names = [v["name"] for v in steps]
    bits = {n: 1 << i for i, n in enumerate(names)}
    deps = [sum(bits.get(k, 0) for k in v["uses"]) for v in steps]
    full = (1 << len(names)) - 1
    stack = [(0, ())]
    while stack:
        seen, path = stack.pop()
        if seen == full:
            yield path
        else:
            for i in reversed(range(len(names))):
                if not (seen >> i & 1) and deps[i] & seen == deps[i]:
                    stack.append((seen | (1 << i), path + (names[i],)))


def schedules(ir, order="all", max_kernels=None, limit=4096):
    """Never represent an exhausted search as complete."""
    steps = ir["steps"]
    if order not in ("source", "dependency", "all") or limit < 1:
        raise ValueError("invalid traversal or budget")
    count = max(1, len(steps))
    cap = count if max_kernels is None else min(max_kernels, count)
    if cap < 1:
        raise ValueError("max_kernels must be positive")
    orders = extensions(steps) if order == "all" else [tuple(v["name"] for v in steps)]
    yielded = 0
    for path in orders:
        for k in range(cap):
            for cuts in combinations(range(1, count), k):
                yielded += 1
                if yielded > limit:
                    raise ValueError(f"incomplete DAG search, more than {limit} schedules")
                yield tuple(path[i:j] for i, j in zip((0, *cuts), (*cuts, count)))


def ports(ir, outputs, plan):
    uses = {s["name"]: s["uses"] for s in ir["steps"]}
    inputs = list(ir["input_axes"])
    external = [name for name in outputs if name in inputs]
    needed = set(outputs)
    stages = []
    for i in reversed(range(len(plan))):
        stage = plan[i]
        inside = set(stage)
        writes = [name for name in stage if name in needed] + (external if i == 0 else [])
        reads = list(dict.fromkeys([k for name in stage for k in uses[name] if k not in inside]
                                   + (external if i == 0 else [])))
        needed = (needed - inside) | set(reads)
        stages.append(dict(nodes=stage, reads=reads, writes=writes))
    return stages[::-1]


def choose(recipe, sizes=None, order="all", max_kernels=None, limit=4096, index=None, max_stage_nodes=None,
           solver="enumerate", work_limit=1_000_000):
    recipe = normalize(recipe)
    if order == "dependency":
        recipe = order_recipe(recipe, order)
    ir = derive(recipe, sizes)
    axes = {**ir["input_axes"], **{s["name"]: s["axes"] for s in ir["steps"]}}
    sizes = {k: prod(ir["axis_sizes"][a] for a in v) for k, v in axes.items()}
    if max_stage_nodes is not None and max_stage_nodes < 1:
        raise ValueError("max_stage_nodes must be positive")
    if solver not in ("enumerate", "ideals") or work_limit < 1:
        raise ValueError("invalid DAG solver or work limit")
    if solver == "ideals":
        if order != "all" or index is not None:
            raise ValueError("the ideal solver optimizes over all orders and cannot force an index")
        if ir["steps"]:
            from .ideals import search
            path, info = search(ir, recipe["outputs"], sizes, max_kernels, max_stage_nodes, work_limit)
            stages = ports(ir, recipe["outputs"], path)
            traffic = sum(sizes[k] * 4 for s in stages for k in s["reads"] + s["writes"])
            if info.get("logical_port_bytes", traffic) != traffic:
                raise ValueError("inconsistent cost certificate")
            return recipe, ir, {**info, "order": order, "index": None, "logical_port_bytes": traffic,
                                "stages": stages, "axes": axes, "elements": sizes}
    best = None
    n = feasible = 0
    for plan in schedules(ir, order, max_kernels, limit):
        if max_stage_nodes is not None and any(len(s) > max_stage_nodes for s in plan):
            n += 1
            continue
        feasible += 1
        if index is None or index == n:
            stages = ports(ir, recipe["outputs"], plan)
            traffic = sum(sizes[k] * 4 for s in stages for k in s["reads"] + s["writes"])
            if best is None or traffic < best[0]:
                best = traffic, n, stages
        n += 1
    if best is None:
        raise ValueError("no feasible plan at the requested index or stage budget")
    cost, selected, stages = best
    return recipe, ir, dict(order=order, count=n, feasible=feasible, index=selected, logical_port_bytes=cost,
                            stages=stages, axes=axes, elements=sizes)
