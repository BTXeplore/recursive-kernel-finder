"""Structural reads and two-way cuts for dense, pure formulas over named axes."""
import ast
from dataclasses import dataclass
from keyword import iskeyword
from math import comb, isfinite, prod


def partitions(length, max_kernels, max_plans):
    """Each increasing sequence of proper boundaries is visited exactly once."""
    if length < 1:
        raise ValueError("no live equations to compile")
    limit = length if max_kernels is None else min(length, max_kernels)
    if limit < 1 or max_plans < 1:
        raise ValueError("plan limits must be positive")
    count = sum(comb(length - 1, k - 1) for k in range(1, limit + 1))
    if count > max_plans:
        raise ValueError(f"{count} candidates exceed --max-plans {max_plans}, narrow --max-kernels or increase the budget")

    def visit(start, budget):
        yield ((start, length),)
        if budget > 1:
            for stop in range(start + 1, length):
                for rest in visit(stop, budget - 1):
                    yield ((start, stop), *rest)

    return list(visit(0, limit))


def insert(terms, fixed):
    """A mask with fewer equalities denotes a larger set of input coordinates."""
    if any(term <= fixed for term in terms):
        return
    terms.difference_update([term for term in terms if fixed < term])
    terms.add(fixed)


def merge(left, right):
    result = {name: set(terms) for name, terms in left.items()}
    for name, terms in right.items():
        for fixed in terms:
            insert(result.setdefault(name, set()), fixed)
    return result


@dataclass
class Value:
    axes: frozenset
    reads: dict
    depth: int


def expression(node, values, reductions):
    if isinstance(node, ast.Name) and node.id in values:
        source = values[node.id]
        return Value(source.axes, {node.id: {source.axes}}, source.depth)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if isinstance(node.value, float) and not isfinite(node.value):
            raise ValueError("constants must be finite")
        return Value(frozenset(), {}, 0)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return expression(node.operand, values, reductions)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a = expression(node.left, values, reductions)
        b = expression(node.right, values, reductions)
        return Value(a.axes | b.axes, merge(a.reads, b.reads), max(a.depth, b.depth))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name in ("rsqrt", "tanh", "exp") and len(node.args) == 1:
            return expression(node.args[0], values, reductions)
        if name in ("sum", "mean") and len(node.args) == 2:
            value = expression(node.args[0], values, reductions)
            axis = node.args[1]
            if not isinstance(axis, ast.Constant) or axis.value not in value.axes:
                raise ValueError("reduction needs a quoted axis of its operand")
            axes = value.axes - {axis.value}
            reductions.append((name, axis.value, axes, value.depth + 1))
            reads = {}
            for source, terms in value.reads.items():
                for fixed in terms:
                    insert(reads.setdefault(source, set()), fixed - {axis.value})
            return Value(axes, reads, value.depth + 1)
    raise ValueError(f"unsupported expression or unknown value: {ast.unparse(node)}")


def valid_name(name):
    return isinstance(name, str) and name.isidentifier() and not iskeyword(name)


def derive(recipe, sizes=None):
    if not isinstance(recipe, dict) or set(recipe) != {"axes", "inputs", "equations", "outputs"}:
        raise ValueError("formula requires axes, inputs, equations and outputs")
    dims = recipe["axes"]
    if not isinstance(dims, dict) or not all(map(valid_name, dims)):
        raise ValueError("axes must map dimension names to positive sizes")
    sizes = sizes or {}
    if sizes.keys() - dims.keys():
        raise ValueError("unknown size override")
    dims = {**dims, **sizes}
    if any(type(n) is not int or n < 1 for n in dims.values()):
        raise ValueError("axis sizes must be positive integers")
    inputs = recipe["inputs"]
    if not isinstance(inputs, dict) or not all(map(valid_name, inputs)):
        raise ValueError("inputs must map tensor names to axis lists")
    values = {}
    for name, axes in inputs.items():
        if (not isinstance(axes, list) or not all(map(valid_name, axes))
                or len(axes) != len(set(axes)) or set(axes) - dims.keys()):
            raise ValueError(f"{name}: invalid input axes")
        shape = frozenset(axes)
        values[name] = Value(shape, {name: {shape}}, 0)

    def ordered(axes):
        return [axis for axis in dims if axis in axes]

    direct = {}
    reductions = []
    if not isinstance(recipe["equations"], list):
        raise ValueError("equations must be an ordered list of [name, expression] pairs")
    for pair in recipe["equations"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("each equation must be a [name, expression] pair")
        name, source = pair
        if not valid_name(name) or name in values or not isinstance(source, str):
            raise ValueError(f"invalid or repeated definition: {name}")
        events = []
        try:
            local = expression(ast.parse(source, mode="eval").body, values, events)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        direct[name] = list(local.reads)
        inherited = {}
        for ref, outer in local.reads.items():
            for origin, inner in values[ref].reads.items():
                terms = inherited.setdefault(origin, set())
                for first in outer:
                    for second in inner:
                        insert(terms, first & second)
        values[name] = Value(local.axes, inherited, local.depth)
        reductions.extend({"in": name, "op": op, "axis": axis, "group_axes": ordered(group),
                           "depth": depth} for op, axis, group, depth in events)

    outputs = recipe["outputs"]
    if (not isinstance(outputs, list) or not outputs or not all(map(valid_name, outputs))
            or len(set(outputs)) != len(outputs) or set(outputs) - values.keys()):
        raise ValueError("outputs must be a nonempty list of distinct defined names")
    needed = set(outputs)
    for name in reversed(direct):
        if name in needed:
            needed.update(direct[name])
    steps = [name for name in direct if name in needed]

    def elements(names):
        return sum(prod(dims[axis] for axis in values[name].axes) for name in names)

    cuts = []
    for index in range(1, len(steps)):
        prefix, suffix = steps[:index], steps[index:]
        left_reads = {ref for name in prefix for ref in direct[name]}
        right_reads = {ref for name in suffix for ref in direct[name]}
        crossing = [name for name in prefix if name in right_reads]
        shared = [name for name in inputs if name in left_reads and name in right_reads]
        # Relative to one fused region: read a shared original input once more.
        # A returned intermediate already owes its write, so only its next read is extra.
        extra = elements(shared) + elements(crossing) + elements(v for v in crossing if v not in outputs)
        cuts.append({"after": prefix[-1], "suffix_needs": crossing,
                     "crossing_elements": elements(crossing),
                     "outputs_already_produced": [name for name in prefix if name in outputs],
                     "inputs_read_on_both_sides": shared, "shared_input_elements": elements(shared),
                     "extra_logical_access_elements_vs_fused": extra})

    reads = {}
    for name in outputs:
        reads[name] = {}
        for source, terms in values[name].reads.items():
            ordered_terms = [ordered(mask) for mask in terms]
            reads[name][source] = sorted(ordered_terms, key=lambda term: (len(term), term))
    minima = {}
    for metric in ("crossing_elements", "extra_logical_access_elements_vs_fused"):
        minimum = min((cut[metric] for cut in cuts), default=None)
        minima[metric] = [cut["after"] for cut in cuts if cut[metric] == minimum]
    return {"axis_sizes": dims, "input_axes": inputs, "output_reads": reads,
            "steps": [{"name": name, "axes": ordered(values[name].axes), "uses": direct[name]}
                      for name in steps],
            "reductions": [event for event in reductions if event["in"] in needed],
            "reduction_depth": {name: values[name].depth for name in outputs},
            "cuts": cuts, "minimum_cuts_after": minima}


def order_recipe(recipe, order="source"):
    """Choose a linear extension without reassociation or duplicating shared producers."""
    if order == "source":
        return recipe
    if order != "dependency":
        raise ValueError("order must be source or dependency")
    # Validate the entire input (including dead definitions) before reordering.
    uses = {s["name"]: s["uses"] for s in derive(recipe)["steps"]}
    definitions = dict(recipe["equations"])
    seen, ordered = set(), []
    pending = [(out, False) for out in reversed(recipe["outputs"])]
    while pending:
        name, ready = pending.pop()
        if name not in uses or name in seen:
            continue
        if ready:
            ordered.append([name, definitions[name]])
            seen.add(name)
        else:
            pending.append((name, True))
            pending.extend((dep, False) for dep in reversed(uses[name]))
    return {**recipe, "equations": ordered}
