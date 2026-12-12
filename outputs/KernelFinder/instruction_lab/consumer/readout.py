"""Infer observable bilinear maps from ordinary RKF equations.

This module handles pure integers. The caller must declare a ring explicitly.
There is no conversion of a floating-point region to the integer grammar.
"""
import ast
from dataclasses import asdict
from hashlib import sha256
import json

from ascend.dag import normalize
from formula import derive
from .pencil import integer_lower_bound, witness_error
from . import guarded
from .modular import certificate
from .word import signed, word_program


def combine(p, q, sign=1):
    result = p.copy()
    for term, value in q.items():
        result[term] = result.get(term, 0)+sign*value
    return {k:v for k,v in result.items() if v}


def product(p, q):
    result = {}
    for lhs,x in p.items():
        for rhs,y in q.items():
            term = tuple(sorted(lhs+rhs))
            if len(term) > 2:
                raise ValueError("degree exceeds two")
            value = result.get(term,0) + x*y
            if value.bit_length() > 4096:
                raise ValueError("integer expression budget exhausted")
            result[term] = value
    return {k:v for k,v in result.items() if v}


def polynomial(node, env, axis):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return "scalar", {(): node.value}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        kind, p = polynomial(node.operand, env, axis)
        return kind, ({k:-v for k,v in p.items()} if isinstance(node.op, ast.USub) else p)
    if isinstance(node, ast.BinOp):
        left, p = polynomial(node.left, env, axis)
        right, q = polynomial(node.right, env, axis)
        if isinstance(node.op, (ast.Add, ast.Sub)) and left == right:
            return left, combine(p, q, -1 if isinstance(node.op, ast.Sub) else 1)
        if isinstance(node.op, ast.Mult):
            if left == "scalar" or right == "scalar":
                return (right if left == "scalar" else left), product(p,q)
            if left == right == "point":
                return left, product(p,q)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "sum" and len(node.args) == 2 and not node.keywords
            and isinstance(node.args[1], ast.Constant) and node.args[1].value == axis):
        kind, p = polynomial(node.args[0], env, axis)
        if kind == "point":
            return "reduced", p
    raise ValueError("require integer scales and a single reduction over the leading input axis")


def observations(recipe, *, domain="Z"):
    """Recover exactly the two live readouts, including their order and reduction."""
    if domain not in ("Z","uint32"):
        raise ValueError("unknown readout domain")
    spec = normalize(recipe)
    graph = derive(spec)
    inputs = spec["inputs"]
    if len(inputs) != 4 or len(spec["outputs"]) != 2:
        raise ValueError("exactly four inputs and two observable outputs required")
    axes = next(iter(inputs.values()))
    if len(axes) != 2 or len(spec["axes"]) != 2 or any(a != axes for a in inputs.values()):
        raise ValueError("inputs must share [reduction, row] storage")
    live = {step["name"] for step in graph["steps"]}
    env = {name:("point",{(name,):1}) for name in inputs}
    for name,expr in spec["equations"]:
        if name in live:
            env[name] = polynomial(ast.parse(expr, mode="eval").body, env, axes[0])
    maps = []
    for output in spec["outputs"]:
        kind, p = env[output]
        if domain == "uint32":
            p = {k:signed(v) for k,v in p.items() if signed(v)}
        if kind != "reduced" or any(len(t)!=2 or t[0]==t[1] for t in p):
            raise ValueError("all observable outputs must be sums of cross-products")
        if any(abs(v)>1 for v in p.values()):
            raise ValueError("consumer coefficients must lie in {-1,0,1}")
        maps.append(p)
    return tuple(maps)


def partitions(spec, maps):
    """Three unordered 2+2 splits. Permuting either side preserves the cost."""
    names = list(spec["inputs"])
    for partner in names[1:]:
        left = (names[0], partner)
        right = tuple(x for x in names if x not in left)
        pairs = [tuple(sorted((a,b))) for a in left for b in right]
        if all(p.keys() <= set(pairs) for p in maps):
            yield left, right, tuple(p.get(pair,0) for p in maps for pair in pairs)


def rewrite(spec, order, terms):
    axis, _ = spec["inputs"][order[0]]
    used = set(spec["inputs"]) | {name for name,_ in spec["equations"]}
    equations, names = [], []

    def linear(symbols, coefficients):
        terms = [f"({c} * {name})" for c,name in zip(coefficients,symbols,strict=True) if c]
        return " + ".join(terms)

    for i,f in enumerate(terms):
        name = f"rkf_product_{i}"
        while name in used:
            name += "_"
        names.append(name)
        x,y = linear(order[:2], f.left), linear(order[2:], f.right)
        equations.append([name, f"sum(({x}) * ({y}), {axis!r})"])
    for i,name in enumerate(spec["outputs"]):
        formula = linear(names, (f.output[i] for f in terms))
        equations.append([name, formula or f"sum(0 * {order[0]}, {axis!r})"])
    return {**spec, "equations": equations}


def contract_digest(recipe, domain):
    original = json.dumps([domain,recipe],ensure_ascii=False,separators=(",",":"))
    return sha256(original.encode()).hexdigest()


def plan(recipe, *, domain, cuda=False, catalog=None):
    """Optimize multiplication count, keeping the original recipe as a control."""
    if domain not in ("Z","uint32"):
        raise ValueError("declare Z or uint32, never assume FP32 reassociation")
    maps = observations(recipe, domain=domain)
    splits = list(partitions(recipe, maps))
    if not splits:
        raise ValueError("no shared two-by-two partition for all consumers")
    from .discover import key_of
    from .synthesis import compile_bank
    receipt, unit, wider = compile_bank(cuda) if catalog is None else catalog
    options = []
    for left,right,row in splits:
        key = key_of(row)
        terms = wider[key]
        bound = integer_lower_bound(row)
        modular = certificate(row)
        if witness_error(row, terms) is not None or len(terms) != bound or modular["integer"] != bound:
            raise ValueError("uncertified replacement")
        options.append(dict(left=left, right=right, target=row, key=key,
                            unit_terms=len(unit[key]), integer_minimum=bound, lower_bounds=modular,
                            minimum=bound if domain=="Z" else modular["uint32"]))
    best = min(options, key=lambda x:x["minimum"])
    order = best["left"] + best["right"]
    exact = wider[best["key"]]
    fs = exact if domain == "Z" else word_program(best["target"],exact)
    result = rewrite(recipe, order, fs)
    if observations(result,domain=domain) != maps:
        raise ArithmeticError("the rewritten recipe changed an observed output")
    k, row = recipe["inputs"][order[0]]
    n, depth = (recipe["axes"][a] for a in (row, k))
    if domain == "uint32" and 4*n*depth > 2**32:
        raise ValueError("device index space exceeded")
    return dict(domain=domain, outputs=recipe["outputs"], original=recipe,
                contract_sha256=contract_digest(recipe,domain),
                search=receipt, partitions=options, chosen=best,
                abi=dict(input_order=order, input_shape=[depth,4,n], output_shape=[2,n]),
                factors=[asdict(f) for f in fs], integer_factors=[asdict(f) for f in exact],
                rewritten=result, domain_identity_checked=True,
                integer_identity_checked=(fs==exact and observations_safe(recipe,maps)),
                guarded_alternative=guarded.describe(best["target"]) if domain=="uint32" else None,
                latency_promoted=False)


def observations_safe(recipe, maps):
    """A modular readout may normalize coefficients that differ over Z."""
    try:
        return observations(recipe) == maps
    except ValueError:
        return False


def emit_plan(proposal, folder):
    """Emit uint32 source only after rechecking the declared observation contract."""
    from instruction_lab.tensor_factors import Factor
    from .bench import emit
    from .ascend import emit as emit_ascend
    from .ptx import emit as emit_ptx
    from .certificate import source as lean_source
    from .discover import key_of

    if proposal.get("domain") not in ("Z","uint32"):
        raise ValueError("unknown domain")
    spec = proposal["original"]
    domain = proposal["domain"]
    maps = observations(spec, domain=domain)
    best = proposal["chosen"]
    order = tuple(proposal["abi"]["input_order"])
    row = tuple(best["target"])
    if (contract_digest(spec,domain) != proposal["contract_sha256"]
            or tuple(best["left"])+tuple(best["right"]) != order
            or len(best["left"])!=2 or best not in proposal["partitions"]
            or (order[:2], order[2:], row) not in partitions(spec,maps) or key_of(row) != best["key"]):
        raise ValueError("source, domain or partition changed")
    k, r = spec["inputs"][order[0]]
    n, depth = spec["axes"][r], spec["axes"][k]
    if (proposal["abi"]["input_shape"] != [depth,4,n] or proposal["abi"]["output_shape"] != [2,n]
            or proposal["outputs"] != spec["outputs"] or (proposal["domain"] == "uint32" and 4*n*depth > 2**32)):
        raise ValueError("ABI changed")
    def recover(items,limit):
        terms = []
        for item in items:
            f = Factor(**item)
            if any(len(v)!=2 or any(type(c) is not int or abs(c)>limit for c in v)
                   for v in (f.left,f.right,f.output)):
                raise ValueError("invalid factor")
            terms.append(Factor(tuple(f.left),tuple(f.right),tuple(f.output)))
        return tuple(terms)

    exact = recover(proposal["integer_factors"],2)
    factors = recover(proposal["factors"],2**31)
    if (len(exact) != integer_lower_bound(row) or len(exact) != best["integer_minimum"]
            or best["lower_bounds"] != certificate(row) or witness_error(row,exact) is not None
            or proposal["integer_identity_checked"] is not (factors==exact and observations_safe(spec,maps))
            or proposal["domain_identity_checked"] is not True or proposal["latency_promoted"] is not False
            or factors != (exact if domain=="Z" else word_program(row,exact))
            or len(factors) != best["minimum"]
            or rewrite(spec,order,factors) != proposal["rewritten"]):
        raise ValueError("inconsistent factors or rewrite")
    sources = {}
    alternative = None
    if domain=="uint32":
        sources = {"program.cu":emit(factors,row), "program.ptx":emit_ptx(factors,row),
                   "program.asc":emit_ascend(factors,row,n,depth)}
        alternative = guarded.describe(row)
        if alternative is not None and "guarded_alternative" in proposal:
            sources["guarded.cu"] = guarded.emit(row)
    if "guarded_alternative" in proposal:
        if json.dumps(alternative, sort_keys=True) != json.dumps(proposal["guarded_alternative"], sort_keys=True):
            raise ValueError("invalid guarded numerator")
    proof = lean_source(row,exact)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"Readout.lean").write_bytes(proof.encode())
    for name,body in sources.items():
        (folder/name).write_bytes(body.encode())
    manifest = dict(proposal,source_sha256={k:sha256(v.encode()).hexdigest() for k,v in sources.items()})
    (folder/"plan.json").write_bytes((json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode())
