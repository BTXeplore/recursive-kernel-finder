"""Exact coefficient audit. No import or execution of the supplied model source."""

import argparse
import ast
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from math import exp
from pathlib import Path
from random import Random
from struct import pack, unpack


REFERENCE = {
    "LoopedGemmaConfig": "286524ff850ef9004ba22e4a25184a3e10b013cb75ce1b68908021112e26507c",
    "GemmaRMSNorm": "8eb238b242427e947345d7657bdc16c7fda3dee1ce8f73112c50fc6be142c394",
    "apply_rope": "3487fdfc831b23babc01659df02c0beecd15933885d07368b99d3d2fe79cb685",
    "Gemma4Attention": "519d3ba195e1c8a1c061264b5d7983e9b9839acc98c146f985e98ee6acf6cfc3",
}


def source_check(path):
    src = Path(path).read_text(encoding="utf-8")
    config, found = {}, {}
    for node in ast.parse(src).body:
        name = getattr(node, "name", None)
        if name not in REFERENCE:
            continue
        digest = sha256(ast.get_source_segment(src, node).encode("utf-8")).hexdigest()
        if name in found or digest != REFERENCE[name]:
            raise ValueError(f"review required for {name}")
        found[name] = [node.lineno, node.end_lineno]
        if name == "LoopedGemmaConfig":
            config = {s.target.id: ast.literal_eval(s.value) for s in node.body
                      if isinstance(s, ast.AnnAssign)}
    if set(found) != set(REFERENCE):
        raise ValueError("missing reference nodes")
    return found, config


def rational(v):
    if type(v) not in (int, Q):
        raise TypeError("integer or Fraction coefficient required")
    return Q(v)


def transpose(a):
    return [list(row) for row in zip(*a, strict=True)]


def matmul(a, b):
    bt = transpose(b)
    return [[sum(rational(x) * rational(y) for x, y in zip(row, col, strict=True))
             for col in bt] for row in a]


def pullback(q_map, m, k_map):
    """Coefficients on independent source variables x,z for q=Qx, k=Kz."""
    return matmul(matmul(transpose(q_map), m), k_map)


def rref_basis(a):
    """A = A[:,pivots] * coordinates, over the rationals."""
    rows = [[rational(v) for v in row] for row in a]
    pivots = []
    for j in range(len(rows[0])):
        r = len(pivots)
        i = next((i for i in range(r, len(rows)) if rows[i][j]), None)
        if i is None:
            continue
        rows[r], rows[i] = rows[i], rows[r]
        scale = rows[r][j]
        rows[r] = [v/scale for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][j]:
                factor = rows[i][j]
                rows[i] = [x-factor*y for x, y in zip(rows[i], rows[r])]
        pivots.append(j)
    return pivots, rows[:len(pivots)]


def observe(raw, taps=(), softmax=True):
    """Output coefficient tensor after quotienting a single finite active row."""
    n = len(raw)
    if not n:
        raise ValueError("empty active row")
    rows, cols = len(raw[0]), len(raw[0][0])
    if not cols or any(len(m) != rows or any(len(r) != cols for r in m) for m in raw):
        raise ValueError("ragged matrices")
    raw = [[[rational(x) for x in r] for r in m] for m in raw]
    identity = [[int(i == j) for j in range(n)] for i in range(n)]
    readers = [[x-y for x, y in zip(r, identity[0])] for r in identity[1:]] if softmax else identity
    for tap in taps:
        if len(tap) != n:
            raise ValueError("readout dimension mismatch")
        readers.append([rational(v) for v in tap])
    return [[[sum(c*matrix[i][j] for c, matrix in zip(tap, raw))
              for j in range(cols)] for i in range(rows)] for tap in readers]


def verify(tensor, terms):
    if not tensor:
        return not terms
    dims = (len(tensor), len(tensor[0]), len(tensor[0][0]))
    if any(tuple(map(len, term)) != dims for term in terms):
        return False
    return all(sum(o[h] * x[i] * z[j] for o, x, z in terms) == tensor[h][i][j]
               for h, i, j in product(*map(range, dims)))


def certify(tensor):
    """Return three unfolding ranks and the cheapest of three verified constructions."""
    if not tensor:
        return dict(lower=0, upper=0, exact=True, unfold=[0, 0, 0], terms=[])
    dims = (len(tensor), len(tensor[0]), len(tensor[0][0]))
    by_index = {(h, i, j): rational(tensor[h][i][j])
                for h, i, j in product(*map(range, dims))}
    plans, ranks = [], []
    for axis in range(3):
        a, b = [s for s in range(3) if s != axis]
        matrix = [[Q(0)] * dims[axis] for _ in range(dims[a] * dims[b])]
        for index, c in by_index.items():
            matrix[index[a]*dims[b]+index[b]][index[axis]] = c
        piv, coeff = rref_basis(matrix)
        ranks.append(len(piv))
        plan = []
        for j, coord in zip(piv, coeff):
            block = [[matrix[x*dims[b]+y][j] for y in range(dims[b])]
                     for x in range(dims[a])]
            piv2, coeff2 = rref_basis(block)
            for y, v in zip(piv2, coeff2):
                term = [None] * 3
                term[axis], term[a], term[b] = coord, [r[y] for r in block], v
                plan.append(term)
        if not verify(tensor, plan):
            raise ArithmeticError("coefficient mismatch")
        plans.append(plan)
    best = min(plans, key=len)
    return dict(lower=max(ranks), upper=len(best), exact=max(ranks) == len(best),
                unfold=ranks, terms=best)


def independent_scores(mats):
    """Put independent per-key variables into one concatenated input vector."""
    size = sum(len(m[0]) for m in mats)
    offset, outputs = 0, []
    for m in mats:
        width = len(m[0])
        outputs.append([[0]*offset + list(r) + [0]*(size-offset-width) for r in m])
        offset += width
    return outputs


def evaluate_cases():
    I, P, K = [[1, 0], [0, 1]], [[1, 0], [0, 0]], [[0, -1], [1, 0]]
    blocks = independent_scores([I, I, I])
    fixtures = {
        "three_independent_keys": (observe(blocks), 4),
        "zero_sum_tap": (observe(blocks, [[1, -2, 1]]), 4),
        "one_logit_export": (observe(blocks, [[1, 0, 0]]), 6),
        "rank_deficient": (observe(independent_scores([I, P, P])), 3),
        "one_key": (observe([I]), 0),
        "same_key_used_three_times": (observe([I, I, I]), 0),
        "shared_key_different_maps": (observe([I, K]), 2),
        "pruned_query_channel": (observe(independent_scores([pullback(P, I, I)] * 3)), 2),
    }
    result = {}
    for name, (tensor, expected) in fixtures.items():
        cert = certify(tensor)
        if not (cert["exact"] and cert["lower"] == expected):
            raise ArithmeticError(name)
        if name != "three_independent_keys":
            cert.pop("terms")
        result[name] = cert
    # A tied key can break sharpness of the unfolding lower bound.
    core = observe([I, K], softmax=False)
    incomplete = certify(core)
    assert incomplete["lower"] == 2 and not incomplete["exact"]
    # q^T I k = ac + bd, q^T K k = bc - ad.
    products = [([1, 1], [1, 0], [1, 0]),
                ([1, -1], [0, 1], [0, 1]),
                ([0, -1], [1, -1], [1, 1])]
    assert verify(core, products)
    result["complex_pair"] = dict(unfold=incomplete["unfold"], verified_products=3,
                                  lower_by_irreducible_pencil=3)
    return result


def shared_graph(width, query_heads, key_heads, windows):
    """Post-RoPE GQA counts. Dense matrices are unnecessary for this special case."""
    if not (width > 0 and query_heads > 0 and key_heads > 0 and query_heads % key_heads == 0):
        raise ValueError("invalid head geometry")
    sets = [tuple(sorted(set(win))) for win in windows]
    if any(not s for s in sets):
        raise ValueError("all-masked rows unsupported")
    keys = set().union(*sets)
    leader = {j: j for j in keys}
    def root(j):
        while leader[j] != j:
            leader[j] = leader[leader[j]]
            j = leader[j]
        return j
    for win in sets:
        for j in win[1:]:
            leader[root(j)] = root(win[0])
    components = len({root(j) for j in keys})
    mask_size = sum(map(len, sets))
    q_rank = query_heads * width * sum(len(s) > 1 for s in sets)
    k_rank = key_heads * width * (len(keys) - components)
    o_rank = query_heads * (mask_size - len(sets))
    return dict(query_flattening=q_rank, key_flattening=k_rank,
                output_flattening=o_rank, components_per_kv_head=components,
                rank_lower=max(q_rank, k_rank, o_rank),
                rowwise_upper=o_rank*width,
                raw_rowwise_products=query_heads*mask_size*width)


def check_centered_tile(path):
    """Pull the repository's integer 2x2 product back through two key differences."""
    data = json.loads(path.read_text(encoding="utf-8"))
    a, b, wt = data["archives"]["Z"]["factors"]
    if any(len(table) != 4 or any(len(row) != 7 for row in table)
           for table in (a, b, wt)):
        raise ValueError("unexpected factor dimensions")
    if any(type(x) is not int or abs(x) > 1 for table in (a, b, wt)
           for row in table for x in row):
        raise ValueError("expected signed units")
    # Right operand, flattened row-major: (k1-k0, k2-k0) as two feature columns.
    terms = []
    for j in range(7):
        w = [wt[i][j] for i in (0, 2, 1, 3)]
        left = [row[j] for row in a]
        r, s, u, v = [row[j] for row in b]
        right = [-r-s, -u-v, r, u, s, v]
        terms.append((w, left, right))
    scores = [[[int(x//2 == h and x % 2 == z % 2) *
                (int(z//2 == j+1) - int(z//2 == 0)) for z in range(6)]
               for x in range(4)] for h, j in product(range(2), repeat=2)]
    if not verify(scores, terms):
        raise ArithmeticError("2x2 tile does not match the four score differences")
    return dict(checked_coefficients=4*4*6, products=len(terms),
                direct_products=8, source=path.name, domain="Z",
                guarded_fp32=bounded_replay(terms))


def bounded_replay(terms):
    """Specific scalar binary32 semantics. The actual model backend is not emulated."""
    width, limit, cases = 64, 16, 40
    bound = 112 * width * limit**2
    assert bound <= 2**24
    rng = Random(73)
    def f(x):
        return unpack("<f", pack("<f", x))[0]
    def dot(x, y):
        total = 0
        for a, b in zip(x, y, strict=True):
            total = f(total + f(a*b))
        return total
    def stable(row):
        return [f(x - max(row)) for x in row]
    for test in range(cases):
        q0, q1, k0, k1, k2 = [
            [limit * (-1)**(i+j) if test == 0 else rng.randint(-limit, limit)
             for j in range(width)] for i in range(5)]
        raw = [[f(dot(q, k) / 8) for k in (k0, k1, k2)] for q in (q0, q1)]
        total = [0]*4
        for i in range(0, width, 2):
            q = q0[i:i+2]+q1[i:i+2]
            k = k0[i:i+2]+k1[i:i+2]+k2[i:i+2]
            for o, left, right in terms:
                value = f(dot(q, left)*dot(k, right))
                total = [f(x + f(y*value)) for x, y in zip(total, o)]
        centered = [[0, f(total[j]/8), f(total[j+1]/8)] for j in (0, 2)]
        if list(map(stable, raw)) != list(map(stable, centered)):
            raise ArithmeticError("bounded binary32 replay mismatch")
    return dict(input_abs=limit, head_dim=width, arithmetic_bound=bound,
                checked_windows=cases, comparator="equal after max subtraction, +/-0 identified")


def graph_regression():
    """Compare all three graph formulas with actual coefficient matrices."""
    windows = [(0,), (0, 1), (1, 2), (3, 4)]
    width, heads, kv = 2, 4, 2
    slices = []
    for head, i in product(range(heads), range(len(windows))):
        for key in windows[i][1:]:
            M = [[0]*(kv*5*width) for _ in range(heads*len(windows)*width)]
            for h in range(width):
                x = (head*len(windows)+i)*width+h
                base = (head // (heads//kv))*5*width+h
                M[x][base+width*key] = 1
                M[x][base+width*windows[i][0]] = -1
            slices.append(M)
    cert = certify(slices)
    graph = shared_graph(width, heads, kv, windows)
    expected = [graph[name+"_flattening"] for name in ("output", "query", "key")]
    if cert["unfold"] != expected or graph["components_per_kv_head"] != 2:
        raise ArithmeticError("shared graph rank formula mismatch")
    return dict(exact_matrix_ranks=cert["unfold"], components=2)


def rounding_counterexample():
    def fp16(x):
        return unpack("<e", pack("<e", x))[0]
    # Query (1,1,0,0). Keys (2048,0,0,0), (2048,1,0,0).
    raw = [fp16(fp16(2048 + x) / 2) for x in [0, 1]]
    centered = [fp16(x / 2) for x in [0, 1]]
    def probs(v):
        z = [exp(x-max(v)) for x in v]
        return [fp16(x/sum(z)) for x in z]
    assert probs(raw) != probs(centered)
    return dict(raw_scores=raw, centered_scores=centered,
                raw_probs=probs(raw), centered_probs=probs(centered))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    report = dict(scope="exact rational score tensors only", dispatch=False,
                  fixtures=evaluate_cases(), graph_check=graph_regression(),
                  fp16_counterexample=rounding_counterexample())
    if args.source:
        found, cfg = source_check(args.source)
        report["source_ranges"] = found
        report["tile"] = check_centered_tile(args.source.with_name("alphatensor-2x2.json"))
        size = 40
        for name, full in (("swa", False), ("full", True)):
            width = cfg["global_head_dim" if full else "head_dim"]
            heads = cfg["num_global_kv_heads" if full else "num_kv_heads"]
            limit = size if full else cfg["sliding_window"]
            windows = [range(max(0, i-limit+1), i+1) for i in range(size)]
            report[name] = shared_graph(width, cfg["num_heads"], heads, windows)
            tiles = (heads * (cfg["num_heads"]//heads//2) * (width//2) *
                     sum((len(win)-1)//2 for win in windows))
            report[name]["two_head_tiles"] = tiles
            report[name]["tiled_upper"] = report[name]["rowwise_upper"] - tiles
            report[name].update(length=size, width=width, kv_heads=heads,
                                query_heads=cfg["num_heads"], active_limit=limit)
    print(json.dumps(report, default=str, indent=2))


if __name__ == "__main__":
    main()
