"""Run python -I -B -S -Werror check.py REPOSITORY. No imports from the repository."""
import ast
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys


def source(root, name):
    return (root / name).read_text(encoding="utf-8")


def read(root, name):
    return json.loads(source(root, name))


def audit(root):
    topo = read(root, "ascend/p03/forecast/graph.json")["topology"]
    assert topo["sides"] == "AB"*40 + "ACACA"
    assert topo["aux_indices"] == [81, 83]
    assert topo["order"].count("bridge") == 85
    assert topo["order"].count("moe") == 43
    assert topo["order"].count("attention") == 43
    graph = source(root, "ascend/p03/forecast/graph.py")
    assert 'args[:4] == [("next", i), (i, 0), (i, 1), (i, 2)]' in graph
    assert 'args[:3] == [(i, 3), (i, 4), (i, 3)]' in graph
    fp = source(root, "ascend/p03/invariants.py")
    assert 'c @ r + post[:, :, None] * x[:, None, :]' in fp and 'a[:, :, None]*z' in fp
    measure = source(root, "ascend/p03/measure.py")
    assert 'rand(m, 4, 4096, bf=True)' in measure and 'return h, pn, cn, y, yf, mean' in measure
    print("0731", Counter(topo["sides"]), "aux", topo["aux_indices"])
    archive = read(root, "service_model/joint1214.json")
    assert len(archive["boundary"]) == 200 and all(len(x) == 7 for x in archive["boundary"])
    for tag in ("joint", "sink"):
        name = "joint1214/" + tag
        src = source(root, "ascend/"+name+".py")
        assert sha256(src.encode()).hexdigest() == archive["release_programs"][name]
    joint = source(root, "ascend/joint1214/joint.py")
    assert "return y, h, *mix_ffn(y, w, fused), *route(h, w)" in joint
    assert "(1, 4, 5120)" in joint and "topk(6" in joint
    trace = source(root, "ascend/auto1214/layer.py")
    assert 'call("ffn_mix", pair)' in trace and 'call("router", pair)' in trace
    gemma = source(root, "instruction_lab/looped_gemma_tala.py")
    assert "x_rot[..., :half], x_rot[..., half:]" in gemma
    assert "freqs.cos()[None, None, :, :]" in gemma
    assert 'F.gelu(gate, approximate="tanh") * up' in gemma
    print("1214 matched joint/sink hashes, 200 x 7 archived signatures. Gemma split-half RoPE.")
    comp = read(root, "instruction_lab/consumer/evidence/first-search.json")["examples"]["complex_product"]
    assert len(comp["factors"]) == 3
    row = [sum(f["output"][z]*f["left"][x]*f["right"][y] for f in comp["factors"])
           for z, x, y in product(range(2), repeat=3)]
    assert row == comp["row"] == [1,0,0,-1,0,1,1,0]


def point(spec, env):
    # Scalar interpretation of one summand. Only linear combinations outside sum.
    equations = dict(spec["equations"])
    def val(t):
        if isinstance(t, ast.Name):
            return env[t.id] if t.id in env else val(ast.parse(equations[t.id], mode="eval").body)
        if isinstance(t, ast.Call):
            assert t.func.id == "sum" and len(t.args) == 2 and t.args[1].value == "k"
            return val(t.args[0])
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return -val(t.operand)
        if isinstance(t, ast.BinOp):
            a,b = val(t.left),val(t.right)
            if isinstance(t.op,ast.Mult):
                return a*b
            if isinstance(t.op,ast.Add):
                return a+b
            if isinstance(t.op,ast.Sub):
                return a-b
        raise ValueError(ast.dump(t))
    return tuple(val(ast.Name(id=name)) for name in spec["outputs"])


def pair(root, name):
    s = read(root, "instruction_lab/consumer/examples/"+name+".json")
    assert s["axes"] == {"k":64, "row":4096}
    assert list(s["inputs"]) == list("acbd" if name == "dual" else "abcd")
    assert all(v == ["k", "row"] for v in s["inputs"].values())
    # Verify original abstract factors on the two input bases before restricting.
    rows = [point(s, {v:int(v in (i,j)) for v in "abcd"}) for i in "ab" for j in "cd"]
    assert list(zip(*rows)) == ([(1,0,-1,-1),(1,1,1,1)] if name=="dual"
                                else [(-1,1,0,-1),(-1,-1,-1,-1)])
    abi = "abcd"  # after grouping as (a,b) x (c,d)
    assert "input_order=order" in source(root, "instruction_lab/consumer/readout.py")
    assert "base = in+(4*k)*n+i" in source(root, "instruction_lab/consumer/bench.py")
    def encode(x, y):
        slots = {}
        def write(r,k,l,a,b):
            # Desired two row contributions are l*a and l*b.
            vals = (l,0,a,b-a) if name=="dual" else (0,l,a-b,-a)
            for j,v in enumerate(vals):
                idx = (4*k+j)*4096+r
                assert idx not in slots
                slots[idx] = v
        for i in range(2):
            u,v=x[2*i:2*i+2]
            p,q=y[2*i:2*i+2]
            write(i,0,u,p,q)
            write(i,1,v,q,p+q)
            write(2,i,u,p,q)
        # All other ABI entries are zero. Only three rows can produce nonzero outputs.
        outputs = []
        for r in range(3):
            terms = [point(s,{v:slots.get((4*k+j)*4096+r,0) for j,v in enumerate(abi)})
                     for k in range(64)]
            outputs.extend(map(sum,zip(*terms)))
        return outputs
    axes = [[int(i==k) for i in range(4)] for k in range(4)]
    expected = [{(0,0),(1,1)}, {(0,1),(1,0),(1,1)},
                {(2,2),(3,3)}, {(2,3),(3,2),(3,3)}, {(0,0),(2,2)}, {(0,1),(2,3)}]
    for i,j in product(range(4), repeat=2):
        assert encode(axes[i],axes[j]) == [int((i,j) in m) for m in expected]
    print(name, "checked 6 x 16 integer coefficients including cross zeros, packed 64 x 4 x 4096")


def span(values):
    s = {0}
    for x in values:
        s |= {x ^ y for y in s}
    return frozenset(s)


def dim(space):
    return len(space).bit_length()-1


def shared():
    # Independent tensor rank test. For two copies of J over F2, ordinary
    # matrix slices on (c,s) x v are packed as two nibbles.
    small = {frozenset({0})}
    for x in range(1,16):
        small |= {span((*u,x)) for u in small}
    assert len(small)==67
    def J(r):
        return ((r & 5)<<1) ^ ((r & 10)>>1) ^ (r & 10)
    core = [r | (J(r)<<4) for r in (1,2,4,8)]
    atoms = {r*flag for flag in (1,16,17) for r in range(1,16)}
    # Every superspace of the core is uniquely core + a subspace on c alone.
    feasible = {}
    for u in small:
        full = span((*core,*u))
        if span(atoms & full)==full:
            feasible[u] = dim(full)
    prices = Counter()
    for w in small:
        exact = min(cost for u,cost in feasible.items() if u >= w)
        stable = w & {J(r) for r in w}
        assert dim(stable)%2==0 and exact == 6+dim(stable)//2
        prices[exact] += 1
    assert min(cost for u,cost in feasible.items() if u >= span([5,10])) == 7
    print("shared F2 / J: all 67 subspaces, costs",dict(sorted(prices.items())))


def outer():
    # Formal post*x projection. Neither matrix orientation nor device rounding is used.
    for i,j in product(range(4),repeat=2):
        z = [[int(a==i and b==j) for b in range(4)] for a in range(4)]
        observed = []
        for k in [0,2]:
            a,b,c,d=z[k][k],z[k][k+1],z[k+1][k],z[k+1][k+1]
            I,J,X,Y=a+d,b+c+d,a,b
            assert (X,Y,J-Y-I+X,I-X)==(a,b,c,d)
            observed.append((I,J,X,Y))
        if i//2 != j//2:
            assert not any(sum(observed,()))
        assert sum(map(sum,z))==1  # full unprojected cross entry remains observable
    # One-sided common input test for formal collapse Z^T g.
    for i,j in product(range(4),repeat=2):
        g = [int(k==i) for k in range(4)]
        y = [int(k==j) for k in range(4)]
        rows=[]
        for k in (0,2):
            p,q=y[k:k+2]
            rows += [[0]*k+[p,q]+[0]*(2-k)+[p,q], [0]*k+[q,p+q]+[0]*(2-k)+[0,0]]
        out=[sum(a*b for a,b in zip(g,col)) for col in zip(*rows)]
        assert out == [observed_entry for t in range(2) for observed_entry in
                       (int(i==j and i//2==t),int(i//2==j//2==t and (i%2,j%2)!=(0,0)))] + [
                       int(i%2==0 and i==j),int(i%2==0 and j==i+1)]
    print("formal post*x, collapse: cross coefficients checked")


if __name__ == "__main__":
    root = Path(sys.argv[1]) / "outputs" / "KernelFinder"
    audit(root)
    pair(root, "dual")
    pair(root, "word")
    outer()
    shared()
