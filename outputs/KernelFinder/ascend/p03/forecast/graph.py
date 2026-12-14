"""Read a torch.compile export as data. Never import a model or execute its code."""
import ast
import hashlib
import json
import re
from pathlib import Path


def check(ok, why):
    if not ok:
        raise ValueError(why)


def parse(source, namespace="mk_p0_3"):
    # Straight-line subset of the frozen backbone. Follow views, tuple slots,
    # and DSA's out parameter, including the two results returned out of band.
    tree = ast.parse(source)
    check(re.fullmatch(r"mk_p0_3|rkf_[a-z0-9]+", namespace), "unknown namespace")
    bridge = f"torch.ops.{namespace}.mhc_bridge"
    blocks = [fn for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
              and any(isinstance(getattr(s, "value", None), ast.Call)
                      and ast.unparse(s.value.func) == bridge for s in fn.body)]
    check(len(blocks) == 1, "expected one bridge backbone")
    values, order, sides = {}, [], []
    readers, returned = [], None

    def ref(arg):
        if isinstance(arg, ast.Name):
            return values.get(arg.id)
        return None

    for s in blocks[0].body:
        if isinstance(s, ast.Return):
            returned = [ref(x) for x in s.value.elts]
            continue
        if not isinstance(s, (ast.Assign, ast.AnnAssign)):
            continue
        target = s.target if isinstance(s, ast.AnnAssign) else s.targets[0]
        v = s.value
        if not isinstance(target, ast.Name):
            continue
        t = target.id
        i = len(sides) - 1
        if isinstance(v, ast.Subscript) and ref(v.value) in {("bridge", i), ("moe", i)}:
            slot = ast.literal_eval(v.slice)
            if ref(v.value) == ("bridge", i):
                readers[-1].append(slot)
                values[t] = (i, slot)
            else:
                values[t] = ("expert", i, slot)
            continue
        if not isinstance(v, ast.Call):
            values[t] = ref(v)
            continue
        op = ast.unparse(v.func)
        args = [ref(a) for a in v.args]
        values[t] = None
        if op == bridge:
            if i < 0:
                check(args[0] == ("next", -1), "missing initial attention edge")
            else:
                check(args[:4] == [("next", i), (i, 0), (i, 1), (i, 2)], "broken state edge")
            check(len(args) == 14 and [ast.literal_eval(a) for a in v.args[8:12]] ==
                  [4, 20, 1e-6, 1e-6], "unknown contract")
            flags = tuple(ast.literal_eval(a) for a in v.args[12:])
            check(all(type(x) is bool for x in flags), "invalid flags")
            check(flags != (True, True), "unsupported reader pair")
            sides.append({(True, False): "A", (False, False): "B", (False, True): "C"}[flags])
            values[t] = ("bridge", i + 1)
            order.append("bridge")
            readers.append([])
        elif op.endswith((".view", ".unsqueeze")):
            values[t] = ref(v.func.value)
        elif op == "torch.ops.vllm.dsa_forward":
            if i >= 0:
                check(args[0] == (i, 3), "attention reader")
            values[v.args[1].id] = ("next", i)
            order.append("attention")
        elif op == "torch.ops.vllm.moe_forward_shared":
            check(args[:3] == [(i, 3), (i, 4), (i, 3)], "MoE readers")
            values[t] = ("moe", i)
            order.append("moe")
        elif op == "torch.ops.vllm.maybe_all_reduce_shared_expert":
            check(args[0] == ("expert", i, 0), "shared reduction")
            values[t] = ("shared", i)
            order.append("shared")
        elif op == "torch.ops.vllm.xmd_c75_full_add":
            check(args[:2] == [("shared", i), ("expert", i, 1)], "expert add")
            values[t] = ("add", i)
            order.append("add")
        elif op == "torch.ops.vllm.maybe_all_reduce_tensor_model_parallel":
            check(args[0] == ("add", i), "TP reduction")
            values[t] = ("next", i)
            order.append("tp")
        elif op == "torch.ops._C_ascend.npu_hc_post":
            check(args[:4] == [("next", i), (i, 0), (i, 1), (i, 2)], "final state")
            order.append("post")
    expected = ["attention"] + (["bridge", "moe", "shared", "add", "tp", "bridge", "attention"]
                                * 42) + ["bridge", "moe", "shared", "add", "tp", "post"]
    check(order == expected, "unsupported reader order")
    check("".join(sides) == "AB"*40 + "ACACA", "decode side changes")
    check(all(r == [0, 1, 2, 3] + {"A": [4], "B": [], "C": [5]}[k]
              for k, r in zip(sides, readers)), "slot drift")
    check(returned and returned[1:3] == [(81, 5), (83, 5)], "missing auxiliary exports")
    return dict(sides="".join(sides), order=order, aux_indices=[81, 83])


def extract(root, namespace="mk_p0_3"):
    ranks = {}
    common = None
    for p in sorted(Path(root).rglob("backbone/computation_graph.py")):
        m = re.fullmatch(r"rank_(\d+)_0", p.parents[1].name)
        if not m:
            continue
        src = p.read_bytes()
        if src.count(f"torch.ops.{namespace}.mhc_bridge(".encode()) < 4:
            continue  # separate three-call draft graph
        topology = parse(src, namespace)
        check(common is None or common == topology, "rank mismatch")
        common = topology
        check(m[1] not in ranks, "duplicate rank")
        ranks[m[1]] = hashlib.sha256(src).hexdigest()
    check(set(ranks) == set("01234567"), "incomplete export")
    return dict(namespace=namespace, backbone_sha256=ranks, topology=common)


if __name__ == "__main__":
    import sys
    print(json.dumps(extract(*sys.argv[1:]), indent=2))
