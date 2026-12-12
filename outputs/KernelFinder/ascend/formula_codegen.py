"""Ascend C reference lowering for the entire dense named-axis FP32 formula language."""
import ast
import json
from hashlib import sha256
from pathlib import Path

from .dag import choose

PRELUDE = """#include "kernel_operator.h"
#include "acl/acl.h"
using namespace AscendC;

template<HardEvent E>
__aicore__ inline void rkf_fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

__aicore__ inline float rkf_math(LocalTensor<float> temp, float x, int kind) {
    const bool neg = x < 0.0f;
    if (kind == 2) x = -2.0f * (neg ? -x : x);
    Duplicate(temp, x, 8);
    PipeBarrier<PIPE_V>();
    if (kind == 0) {
        Sqrt(temp, temp, 8);
    } else {
        Exp(temp, temp, 8);
    }
    rkf_fence<HardEvent::V_S>();
    float y = temp.GetValue(0);
    rkf_fence<HardEvent::S_V>();
    if (kind == 0) return 1.0f / y;
    if (kind == 1) return y;
    float h = (1.0f - y) / (1.0f + y);
    return neg ? -h : h;
}
"""


def literal(x):
    if not -3.4028234663852886e38 <= x <= 3.4028234663852886e38:
        raise ValueError("constant overflows FP32")
    return repr(float(x)) + "f"


class Emitter:
    def __init__(self, recipe, ir, plan):
        self.expr = {name: ast.parse(text, mode="eval").body for name, text in recipe["equations"]}
        self.axes = plan["axes"]
        self.dims = ir["axis_sizes"]
        self.size = plan["elements"]
        self.indices = {k: i for i, k in enumerate(self.axes)}
        self.inputs = list(recipe["inputs"])
        self.slots = [(x, "input") for x in self.inputs]
        self.slots.extend((x, "output") for x in recipe["outputs"])
        for s in plan["stages"]:
            self.slots.extend((x, "workspace") for x in s["writes"] if x not in recipe["outputs"])
        self.uid = 0

    def new(self):
        self.uid += 1
        return f"v{self.uid}"

    def value(self, name, coords):
        indices = [coords[a] for a in self.axes[name]]
        if name in self.internal:
            return f"eval{self.indices[name]}({', '.join(indices)})"
        idx = "0ULL"
        for key, i in zip(self.axes[name], indices, strict=True):
            idx = f"({idx} * {self.dims[key]}ULL + {i})"
        return f"in{self.indices[name]}.GetValue({idx})"

    def lower(self, node, coords, lines, indent="        "):
        def get(n):
            return self.lower(n, coords, lines, indent)
        if isinstance(node, ast.Name):
            return self.value(node.id, coords)
        if isinstance(node, ast.Constant):
            return literal(node.value)
        if isinstance(node, ast.UnaryOp):
            return ("-" if isinstance(node.op, ast.USub) else "+") + "(" + get(node.operand) + ")"
        if isinstance(node, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(node.op)]
            return f"({get(node.left)} {op} {get(node.right)})"
        op = node.func.id
        if op in ("sum", "mean"):
            axis = node.args[1].value
            acc, i = self.new(), self.new()
            d = self.dims[axis]
            lines.append(indent + f"float {acc} = 0.0f;")
            lines.append(indent + f"for (uint64_t {i}=0; {i}<{d}ULL; ++{i}) {{")
            term = self.lower(node.args[0], {**coords, axis: i}, lines, indent+"    ")
            lines.extend([indent + f"    {acc} += {term};", indent + "}"])
            return acc if op == "sum" else f"({acc} / {literal(d)})"
        kind = {"rsqrt": 0, "exp": 1, "tanh": 2}[op]
        v = self.new()
        lines.append(indent + f"float {v} = rkf_math(temp, {get(node.args[0])}, {kind});")
        return v

    def stage(self, n, stage):
        self.internal = set(stage["nodes"])
        lines = [f"class Program{n} {{", "public:", "    LocalTensor<float> temp;"]
        ports = []
        bind = []
        for kind, names in [("in", stage["reads"]), ("out", stage["writes"])]:
            for x in names:
                if kind == "in" and x in self.inputs:
                    slot = self.slots.index((x, "input"))
                else:
                    slot = next(j for j, (name, role) in enumerate(self.slots)
                                if name == x and role != "input")
                var = kind + str(self.indices[x])
                lines.append(f"    GlobalTensor<float> {var};")
                bind.append(f"    p.{var}.SetGlobalBuffer((__gm__ float *)a{slot}, {self.size[x]}ULL);")
                ports.append(slot)
        for x in stage["nodes"]:
            coords = {a: self.new() for a in self.axes[x]}
            args = ", ".join("uint64_t " + i for i in coords.values())
            tag = self.indices[x]
            # One-entry memo per definition, scoped to a single kernel invocation and lane.
            # A row reduction used in a broadcast need not run again for every scalar.
            lines.extend([f"    uint64_t prev{tag} = ~0ULL;", f"    float cached{tag} = 0.0f;",
                          f"    __aicore__ inline float eval{tag}({args}) {{"])
            idx = "0ULL"
            for key, var in coords.items():
                idx = f"({idx} * {self.dims[key]}ULL + {var})"
            lines.append(f"        if (prev{tag} == {idx}) return cached{tag};")
            term = self.lower(self.expr[x], coords, lines)
            lines.extend([f"        prev{tag} = {idx};", f"        cached{tag} = {term};",
                          f"        return cached{tag};", "    }"])
        lines.extend(["    __aicore__ inline void run(LocalTensor<float> tile) {"])
        blocks = 1
        for x in stage["writes"]:
            count = self.size[x]
            blocks = max(blocks, min(48, (count+7)//8))
            coords = {}
            stride = 1
            for a in reversed(self.axes[x]):
                coords[a] = f"((pos / {stride}ULL) % {self.dims[a]}ULL)"
                stride *= self.dims[a]
            lines.append(f"""        for (uint64_t offset = GetBlockIdx()*8ULL; offset < {count}ULL; offset += GetBlockNum()*8ULL) {{
            uint32_t len = {count}ULL-offset < 8 ? {count}ULL-offset : 8;
            for (uint32_t j=0; j<len; ++j) {{
                uint64_t pos = offset + j;
                tile.SetValue(j, {self.value(x, coords)});
            }}
            rkf_fence<HardEvent::S_MTE3>();
            DataCopyExtParams cp{{1, len*4, 0, 0, 0}};
            DataCopyPad(out{self.indices[x]}[offset], tile, cp);
            rkf_fence<HardEvent::MTE3_S>();
        }}""")
        args = ", ".join("GM_ADDR a" + str(i) for i in ports)
        lines.extend(["    }", "};", f'extern "C" __global__ __aicore__ void stage{n}({args}) {{',
                      "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);",
                      "    TPipe pipe;", "    TBuf<QuePosition::VECCALC> ub;",
                      "    pipe.InitBuffer(ub, 64);", f"    Program{n} p;",
                      "    auto buf = ub.Get<float>();", "    p.temp = buf[8];",
                      *bind, "    p.run(buf);", "}"])
        argv = ", ".join(f"(uint8_t*)slots[{i}]" for i in ports)
        return "\n".join(lines), f"    stage{n}<<<{blocks}, nullptr, stream>>>({argv});"


def generate(recipe, **options):
    recipe, ir, plan = choose(recipe, **options)
    if any(x > (2**63-1)//4 for x in plan["elements"].values()):
        raise ValueError("tensor storage size overflows int64")
    emitter = Emitter(recipe, ir, plan)
    bodies, calls = zip(*(emitter.stage(i, s) for i, s in enumerate(plan["stages"])))
    src = "\n".join([PRELUDE, *bodies,
                     'extern "C" void rkf_run(void **slots, aclrtStream stream) {', *calls, "}", ""])
    meta = {**plan, "recipe": recipe, "dtype": "float32", "dims": ir["axis_sizes"],
            "source_sha256": sha256(src.encode()).hexdigest(),
            "slots": [{"name": x, "role": kind, "shape": [ir["axis_sizes"][a] for a in plan["axes"][x]]}
                      for x, kind in emitter.slots]}
    return src, meta


def write(recipe, output, **options):
    src, meta = generate(recipe, **options)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "program.asc").write_bytes(src.encode())
    (output / "plan.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return meta
