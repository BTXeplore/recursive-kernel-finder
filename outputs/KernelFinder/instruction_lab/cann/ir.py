"""Pure multi-output SSA. Types describe stored values, including rounding boundaries."""
from dataclasses import dataclass, field
from math import isfinite, prod

WIDTH = {"f16": 2, "bf16": 2, "f32": 4, "i8": 1}
FLOATS = {"f16", "bf16", "f32"}


@dataclass(frozen=True)
class Tensor:
    shape: tuple
    dtype: str
    layout: str = "ND"

    def __post_init__(self):
        if self.dtype not in WIDTH or self.layout != "ND":
            raise ValueError("unsupported dtype or layout")
        if any(type(d) is not int or d <= 0 for d in self.shape):
            raise ValueError("this materialization profile requires positive static extents")

    @property
    def nbytes(self):
        return prod(self.shape) * WIDTH[self.dtype]


def infer(op, args, attrs):
    if not args:
        raise ValueError("missing operands")
    a = args[0]
    if op != "view" and a.dtype not in FLOATS:
        raise ValueError("floating input required")
    if op in ("add", "mul", "bias_add", "sum_n"):
        if len(args) < 2 or (op != "sum_n" and len(args) != 2) or any(t.dtype != a.dtype for t in args):
            raise ValueError("elementwise signature")
        if attrs:
            raise ValueError("unsupported elementwise attribute")
        if op == "sum_n" and any(t.shape != a.shape for t in args):
            raise ValueError("variadic sum shapes must agree")
        if op == "bias_add" and (not a.shape or args[1].shape != a.shape[-1:]):
            raise ValueError("bias axis")
        from itertools import zip_longest
        out = []
        for dims in zip_longest(*(reversed(t.shape) for t in args), fillvalue=1):
            nonunit = set(dims) - {1}
            if len(nonunit) > 1:
                raise ValueError("incompatible broadcast")
            out.append(max(dims))
        return (Tensor(tuple(reversed(out)), a.dtype),)
    if op == "view" and len(args) == 1 and set(attrs) == {"shape"}:
        t = Tensor(tuple(attrs["shape"]), a.dtype)
        if t.nbytes != a.nbytes:
            raise ValueError("view changes element count")
        return (t,)
    if op == "cast" and len(args) == 1 and set(attrs) == {"dtype"} and attrs["dtype"] in FLOATS:
        return (Tensor(a.shape, attrs["dtype"]),)
    if op == "matmul" and not attrs and len(args) == 2:
        b = args[1]
        if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0] or a.dtype != b.dtype:
            raise ValueError("matrix product signature")
        return (Tensor((a.shape[0], b.shape[1]), a.dtype),)
    if op in ("rms_add", "layer_norm"):
        if set(attrs) != {"epsilon"} or not isfinite(attrs["epsilon"]) or attrs["epsilon"] <= 0 or not a.shape:
            raise ValueError("invalid normalization attributes")
        if len(args) != 3:
            raise ValueError("normalization arity")
        feature = Tensor(a.shape[-1:], a.dtype)
        expected = (a, a, feature) if op == "rms_add" else (a, feature, feature)
        if tuple(args) != expected:
            raise ValueError("normalization operand descriptors")
        stat = Tensor((*a.shape[:-1], 1), "f32")
        return (a, stat, a) if op == "rms_add" else (a, stat, stat)
    if op == "quant_rows" and not attrs and a.shape and len(args) in (1, 2):
        if len(args) == 2 and args[1] != Tensor(a.shape[-1:], a.dtype):
            raise ValueError("smooth scale descriptor")
        return (Tensor(a.shape, "i8"), Tensor(a.shape[:-1], "f32"))
    raise ValueError(f"unsupported ordered primitive or attributes: {op}")


@dataclass(frozen=True)
class Node:
    name: str
    op: str
    inputs: tuple
    outputs: tuple
    attrs: dict = field(default_factory=dict)

    def ports(self):
        return tuple(f"{self.name}.{i}" for i in range(len(self.outputs)))


class Graph:
    def __init__(self, inputs):
        if any("." in name or not name for name in inputs):
            raise ValueError("invalid external name")
        self.inputs = dict(inputs)
        self.values = dict(inputs)
        self.nodes = []
        self.outputs = ()

    def emit(self, name, op, *inputs, **attrs):
        if not name or "." in name or name in self.inputs or any(n.name == name for n in self.nodes):
            raise ValueError("duplicate or invalid SSA name")
        if any(ref not in self.values for ref in inputs):
            raise ValueError("missing or forward operand")
        outputs = infer(op, [self.values[k] for k in inputs], attrs)
        n = Node(name, op, inputs, outputs, attrs)
        self.nodes.append(n)
        self.values.update(zip(n.ports(), outputs))
        return n.ports()

    def observe(self, *refs):
        if not refs or any(ref not in self.values for ref in refs):
            raise ValueError("missing observable port")
        self.outputs = refs
        return self

    def record(self):
        def desc(t):
            return {"shape": t.shape, "dtype": t.dtype, "layout": t.layout}
        return {"inputs": {k: desc(t) for k, t in self.inputs.items()}, "outputs": self.outputs,
                "nodes": [{"id": n.name, "op": n.op, "inputs": n.inputs, "attrs": n.attrs,
                           "outputs": [desc(t) for t in n.outputs]} for n in self.nodes]}

    @classmethod
    def from_record(cls, record):
        if set(record) != {"inputs", "nodes", "outputs"}:
            raise ValueError("unsupported graph fields; pure data edges only")
        def tensor(d):
            if set(d) != {"shape", "dtype", "layout"}:
                raise ValueError("unsupported storage or alias descriptors")
            return Tensor(tuple(d["shape"]), d["dtype"], d["layout"])
        g = cls({k: tensor(t) for k, t in record["inputs"].items()})
        for n in record["nodes"]:
            if set(n) != {"id", "op", "inputs", "outputs", "attrs"}:
                raise ValueError("unsupported effect, control or node metadata")
            ports = g.emit(n["id"], n["op"], *n["inputs"], **n["attrs"])
            if tuple(g.values[p] for p in ports) != tuple(tensor(t) for t in n["outputs"]):
                raise ValueError("declared result descriptor disagrees with primitive")
        return g.observe(*record["outputs"])
