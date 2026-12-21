"""Static prices on two RKF CPU traces. See tensor-trace.zh.md for the contract."""
from collections import Counter
from dataclasses import dataclass, field
from importlib import import_module
import operator
import os
from pathlib import Path
from random import Random
import sys


CASES = ("tala", "retrieval")


def _union(ancestors, mask):
    selected = 0
    for i, bits in enumerate(ancestors):
        if mask & (1 << i):
            selected |= bits
    return selected


@dataclass(frozen=True)
class TensorTrace:
    labels: tuple[str, ...]
    calls: int  # All call_function nodes, even unused ones.
    checked_masks: int
    _ancestors: tuple[int, ...] = field(repr=False)
    _histogram: tuple[tuple[int, int], ...] = field(repr=False)

    @property
    def n(self):
        return len(self.labels)

    def quote(self, mask: int) -> int:
        """Unit cost per distinct call in the fixed slice for the requested ports."""
        if type(mask) is not int or not 0 <= mask < 1 << self.n:
            raise ValueError("expected an unsigned mask over the output ports")
        return _union(self._ancestors, mask).bit_count()

    def truth(self) -> dict[int, int]:
        """Audit only. Reached output mask -> number of calls, via FX users."""
        return dict(self._histogram)

    def additional(self, retained: int, request: int) -> int:
        """Calls in the new slice absent from a fully materialized earlier slice."""
        for mask in (retained, request):
            if type(mask) is not int or not 0 <= mask < 1 << self.n:
                raise ValueError("expected two output masks")
        return (_union(self._ancestors, request) & ~_union(self._ancestors, retained)).bit_count()


def _ancestors(port, bit):
    """Walk operands from one output. Do not read users or the histogram."""
    stack, seen, result = [port], set(), 0
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            result |= bit.get(node, 0)
            stack.extend(node.all_input_nodes)
    return result


def _truth(nodes, ports):
    """Independently propagate port labels backwards via outgoing edges."""
    masks = {}
    for i, port in enumerate(ports):
        masks[port] = masks.get(port, 0) | (1 << i)
    counts = Counter()
    for node in reversed(nodes):
        readers = masks.get(node, 0)
        for user in node.users:
            readers |= masks[user]
        masks[node] = readers
        if readers and node.op == "call_function":
            counts[readers] += 1
    return tuple(sorted(counts.items()))


def _compare(torch, actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)


def _audit(torch, graph_module, args, labels, expected):
    """Run the full exported function, then execute exactly each quoted slice."""
    graph_module.graph.lint()
    nodes = tuple(graph_module.graph.nodes)
    ports = nodes[-1].args[0]
    if len(ports) != len(labels) or not all(isinstance(p, torch.fx.Node) for p in ports):
        raise ValueError("expected a flat tuple of tensor ports")
    for node in nodes:
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        schema = getattr(node.target, "_schema", None)
        aten = schema is not None and schema.name.startswith("aten::") and not schema.is_mutable
        if node.op != "call_function" or node.is_impure() or not (aten or node.target is operator.getitem):
            raise ValueError(f"unsupported operation: {node.format_node()}")
    if not all(torch.isfinite(t).all() for t in expected):
        raise ValueError("non-finite reference output")
    _compare(torch, graph_module(*args), expected)
    calls = tuple(node for node in nodes if node.op == "call_function")
    bit = {node: 1 << i for i, node in enumerate(calls)}
    ancestors = tuple(_ancestors(p, bit) for p in ports)

    class CountCalls(torch.fx.Interpreter):
        def call_function(self, target, args, kwargs):
            self.count += 1
            return super().call_function(target, args, kwargs)

    runner = CountCalls(graph_module)
    total = 1 << len(labels)
    for mask in range(total):
        chosen = _union(ancestors, mask)
        # FX skips nodes pre-populated in initial_env. Never reuse a real tensor.
        skip = {node: None for node in calls if not chosen & bit[node]}
        runner.count = 0
        got = runner.run(*args, initial_env=skip)
        if runner.count != chosen.bit_count():
            raise AssertionError(f"wrong executed call count for mask {mask}")
        for i, ref in enumerate(expected):
            if mask & (1 << i):
                _compare(torch, got[i], ref)
    return TensorTrace(labels, len(calls), total, ancestors, _truth(nodes, ports))


def _tala(torch, lab):
    from torch.fx.experimental.proxy_tensor import make_fx

    # CPU configuration from outputs/KernelFinder/test_looped_gemma_tala.py.
    cfg = lab.LoopedGemmaConfig(
        vocab_size=32, hidden_size=64, intermediate_size=128,
        num_heads=4, num_kv_heads=2, head_dim=16, num_global_kv_heads=1,
        global_head_dim=32, sliding_window=8, loop_steps=2,
        tala_base_dim=12, tala_stage_dim=4, tala_global_base_dim=24, tala_global_stage_dim=8,
    )
    torch.random.default_generator.manual_seed(71)
    model = lab.LoopedGemmaTALA(cfg).eval()
    x, _ = lab.make_multihop_batch(2, 6, 3, 32, Random(42), "cpu")
    original = model(x)
    ports = []

    def observe(module, args, output):
        if module is model.tala_base:
            k, v = output["full"]
            if k is not v:
                raise ValueError("expected tied full-attention K/V")
            ports.extend((*output["swa"], k))
        else:
            ports.append(output)

    def observed(z):
        ports.clear()
        logits = model(z)
        return (*ports, logits)

    modules = (model.tala_base, model.layers[0].attn, model.layers[-1].mlp)
    handles = [m.register_forward_hook(observe) for m in modules]
    try:
        expected = observed(x)
        _compare(torch, expected[-1], original)
        gm = make_fx(observed)(x)
    finally:
        for handle in handles:
            handle.remove()
    labels = ("swa.k", "swa.v", "full.kv", "loop0.attn0", "loop0.mlp5",
              "loop1.attn0", "loop1.mlp5", "logits")
    return _audit(torch, gm, (x,), labels, expected)


def _retrieval(torch, lab):
    rows, sizes = (4, 3, 2), (2, 5)
    ep = lab.export_readers(rows, sizes, shared_sort=True, features=4)
    matrix = [(1, 0, 3, 1), (0, 1, 2, 2), (2, 1, 0, 2), (1, 1, 2, 0),
              (3, 1, 0, 0), (1, 0, 0, 1), (0, 3, 1, 0), (3, 0, 4, 2), (1, 0, 2, 1)]
    query = [2, -1, 0, 1]
    table = [0x80, 0xF3, 0xB7, 0x41, 0x29, 0xF8, 0x55, 0xA1, 0x04]
    shards = torch.tensor(matrix, dtype=torch.float32).split(rows)
    args = (*shards, torch.tensor(table, dtype=torch.int32), torch.tensor(query, dtype=torch.float32))

    # Independent integer dot products, stable ranking and signed int4 decoding.
    scores = [sum(a*b for a, b in zip(row, query, strict=True)) for row in matrix]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    expected = []
    for k in sizes:
        ids = order[:k]
        expected.append(torch.tensor(ids, dtype=torch.int64))
        expected.append(torch.tensor([scores[i] for i in ids], dtype=torch.float32))
        for shift in (0, 4):
            values = [((table[i] >> shift) + 8) % 16 - 8 for i in ids]
            expected.append(torch.tensor(values, dtype=torch.int32))
    labels = tuple(f"top{k}.{name}" for k in sizes for name in ("ids", "scores", "lo", "hi"))
    return _audit(torch, ep.graph_module, args, labels, tuple(expected))


def build_trace(case: str, root=None) -> TensorTrace:
    """Build one CPU fixture in a local RKF checkout, checking every output subset."""
    if case not in CASES:
        raise ValueError(f"expected one of {CASES}")
    import torch

    if root is None:
        root = os.environ.get("RKF_ROOT", Path(__file__).resolve().parents[3])
        if not (Path(root) / "outputs/KernelFinder").is_dir():
            root = Path.cwd()
    package = Path(root).resolve() / "outputs/KernelFinder"
    name = "looped_gemma_tala" if case == "tala" else "prefix_graph"
    sys.path.insert(0, str(package))
    try:
        lab = import_module(f"instruction_lab.{name}")
    finally:
        sys.path.pop(0)
    if Path(lab.__file__).resolve() != package / "instruction_lab" / f"{name}.py":
        raise ImportError(f"expected RKF sources under {package}")
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        return (_tala if case == "tala" else _retrieval)(torch, lab)


if __name__ == "__main__":
    import torch

    print("torch", torch.__version__, "cpu")
    for case in CASES:
        trace = build_trace(case)
        print(case, trace)
        print("reachable", trace.quote((1 << trace.n) - 1), "signatures", trace.truth())
