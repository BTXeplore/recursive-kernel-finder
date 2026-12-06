"""Budgeted search on an unrolled, source-pinned decoder. Times use an explicit simulation."""

import ast
import hashlib
import itertools
import time
import tracemalloc
from dataclasses import dataclass

from .foundry_layout import DECODER_SHA, source_bytes
from .layout_search import receive_bytes


@dataclass(frozen=True)
class Node:
    kind: str
    reads: tuple
    writes: tuple
    widths: tuple
    movable: bool


WIDTHS = {
    "hc_pre": (10240, 16, 64, 16),
    "hc_post": (40960,),
    "input_layernorm": (10240,),
    "self_attn": (10240,),
    "rms_norm_cast": (10240, 20480),
    "mlp": (10240,),
}


def decoder(path, layers):
    """No-SP path over consecutive non-Engram layers; retain both layer returns."""
    data = source_bytes(path)
    if hashlib.sha256(data).hexdigest() != DECODER_SHA or not 1 <= layers <= 4:
        raise ValueError("unrecognized model or unsupported unroll")
    module = ast.parse(data)
    cls = next(
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41DecoderLayer"
    )
    function = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    calls = [
        n
        for n in ast.walk(module)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "layer"
        and ast.unparse(n.targets[0]) == "(hidden_states, pre_mix)"
    ]
    if not any(
        [ast.unparse(x) for x in n.value.args[:3]]
        == ["positions", "hidden_states", "pre_mix"]
        for n in calls
    ):
        raise ValueError("inter-layer ABI changed")
    ops, hidden, mix, serial = [], 0, 1, 2
    for _ in range(layers):
        env = {"hidden_states": hidden, "pre_mix": mix}
        for stmt in function.body:
            if (
                isinstance(stmt, ast.If)
                and ast.unparse(stmt.test) == "use_sequence_parallel"
            ):
                continue
            if isinstance(stmt, ast.Return):
                hidden, mix = [env[x.id] for x in stmt.value.elts]
                break
            if not isinstance(stmt, ast.Assign):
                raise TypeError("unmodeled effect")
            (target,) = stmt.targets
            if isinstance(stmt.value, ast.Name):
                env[target.id] = env[stmt.value.id]
                continue
            call = stmt.value
            method = ast.unparse(call.func)
            if method == "getattr" and ast.unparse(target) == "use_sequence_parallel":
                continue
            kind = method.removeprefix("self.")
            widths = WIDTHS[kind]
            reads = tuple(
                dict.fromkeys(
                    env[n.id]
                    for x in [*call.args, *(kw.value for kw in call.keywords)]
                    for n in ast.walk(x)
                    if isinstance(n, ast.Name) and n.id in env
                )
            )
            outs = tuple(range(serial, serial + len(widths)))
            serial += len(outs)
            names = target.elts if isinstance(target, ast.Tuple) else [target]
            env.update((n.id, i) for n, i in zip(names, outs, strict=True))
            ops.append(Node(kind, reads, outs, widths, kind in ("hc_pre", "hc_post")))
    return (*ops, Node("return", (hidden, mix), (), (), False))


@dataclass(frozen=True)
class Machine:
    rows: int
    ranks: int
    bytes_per_tick: int
    startup_ticks: int
    local_percent: int

    def duration(self, kind, local):
        # Named scenarios, not calibrated 910B1 times. Fixed work is explicit.
        units = {
            "hc_pre": 54,
            "hc_post": 22,
            "input_layernorm": 8,
            "self_attn": 95,
            "rms_norm_cast": 10,
            "mlp": 136,
            "return": 0,
        }[kind]
        if not units:
            return 0
        full = units * self.rows
        return 17 + ((full * self.local_percent + 99) // 100 if local else full)

    def crossing(self, width):
        amount = receive_bytes(self.rows, self.ranks, width)
        return (
            self.startup_ticks
            + (amount + self.bytes_per_tick - 1) // self.bytes_per_tick
            if amount
            else 0
        )


class Model:
    def __init__(self, ops, machine):
        self.ops = ops
        self.durations = [
            (machine.duration(n.kind, False), machine.duration(n.kind, True))
            for n in ops
        ]
        self.cross = {
            p: machine.crossing(w) for n in ops for p, w in zip(n.writes, n.widths)
        }
        self.last = {p: i for i, n in enumerate(ops) for p in n.reads}
        self.fixed = {p: i for i, n in enumerate(ops) if not n.movable for p in n.reads}
        self.minimum = [
            min(t) if n.movable else t[0] for n, t in zip(ops, self.durations)
        ]
        self.suffix = [sum(self.minimum[i:]) for i in range(len(ops) + 1)]

    def step(self, i, state, owned):
        cpu, link, previous = state
        ports = dict(previous)
        op = self.ops[i]
        for p in op.reads:
            produced, replicated = ports[p]
            if not owned and replicated is None:
                link = max(link, produced) + self.cross[p]
                replicated = link
                ports[p] = produced, replicated
            cpu = max(cpu, produced if owned else replicated)
        cpu += self.durations[i][owned]
        for p in op.writes:
            ports[p] = cpu, None if owned else cpu
        return cpu, link, {p: x for p, x in ports.items() if self.last.get(p, -1) > i}

    def complete(self, bits):
        state = initial()
        choices = iter(bits)
        for i, n in enumerate(self.ops):
            state = self.step(i, state, next(choices) if n.movable else False)
        return state[0]


def initial():
    return 0, 0, {0: (0, 0), 1: (0, 0)}


def oracle(ops, machine, check=None):
    """Independent transcript scheduler retaining every emitted port. Full enumeration."""
    nbits = sum(n.movable for n in ops)
    best, witness = None, None
    for trial, bits in enumerate(itertools.product((False, True), repeat=nbits)):
        if check and trial % 64 == 0:
            check()
        cpu = link = 0
        native = {0: 0, 1: 0}
        full = {0: 0, 1: 0}
        width = {}
        bit = iter(bits)
        for n in ops:
            local = n.movable and next(bit)
            waits = [cpu]
            for p in n.reads:
                if not local and p not in full:
                    chunks = (machine.rows + machine.ranks - 1) // machine.ranks
                    payload = chunks * (machine.ranks - 1) * width[p]
                    transfer = (
                        machine.startup_ticks
                        + (payload + machine.bytes_per_tick - 1)
                        // machine.bytes_per_tick
                        if payload
                        else 0
                    )
                    link = max(link, native[p]) + transfer
                    full[p] = link
                waits.append(native[p] if local else full[p])
            cpu = max(waits) + machine.duration(n.kind, local)
            for p, w in zip(n.writes, n.widths):
                width[p] = w
                native[p] = cpu
                if not local:
                    full[p] = cpu
        if best is None or cpu < best:
            best, witness = cpu, bits
    return best, witness


# A no-match arm executes the same ordinary search and records zero rule firings.
ARMS = {
    "plain": (),
    "tensor_spectrum": (),
    "grh_bracket": ("bracket",),
    "gram": (),
    "treewidth": ("separator",),
    "egraph": (),
    "maxplus": ("path",),
    "information": (),
    "fixed_wire": ("wire",),
    "separator_path": ("separator", "path"),
    "joint": ("bracket", "separator", "path", "wire", "coupled"),
}


def lower(model, i, state, flags):
    cpu, link, ports = state
    if i == len(model.ops):
        return cpu
    floor = cpu
    if "bracket" in flags:
        floor = max(floor, cpu + model.suffix[i])
    owed = {
        p
        for p, (_, full) in ports.items()
        if full is None and model.fixed.get(p, -1) >= i
    }
    if "wire" in flags and owed:
        floor = max(floor, link + sum(model.cross[p] for p in owed))
    if "path" in flags:
        times = {p: v[0] for p, v in ports.items()}
        for j in range(i, len(model.ops)):
            n = model.ops[j]
            waits = [cpu, *(times[p] for p in n.reads)]
            if not n.movable:
                fixed_ports = [p for p in n.reads if p in ports]
                for p in fixed_ports:
                    production, full = ports[p]
                    waits.append(
                        full
                        if full is not None
                        else max(link, production) + model.cross[p]
                    )
                if "coupled" in flags:
                    # All these outstanding gathers must finish on the one link
                    # before this same fixed consumer can start.
                    incoming = [p for p in fixed_ports if p in owed]
                    if incoming:
                        waits.append(link + sum(model.cross[p] for p in incoming))
            finish = max(waits) + model.minimum[j]
            for p in n.writes:
                times[p] = finish
        floor = max(floor, finish)
    return floor


def bounded(model, arm, budget, local_first, measure_memory=False, time_budget_ns=None):
    flags = ARMS[arm]
    if budget < 1:
        raise ValueError("empty search budget")
    if measure_memory:
        tracemalloc.start()
    start = time.perf_counter_ns()
    nbits = sum(n.movable for n in model.ops)
    best_bits = (False,) * nbits
    best = baseline = model.complete(best_bits)
    stack = [(0, initial(), ())]
    seen = {}
    popped = leaves = by_bound = dominated = proven = 0
    while stack and popped < budget:
        if (
            time_budget_ns is not None
            and time.perf_counter_ns() - start >= time_budget_ns
        ):
            break
        i, state, bits = stack.pop()
        popped += 1
        while i < len(model.ops) and not model.ops[i].movable:
            state = model.step(i, state, False)
            i += 1
        if i == len(model.ops):
            leaves += 1
            if state[0] < best:
                best, best_bits = state[0], bits
            continue
        if (
            any(x in flags for x in ("bracket", "path", "wire"))
            and lower(model, i, state, flags) >= best
        ):
            by_bound += 1
            proven += 1 << (nbits - len(bits))
            continue
        if "separator" in flags:
            cpu, link, ports = state
            ordered = sorted(ports)
            key = i, tuple((p, ports[p][1] is None) for p in ordered)
            vector = (
                cpu,
                link,
                *(v for p in ordered for v in ports[p] if v is not None),
            )
            prior = seen.setdefault(key, [])
            if any(all(a <= b for a, b in zip(s, vector)) for s in prior):
                dominated += 1
                proven += 1 << (nbits - len(bits))
                continue
            seen[key] = [
                s for s in prior if not all(a <= b for a, b in zip(vector, s))
            ] + [vector]
        for local in (not local_first, local_first):
            stack.append((i + 1, model.step(i, state, local), (*bits, local)))
    pending = sum(1 << (nbits - len(bits)) for _, _, bits in stack)
    if leaves + proven + pending != 1 << nbits:
        raise ValueError("lost or double-counted subtrees")
    dual = min([best, *(lower(model, i, s, flags) for i, s, _ in stack)])
    elapsed = time.perf_counter_ns() - start
    peak = None
    if measure_memory:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return {
        "arm": arm,
        "budget": budget,
        "states": popped,
        "completed_leaves": leaves,
        "assignments": 1 << nbits,
        "baseline": baseline,
        "best": best,
        "witness": best_bits,
        "lower": dual,
        "certified_gap": best - dual,
        "search_wall_ns": elapsed,
        "python_peak_bytes": peak,
        "frontier": len(stack),
        "bounded": by_bound,
        "dominated": dominated,
        "rule_applicable": bool(flags),
        "proven_assignments": proven,
        "pending_assignments": pending,
        "time_budget_ns": time_budget_ns,
    }
