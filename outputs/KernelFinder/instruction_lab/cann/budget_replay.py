"""Independent byte accounting and CPU data replay for the MultiAdd schedule witnesses."""

import struct
from itertools import product
from math import prod

import numpy as np

from .ir import WIDTH
from .oracle import all_regions


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stripes(g, port):
    t = g.values[port]
    producer, _, slot = port.partition(".")
    scale = slot == "1" and any(n.name == producer and n.op == "quant_rows" for n in g.nodes)
    groups = prod(t.shape) if scale else prod(t.shape[:-1])
    width = t.nbytes // groups
    return groups, width, (width + 31) & ~31


class Ledger:
    def __init__(self, g, admitted):
        self.g = g
        self.cuts = all_regions(g)
        self.admitted = {x["id"]: x for x in admitted if x["status"] == "admitted"}
        self.stripes = {p: stripes(g, p) for p in g.values}
        self.sources = {p: (i, j) for i, n in enumerate(g.nodes, 1) for j, p in enumerate(n.ports())}
        self.sources.update({p: (0, j) for j, p in enumerate(g.inputs)})

    def interfaces(self, state, stage, persistent):
        """Independent Cartesian choice of boundary placements, including every legal eviction."""
        g = self.g
        _, before = state
        ids = tuple(range(stage.start, stage.stop))
        reads, writes, _ = self.cuts[ids]
        future_reads = {p for n in g.nodes[stage.stop :] for p in n.inputs}
        fresh = sorted(writes & future_reads) if persistent else []
        possible = set()
        for mask in product((False, True), repeat=len(before) + len(fresh)):
            keep = tuple(x for x, on in zip(before, mask) if on)
            if any(p in reads and l != stage.layout for p, l in keep):
                continue
            dest = [(p, l) for p, l in keep if p in future_reads]
            dest.extend((p, stage.layout) for p, on in zip(fresh, mask[len(before) :]) if on)
            possible.add((keep, tuple(sorted(dest))))
        return possible

    def check(self, state, step):
        g = self.g
        pos, before = state
        start, stop = step["nodes"]
        require(start == pos and start < stop <= len(g.nodes), "cut order")
        ids = tuple(range(start, stop))
        reads, writes, _ = self.cuts[ids]
        live = {p for node in g.nodes[stop:] for p in node.inputs}
        keep, after = dict(step["keep_at_entry"]), dict(step["resident_at_exit"])
        require(
            len(keep) == len(step["keep_at_entry"]) and len(after) == len(step["resident_at_exit"]),
            "duplicate port",
        )
        incoming = dict(before)
        layout = step["layout"]
        require(
            layout in ("dense", "rows32") and all(incoming.get(p) == l for p, l in keep.items()),
            "entry layout",
        )
        require(all(keep[p] == layout for p in reads & keep.keys()), "direct read layout")
        require(
            set(after) <= live and all(p in writes or keep.get(p) == l for p, l in after.items()),
            "fabricated copy",
        )
        require(all(after.get(p) == l for p, l in keep.items() if p in live), "lost carried copy")
        require(all(after[p] == layout for p in after.keys() & writes), "output layout")
        name = step["implementation"]
        source = name in ("source/ordered", "source/ordered-rows")
        require((name == "source/ordered-rows") == (layout == "rows32"), "wrong physical program")
        if not source:
            require(
                name in self.admitted and tuple(self.admitted[name]["nodes"]) == ids, "unadmitted program"
            )

        # List the actual allocations and external transactions independently of the scheduler's formula.
        def allocation(p, l, full):
            rows, _, pitch = self.stripes[p]
            return g.values[p].nbytes if l == "dense" else pitch * (rows if full else 1)

        allocations = [allocation(p, l, True) for p, l in keep.items()]
        allocations.extend(allocation(p, layout, False) for p in reads - keep.keys())
        if source:
            allocations.extend(
                allocation(p, layout, p in after) for n in g.nodes[start:stop] for p in n.ports()
            )
        else:
            patch = self.admitted[name]["program"]
            allocations.extend(
                prod(t["shape"]) * WIDTH[t["dtype"]] for op in patch["body"] for t in op["outputs"]
            )
        evictions = incoming.keys() - keep.keys() - set(g.outputs)
        imports = reads - keep.keys()
        exports = (writes - after.keys()) | (writes & set(g.outputs))
        traffic = sum(g.values[p].nbytes for io in (evictions, imports, exports) for p in io)
        require((traffic, sum(allocations)) == (step["traffic_bytes"], step["peak_bytes"]), "byte ledger")
        return (stop, tuple(sorted(after.items())))

    def path(self, result, cap):
        state = (0, ())
        steps = result["stages"]
        for step in steps:
            state = self.check(state, step)
        require(state == (len(self.g.nodes), ()), "incomplete schedule")
        peak = max((s["peak_bytes"] for s in steps), default=0)
        require(peak == result["peak_bytes"] and peak <= cap, "capacity")
        require(sum(s["traffic_bytes"] for s in steps) == result["traffic_bytes"], "total traffic")


def primitive(op, args, shapes, epsilon=None, output_dtype=None):
    a = args[0]
    if op == "add":
        return [np.add(a, args[1])]
    if op == "view":
        return [a.reshape(shapes[0])]
    if op == "cast":
        return [a.astype({"f16": np.float16, "f32": np.float32}[output_dtype])]
    if op == "rms_add":
        x = a.astype(np.float32) + args[1].astype(np.float32)
        inv = np.float32(1) / np.sqrt(
            np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + np.float32(epsilon)
        )
        return [(x * inv * args[2].astype(np.float32)).astype(a.dtype), inv, x.astype(a.dtype)]
    if op == "quant_rows":
        y = a.astype(np.float32)
        if len(args) == 2:
            y = y * args[1].astype(np.float32)
        scale = np.max(abs(y), axis=-1) / np.float32(127)
        return [np.rint(y / np.where(scale == 0, 1, scale)[..., None]).astype(np.int8), scale]
    raise ValueError(op)


def ordered(g, nodes, local, rows=False):
    if not rows:
        for n in nodes:
            values = primitive(
                n.op,
                [local[p] for p in n.inputs],
                [t.shape for t in n.outputs],
                n.attrs.get("epsilon"),
                n.outputs[0].dtype,
            )
            local.update(zip(n.ports(), values, strict=True))
        return local
    count = prod(g.values[nodes[0].inputs[0]].shape[:-1])
    buffers = {}
    for r in range(count):
        lane = {p: (x.reshape(count, -1)[r : r + 1] if x.ndim >= 2 else x) for p, x in local.items()}
        for n in nodes:
            shapes = [(1, prod(t.shape) // count) for t in n.outputs]
            out = primitive(n.op, [lane[p] for p in n.inputs], shapes, n.attrs.get("epsilon"))
            for p, x in zip(n.ports(), out, strict=True):
                lane[p] = x
                if p not in buffers:
                    buffers[p] = np.empty(g.values[p].shape, dtype=x.dtype)
                buffers[p].reshape(count, -1)[r] = x.ravel()
    return {**local, **buffers}


def patch_values(ledger, patch, local):
    wire = {ledger.sources[p]: x for p, x in local.items()}
    values = {(0, i): wire[tuple(src)] for i, src in enumerate(patch["imports"])}
    for i, op in enumerate(patch["body"], 1):
        bits = op["epsilonBits"]
        eps = None if bits is None else struct.unpack(">d", bits.to_bytes(8, "big"))[0]
        outs = primitive(
            op["op"],
            [values[tuple(p)] for p in op["inputs"]],
            [t["shape"] for t in op["outputs"]],
            eps,
            op["outputs"][0]["dtype"],
        )
        values.update({(i, j): x for j, x in enumerate(outs)})
    slots = dict(patch["slots"])
    names = {key: p for p, key in ledger.sources.items()}
    return {names[tuple(src)]: values[tuple(slots[slot])] for src, slot in patch["bindings"]}


def stored(x, stripe, layout):
    if layout == "dense":
        return x.copy()
    rows, width, pitch = stripe
    raw = np.full((rows, pitch), 0xA5, dtype=np.uint8)
    raw[:, :width] = np.ascontiguousarray(x).view(np.uint8).reshape(rows, width)
    return raw


def logical(data, tensor, layout, stripe):
    if layout == "dense":
        return data.copy()
    _, width, _ = stripe
    require(np.all(data[:, width:] == 0xA5), "padding modified")
    dtype = {"f16": np.float16, "f32": np.float32, "i8": np.int8}[tensor.dtype]
    return data[:, :width].copy().view(dtype).reshape(tensor.shape)


def numeric(ledger, plan, inputs):
    """Run the chosen dense/row program. A dirty live value exists only in its current buffer."""
    g = ledger.g
    ref = ordered(g, g.nodes, dict(inputs))
    gm, resident = dict(inputs), {}
    for step in plan["stages"]:
        first, stop = step["nodes"]
        reads, writes, _ = ledger.cuts[tuple(range(first, stop))]
        keep, after = dict(step["keep_at_entry"]), dict(step["resident_at_exit"])
        for p in list(resident):
            if p not in keep:
                layout, buf = resident.pop(p)
                if p not in gm:
                    gm[p] = logical(buf, g.values[p], layout, ledger.stripes[p])
        args = {
            p: logical(resident[p][1], g.values[p], keep[p], ledger.stripes[p]) if p in keep else gm[p]
            for p in reads
        }
        name = step["implementation"]
        if name in ledger.admitted:
            vals = patch_values(ledger, ledger.admitted[name]["program"], args)
        else:
            vals = ordered(g, g.nodes[first:stop], args, rows=step["layout"] == "rows32")
        for p in writes:
            x = vals[p]
            if p not in after or p in g.outputs:
                gm[p] = x.copy()
            if p in after:
                resident[p] = (after[p], stored(x, ledger.stripes[p], after[p]))
        resident = {p: resident[p] for p in after}
    for p in g.outputs:
        x, y = ref[p], gm[p]
        require((x.shape, x.dtype, x.tobytes()) == (y.shape, y.dtype, y.tobytes()), "output bytes: " + p)
