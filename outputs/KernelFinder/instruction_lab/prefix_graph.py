"""Recognize shared ordered row prefixes in a functional torch.export graph."""

import operator
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Prefix:
    node: str
    k: int


@dataclass(frozen=True)
class PrefixRegion:
    scores: str
    shards: tuple[str, ...]
    row_inputs: tuple[str, ...]
    shared_query: str | None
    rows: tuple[int, ...]
    readers: tuple[Prefix, ...]


def argument(node, position, name, default):
    if len(node.args) > position:
        return node.args[position]
    return node.kwargs.get(name, default)


def row_source(shard, inputs):
    """Trace a completed score vector, or a full row dot against a shared query."""
    import torch
    from torch.fx import Node

    vector = shard.meta.get("val") if isinstance(shard, Node) else None
    if (vector is None or vector.dtype != torch.float32 or vector.ndim != 1
            or type(vector.shape[0]) is not int):
        return None
    if shard.op == "placeholder" and shard.name in inputs:
        return shard.name, None, vector.shape[0]
    if shard.target in (torch.ops.aten.matmul.default, torch.ops.aten.mv.default):
        rows, query = shard.args[:2]
        if not all(isinstance(n, Node) and n.op == "placeholder" and n.name in inputs for n in (rows, query)):
            return None
        matrix, q = rows.meta["val"], query.meta["val"]
        if (matrix.dtype == q.dtype == torch.float32 and matrix.ndim == 2 and q.ndim == 1
                and type(matrix.shape[1]) is int and type(q.shape[0]) is int
                and matrix.shape[1] == q.shape[0] and matrix.shape[1] > 0):
            return rows.name, query.name, vector.shape[0]
    return None


def index_prefixes(order, size):
    """Return every observed index prefix, or None if the full order escapes."""
    import torch

    aten = torch.ops.aten
    indices = [order]
    if order.target == aten.sort.stable:
        indices = [u for u in order.users if u.users or u.op == "output"]
        if any(u.target != operator.getitem or u.args[1] != 1 for u in indices):
            return None
    prefixes = {}
    for index in indices:
        for user in index.users:
            if user.target not in (aten.slice.Tensor, aten.narrow.default):
                return None
            name = "length" if user.target == aten.narrow.default else "end"
            end = argument(user, 3, name, None)
            if (argument(user, 1, "dim", 0) not in (0, -1)
                    or argument(user, 2, "start", None) not in (0, None)
                    or type(end) is not int or end <= 0 or argument(user, 4, "step", 1) != 1):
                return None
            if user.users:
                prefixes[user] = min(end, size)
    return prefixes


def discover(exported):
    """Recover row ownership from cat and total order from stable descending sort.

    The inspector nominates the ranking region. Consumer placement and value-table
    decoding belong to the caller. A full-score user may gather selected scores,
    but may not otherwise observe the materialization that a sparse plan drops.
    """
    import torch

    aten = torch.ops.aten
    nodes = tuple(exported.graph.nodes)
    inputs = {spec.arg.name for spec in exported.graph_signature.input_specs
              if spec.kind.name == "USER_INPUT" and hasattr(spec.arg, "name")}
    if any(spec.kind.name.endswith("_MUTATION") for spec in exported.graph_signature.output_specs):
        return (), ("graph returns a mutation",)
    for n in nodes:
        if n.op == "call_function" and n.target != operator.getitem:
            schema = getattr(n.target, "_schema", None)
            if schema is None or not schema.name.startswith("aten::") or schema.is_mutable:
                return (), ("graph contains mutation or an opaque operation",)

    regions, rejected = [], []
    for scores in nodes:
        if scores.target != aten.cat.default:
            continue
        shards = argument(scores, 0, "tensors", ())
        if (len(shards) < 2 or len(set(shards)) != len(shards)
                or argument(scores, 1, "dim", 0) not in (0, -1)):
            continue
        owners = [row_source(s, inputs) for s in shards]
        if any(owner is None for owner in owners):
            rejected.append(f"{scores.name}: need completed rows or full row dots from distinct inputs")
            continue
        row_inputs, queries, rows = zip(*owners, strict=True)
        if len(set(row_inputs)) != len(shards) or len(set(queries)) != 1:
            rejected.append(f"{scores.name}: row ownership or common query is ambiguous")
            continue

        sorts, prefixes = set(), {}
        live_order = False
        for order in scores.users:
            if (order.target not in (aten.argsort.stable, aten.sort.stable)
                    or order.kwargs.get("stable") is not True
                    or order.kwargs.get("descending") is not True
                    or order.kwargs.get("dim", -1) not in (0, -1)):
                continue
            sorts.add(order)
            found = index_prefixes(order, sum(rows))
            if found is None:
                live_order = True
                break
            prefixes.update(found)

        def selects_ranked_scores(user):
            if user.target == aten.index.Tensor:
                indices = argument(user, 1, "indices", ())
                return len(indices) == 1 and indices[0] in prefixes
            return (user.target in (aten.index_select.default, aten.gather.default)
                    and argument(user, 1, "dim", None) in (0, -1)
                    and argument(user, 2, "index", None) in prefixes)

        if live_order or any(u not in sorts and not selects_ranked_scores(u) for u in scores.users):
            rejected.append(f"{scores.name}: full scores, unproved order or non-prefix use")
        elif len(prefixes) >= 2:
            regions.append(PrefixRegion(scores.name, tuple(s.name for s in shards), row_inputs, queries[0], rows,
                                        tuple(Prefix(n.name, k) for n, k in prefixes.items())))
    return tuple(regions), tuple(rejected)


def inspect_file(path):
    import torch

    regions, rejected = discover(torch.export.load(path))
    return {"regions": [asdict(r) for r in regions], "rejected": rejected}


def export_readers(rows, sizes, *, shared_sort=False, features=0):
    """Capture an ordinary four-port retrieval graph without supplying sharing hints."""
    import torch

    class Retrieval(torch.nn.Module):
        def forward(self, shards, table, query=None):
            vectors = tuple(matrix @ query for matrix in shards) if features else shards
            scores = torch.cat(vectors)
            ports = []
            shared = torch.sort(scores, stable=True, descending=True).indices if shared_sort else None
            for k in sizes:
                order = shared if shared_sort else torch.argsort(scores, stable=True, descending=True)
                ids = order[:k]
                selected = scores.index_select(0, ids)
                byte = table.index_select(0, ids)
                ports.append((ids, selected, ((byte & 15) ^ 8) - 8, ((byte >> 4) ^ 8) - 8))
            return tuple(ports)

    shards = tuple(torch.zeros(n, features) if features else torch.zeros(n) for n in rows)
    inputs = (shards, torch.zeros(sum(rows), dtype=torch.int32))
    if features:
        inputs += (torch.zeros(features),)
    return torch.export.export(Retrieval(), inputs)


def bind_readers(exported, placements, islands):
    """Bind the demo's observable ID ports to discovered nodes, preserving port order."""
    from .summary_search import Domain, Reader

    regions, reasons = discover(exported)
    if len(regions) != 1:
        raise ValueError(f"expected one shared score region: {reasons}")
    region = regions[0]
    outputs = next(n for n in exported.graph.nodes if n.op == "output").args[0]
    sizes = {r.node: r.k for r in region.readers}
    if len(outputs) != 4 * len(placements) or {n.name for n in outputs[::4]} != sizes.keys():
        raise ValueError("prefix nodes do not match returned reader IDs")
    readers = tuple(Reader(sizes[node.name], rank, region.scores, "v0")
                    for node, rank in zip(outputs[::4], placements, strict=True))
    return Domain(region.rows, tuple(islands), readers), region
