"""Synthesize exact distributed selection trees and share consumers of immutable rows.

Rows belong to exactly one rank. Scores are complete and finite, ordered by
descending score then unique global row ID. Known contiguous rank ranges let a
dense message omit IDs. Each recipient can read the declared packed value table
locally. Score keys identify the entire query/mask/version/order contract, and
value keys identify the table/codec/version. Costs are logical unicast bytes
and entries presented to selection. No physical link speed is assumed.
"""

import heapq
import math
import struct
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import groupby, product
from typing import NamedTuple

from .layout_search import natural


@dataclass(frozen=True)
class Reader:
    k: int
    rank: int
    score_key: str
    value_key: str


@dataclass(frozen=True)
class Domain:
    rows: tuple[int, ...]
    islands: tuple[int, ...]
    readers: tuple[Reader, ...]
    score_bytes: int = 4
    id_bytes: int = 4
    complete_disjoint_scores: bool = True
    finite_total_order: bool = True
    local_immutable_values: bool = True
    full_scores_live: bool = False

    def __post_init__(self):
        if not self.rows or len(self.rows) != len(self.islands) or not self.readers:
            raise ValueError("need rank sizes, topology and observable readers")
        for n in (*self.rows, *self.islands):
            natural(n)
        natural(self.score_bytes, positive=True)
        natural(self.id_bytes, positive=True)
        if sum(self.rows) > 1 << (8 * self.id_bytes):
            raise ValueError("row IDs do not fit the message format")
        for r in self.readers:
            natural(r.k)
            if not 0 <= r.rank < len(self.rows) or not r.score_key or not r.value_key:
                raise ValueError("invalid reader or missing versioned identity")
        if (
            not (
                self.complete_disjoint_scores
                and self.finite_total_order
                and self.local_immutable_values
            )
            or self.full_scores_live
        ):
            raise ValueError("unproved selection or value-table contract")


class Cost(NamedTuple):
    wire: int = 0
    cross_island: int = 0
    select_inputs: int = 0
    messages: int = 0


def total(costs):
    return Cost(*(map(sum, zip(Cost(), *costs))))


@dataclass(frozen=True)
class Prices:
    cross_extra: int = 0
    per_entry: int = 0

    def __post_init__(self):
        natural(self.cross_extra)
        natural(self.per_entry)

    def key(self, c):
        return (
            c.wire
            + self.cross_extra * c.cross_island
            + self.per_entry * c.select_inputs,
            c.cross_island,
            c.wire,
            c.select_inputs,
            c.messages,
        )


class Tree(NamedTuple):
    rank: int
    compact: bool
    children: tuple = ()


class Choice(NamedTuple):
    tree: Tree
    entries: int
    cost: Cost


class Group(NamedTuple):
    audience: tuple[int, ...]
    k: int
    tree: Tree
    cost: Cost


def message(d, src, dst, amount):
    if src == dst or amount == 0:
        return Cost()
    return Cost(amount, amount if d.islands[src] != d.islands[dst] else 0, 0, 1)


def leaf(d, rank, k, compact):
    n = d.rows[rank]
    return Choice(
        Tree(rank, compact),
        min(n, k) if compact else n,
        Cost(select_inputs=n if compact and k else 0),
    )


def send(d, choice, root):
    width = d.score_bytes + (d.id_bytes if choice.tree.compact else 0)
    return message(d, choice.tree.rank, root, choice.entries * width)


def join(d, children, k, compact):
    root = children[0].tree.rank
    if not compact and any(c.tree.compact for c in children):
        raise ValueError("a truncated child cannot supply implicit dense IDs")
    offered = sum(c.entries for c in children)
    cost = total(
        [
            *(c.cost for c in children),
            *(send(d, c, root) for c in children),
            Cost(select_inputs=offered if compact and k else 0),
        ]
    )
    return Choice(
        Tree(root, compact, tuple(c.tree for c in children)),
        min(k, offered) if compact else offered,
        cost,
    )


def root_choices(d, k, root, prices):
    """Dense, locally truncated, adaptive star, balanced and recursive controls."""
    order = tuple(range(root, len(d.rows))) + tuple(range(root))
    nodes = [(leaf(d, r, k, False), leaf(d, r, k, True)) for r in order]
    key = lambda c: prices.key(c.cost)
    if len(nodes) == 1:
        return {
            name: nodes[0][1]
            for name in ("dense", "local", "star", "balanced", "recursive")
        }

    def input_key(c):
        return prices.key(
            total([c.cost, send(d, c, root), Cost(select_inputs=c.entries if k else 0)])
        )

    @cache
    def interval(i, j, fixed):
        if j == i + 1:
            return nodes[i]
        mids = ((i + j) // 2,) if fixed else range(i + 1, j)
        best = [None, None]
        for m in mids:
            left, right = interval(i, m, fixed), interval(m, j, fixed)
            options = [join(d, (left[0], right[0]), k, False)]
            options.extend(join(d, cs, k, True) for cs in product(left, right))
            for c in options:
                mode = c.tree.compact
                if best[mode] is None or key(c) < key(best[mode]):
                    best[mode] = c
        return tuple(best)

    result = {
        "dense": join(d, [ns[0] for ns in nodes], k, True),
        "local": join(d, [ns[1] for ns in nodes], k, True),
        "star": join(d, [min(ns, key=input_key) for ns in nodes], k, True),
        "balanced": interval(0, len(nodes), True)[1],
        "recursive": interval(0, len(nodes), False)[1],
    }
    interval.cache_clear()
    return result


class Program(NamedTuple):
    groups: tuple[Group, ...]
    cost: Cost


def synthesize(d, prices=Prices()):
    """Enumerate cuts in K-sorted, same-score consumers and all interval merge trees.

    The dynamic program keeps a best implementation for each interface: fixed
    leader, rank interval, output encoding, and K imply all downstream costs.
    Control plans may share all consumers or split every consumer. All schemes
    choose among the same recipient and island-leader roots.
    """
    names = ("dense", "local", "star", "balanced", "recursive")
    result = {name: [] for name in (*names[:-1], "generated")}
    leaders = {d.islands.index(i) for i in d.islands}
    tree_for = lru_cache(maxsize=None)(lambda k, root: root_choices(d, k, root, prices))
    plan_key = lambda xs: prices.key(total([g.cost for g in xs]))
    order = sorted(
        range(len(d.readers)), key=lambda i: (d.readers[i].score_key, d.readers[i].k, i)
    )
    for _, it in groupby(order, key=lambda i: d.readers[i].score_key):
        ids = tuple(it)

        @cache
        def group(audience):
            k = min(max(d.readers[i].k for i in audience), sum(d.rows))
            need = {}
            for i in audience:
                r = d.readers[i]
                need[r.rank] = max(need.get(r.rank, 0), min(k, r.k))
            choices = {name: [] for name in names}
            for root in sorted(leaders | need.keys()):
                delivery = [
                    message(d, root, rank, n * (d.id_bytes + d.score_bytes))
                    for rank, n in need.items()
                ]
                for name, choice in tree_for(k, root).items():
                    choices[name].append(
                        Group(audience, k, choice.tree, total([choice.cost, *delivery]))
                    )
            return {
                name: min(xs, key=lambda candidate: prices.key(candidate.cost))
                for name, xs in choices.items()
            }

        for name in names[:-1]:
            shared = [group(ids)[name]]
            separate = [group((i,))[name] for i in ids]
            result[name].extend(min((shared, separate), key=plan_key))
        best = [()]
        for j in range(1, len(ids) + 1):
            options = []
            for i in range(j):
                g = min(group(ids[i:j]).values(), key=lambda x: prices.key(x.cost))
                options.append((*best[i], g))
            best.append(min(options, key=plan_key))
        result["generated"].extend(best[-1])
        group.cache_clear()
    tree_for.cache_clear()
    return {
        n: Program(tuple(gs), total([g.cost for g in gs])) for n, gs in result.items()
    }


def top(entries, k):
    return heapq.nsmallest(k, entries, key=lambda item: (-item[1], item[0]))


class WireReplay:
    """Encode/decode actual FP32 and uint32 byte strings in a single CPU process."""

    def __init__(self, domain):
        if (domain.score_bytes, domain.id_bytes) != (4, 4):
            raise ValueError(
                "wire replay currently supports FP32 scores and uint32 IDs"
            )
        self.d = domain
        self.wire = self.cross = self.messages = 0

    def exchange(self, src, dst, compact, entries, dense_ids):
        if src == dst or not entries:
            return entries
        if compact:
            data = b"".join(struct.pack("<If", i, s) for i, s in entries)
            out = list(struct.iter_unpack("<If", data))
        else:
            data = struct.pack(f"<{len(entries)}f", *(s for _, s in entries))
            out = list(
                zip(dense_ids, struct.unpack(f"<{len(entries)}f", data), strict=True)
            )
        if out != entries:
            raise ValueError("dense rank ranges, sparse IDs or FP32 round trip invalid")
        self.messages += 1
        self.wire += len(data)
        if self.d.islands[src] != self.d.islands[dst]:
            self.cross += len(data)
        return out


def run(d, program, scores, decode, *, reuse=True, wire=None):
    """CPU executor for the generated tree. decode(rank, value_key, id) is pure.

    The returned ports preserve reader order and all selected IDs, scores and
    decoded values. The local cache lives for one invocation and one recipient.
    Rows carry original IDs in the interpreter; dense wire IDs are implicit.
    """
    starts = [0]
    for n in d.rows:
        starts.append(starts[-1] + n)
    if any(
        len(scores[key]) != starts[-1] or not all(map(math.isfinite, scores[key]))
        for key in {r.score_key for r in d.readers}
    ):
        raise ValueError("invalid score vector or nonfinite key")
    cache, out = {}, [None] * len(d.readers)
    for audience, k, tree, _ in program.groups:
        vector = scores[d.readers[audience[0]].score_key]

        def dense_ids(t):
            if not t.children:
                yield from range(starts[t.rank], starts[t.rank + 1])
            else:
                for child in t.children:
                    yield from dense_ids(child)

        def execute(t, vector=vector, k=k):
            if t.children:
                entries = []
                for child in t.children:
                    values = execute(child)
                    if wire:
                        values = wire.exchange(
                            child.rank, t.rank, child.compact, values, dense_ids(child)
                        )
                    entries.extend(values)
            else:
                entries = [
                    (i, vector[i]) for i in range(starts[t.rank], starts[t.rank + 1])
                ]
            return top(entries, k) if t.compact else entries

        ranked = execute(tree)
        deliveries = {}
        for rank in {d.readers[i].rank for i in audience}:
            n = max(d.readers[i].k for i in audience if d.readers[i].rank == rank)
            values = ranked[:n]
            deliveries[rank] = (
                wire.exchange(tree.rank, rank, True, values, ()) if wire else values
            )
        for i in audience:
            r = d.readers[i]
            if out[i] is not None or r.score_key != d.readers[audience[0]].score_key:
                raise ValueError("reader sharing violates the score identity")
            rows = []
            for index, score in deliveries[r.rank][: r.k]:
                key = (r.rank, r.value_key, index)
                if not reuse or key not in cache:
                    cache[key] = decode(*key)
                rows.append((index, score, cache[key]))
            out[i] = rows
    if any(port is None for port in out):
        raise ValueError("missing output reader")
    return out
