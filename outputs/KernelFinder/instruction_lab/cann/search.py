"""Enumerate connected pure SSA regions. Indexed and exhaustive searches share admission only."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations

from cut_contract import verify_interfaces


@dataclass(frozen=True)
class Region:
    ids: tuple
    reads: tuple
    writes: tuple
    bytes_no_reuse: int


@dataclass(frozen=True)
class EdgeRegion(Region):
    """Region plus the annotated producer/consumer boundary edges it starts or ends on.

    A separate dataclass keeps ``dataclasses.asdict`` byte-identical for graphs without edge
    notes, because the pinned benchmark evidence stores region metadata verbatim.
    """
    boundary_edges: tuple = ()

    def fusible_edges(self):
        return tuple(edge for edge in self.boundary_edges if edge[2])


class RegionSearch:
    def __init__(self, graph):
        if not graph.outputs:
            raise ValueError("declare observable ports before search")
        self.g = graph
        self.edges = dict(getattr(graph, "edge_notes", {}))
        self.parent = {p: i for i, n in enumerate(graph.nodes) for p in n.ports()}
        self.users = {p: set() for p in self.parent}
        self.adj = [set() for n in graph.nodes]
        self.pred = [set() for n in graph.nodes]
        for i, n in enumerate(graph.nodes):
            for p in n.inputs:
                if p in self.parent:
                    j = self.parent[p]
                    self.adj[i].add(j)
                    self.adj[j].add(i)
                    self.pred[i].add(j)
                    self.users[p].add(i)

    def connected(self, group):
        reached = {min(group)}
        todo = list(reached)
        while todo:
            fresh = (self.adj[todo.pop()] & group) - reached
            reached.update(fresh)
            todo.extend(fresh)
        return reached == group

    def contract_order(self, group):
        # Place all transitive outside predecessors before one atomic group. If any
        # requires a group output, contraction introduces a cycle.
        before = set.union(*(self.pred[i] for i in group)) - group
        pending = list(before)
        while pending:
            deps = self.pred[pending.pop()]
            if deps & group:
                return None
            fresh = deps - before
            before.update(fresh)
            pending.extend(fresh)
        after = set(range(len(self.g.nodes))) - group - before
        return [*(tuple([i]) for i in sorted(before)), tuple(sorted(group)), *(tuple([i]) for i in sorted(after))]

    def boundary(self, group):
        reads = tuple(dict.fromkeys(p for i in sorted(group) for p in self.g.nodes[i].inputs
                                    if self.parent.get(p) not in group))
        writes = tuple(p for i in sorted(group) for p in self.g.nodes[i].ports()
                       if p in self.g.outputs or self.users[p] - group)
        return reads, writes

    def annotated_edges(self, reads, writes):
        """Producer/consumer boundary edges this cut would fuse, with their fusibility.

        The tuple is ``(edge name, role, fusible, bytes saved per row)``; ``device_ns`` stays
        on the graph note because it only gates admissibility in the search layer.
        """
        found = []
        for name in sorted(self.edges):
            note = self.edges[name]
            if note.get("producer") is not None and name in reads:
                role = "producer"
            elif note.get("consumer") is not None and name in writes:
                role = "consumer"
            else:
                continue
            found.append((name, role, note["fusible"], note["fusion_saves_bytes_per_row"]))
        return tuple(found)

    def certify(self, group, capacity=None):
        if not group or not self.connected(group):
            return None
        order = self.contract_order(group)
        if order is None:
            return None
        reads, writes = self.boundary(group)
        materialized = (*reads, *(p for i in group for p in self.g.nodes[i].ports()))
        size = sum(self.g.values[p].nbytes for p in materialized)
        if capacity is not None and size > capacity:
            return None
        steps, stages = [], []
        for part in order:
            equations = []
            for index in part:
                n = self.g.nodes[index]
                for port in n.ports():
                    equations.append(port)
                    steps.append({"name": port, "uses": n.inputs})
            imported, exported = self.boundary(set(part))
            stages.append((equations, imported, exported))
        verify_interfaces(steps, self.g.inputs, self.g.outputs, stages)
        boundary_edges = self.annotated_edges(reads, writes)
        if boundary_edges:
            return EdgeRegion(tuple(sorted(group)), reads, writes, size, boundary_edges)
        return Region(tuple(sorted(group)), reads, writes, size)

    def enumerate(self, mode="indexed", max_nodes=8, budget=100000, capacity=None, preferred=()):
        if mode not in ("indexed", "exhaustive") or max_nodes < 1 or budget < 1:
            raise ValueError("invalid search controls")
        n = len(self.g.nodes)
        def indexed():
            queue = deque(frozenset([i]) for i in range(n))
            seen = set(queue)
            # Keep singleton baselines first. Early hints do not suppress later BFS expansion.
            yield from queue
            early = set()
            for proposal in preferred:
                group = frozenset(proposal)
                if (1 < len(group) <= max_nodes and group not in early and
                        all(0 <= i < n for i in group)):
                    early.add(group)
                    yield group
            while queue:
                group = queue.popleft()
                if len(group) > 1 and group not in early:
                    yield group
                if len(group) < max_nodes:
                    for i in sorted(set.union(*(self.adj[j] for j in group)) - group):
                        new = group | {i}
                        if new not in seen:
                            seen.add(new)
                            queue.append(new)
        groups = indexed() if mode == "indexed" else (frozenset(v) for k in range(1, min(n, max_nodes) + 1)
                                                       for v in combinations(range(n), k))
        checked = 0
        answers = {}
        complete = True
        for group in groups:
            if checked == budget:
                complete = False
                break
            checked += 1
            region = self.certify(group, capacity)
            if region is not None:
                answers[region.ids] = region
        return answers, {"candidates": checked, "complete": complete}
