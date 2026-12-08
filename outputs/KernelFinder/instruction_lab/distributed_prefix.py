"""Execute the selection synthesizer's trees and three hand-written sharing controls.

This backend specializes the bounded integral FP32 scores in the retrieval
experiment. Dense tree messages carry scores, compact messages carry (score,
global row ID) FP32 pairs. The collective control can pack both into one key.
"""

from itertools import accumulate
from math import prod

import torch
import torch.distributed as dist


CONTROLS = ("dense_shared", "local_shared", "root_shared")
ARMS = (*CONTROLS, "rkf_tree")


def check_scores(scores):
    if any(type(s) is not int or not -63 <= s <= 63 for s in scores):
        raise ValueError("the packed-key specialization needs integer scores in [-63, 63]")


def order_keys(scores, ids, size):
    # A unique, exactly representable FP32 integer for every (score, global ID).
    return (scores + 63) * size + ((size - 1) - ids)


def decode(pairs, table):
    scores, row_ids = pairs
    ids = row_ids.to(torch.int64)
    byte = table.index_select(0, ids)
    return ids, scores, ((byte & 15) ^ 8) - 8, ((byte >> 4) ^ 8) - 8


class DistributedPrefix:
    """Prepared for one graph, rank placement and immutable replicated value table."""

    def __init__(self, domain, program, device):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.device = device
        self.size = sum(domain.rows)
        if (self.world != len(domain.rows) or len(set(domain.rows)) != 1 or min(domain.rows) < 1
                or 127 * self.size > 2**24 or min(r.k for r in domain.readers) < 1
                or max(r.k for r in domain.readers) > self.size
                or len({(r.score_key, r.value_key) for r in domain.readers}) != 1):
            raise ValueError("backend needs equal nonempty shards, one score/table and exact FP32 keys")
        self.rows = domain.rows
        self.starts = tuple(accumulate(self.rows, initial=0))
        self.readers = domain.readers
        self.owned = tuple(i for i, r in enumerate(self.readers) if r.rank == self.rank)
        self.max_k = max(r.k for r in self.readers)
        self.local_k = max((self.readers[i].k for i in self.owned), default=0)
        self.destinations = {}
        for r in self.readers:
            self.destinations[r.rank] = max(self.destinations.get(r.rank, 0), r.k)
        self.root = min(self.destinations, key=lambda rank: (-self.destinations[rank], rank))
        self.all_ids = torch.arange(self.size, device=device, dtype=torch.float32)
        self.local_ids = self.all_ids[self.starts[self.rank]:self.starts[self.rank + 1]]
        self.send_bytes = self.send_count = 0
        self.groups = []
        for group in program.groups:
            execute, _, _ = self._tree(group.tree, group.k)
            deliveries = {}
            for i in group.audience:
                reader = self.readers[i]
                deliveries.setdefault(reader.rank, []).append(i)
            routes = []
            for rank, ports in sorted(deliveries.items()):
                k = max(self.readers[i].k for i in ports)
                routes.append((rank, k, ports, self._route(group.tree.rank, rank, (2, k))))
            self.groups.append((execute, routes))

    def _route(self, source, target, shape):
        if self.rank == source and source != target:
            self.send_bytes += 4 * prod(shape)
            self.send_count += 1

        def move(tensor):
            if source == target:
                return tensor
            if self.rank == source:
                dist.send(tensor.contiguous(), dst=target)
            if self.rank == target:
                received = torch.empty(shape, device=self.device, dtype=torch.float32)
                dist.recv(received, src=source)
                return received
            return None
        return move

    def _tree(self, node, k):
        """Compile in one global postorder so blocking peer calls have matching peers."""
        children = []
        leaves = []
        for child in node.children:
            execute, ranks, count = self._tree(child, k)
            leaves.extend(ranks)
            shape = (2, count) if child.compact else (count,)
            move = self._route(child.rank, node.rank, shape)
            ids = None
            if self.rank == node.rank and node.compact and not child.compact:
                ids = torch.cat([self.all_ids[self.starts[r]:self.starts[r+1]] for r in ranks])
            children.append((execute, move, ids))
        ranks = tuple(leaves) if children else (node.rank,)
        offered = sum(self.rows[r] for r in ranks)
        count = min(offered, k) if node.compact else offered

        def execute(local_scores):
            parts = []
            for child_run, move, ids in children:
                part = move(child_run(local_scores))
                if self.rank == node.rank:
                    parts.append(torch.stack((part, ids)) if ids is not None else part)
            if self.rank != node.rank:
                return None
            if not children:
                if not node.compact:
                    return local_scores
                entries = torch.stack((local_scores, self.local_ids))
            else:
                entries = torch.cat(parts, dim=-1)
            if not node.compact:
                return entries
            keys = order_keys(entries[0], entries[1], self.size)
            positions = keys.topk(count).indices
            return entries.index_select(1, positions)

        return execute, ranks, count

    def _deliver(self, ports, indices, pairs, table):
        # Readers of the same local table share its longest decoded prefix.
        columns = decode(pairs, table)
        for i in indices:
            ports[i] = tuple(column[:self.readers[i].k] for column in columns)

    def _collect(self, values):
        gathered = values.new_empty(self.world * values.numel())
        dist.all_gather_into_tensor(gathered, values.contiguous())
        return gathered

    def _unpack(self, keys):
        selected = keys.to(torch.int32)
        ids = self.size - 1 - selected.remainder(self.size)
        scores = torch.div(selected, self.size, rounding_mode="floor") - 63
        return scores.to(keys.dtype), ids

    def _one_root(self, keys):
        # Only non-root shards truncate before transport. The largest reader's
        # rank can include its entire local shard directly in the final Top-K.
        if self.rank == self.root:
            parts = [keys]
            for peer, count in enumerate(self.rows):
                if peer != self.root:
                    part = keys.new_empty(min(count, self.max_k))
                    dist.recv(part, src=peer)
                    parts.append(part)
            ranked = torch.cat(parts).topk(self.max_k).values
            for peer, k in sorted(self.destinations.items()):
                if peer != self.root:
                    dist.send(ranked[:k].contiguous(), dst=peer)
            return ranked[:self.local_k]
        if keys.numel() > self.max_k:
            keys = keys.topk(self.max_k, sorted=False).values
        dist.send(keys.contiguous(), dst=self.root)
        if self.owned:
            ranked = keys.new_empty(self.local_k)
            dist.recv(ranked, src=self.root)
            return ranked
        return None

    def run(self, arm, scores, table):
        ports = {}
        if arm == "rkf_tree":
            for execute, routes in self.groups:
                ordered = execute(scores)
                for rank, k, indices, move in routes:
                    pairs = move(ordered[:, :k] if ordered is not None else None)
                    if self.rank == rank:
                        self._deliver(ports, indices, pairs, table)
            return ports
        if arm == "dense_shared":
            full = self._collect(scores)
            if self.owned:
                keys = order_keys(full, self.all_ids, self.size)
                ids = keys.topk(self.local_k).indices
                pairs = full.index_select(0, ids), ids
        elif arm == "local_shared":
            keys = order_keys(scores, self.local_ids, self.size)
            if keys.numel() > self.max_k:
                keys = keys.topk(self.max_k, sorted=False).values
            gathered = self._collect(keys)
            if self.owned:
                pairs = self._unpack(gathered.topk(self.local_k).values)
        elif arm == "root_shared":
            ranked = self._one_root(order_keys(scores, self.local_ids, self.size))
            if self.owned:
                pairs = self._unpack(ranked)
        else:
            raise ValueError(f"unknown program {arm}")
        if self.owned:
            self._deliver(ports, self.owned, pairs, table)
        return ports
