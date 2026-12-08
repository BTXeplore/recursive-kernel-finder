"""Congruence closure on a finite ground term bank with kernel-replayable explanations."""

from collections import deque
from functools import lru_cache

from .egraph_rewriter import Add, Expr, Mul, Var, apply_root, verify_trace
from .tensor_factors import check_seven_axis_formula


# Every edge can be traversed in either direction by the repository's trace checker.
INVERSE = {"mulComm": "mulComm", "factorL": "distribL", "distribL": "factorL"}


def children(e):
    if e.kind in ("add", "mul"):
        return (("left", e.a), ("right", e.b))
    if e.kind == "rsum":
        return (("body", e.b),)
    return ()


class GroundEGraph:
    """Saturate root matches present in the bank and rebuild all represented parents."""

    def __init__(self, roots):
        self.parent = {}
        self.edges = {}
        self.congruence_merges = 0
        for root in roots:
            self._insert(root)
        self._saturate()

    def _insert(self, term):
        if term in self.parent:
            return
        for _, child in children(term):
            self._insert(child)
        self.parent[term] = term
        self.edges[term] = []

    def find(self, term):
        while self.parent[term] != term:
            self.parent[term] = self.parent[self.parent[term]]
            term = self.parent[term]
        return term

    def _merge(self, a, b, proof):
        left, right = self.find(a), self.find(b)
        if left == right:
            return False
        if not verify_trace(a, proof, b):
            raise ValueError("invalid equality explanation")
        reverse = [(path, INVERSE[rule]) for path, rule in reversed(proof)]
        self.parent[right] = left
        self.edges[a].append((b, proof))
        self.edges[b].append((a, reverse))
        return True

    def explain(self, a, b):
        if a not in self.parent or b not in self.parent or self.find(a) != self.find(b):
            return None
        queue = deque([(a, [])])
        seen = {a}
        while queue:
            node, proof = queue.popleft()
            if node == b:
                return proof
            for other, edge in self.edges[node]:
                if other not in seen:
                    seen.add(other)
                    queue.append((other, proof + edge))
        raise RuntimeError("equivalence class has no explanation")

    def _signature(self, term):
        if term.kind in ("add", "mul"):
            return term.kind, self.find(term.a), self.find(term.b)
        if term.kind == "rsum":
            return term.kind, term.a, self.find(term.b)
        return term.kind, term.a

    def _saturate(self):
        for term in self.parent:
            for rule in INVERSE:
                target = apply_root(rule, term)
                if target in self.parent:
                    self._merge(term, target, [((), rule)])
        while True:
            signatures = {}
            merges = 0
            for term in self.parent:
                peer = signatures.setdefault(self._signature(term), term)
                if self.find(peer) == self.find(term):
                    continue
                proof = []
                for (side, a), (_, b) in zip(children(peer), children(term)):
                    proof.extend(((side, *path), rule) for path, rule in self.explain(a, b))
                merges += self._merge(peer, term, proof)
            self.congruence_merges += merges
            if not merges:
                return


@lru_cache(maxsize=1)
def bilinear_formulas():
    x, y, z, w = map(Var, range(4))
    left, right = Add(x, y), Add(z, w)
    dense = Add(Add(Mul(x, z), Mul(x, w)), Add(Mul(y, z), Mul(y, w)))
    factored = Mul(left, right)
    bank = (dense, factored, Mul(x, right), Mul(y, right),
            Add(Mul(right, x), Mul(right, y)), Mul(right, left))
    graph = GroundEGraph(bank)
    proof = graph.explain(dense, factored)
    if proof is None or not verify_trace(dense, proof, factored):
        raise ValueError("bilinear rewrite did not replay")
    check_seven_axis_formula(dense)
    check_seven_axis_formula(factored)
    return dense, factored, tuple(proof), len(graph.parent), graph.congruence_merges
