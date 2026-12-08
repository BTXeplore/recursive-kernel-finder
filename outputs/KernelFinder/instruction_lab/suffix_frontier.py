"""Exact value of a finite additive suffix as a function of its remaining error budget."""
from bisect import bisect_right
from dataclasses import dataclass

from .joint_planner import _prune_2d_entries


@dataclass(frozen=True)
class SuffixFrontier:
    # Points are (cost, error, option indices), in strictly increasing error order.
    points: tuple
    errors: tuple
    stages: int
    pairs_scored: int

    @classmethod
    def build(cls, blocks, stages, pair_budget):
        if type(stages) is not int or not 0 <= stages <= len(blocks):
            raise ValueError("tail_stages must lie within the pipeline")
        if type(pair_budget) is not int or pair_budget < 0:
            raise ValueError("tail_pair_budget must be a nonnegative integer")
        frontier = [(0, 0, ())]
        pairs = folded = 0
        for i in range(len(blocks) - 1, len(blocks) - stages - 1, -1):
            options = blocks[i]
            work = len(options) * len(frontier)
            if pairs + work > pair_budget:
                break
            if any(type(o[k]) is not int or o[k] < 0 for o in options for k in ("cost", "err")):
                raise ValueError("suffix scores must be nonnegative integers")
            candidates = ((o["cost"] + cost, o["err"] + err, (j, *witness))
                          for j, o in enumerate(options) for cost, err, witness in frontier)
            frontier, _ = _prune_2d_entries(candidates, record_pruned=False)
            pairs += work
            folded += 1
        points = tuple(reversed(frontier))
        return cls(points, tuple(p[1] for p in points), folded, pairs)

    def best(self, remaining):
        """Minimum feasible cost and a concrete witness, or None if infeasible."""
        pos = bisect_right(self.errors, remaining) - 1
        return self.points[pos] if pos >= 0 else None

    def compare_affine(self, budget, budget_step, cost, cost_step):
        """Sign of V(budget + t*budget_step) - (cost + t*cost_step) for all natural t.

        Return maximal half-open integer intervals. A missing upper endpoint denotes infinity.
        Negative budgets are infeasible for nonnegative error scores. Either step can have any sign.
        """
        if any(type(x) is not int for x in (budget, budget_step, cost, cost_step)):
            raise ValueError("integer coefficients required")
        cuts = {0}
        if budget_step > 0:
            # First integer t for which each error threshold becomes affordable.
            cuts.update(max(0, -((budget - e) // budget_step)) for e in self.errors)
        elif budget_step < 0:
            # First integer t strictly below each threshold.
            cuts.update(max(0, (budget - e) // (-budget_step) + 1) for e in self.errors)
        if cost_step:
            # On each budget cell the optimum is constant. Around a rational crossing
            # floor(root) and its successor distinguish a tie from either strict sign.
            for value, _, _ in self.points:
                root = (value - cost) // cost_step
                cuts.update((max(0, root), max(0, root + 1)))
        starts = sorted(cuts)
        result = []
        for t, end in zip(starts, [*starts[1:], None], strict=True):
            point = self.best(budget + t*budget_step)
            if point is None:
                rel = "infeasible"
            else:
                delta = point[0] - (cost + t*cost_step)
                rel = "lt" if delta < 0 else "gt" if delta > 0 else "eq"
            if result and result[-1][2] == rel:
                result[-1] = (result[-1][0], end, rel)
            else:
                result.append((t, end, rel))
        return result
