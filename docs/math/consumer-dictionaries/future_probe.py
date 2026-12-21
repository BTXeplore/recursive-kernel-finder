"""Recover labelled successor constraints from G.4 price queries.

Each group is a nonzero bit mask. The oracle receives (root, group_heights, h)
and returns a total price, including the h+2 baseline. No graph is passed to
the reconstruction routines. See future.zh.md for quantifiers and proofs.
"""

from dataclasses import dataclass


def _groups(n, group_masks):
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    groups = tuple(group_masks)
    cover = 0
    for mask in groups:
        if type(mask) is not int or not 0 < mask < 1 << n:
            raise ValueError("invalid group mask")
        cover |= mask
    if cover != (1 << n) - 1:
        raise ValueError("groups must cover every vertex")
    return groups


def actual_depths(n, group_masks, heights):
    """Maximum complete depth available for every action at each vertex."""
    groups = _groups(n, group_masks)
    heights = tuple(heights)
    if len(heights) != len(groups) or any(type(t) is not int or t < 0 for t in heights):
        raise ValueError("expected one nonnegative integer height per group")
    return tuple(min(t for mask, t in zip(groups, heights) if mask & (1 << i))
                 for i in range(n))


def _rows(masks):
    return tuple(tuple(j for j in range(len(masks)) if row & (1 << j))
                 for row in masks)


@dataclass(frozen=True)
class PriceClass:
    """Each row must be a subset of allowed[i] hitting every mask in hits[i]."""

    allowed: tuple
    hits: tuple

    @property
    def maximum(self):
        return _rows(self.allowed)

    @property
    def forced(self):
        """Edges present in every compatible graph, without reachability priors."""
        return _rows(tuple(sum(mask for mask in row if mask.bit_count() == 1)
                           for row in self.hits))

    def contains(self, successors):
        """Test a labelled graph against all observed prices."""
        rows = tuple(successors)
        n = len(self.allowed)
        if len(rows) != n:
            return False
        for i, row in enumerate(rows):
            mask = 0
            for j in row:
                if type(j) is not int or not 0 <= j < n:
                    return False
                mask |= 1 << j
            if mask & ~self.allowed[i] or any(not mask & b for b in self.hits[i]):
                return False
        return True


def _consistent(allowed, hits):
    # A later negative test may also narrow an earlier positive test.
    rows = tuple(tuple(sorted({b & a for b in row})) for a, row in zip(allowed, hits))
    if any(0 in row for row in rows):
        raise ValueError("no graph matches the observed prices")
    return PriceClass(tuple(allowed), rows)


def short_class(n, group_masks, quote):
    """All graphs with the same prices through h=10 at every group height."""
    groups = _groups(n, group_masks)
    tests = tuple(dict.fromkeys(groups))
    private = tuple(1 << j for j in range(n))
    if set(private).issubset(tests):
        tests = private
    allowed = [(1 << n) - 1] * n
    hits = [set() for _ in range(n)]
    for bag in tests:
        heights = tuple(0 if mask == bag else 5 for mask in groups)
        for i in range(n):
            value = quote(i, heights, 7)
            if type(value) is not int:
                raise ValueError("expected an integer total price")
            hit = value - 9 - ((bag >> i) & 1)
            if hit == 1:
                hits[i].add(bag)
            elif hit == 0:
                allowed[i] &= ~bag
            else:
                raise ValueError("impossible seven-step price")
    return _consistent(allowed, hits)


def probe(n, group_masks, quote):
    """Return the largest graph matching the seven-step group tests.

    With a singleton group for each vertex this is the exact adjacency list.
    Otherwise use short_class for the full set of compatible choices.
    """
    return short_class(n, group_masks, quote).maximum


def prefix_class(n, group_masks, experiments, quote):
    """All graphs matching the supplied finite experiments.

    Each (heights, H) includes every labelled root and every horizon 1..H.
    This computes a finite class, with no extrapolation past observed horizons.
    """
    groups = _groups(n, group_masks)
    allowed = [(1 << n) - 1] * n
    hits = [set() for _ in range(n)]
    for heights, limit in experiments:
        heights = tuple(heights)
        depths = actual_depths(n, groups, heights)
        if type(limit) is not int or limit < 1:
            raise ValueError("expected a positive integer horizon")
        extra = [[] for _ in range(n)]
        for budget in range(limit):
            h = budget + 1
            for i, depth in enumerate(depths):
                price = quote(i, heights, h)
                if type(price) is not int:
                    raise ValueError("expected an integer total price")
                value = price - h - 2
                terminal = int(budget >= depth + 2)
                if value < terminal:
                    raise ValueError("observed price below terminal option")
                extra[i].append(value)
                witnesses = 0
                if budget >= 4:
                    for j, future in enumerate(extra):
                        candidate = future[budget - 4]
                        if budget >= depth + 4:
                            candidate = max(candidate, 1 + future[budget - depth - 4])
                        if candidate > value:
                            allowed[i] &= ~(1 << j)
                        elif candidate == value:
                            witnesses |= 1 << j
                if value > terminal:
                    hits[i].add(witnesses)
    return _consistent(allowed, hits)
