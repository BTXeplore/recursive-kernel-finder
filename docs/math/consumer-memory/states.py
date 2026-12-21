"""Count predictive states. Independently close all probe tables for small F2 spaces.

This script starts empty and counts INCREMENTAL optimal product cost functions.
Each input is one requested subspace and a nonnegative outgoing capacity.
"""
from collections import deque
from functools import lru_cache
from itertools import combinations
from math import prod

from core_planes import span as literal_span


def gaussian(n, r, q):
    return prod(q**(n-i)-1 for i in range(r)) // prod(q**(r-i)-1 for i in range(r))


def count(d, k, q=2):
    """q is the order of a finite field. The caller supplies a prime power."""
    if d < 0 or k < 0 or q < 2:
        raise ValueError("invalid parameters")

    @lru_cache(None)
    def chains(top, offset):
        # A nonempty nested flag can stop here, or have a predecessor.
        if top + offset > k:
            stop = 0
        else:
            stop = 1
        return stop + sum(gaussian(top, lower, q) *
                          sum(chains(lower, offset+j) for j in range(1, top-lower))
                          for lower in range(top-1))

    return sum(gaussian(d, top, q) * chains(top, 0) for top in range(d+1))


def close(d):
    """Enumerate distinct normalized query responses, without cut/flag formulas.

    For a probe U after (W,k), enumerate every part C of U that can be
    physically kept. Its cost to the previous state is F(W+C). If the real
    cache contained other directions, intersecting it with U is sufficient
    for this single probe. Subtract the minimum cost at the new boundary.
    """
    spaces = sorted({literal_span(xs) for n in range(d+1)
                     for xs in combinations(range(1, 1 << d), n)},
                    key=lambda s: (len(s), sorted(s)))
    index = {v: i for i, v in enumerate(spaces)}
    ranks = tuple(len(v).bit_length()-1 for v in spaces)
    unions = [tuple(index[literal_span(a | b)] for b in spaces) for a in spaces]
    choices = [[[(j, ranks[i]-ranks[j]) for j, c in enumerate(spaces)
                 if c <= u and ranks[j] <= k] for i, u in enumerate(spaces)] for k in range(d+1)]
    reached = {ranks}
    outgoing = [set() for _ in choices]
    todo = deque([ranks])
    while todo:
        f = todo.popleft()
        for w, row in enumerate(unions):
            prep = [f[i]-f[w] for i in row]
            for k, queries in enumerate(choices):
                child = tuple(min(prep[j]+gap for j, gap in query) for query in queries)
                outgoing[k].add(child)
                if child not in reached:
                    reached.add(child)
                    todo.append(child)
    return [len(s) for s in outgoing], len(reached)*len(spaces)*(d+1)


if __name__ == "__main__":
    for d in range(5):
        actual, edges = close(d)
        expected = [count(d, k) for k in range(d+1)]
        if actual != expected:
            raise ValueError((actual, expected))
        print("dimension", d, "states by final capacity", actual, "transitions", edges)
