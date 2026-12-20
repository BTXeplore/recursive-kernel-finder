"""Reproduce the bounded-degree family and its coefficient (standard library)."""
from fractions import Fraction


def example(scale):
    t = 100 * scale
    graph = [set() for _ in range(t)]

    def vertex(*neighbours):
        v = len(graph)
        graph.append(set(neighbours))
        for w in neighbours:
            graph[w].add(v)
        return v

    for i in range(t):
        vertex(i, (i + 1) % t)
    for i in range(scale):
        vertex(i, i + 50 * scale)
    leaves = []
    witness = []
    for i in range(t):
        added = [vertex(i) for _ in range(37 - len(graph[i]))]
        leaves.extend(added)
        witness.append((i, added[0]))
    for v in leaves[:25*scale]:
        vertex(v)

    def components(start):
        unseen = set(range(start, len(graph)))
        while unseen:
            pending = [unseen.pop()]
            count = 0
            while pending:
                v = pending.pop()
                count += 1
                for w in graph[v]:
                    if w in unseen:
                        unseen.remove(w)
                        pending.append(w)
            yield count

    k = len(graph)
    m = sum(map(len, graph)) // 2
    assert max(map(len, graph)) == 37 and k == 3724*scale
    assert all(j in graph[i] for i, j in witness)
    assert len(set(v for pair in witness for v in pair)) == 2*t
    assert list(components(0)) == [k] and m-k+1 == scale+1
    sizes = list(components(t))
    b, c, odd = sum(sizes), len(sizes), sum(s % 2 for s in sizes)
    assert (b, c, odd) == (3624*scale, 3599*scale, 3574*scale)
    assert sizes.count(2) == 25*scale and max(sizes) == 2
    limit = 1 - Fraction(2*c**9-odd**9-36*t*b**8, 2*k**9)
    assert limit < Fraction(998686, 10**6)
    print(f"scale={scale}, k={k}, m={m}, cycles={m-k+1}, leading bound={float(limit):.12f}")
    return limit


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert 27**2 - 4*1008 < 0
    assert len({example(s) for s in (1, 2, 7, 20)}) == 1
    print("PASS")
