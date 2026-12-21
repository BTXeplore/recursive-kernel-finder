"""Online controller for the rooted shared-tree graph in shared-geometry.zh.md.

Run from this directory with Python 3. Example with one shared and one private
tree, and a switch from entry 0 to entry 1.

>>> ctrl = Controller(((1,), ()), ((0, 1), (1,)), (2, 1))
>>> path = [(0, "C", 0), (0, "D", 0), (0, "A", 1), (0, "GA", 1, 0),
...         (0, "K", 0), (1, "C", 0)]
>>> lines = [ctrl.step(v) for v in path]
>>> lines[1]
((0, 35, 0, 64), (64, 35, 0, 64))
"""


def _inputs(successors, groups, depths, root):
    edges = tuple(map(tuple, successors))
    trees = tuple(map(tuple, groups))
    depths = tuple(depths)
    n = len(edges)

    def entry(i):
        return type(i) is int and 0 <= i < n

    if not entry(root) or any(not entry(j) for row in edges for j in row):
        raise ValueError("root and successors must be entry indices")
    if len(depths) != n or any(type(s) is not int or s < 0 for s in depths):
        raise ValueError("supply one nonnegative integer depth per entry")
    choices = [[] for _ in edges]
    for label, group in enumerate(trees):
        if not group or not all(map(entry, group)):
            raise ValueError("each group needs valid entry indices")
        for i in set(group):
            choices[i].append(label)
    if not all(choices):
        raise ValueError("groups must cover all entries")
    seen, pending = {root}, [root]
    while pending:
        for j in edges[pending.pop()]:
            if j not in seen:
                seen.add(j)
                pending.append(j)
    if len(seen) != n:
        raise ValueError("all entries must be reachable from the root")
    return edges, choices, len(trees), depths


def _transitions(edges, choices):
    """Materialize the control vertices only. Tree prefixes are never unrolled."""
    graph = {}
    for i, row in enumerate(edges):
        pair = ((i, "C", 0), (i, "C", 1))
        graph[pair[0]] = graph[pair[1]] = frozenset(pair).union(
            (i, "D", g) for g in choices[i])
        pair = ((i, "K", 0), (i, "K", 1))
        graph[pair[0]] = graph[pair[1]] = frozenset(pair).union(
            (j, "C", 0) for j in row)
        for kind, following, labels in (("D", "A", choices[i]),
                                        ("A", "B", (0, 1)),
                                        ("B", "A", (0, 1))):
            for label in labels:
                first = (i, "G" + kind, label, 0)
                second = (i, "G" + kind, label, 1)
                graph[i, kind, label] = frozenset(
                    ((i, following, 0), (i, following, 1), first))
                graph[first] = graph[second] = frozenset((first, second, (i, "K", 0)))
    return graph


class Controller:
    """Execute given depths, for example the depths of a synthesized plan.

    successors[i] lists entries following i, possibly none. groups[g] is a
    nonempty set of entry indices. Repeated indices count once. Groups with identical
    members retain separate labels g. Depth counts the D action as step one.
    All three inputs may be one-shot iterables. No horizon is needed.
    """

    def __init__(self, successors, groups, depths, root=0):
        edges, choices, count, self.depths = _inputs(successors, groups, depths, root)
        self._graph = _transitions(edges, choices)
        self._allowed = frozenset(((root, "C", 0),))
        self._scale = 1 << (10 * (len(edges) + count)).bit_length()
        self._n = len(edges)
        self.depth = 0
        self._line = None

    @property
    def next_vertices(self):
        """Legal next vertex labels, initially just the root."""
        return self._allowed

    def _parameter(self, index):
        # Numerator over the common power-of-two denominator.
        return self._scale // 2 + index + 1

    def _project(self, kind, bit):
        # Intersect d*y = m*x + b with the request and join with the guard.
        m, b, d = self._line
        x, guard = (bit, 6) if kind == "A" else (5 - bit, -1)
        rise = bit * d - m * x - b
        m = rise if guard > x else -rise
        d *= abs(guard - x)
        self._line = m, bit * d - m * guard, d

    def step(self, vertex):
        """Return two integer homogeneous points (X, Y, 0, D) of the dual exit.

        Use (i, kind, k) with kind C, K, A, B for bit k or D for group k.
        The two check guards of action (i, a, k) are (i, "G"+a, k, 0/1).
        The first call must reveal (root, "C", 0). A bad vertex raises
        ValueError without changing the controller.
        """
        if (type(vertex) is not tuple or len(vertex) not in (3, 4)
                or type(vertex[0]) is not int or type(vertex[1]) is not str
                or any(type(k) is not int for k in vertex[2:])
                or vertex not in self._allowed):
            raise ValueError("expected the root or a legal successor")
        i, kind, k = vertex[:3]
        self._allowed = self._graph[vertex]
        scale = self._scale
        if kind == "K" or kind.startswith("G"):
            self.depth, self._line = 0, None
            if kind == "K":
                return (2, 0, 0, 1), (2, 1, 0, 1)
            if kind == "GD":
                p = (7 * scale, self._parameter(self._n + k), 0, scale)
            else:
                p = (6 if kind == "GA" else -1, k, 0, 1)
            return p, (2, 10 + i, 0, 1)

        if kind == "C":
            self.depth = 0
            self._line = self._parameter(i), 0, scale
        elif self.depth < self.depths[i]:
            if kind == "D":
                self._line = 0, self._parameter(self._n + k), scale
            else:
                self._project(kind, k)
            self.depth += 1
        m, b, d = self._line
        return (0, b, 0, d), (d, b + m, 0, d)
