"""Exact finite-field research model. Counts products, never device latency.

A row is a nonnegative bit mask over F2. A space is a tuple of basis rows.
A stage is (requested rows, capacity AFTER delivery). See README.md for the
information and storage contracts. The comparison ignores all linear work.
"""
from dataclasses import dataclass
from itertools import chain


def require(test, message):
    if not test:
        raise ValueError(message)


def span(*spaces):
    """Reduced echelon basis with descending pivot positions."""
    basis = []
    for x in chain.from_iterable(spaces):
        require(type(x) is int and x >= 0, "expected a nonnegative bit mask")
        for y in basis:
            x = min(x, x ^ y)
        if x:
            basis = sorted([min(y, y ^ x) for y in basis] + [x], reverse=True)
    return tuple(basis)


def meet(a, b):
    """Each dependent row carries a relation between a and b."""
    pivots, common = {}, []
    for x, y in [(u, u) for u in a] + [(v, 0) for v in b]:
        while x:
            p = x.bit_length()
            if p not in pivots:
                pivots[p] = (x, y)
                break
            row, tag = pivots[p]
            x, y = x ^ row, y ^ tag
        if not x and y:
            common.append(y)
    return span(common)


def capacity(k):
    require(type(k) is int and k >= 0, "invalid capacity")
    return k


def complement(old, target):
    """Return actual rows to buy, not only a rank difference."""
    current = span(old)
    for x in target:
        new = span(current, (x,))
        if len(new) > len(current):
            yield x
            current = new


def retain(available, future, k):
    """Adapt to nested future prefixes. No future capacities are inspected."""
    k = capacity(k)
    prefix = saved = ()
    for rows in future:
        if len(saved) == min(k, len(available)):
            break
        prefix = span(prefix, rows)
        useful = meet(available, prefix)
        saved = span(saved, tuple(complement(saved, useful))[:k-len(saved)])
    return saved


def schedule(start, stages):
    """Primal witness. Only requested directions need be bought."""
    demands = [span(w) for w, _ in stages]
    history = []
    cache = span(start)
    for i, (_, k) in enumerate(stages):
        purchases = tuple(complement(cache, demands[i]))
        cache = retain(span(cache, purchases), demands[i+1:], k)
        history.append((purchases, cache))
    return tuple(history)


def check_schedule(start, stages, history):
    cache, cost = span(start), 0
    for (w, k), (buys, keep) in zip(stages, history, strict=True):
        live = span(cache, buys)
        require(span(live, w, keep) == live, "unavailable output or retained row")
        require(len(keep) <= capacity(k), "cache overflow")
        cache = span(keep)
        cost += len(buys)
    return cost


def cut_bound(start, stages):
    """Dual certificate: optimize over every contiguous partition by DP."""
    source = span(start)
    best = [(0, ())]
    for t in range(1, len(stages)+1):
        rows, options = (), []
        for j in reversed(range(t)):
            rows = span(rows, stages[j][0])
            if j:
                value, cuts = best[j]
                options.append((value + len(rows) - capacity(stages[j-1][1]), cuts+(j,)))
            else:
                options.append((len(span(source, rows))-len(source), ()))
        best.append(max(options))
    return best[-1]


@dataclass(frozen=True)
class Frontier:
    """Canonical function F(U) = max_a {offset + dim(space + U)}.

    Valid for a fixed initial cache. Appending a request updates an offline
    optimum; it does not choose a physical cache without future knowledge.
    """
    terms: tuple

    @classmethod
    def start(cls, cache=()):
        a = span(cache)
        return cls(((-len(a), a),))

    def value(self, rows=()):
        return max(b + len(span(a, rows)) for b, a in self.terms)

    def append(self, rows, k):
        k = capacity(k)
        terms = [(b, span(a, rows)) for b, a in self.terms]
        terms.append((max(b+len(a) for b, a in terms) - k, ()))
        # Subspaces are nested. Equal-dimensional spaces are identical.
        kept = []
        for b, a in sorted(set(terms), key=lambda x: (len(x[1]), -x[0])):
            if kept and b+len(a) <= kept[-1][0]+len(kept[-1][1]):
                continue
            while kept and kept[-1][0] <= b:
                kept.pop()
            kept.append((b, a))
        return Frontier(tuple(kept))

    def incremental(self):
        m = self.value()
        return tuple((b-m, a) for b, a in self.terms)


def golden(x, n):
    """Right multiplication by n golden blocks J = [[0,1],[1,1]]."""
    require(0 <= x < 1 << (2*n), "row outside core domain")
    evens = ((1 << (2*n))-1)//3
    return ((x & evens) << 1) ^ (x & (evens << 1)) ^ ((x >> 1) & evens)


def core_choice(n, stages):
    """Choose an F4 basis adapted to all future prefixes, in first-use order."""
    require(type(n) is int and n > 0, "positive number of blocks required")
    basis, closure = [], ()
    for x in chain(*(w for w, _ in stages), (1 << i for i in range(2*n))):
        y = golden(x, n)
        if span(closure, (x,)) != closure:
            basis.append(x)
            closure = span(closure, (x, y))
    require(len(basis) == n, "invalid extension basis")
    return tuple(basis)


def joint_bound(n, first_k, stages):
    """Include the cost of the initial core even if its plan is not fixed."""
    k = capacity(first_k)
    # Charge for cutting at j and covering all later stages, empty at j.
    # Backward DP avoids solving every suffix as a separate problem.
    m = len(stages)
    tails = [0]*(m+1)
    for j in reversed(range(1, m)):
        block = ()
        price = 0
        for end in range(j+1, m+1):
            block = span(block, stages[end-1][0])
            price = max(price, len(block)+tails[end])
        tails[j] = price-capacity(stages[j-1][1])
    prefix, best = (), 3*n
    for i, (rows, _) in enumerate(stages, 1):
        prefix = span(prefix, rows)
        q = len(span(prefix, (golden(x, n) for x in prefix)))//2
        first = 3*n + len(prefix) - min(k, q)
        best = max(best, first+tails[i])
    return best


def certify(n, first_k, stages):
    basis = core_choice(n, stages)
    initial = basis[:capacity(first_k)]
    steps = schedule(initial, stages)
    work = check_schedule(initial, stages, steps)
    lower, cuts = cut_bound(initial, stages)
    f = Frontier.start(initial)
    for w, k in stages:
        f = f.append(w, k)
    require(work == lower == f.value(), "fixed-cache bounds disagree")
    require(work+3*n == joint_bound(n, first_k, stages), "joint lower bound not met")
    return dict(initial=initial, total=work+3*n, extra=work, cuts=cuts, steps=steps)


if __name__ == "__main__":
    for m in (1, 2, 4, 8):
        print("pairs", m)
        for word in ("XY"*m, "X"*m+"Y"*m):
            stages = [((1, 4) if c == "X" else (2, 8), 2) for c in word]
            result = certify(2, 2, stages)
            print(word, "total", result["total"], "extra", result["extra"], "cuts", result["cuts"])
