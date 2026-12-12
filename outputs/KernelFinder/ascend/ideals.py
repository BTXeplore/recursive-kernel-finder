"""Linear extensions and legal fusions via downward-closed sets of finished nodes."""
from collections import defaultdict
from math import comb


def search(ir, outputs, elements, max_kernels, stage_cap, work_limit):
    """Count exactly, solve the logical-port objective, and return a legal witness.

    A boundary is determined by a prefix ideal, not by its internal order.
    A path through k strictly nested ideals represents k launches. The kernel
    does not reorder a reduction. Each input operand retains its expression order.
    """
    nodes = ir["steps"]
    n = len(nodes)
    names = [s["name"] for s in nodes]
    cap = n if max_kernels is None else min(n, max_kernels)
    width = n if stage_cap is None else min(n, stage_cap)
    if cap < 1 or width < 1 or work_limit < 1:
        raise ValueError("invalid DAG budget")
    if cap * width < n:
        raise ValueError("no feasible schedule with these limits")
    bits = {name: 1 << i for i, name in enumerate(names)}
    deps = [sum(bits.get(r, 0) for r in s["uses"]) for s in nodes]
    required = set(outputs)
    passthrough = required & ir["input_axes"].keys()
    children = defaultdict(int)
    for i, step in enumerate(nodes):
        for r in step["uses"]:
            children[r] |= 1 << i
    full = (1 << n) - 1
    cost = {x: size * 4 for x, size in elements.items()}
    work = 0

    def charge():
        nonlocal work
        work += 1
        if work > work_limit:
            raise ValueError("incomplete ideal search, increase --work-limit")

    # Count linear extensions by advancing a single ready node in every order.
    # Keep one layer of the subset lattice alive at a time.
    layer = {0: 1}
    successors = {}
    for _ in range(n):
        following = defaultdict(int)
        for done, count in layer.items():
            ready = []
            for j, dep in enumerate(deps):
                bit = 1 << j
                if not done & bit and done & dep == dep:
                    charge()
                    following[done | bit] += count
                    ready.append(done | bit)
            successors[done] = ready
        layer = following
    linear = layer[full]

    # Each order admits exactly the same set of compositions of n. Cap each
    # part by width and use sliding sums to count in O(n * cap) operations.
    f = [1] + [0]*n
    compositions = 0
    for _ in range(cap):
        new = [0]*(n+1)
        window = 0
        for i in range(1, n+1):
            window += f[i-1]
            if i > width:
                window -= f[i-width-1]
            new[i] = window
        compositions += new[n]
        f = new
    info = dict(orders=linear, count=linear * sum(comb(n-1, k) for k in range(cap)),
                feasible=linear * compositions, ideals=len(successors)+1)

    if width == n:
        # All external inputs must be read and outputs written at least once.
        return (tuple(names),), {**info, "work": work}

    def segment(left, right):
        stage = tuple(x for x in names if (left ^ right) & bits[x])
        reads = {r for x in stage for r in nodes[bits[x].bit_length()-1]["uses"]
                 if not (left ^ right) & bits.get(r, 0)}
        writes = {x for x in stage if x in required or children[x] & (full ^ right)}
        if left == 0:
            reads.update(passthrough)
            writes.update(passthrough)
        return stage, sum(cost[x] for x in reads) + sum(cost[x] for x in writes)

    # For identical (completed-set, launches-used), the suffix sees identical
    # crossing values. A more expensive prefix can never recover the difference.
    states = {0: (0, ())}
    best = None
    for launched in range(1, cap+1):
        following = {}
        for done, (prefix, path) in states.items():
            frontier = {done}
            for _ in range(width):
                ends = set()
                for x in frontier:
                    for y in successors.get(x, ()):
                        charge()
                        ends.add(y)
                if not ends:
                    break
                for end in ends:
                    if n - end.bit_count() > (cap-launched)*width:
                        continue
                    stage, traffic = segment(done, end)
                    proposal = prefix+traffic, path+(stage,)
                    if end == full:
                        if best is None or proposal < best:
                            best = proposal
                    elif end not in following or proposal < following[end]:
                        following[end] = proposal
                frontier = ends
        states = following
        if not states:
            break
    if best is None:
        raise ValueError("no feasible schedule")
    return best[1], {**info, "work": work, "logical_port_bytes": best[0]}
