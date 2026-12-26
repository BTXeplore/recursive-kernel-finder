"""Exact one-slot bilinear synthesis over GF(2).

Produce x^T A y, save at most one bit x^T T y and then learn which ONE
reader B is required. Inputs remain readable, old outputs do not. Linear
operations are free. Count products of left and right linear forms. All
coefficients are fixed independently of the data.

For fixed T, partition prefix products by whether they decode to A alone,
to T alone, or to both. If the shared group sums to C, the minimum is

    min_C rank(A+C) + rank(T+C) + rank(C).

Each group needs at least its matrix rank and separate factorizations
attain the sum. The continuation costs min(rank(B), rank(B+T)). Moving
the T-only products to just those branches using T never increases the
worst total. Thus the optimum is exactly the minimum over all C of

    rank(A+C) + rank(C) + max_B min(rank(B), rank(B+C)).

The solver can even restrict to shortest prefixes. If the first two
ranks sum to more than rank(A), C and A+C share a nonzero column direction
u or a nonzero row direction (otherwise the sum has full combined rank).
In the column case take l(u)=1 and replace C by C+u*l*C. Its rank drops
by one, the column space of A+C does not grow, and each reader costs at
most one more. Transpose for the row case and repeat. The verifier checks
the unrestricted minimum independently, including possible prepayment.
"""


def _bits(bits, n):
    if (type(bits) is not list or len(bits) != n
            or any(type(x) is not int or x not in (0, 1) for x in bits)):
        raise ValueError(f"expected {n} binary integers")


def _shape(matrix):
    if (type(matrix) is not list or not matrix or type(matrix[0]) is not list
            or not matrix[0] or len(matrix) * len(matrix[0]) > 16):
        raise ValueError("expected a nonempty matrix with at most 16 entries")
    for row in matrix:
        _bits(row, len(matrix[0]))
    return len(matrix), len(matrix[0])


def _pack(matrix):
    return sum(x << (i * len(row) + j)
               for i, row in enumerate(matrix) for j, x in enumerate(row))


def _matrix(mask, rows, cols):
    return [[(mask >> (i * cols + j)) & 1 for j in range(cols)] for i in range(rows)]


def _problem(first, readers):
    rows, cols = _shape(first)
    if (type(readers) is not list or not 1 <= len(readers) <= 64
            or any(_shape(b) != (rows, cols) for b in readers)):
        raise ValueError("expected 1..64 reader matrices matching the first shape")
    return rows, cols, _pack(first), [_pack(b) for b in readers]


def _products(mask, rows, cols):
    """Peel a pivot column times a pivot row, dropping one rank per step."""
    matrix = _matrix(mask, rows, cols)
    products = []
    while any(map(any, matrix)):
        right = next(row for row in matrix if any(row))
        j = right.index(1)
        left = [row[j] for row in matrix]
        products.append([left, right])
        matrix = [[x ^ (u & v) for x, v in zip(row, right)]
                  for u, row in zip(left, matrix)]
    return products


def synthesize(first, readers):
    """Return a minimum worst-case schedule with GF(2) coefficient vectors.

    Accept rectangular matrices of 1..16 binary integer entries and
    1..64 readers. Ties prefer the lowest row-major mask, starting at zero.
    """
    rows, cols, a, goals = _problem(first, readers)
    # Removing the first row after eliminating its pivot leaves a smaller mask.
    ranks = [0] * (1 << (rows * cols))
    for m in range(1, len(ranks)):
        row, rest = m & ((1 << cols) - 1), m >> cols
        pivot = row & -row
        if pivot:
            for shift in range(0, rest.bit_length(), cols):
                if rest & (pivot << shift):
                    rest ^= row << shift
        ranks[m] = ranks[rest] + int(bool(row))

    choices = (c for c in range(len(ranks)) if ranks[c] + ranks[a ^ c] == ranks[a])
    targets = set(goals)
    extra, cache = min((max(min(ranks[b], ranks[b ^ c]) for b in targets), c)
                       for c in choices)
    common = _products(cache, rows, cols)
    own = _products(a ^ cache, rows, cols)
    prefix = dict(products=common + own, output=[1] * ranks[a],
                  save=[1] * len(common) + [0] * len(own))
    branches = []
    for b in goals:
        use = int(ranks[b ^ cache] < ranks[b])
        branches.append(dict(use_cache=use, products=_products(b ^ (use * cache), rows, cols)))
    cost = ranks[a] + extra
    return dict(domain="GF(2)", cost=cost, lower=cost, upper=cost,
                no_cache_cost=ranks[a] + max(ranks[b] for b in goals),
                cache=_matrix(cache, rows, cols), prefix=prefix, branches=branches,
                examined_shared=len(ranks), can_dispatch=False, authorizes_speed_claim=False)


def _keys(obj, *keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError("expected exactly " + ", ".join(keys))


def _validate(certificate):
    _keys(certificate, "domain", "cost", "lower", "upper", "no_cache_cost", "cache",
          "prefix", "branches", "examined_shared", "can_dispatch", "authorizes_speed_claim")
    if (certificate["domain"] != "GF(2)" or certificate["can_dispatch"] is not False
            or certificate["authorizes_speed_claim"] is not False):
        raise ValueError("only an offline GF(2) certificate is supported")
    rows, cols = _shape(certificate["cache"])
    prefix, branches = certificate["prefix"], certificate["branches"]
    _keys(prefix, "products", "output", "save")
    if type(branches) is not list or not 1 <= len(branches) <= 64:
        raise ValueError("expected 1..64 branches")
    for branch in branches:
        _keys(branch, "products", "use_cache")
        _bits([branch["use_cache"]], 1)
    for step in [prefix, *branches]:
        products = step["products"]
        if type(products) is not list or len(products) > 2 * min(rows, cols):
            raise ValueError("product count exceeds the direct computation bound")
        for term in products:
            if type(term) is not list or len(term) != 2:
                raise ValueError("expected a pair of factors")
            _bits(term[0], rows)
            _bits(term[1], cols)
            if not all(map(any, term)):
                raise ValueError("zero product")
    for key in ("output", "save"):
        _bits(prefix[key], len(prefix["products"]))
    n = len(prefix["products"]) + max(len(b["products"]) for b in branches)
    for key in ("cost", "lower", "upper", "no_cache_cost", "examined_shared"):
        if type(certificate[key]) is not int:
            raise ValueError("invalid count")
    if (not n == certificate["cost"] == certificate["lower"] == certificate["upper"]
            or certificate["examined_shared"] != 1 << (rows * cols)):
        raise ValueError("inconsistent certificate counts")
    return rows, cols


def _dot(a, b):
    return sum(x & y for x, y in zip(a, b)) & 1


def _run(certificate, left, right, branch):
    prefix = certificate["prefix"]

    def products(step):
        return [_dot(left, u) & _dot(right, v) for u, v in step["products"]]

    terms = products(prefix)
    first = _dot(terms, prefix["output"])
    cache = _dot(terms, prefix["save"])
    suffix = certificate["branches"][branch]
    reader = (suffix["use_cache"] & cache) ^ (sum(products(suffix)) & 1)
    return dict(first=first, cache=cache, reader=reader)


def execute(certificate, left, right, branch):
    """Evaluate one path. Use verify to check the contract and optimality."""
    rows, cols = _validate(certificate)
    _bits(left, rows)
    _bits(right, cols)
    if type(branch) is not int or not 0 <= branch < len(certificate["branches"]):
        raise ValueError("invalid reader index")
    return _run(certificate, left, right, branch)


def _rank(mask, cols):
    """Independent row-basis elimination for checking the lower bound."""
    pivots = {}
    while mask:
        row, mask = mask & ((1 << cols) - 1), mask >> cols
        while row:
            j = row.bit_length()
            if j not in pivots:
                pivots[j] = row
                break
            row ^= pivots[j]
    return len(pivots)


def verify(first, readers, certificate):
    """Replay basis inputs and check every possible shared matrix. Raise on failure."""
    rows, cols, a, goals = _problem(first, readers)
    if (_validate(certificate) != (rows, cols)
            or len(certificate["branches"]) != len(goals)):
        raise ValueError("problem dimensions differ")
    # Bilinearity makes these unit-vector pairs a complete behavioral test.
    for i in range(rows):
        for j in range(cols):
            left = [int(t == i) for t in range(rows)]
            right = [int(t == j) for t in range(cols)]
            for branch, goal in enumerate(readers):
                result = _run(certificate, left, right, branch)
                if result != dict(first=first[i][j], cache=certificate["cache"][i][j],
                                  reader=goal[i][j]):
                    raise ValueError("incorrect prefix, cache, or reader")

    ranks = [_rank(m, cols) for m in range(1 << (rows * cols))]
    if certificate["no_cache_cost"] != ranks[a] + max(ranks[b] for b in goals):
        raise ValueError("incorrect no-cache comparator")
    for shared, rank in enumerate(ranks):
        paid = rank + ranks[a ^ shared]
        if paid >= certificate["cost"]:
            continue
        if all(min(ranks[b], ranks[b ^ shared]) + paid < certificate["cost"] for b in goals):
            raise ValueError("strictly cheaper shared representation exists")
    return True


def demo():
    """Return a certificate for A=ax+by+cz and three possible readers."""
    first = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    readers = [[[0, 0, 1], [0, 1, 0], [0, 0, 0]],
               [[1, 0, 0], [0, 0, 1], [0, 0, 0]],
               [[1, 0, 0], [0, 1, 0], [1, 0, 0]]]
    certificate = synthesize(first, readers)
    verify(first, readers, certificate)
    return certificate
