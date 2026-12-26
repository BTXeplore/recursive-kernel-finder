"""按实测 G-R（整数 ns）压缩历史上下文。仅对输入的有限表保证最优。

增删、替换样本后再次 solve 即可。每行目标可见，所有行共用列编码。
冲突边的证人是该对列误选损失下界最大的行，平手取首行。证书可转 JSON。
最小性由独立集覆盖的容斥和检验，不依赖着色搜索。适合约 4 到 12 列。
"""


def _width(rows, tau):
    if type(tau) is not int or tau < 0:
        raise ValueError("tau must be a nonnegative integer")
    if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
        raise ValueError("expected a list of rows")
    n = len(rows[0]) if rows else 0
    if any(len(row) != n or any(type(d) is not int for d in row) for row in rows):
        raise ValueError("expected a rectangular integer table")
    return n


def _conflicts(rows, tau, n):
    edges = [0] * n
    witnesses = []
    for i in range(n):
        for j in range(i + 1, n):
            best = tau
            for x, row in enumerate(rows):
                a, b = row[i], row[j]
                if (a > best and b < -best) or (a < -best and b > best):
                    best, target = min(abs(a), abs(b)), x
            if best > tau:
                edges[i] |= 1 << j
                edges[j] |= 1 << i
                witnesses.append(dict(left=i, right=j, row=target, loss=best))
    return edges, witnesses


def _color(edges):
    """逐点尝试所有可用旧色和一种新色，已有更好上界时剪枝。"""
    n = len(edges)
    best = list(range(n))
    limit = n
    colors = [-1] * n
    groups = []

    def visit(left):
        nonlocal best, limit
        if len(groups) >= limit:
            return
        if not left:
            limit, best = len(groups), colors[:]
            return
        # 优先选已有最多种邻色的点。
        def priority(i):
            return (sum(bool(edges[i] & g) for g in groups),
                    (edges[i] & left).bit_count())

        i = max((j for j in range(n) if colors[j] < 0), key=priority)
        bit = 1 << i
        for c, group in enumerate(groups):
            if not edges[i] & group:
                groups[c], colors[i] = group | bit, c
                visit(left ^ bit)
                groups[c] = group
        if len(groups) + 1 < limit:
            colors[i] = len(groups)
            groups.append(bit)
            visit(left ^ bit)
            groups.pop()
        colors[i] = -1

    visit((1 << n) - 1)
    ids = {}
    return [ids.setdefault(c, len(ids)) for c in best]


def _policy(rows, labels, k):
    actions, loss = [], 0
    for row in rows:
        g, r = [0] * k, [0] * k
        for c, delta in zip(labels, row):
            g[c] = max(g[c], delta)
            r[c] = max(r[c], -delta)
        actions.append(["g" if a <= b else "r" for a, b in zip(g, r)])
        for a, b in zip(g, r):
            loss = max(loss, min(a, b))
    return actions, loss


def _lower_bound(edges, k):
    """terms[j] 按大小 j 汇总带符号的 I(S)^(k-1)，I 是含空集的独立集数。

    容斥消去所有未覆盖全体顶点的有序独立集组。覆盖等价于可着色，
    重叠的点任选覆盖它的一色即可。总和为零就排除了少一色的方案。
    """
    if not k:
        return None  # 没有上下文，零类已是下界
    n = len(edges)
    counts = [1] * (1 << n)
    terms = [0] * (n + 1)
    for s in range(1 << n):
        if s:
            bit = s & -s
            rest = s ^ bit
            counts[s] = counts[rest] + counts[rest & ~edges[bit.bit_length() - 1]]
        j = s.bit_count()
        term = counts[s] ** (k - 1)
        terms[j] += -term if (n - j) % 2 else term
    return dict(colors=k - 1, terms=terms)


def solve(rows, tau):
    """返回最少类数的一个分区。类内逐行最小化最坏损失，平手选 g。

    labels 按列首次出现连续编号。actions[x][labels[h]] 是目标 x、
    历史 h 的动作。loss 是全表最大实际误选 ns。空表按零列处理。
    """
    n = _width(rows, tau)
    edges, witnesses = _conflicts(rows, tau, n)
    labels = _color(edges)
    k = len(set(labels))
    actions, loss = _policy(rows, labels, k)
    return dict(labels=labels, actions=actions, loss=loss, witnesses=witnesses,
                minimality=_lower_bound(edges, k))


def _same(a, b):
    # JSON 中 true 和 1 是不同的数据。
    if type(a) is not type(b):
        return False
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in b)
    if isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def verify(rows, tau, cert):
    """核验任一连续编号的最优分区及其证书，不调用 solve 或着色搜索。"""
    try:
        n = _width(rows, tau)
    except ValueError:
        return False
    if type(cert) is not dict or type(cert.get("labels")) is not list:
        return False
    labels = cert["labels"]
    if len(labels) != n or any(type(c) is not int for c in labels):
        return False
    k = len(set(labels))
    if set(labels) != set(range(k)):
        return False
    actions, loss = _policy(rows, labels, k)
    if loss > tau:
        return False
    edges, witnesses = _conflicts(rows, tau, n)
    proof = _lower_bound(edges, k)
    if proof and sum(proof["terms"]) != 0:
        return False
    return _same(cert, dict(labels=labels, actions=actions, loss=loss,
                            witnesses=witnesses, minimality=proof))
