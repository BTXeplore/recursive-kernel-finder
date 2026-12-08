"""Small-graph independent oracle: contract each subset and topologically sort the quotient."""
from itertools import combinations


def all_regions(g):
    producer = {ref: i for i, n in enumerate(g.nodes) for ref in n.ports()}
    edges = [(producer[ref], i, ref) for i, n in enumerate(g.nodes) for ref in n.inputs if ref in producer]
    answer = {}
    for size in range(1, len(g.nodes) + 1):
        for members in combinations(range(len(g.nodes)), size):
            region = set(members)
            components = [{i} for i in members]
            for a, b, _ in edges:
                if a in region and b in region:
                    merged = set.union(*(v for v in components if {a, b} & v))
                    components = [v for v in components if not {a, b} & v] + [merged]
            if len(components) != 1:
                continue
            quotient = {i: -1 if i in region else i for i in range(len(g.nodes))}
            deps = {i: set() for i in quotient.values()}
            for a, b, _ in edges:
                x, y = quotient[a], quotient[b]
                if x != y:
                    deps[y].add(x)
            while free := {v for v, incoming in deps.items() if not incoming}:
                deps = {v: incoming - free for v, incoming in deps.items() if v not in free}
            if deps:
                continue
            produced = {ref for i in members for ref in g.nodes[i].ports()}
            inputs = {p for i in members for p in g.nodes[i].inputs} - produced
            outputs = (produced & set(g.outputs)) | {p for a, b, p in edges if a in region and b not in region}
            answer[members] = (inputs, outputs, sum(g.values[p].nbytes for p in inputs | produced))
    return answer
