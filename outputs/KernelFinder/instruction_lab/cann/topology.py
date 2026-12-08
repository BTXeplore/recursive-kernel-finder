"""Recover closed, straight-line pattern DSL chains. Never join separate control-flow arms."""
from collections import defaultdict


def identifier(value):
    return value.get("ref") or value.get("literal")


def recover(item):
    groups = defaultdict(list)
    for f in item.get("topology_fragments", []):
        if f["op"] in {"declare_node", "declare_output", "declare_outputs", "ordered_producers"}:
            groups[tuple(f["chain"])].append(f)
    for chain, facts in sorted(groups.items()):
        nodes, edges, roots, unresolved = {}, [], [], []
        for f in facts:
            args = f["args"]
            key = identifier(args[0]) if args else None
            if not key:
                unresolved.append("nonliteral graph symbol")
                continue
            if f["op"] == "declare_node":
                if len(args) < 2 or key in nodes:
                    unresolved.append("indirect or repeated node predicate")
                    continue
                nodes[key] = args[1:]
            elif f["op"] == "ordered_producers" and len(args) == 2 and "ordered" in args[1]:
                for i, arg in enumerate(args[1]["ordered"]):
                    parent = identifier(arg)
                    if parent:
                        edges.append([parent, key, i])
                    else:
                        unresolved.append("indirect predecessor")
            elif f["op"] == "declare_output":
                roots.append(key)
            else:
                unresolved.append("dynamic inputs or output list")
        if not roots or not nodes:
            unresolved.append("partial chain without declared root or nodes")
        if set(roots) - nodes.keys() or any(a not in nodes or b not in nodes for a, b, _ in edges):
            unresolved.append("graph symbol declared elsewhere")
        # Detect cycles and ensure every symbol contributes to a declared output.
        left = set(nodes)
        while ready := {x for x in left if not any(a in left and b == x for a, b, _ in edges)}:
            left -= ready
        if left:
            unresolved.append("cycle")
        connected = set(roots)
        while following := {a for a, b, _ in edges if b in connected} - connected:
            connected.update(following)
        if set(nodes) - connected:
            unresolved.append("disconnected from declared outputs")
        yield {"byte_span": chain, "facts": len(facts), "nodes": nodes, "edges": edges, "outputs": roots,
               "lines": [min(f["span"][0] for f in facts), max(f["span"][1] for f in facts)],
               "status": "unresolved" if unresolved else "closed_symbolic_topology",
               "unresolved": sorted(set(unresolved)), "equivalence": "unresolved",
               "port_scope": "predecessor-list ordinal only; concrete producer ports and match predicates unresolved"}
