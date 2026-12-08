"""Import pinned Foundry interface graphs or extract a closed decoder region for layout search."""

import argparse
import ast
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .layout_search import Link, Op, Port, Region, Time

CATALOG_COMMIT = "c0cce2c6eb39eb1935d244d30deb9d5b6754dc54"
CATALOG_DIGEST = "a7c4fb4141d65a270ed89fd392e692afcb135158027f3268e04f71d02e42c845"
DECODER_COMMIT = "c7400abba5e52920f48aaca090ba84a49b9768a0"
DECODER_SHA = "3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1"


def source_bytes(path):
    """The fingerprinted text blobs use LF in Git; support Windows checkouts."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def catalog(root):
    index = root / "progress/candidates.json"
    files = sorted((root / "records/latest/candidates").glob("*.json"))
    digest = hashlib.sha256()
    for path in sorted([index, *files]):
        digest.update(
            path.relative_to(root).as_posix().encode()
            + b"\0"
            + hashlib.sha256(source_bytes(path)).digest()
        )
    if digest.hexdigest() != CATALOG_DIGEST:
        raise ValueError("upstream catalogue fingerprint mismatch")
    declared = {c["id"] for c in json.loads(index.read_bytes())["candidates"]}
    if len(declared) != 42 or declared != {p.stem for p in files}:
        raise ValueError("incomplete catalogue")
    graphs = []
    for path in files:
        g = json.loads(path.read_bytes())
        ports = {}
        for node in g["nodes"]:
            c = node.get("contract") or {}
            ports[node["id"]] = {
                "kind": node["kind"],
                "reads": c.get("reader_ports", []),
                "writes": c.get("writer_ports", []),
                "epoch": c.get("identity_and_epoch"),
            }
        edges = [
            {k: e[k] for k in ("producer", "consumer", "kind")} for e in g["edges"]
        ]
        if any(e[k] not in ports for e in edges for k in ("producer", "consumer")):
            raise ValueError("dangling upstream edge")
        graphs.append(
            {
                "id": path.stem,
                "ports": ports,
                "edges": edges,
                "source_atoms": g["original_atom_union"],
                "original_graph_sha256": g["original_graph_sha256"],
                "source_file": path.relative_to(root).as_posix(),
            }
        )
    return {
        "commit": CATALOG_COMMIT,
        "scope": "upstream proposed regions and observable interfaces",
        "graphs": graphs,
    }


def decoder_spec(path, rows, output_layout):
    data = source_bytes(path)
    if hashlib.sha256(data).hexdigest() != DECODER_SHA:
        raise ValueError("unrecognized decoder source")
    tree = ast.parse(data)
    layer = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41DecoderLayer"
    )
    forward = next(
        n for n in layer.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    start = next(
        i
        for i, n in enumerate(forward.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "self.hc_post"
    )
    # The schema gives this checkpoint's output-port widths, in bytes per row.
    # Tensor edges, aliases and live-outs are derived from the source, not from a proposed placement.
    stages = iter(
        [
            ("attn_post", "hc_post", (40960,)),
            ("ffn_pre", "hc_pre", (10240, 16, 64, 16)),
            ("norm_and_cast", "rms_norm_cast", (10240, 20480)),
            ("moe", "mlp", (10240,)),
            ("ffn_post", "hc_post", (40960,)),
        ]
    )
    env, ops, external = {}, {}, {}
    for stmt in forward.body[start:]:
        if isinstance(stmt, ast.Return):
            liveouts = {env[x.id]: output_layout for x in stmt.value.elts}
            break
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            raise ValueError("unaccounted side effect")
        lhs = stmt.targets[0]
        if isinstance(stmt.value, ast.Name):
            env[lhs.id] = env[stmt.value.id]
            continue
        value = stmt.value
        name, method, widths = next(stages)
        if (
            not isinstance(value, ast.Call)
            or ast.unparse(value.func) != "self." + method
        ):
            raise ValueError("unknown call")
        symbols = [
            x.id
            for expr in [*value.args, *(k.value for k in value.keywords)]
            for x in ast.walk(expr)
            if isinstance(x, ast.Name) and x.id != "self"
        ]
        external[name] = list(dict.fromkeys(x for x in symbols if x not in env))
        ins = tuple(dict.fromkeys(env[x] for x in symbols if x in env))
        names = [t.id for t in lhs.elts] if isinstance(lhs, ast.Tuple) else [lhs.id]
        ports = tuple(
            Port(name + "." + sym, w) for sym, w in zip(names, widths, strict=True)
        )
        # Only row placement of hc_pre/hc_post is enumerated. Unmodified MoE and
        # norm keep their replicated interfaces. No latency or proof is invented.
        ops[name] = Op(
            name,
            ins,
            ports,
            Time(),
            Time() if method in ("hc_pre", "hc_post") else None,
            full_backend="unknown",
        )
        env.update((k, v.name) for k, v in zip(names, ports, strict=True))
    else:
        raise ValueError("missing declared live-outs")
    if list(stages):
        raise ValueError("missing decoder calls")
    region = Region("Ascend 910B1", rows, 8, tuple(ops.values()), liveouts, "unknown")
    return {
        "source": DECODER_COMMIT,
        "model_sha256": DECODER_SHA,
        "external_replicated_inputs": external,
        "setting": "no sequence parallel; same TP group; no recomputation or compressed transports",
        "region": asdict(region),
        "link": asdict(Link(region.sku, region.ranks, "unknown")),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    c = commands.add_parser("catalog")
    c.add_argument("root", type=Path)
    d = commands.add_parser("decoder")
    d.add_argument("source", type=Path)
    d.add_argument("--rows", type=int, required=True)
    d.add_argument("--liveout", choices=("replicated", "owned"), default="replicated")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    value = (
        catalog(args.root)
        if args.mode == "catalog"
        else decoder_spec(args.source, args.rows, args.liveout)
    )
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf8")
    else:
        print(text, end="")
