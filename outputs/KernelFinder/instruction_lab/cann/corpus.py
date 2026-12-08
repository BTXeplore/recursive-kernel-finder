"""Inventory every tracked entry, then index declarations and evidence from pinned source."""
import argparse
import ast
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import warnings

from .records import DATA, digest, read, write_json, write_rows

CPP = {".cc", ".cpp", ".cxx", ".c", ".h", ".hh", ".hpp", ".hxx", ".inc", ".cu"}
DOC = {".md", ".rst", ".adoc", ".pdf", ".docx"}
FUSION = re.compile(rb"fus(?:ion|ed?)|decompos|pattern|rewrite|" + "融合|图优化|分解".encode(), re.I)
SIGNAL = re.compile(rb"(?:fusion|decompos\w*|pattern)[_\s]*(?:pass|pattern|rule|registry)|(?:REG\w*|REGISTER\w*)(?:FUSION|DECOMPOS|PASS)|(?:Graph|Pattern)Pass\b|DefinePatterns|MeetRequirements|ToSubgraphBoundary|graph[_ ]?rewrite", re.I)
REG = re.compile(rb"\b((?:REG(?:ISTER)?|IMPL)_[A-Za-z_0-9]*(?:PASS|PATTERN|FUSION)[A-Za-z_0-9]*)\s*\(\s*([^()\r\n]{1,240})")
CPP_QUERY = """
(function_definition) @fn
(call_expression) @call
(class_specifier name: (_) @class)
(struct_specifier name: (_) @class)
(preproc_def name: (_) @macro)
(preproc_function_def name: (_) @macro)
"""
CALL_TAGS = {
    "pattern": r"Pattern|SetInputs|AddOpDesc|BuildAddChain|Build.*Node|CreateInput|Capture",
    "ports": r"Edge|Boundary|Outputs?|Consumer|Producer|InputDesc|PortIndex|BuildAndReset",
    "constraint": r"Shape|Dtype|DataType|Precision|Format|Platform|Version|Stream|Epsilon|[Tt]iling|UBSize",
    "replacement": r"Replac|Relink|Rewire|RemoveNode|Fuse|Fusion",
    "test": r"EXPECT_|ASSERT_|TEST",
}
CALL_TAGS = {k: re.compile(v) for k, v in CALL_TAGS.items()}
LITERAL = re.compile(rb'^[A-Za-z_][A-Za-z0-9_:]{0,100}$')


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def tracked(repo, rev):
    result = []
    for entry in git(repo, "ls-tree", "-rz", rev).split(b"\0"):
        if entry:
            header, path = entry.split(b"\t", 1)
            mode, kind, oid = header.decode().split()
            result.append((path.decode(), mode, kind, oid))
    return result


def blobs(repo, oids):
    # A real input file avoids the Windows pipe deadlock of writing while Git returns a large blob.
    with tempfile.TemporaryFile() as requests:
        for oid in oids:
            requests.write(oid.encode() + b"\n")
        requests.seek(0)
        with subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                              stdin=requests, stdout=subprocess.PIPE) as process:
            for expected in oids:
                oid, kind, size = process.stdout.readline().split()
                if oid.decode() != expected or kind != b"blob":
                    raise ValueError(f"missing pinned blob {expected}")
                data = process.stdout.read(int(size))
                if len(data) != int(size) or process.stdout.read(1) != b"\n":
                    raise ValueError(f"short pinned blob {expected}")
                yield expected, data
            if process.wait():
                raise RuntimeError("git cat-file failed")


def roles_for(path):
    low = "/" + path.lower()
    ext = PurePosixPath(low).suffix
    roles = []
    for name, expression in (
        ("test", r"/(?:tests?|st|ut|testcases?|fixtures?)/|/test[_./]|_test\.|unittest|/golden"),
        ("example", r"/(?:examples?|samples?)/"),
        ("pass", r"fusion.?pass|decompos.*pass|pass.*fusion|graph[_/]fusion|pattern.*pass|/passes?/|_pass[./]"),
        ("registry", r"regist(?:er|ry|ration)"),
        ("design", r"/(?:docs?|design|specs?)/"),
        ("kernel", r"/(?:op_kernel|kernel[s_]?)/"),
        ("tiling", r"tiling"),
        ("schedule", r"schedul|/task[_/]"),
        ("memory", r"buffer|memory|workspace"),
    ):
        if re.search(expression, low):
            roles.append(name)
    if ext in DOC and "design" not in roles:
        roles.append("design")
    return roles


def last_name(node):
    while node is not None:
        child = node.child_by_field_name("declarator") or node.child_by_field_name("field") or node.child_by_field_name("name")
        if child is None:
            return node.text.decode("utf-8", "replace").rsplit("::", 1)[-1][:140]
        node = child
    return ""


def span(node):
    return [node.start_point.row + 1, node.end_point.row + 1, digest(node.text)]


def term(node):
    """Recover literal DSL operands, retaining unresolved symbolic references."""
    if node.type in ("identifier", "qualified_identifier", "field_identifier"):
        return {"ref": node.text.decode("utf-8", "replace")}
    if node.type == "string_literal" and LITERAL.fullmatch(node.text[1:-1]):
        return {"literal": node.text[1:-1].decode()}
    if node.type == "number_literal" and node.text.isdigit():
        return {"integer": int(node.text)}
    if node.type == "initializer_list":
        return {"ordered": [term(child) for child in node.named_children]}
    return {"unresolved_ast": node.type, "span": span(node)}


class StructuralIndex:
    def __init__(self):
        import tree_sitter_cpp
        from tree_sitter import Language, Parser, Query, QueryCursor
        lang = Language(tree_sitter_cpp.language())
        self.parser = Parser(lang)
        self.query = Query(lang, CPP_QUERY)
        self.cursor = QueryCursor

    def cpp(self, data):
        root = self.parser.parse(data).root_node
        found = self.cursor(self.query).captures(root)
        fns = [[last_name(n.child_by_field_name("declarator")), *span(n)] for n in found.get("fn", [])]
        calls = []
        topology = []
        for n in found.get("call", []):
            name = last_name(n.child_by_field_name("function"))
            args = n.child_by_field_name("arguments")
            operation = {"AddOpDesc": "declare_node", "SetInputs": "ordered_producers",
                         "SetOutput": "declare_output", "SetOutputs": "declare_outputs",
                         "AddEdgeAndUpdatePeerDesc": "connect_ports",
                         "CaptureTensor": "capture_port"}.get(name)
            if operation and args:
                chain = n
                while (chain.parent is not None and chain.parent.type == "field_expression" and
                       chain.parent.parent is not None and chain.parent.parent.type == "call_expression"):
                    chain = chain.parent.parent
                topology.append({"op": operation, "args": [term(a) for a in args.named_children],
                                 "span": span(n), "chain": [chain.start_byte, chain.end_byte]})
            labels = [k for k, pattern in CALL_TAGS.items() if pattern.search(name)]
            if not labels:
                continue
            literals = [a.text[1:-1].decode() for a in args.named_children
                        if a.type == "string_literal" and LITERAL.fullmatch(a.text[1:-1])] if args else []
            calls.append([name, n.start_point.row + 1, labels, literals])
        return {"parser": "tree-sitter-cpp", "recovery": bool(root.has_error),
                "functions": sorted(fns, key=lambda v: (v[1], v[2], v[0])),
                "calls": sorted(calls, key=lambda v: (v[1], v[0], v[3])),
                "classes": sorted({n.text.decode("utf-8", "replace") for n in found.get("class", [])}),
                "topology_fragments": sorted(topology, key=lambda x: (x["span"], x["op"]))}

    @staticmethod
    def python(data):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(data)
        fns = []
        calls = []
        lines = data.splitlines(keepends=True)
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                fns.append([n.name, n.lineno, n.end_lineno, digest(b"".join(lines[n.lineno - 1:n.end_lineno]))])
            if isinstance(n, ast.Call):
                name = getattr(n.func, "attr", getattr(n.func, "id", ""))
                if FUSION.search(name.encode()) or SIGNAL.search(name.encode()):
                    calls.append([name, n.lineno])
        return {"parser": "python-ast", "functions": fns, "calls": calls}


def analyze(index, path, data, roles):
    low = path.lower()
    ext = PurePosixPath(path).suffix.lower()
    if b"\0" in data[:8192] or data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        return "opaque", None
    related = FUSION.search(data) is not None or FUSION.search(low.encode()) is not None
    if not related and "pass" not in roles:
        return "no_signal", None
    specific = "pass" in roles or SIGNAL.search(data) or SIGNAL.search(low.encode())
    if not specific:
        return "topic_only", None
    info = {"status": "unresolved", "reason": "semantic translation pending"}
    if ext in CPP or ext == ".py":
        try:
            info.update(index.cpp(data) if ext in CPP else index.python(data))
        except (ValueError, SyntaxError, UnicodeError, RecursionError) as err:
            info["parse_failure"] = str(err)
    regs = []
    for match in REG.finditer(data):
        start = data.rfind(b"\n", 0, match.start()) + 1
        if data[start:match.start()].strip().startswith((b"#define", b"//", b"*")):
            continue
        regs.append([match[1].decode(), match[2].decode("utf-8", "replace").strip(),
                     data.count(b"\n", 0, match.start()) + 1])
    if regs:
        info["registration_sites"] = regs
    return "candidate", info


def license_name(path):
    return bool(re.match(r"^(?:licen[sc]e|copying|notice)(?:\..*|[-_].*|$)", PurePosixPath(path).name, re.I))


def scan(cache, repo, pin, out):
    local = cache / (repo + ".git")
    entries = tracked(local, pin["commit"])
    by_oid = defaultdict(list)
    licenses = defaultdict(list)
    files, candidates = [], []
    for path, mode, kind, oid in entries:
        if kind != "blob":
            files.append({"path": path, "mode": mode, "git": oid, "status": "unresolved_" + kind})
            continue
        by_oid[oid].append((path, mode))
        if license_name(path):
            licenses[str(PurePosixPath(path).parent)].append(path)
    structural = StructuralIndex()
    for oid, data in blobs(local, list(by_oid)):
        hashed = digest(data)
        for path, mode in by_oid[oid]:
            roles = roles_for(path)
            status, evidence = analyze(structural, path, data, roles)
            nearest = next((licenses[str(p)] for p in PurePosixPath(path).parents if str(p) in licenses), [])
            header = re.search(rb"SPDX-License-Identifier:\s*([^\r\n*;]{1,150})", data[:4096])
            row = {"path": path, "mode": mode, "git": oid, "sha256": hashed, "bytes": len(data),
                   "roles": roles, "status": status, "license_files": sorted(nearest)}
            if header:
                row["spdx_header"] = header[1].decode("ascii", "replace").strip()
            if evidence:
                candidates.append({"path": path, "sha256": hashed, **evidence})
            files.append(row)
    files.sort(key=lambda r: r["path"])
    candidates.sort(key=lambda r: r["path"])
    write_rows(out / f"{repo}-files.jsonl.gz", files)
    write_rows(out / f"{repo}-candidates.jsonl.gz", candidates)
    totals = dict(Counter(r["status"] for r in files))
    write_json(out / f"{repo}-source.json", {
        **pin, "tree": git(local, "rev-parse", pin["commit"] + "^{tree}").decode().strip(),
        "commit_time": git(local, "show", "-s", "--format=%cI", pin["commit"]).decode().strip(),
        "root_license_sha256": next(i["sha256"] for i in files if i["path"] == "LICENSE"),
        "tracked": len(entries), "status": totals, "structural_files": sum("parser" in r for r in candidates),
        "registration_sites_including_tests": sum(len(r.get("registration_sites", [])) for r in candidates),
        "artifacts": {k: digest((out / f"{repo}-{k}.jsonl.gz").read_bytes()) for k in ("files", "candidates")},
    })
    print(repo, len(files), totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="external directory with <repo>.git bare clones")
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--repo", choices=list(read(DATA / "pins.json")))
    args = parser.parse_args()
    for repo, pin in read(DATA / "pins.json").items():
        if args.repo is None or args.repo == repo:
            scan(args.cache, repo, pin, args.out)
