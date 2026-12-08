"""Bind reviews to pinned AST spans and expand the first upstream generator, with no device execution."""
import argparse
from collections import Counter
from pathlib import Path
import re
from .corpus import git
from .profiles import PRIORITY
from .records import DATA, digest, read, rows, write_json, write_rows
from .topology import recover
from .templates import sample_templates


def multi_parameters(repo, commit, path):
    code = git(repo, "show", f"{commit}:{path}").decode()
    header = git(repo, "show", f"{commit}:{path[:-4]}.h").decode()
    def number(source, name):
        return int(re.search(rf"\b{name}\s*=\s*(\d+)\s*;", source)[1])
    limits = [number(header, k) for k in ("MAX_ADD_NUM", "MAX_SMOOTH_NUM")]
    slots = {s.lower(): number(code, "OUTPUT_IDX_" + s) for s in ("Y1", "Y2", "X", "Y", "SCALE1", "SCALE2")}
    function = code.split("static UniqueGraphPtr BuildReplaceGraph", 1)[1].split("::Patterns()", 1)[0]
    sequence = re.findall(r"outputs.emplace_back\(get_output\(OUTPUT_IDX_(\w+)\)\)", function)
    if [s.lower() for s in sequence] != list(slots) or function.count("if (smooth_num == 2)") != 2:
        raise ValueError("unreviewed ABI projection; re-audit the pinned generator")
    if limits != [4, 2] or sorted(slots.values()) != list(range(6)):
        raise ValueError("unreviewed generator domain")
    return limits, slots


def multi_templates(limits, slots):
    """Independent port SSA transcriptions of the pinned generator, not fed into search."""
    for adds in range(limits[0] + 1):
        for smooth in range(limits[1] + 1):
            for view in (False, True):
                nodes = []
                def emit(op, *args, results=1):
                    i = len(nodes)
                    nodes.append({"op": op, "inputs": args, "arity": results})
                    return [f"{i}.{p}" for p in range(results)]
                acc = "x1_0"
                for i in range(1, adds + 1):
                    acc, = emit("add", acc, f"x1_{i}")
                y, _, x = emit("rms_add", acc, "x2", "gamma", results=3)
                if view:
                    y, = emit("view", y, "const_shape")
                q1, sc1 = emit("quant_rows", y, *(["s1"] if smooth else []), results=2)
                mapping = {"y1": q1, "x": x, "y": y, "scale1": sc1}
                if smooth == 2:
                    q2, sc2 = emit("quant_rows", y, "s2", results=2)
                    mapping.update(y2=q2, scale2=sc2)
                yield {"adds": adds, "smooth": smooth, "view": view, "nodes": nodes,
                       "source_to_replacement": {v: slots[k] for k, v in mapping.items()},
                       "abi": sorted(slots[k] for k in mapping),
                       "status": "topology_only", "vendor_equivalence": "unresolved"}


def build(cache, out=DATA):
    pins = read(out / "pins.json")
    catalog = {}
    declarations = []
    chains = []
    fragments = Counter()
    site_types = {"REG_FUSION_PASS", "REG_DECOMPOSE_PASS", "REG_PASS", "REGISTER_CUSTOM_PASS", "REGISTER_PASS",
                  "REG_BUFFER_FUSION_PASS", "REGISTER_BUFFER_FUSION_PASS", "REGISTER_SCOPE_FUSION_PASS"}
    for repo, pin in pins.items():
        files = {x["path"]: x for x in rows(out / f"{repo}-files.jsonl.gz")}
        candidates = {x["path"]: x for x in rows(out / f"{repo}-candidates.jsonl.gz")}
        for path, item in candidates.items():
            sites = item.get("registration_sites", [])
            role = set(files[path]["roles"])
            role_name = "fixture" if role & {"test", "example"} else "source"
            for result in recover(item):
                chains.append({"repo": repo, "path": path, "sha256": item["sha256"], "role": role_name, **result})
            for kind, args, line in sites:
                if kind not in site_types:
                    continue
                declarations.append({"repo": repo, "path": path, "line": line, "kind": kind, "arguments": args,
                                     "role": "fixture" if role & {"test", "example"} else "source",
                                     "sha256": item["sha256"], "status": "unresolved"})
            fragments[repo] += len(item.get("topology_fragments", []))
        for name, spec in PRIORITY.items():
            if spec["repo"] != repo:
                continue
            path = spec["unit"] + "/op_graph/fusion_pass/" + spec["pass"]
            item = candidates[path]
            anchors = [f for f in item.get("functions", []) if f[0] in spec["symbols"]]
            if not set(spec["symbols"]).issubset(f[0] for f in anchors):
                raise ValueError(f"unresolved reviewed span in {name}")
            related = [p for p in files if p.startswith(spec["unit"] + "/")]
            supporting = [{"path": p, "roles": files[p]["roles"], "sha256": files[p]["sha256"]} for p in related
                          if set(files[p]["roles"]) & {"test", "design", "tiling", "kernel"} or "infershape" in p]
            entry = {k: v for k, v in spec.items() if k not in ("symbols", "pass")}
            entry.update(commit=pin["commit"], path=path, sha256=item["sha256"], ast_functions=anchors,
                         supporting=supporting, status="partial", vendor_equivalence="unresolved")
            for record in declarations:
                if record["repo"] == repo and record["path"] == path:
                    record.update(status="reviewed_partial", profile=name)
            if name == "MultiAddRmsNormDynamicQuant":
                limits, slots = multi_parameters(cache / (repo + ".git"), pin["commit"], path)
                entry["variants"] = list(multi_templates(limits, slots))
                entry["abi_slots"] = slots
            else:
                entry["variants"] = list(sample_templates(name))
            catalog[name] = entry
    write_rows(out / "declarations.jsonl.gz", declarations)
    write_rows(out / "symbolic-topologies.jsonl.gz", chains)
    write_json(out / "profiles.json", catalog)
    write_json(out / "coverage.json", {"source_declarations": dict(Counter(r["status"] for r in declarations if r["role"] == "source")),
               "fixture_declarations": sum(r["role"] == "fixture" for r in declarations),
               "dsl_chains": dict(Counter(r["role"] + "/" + r["status"] for r in chains)),
               "partial_topology_fragments_per_repo": dict(fragments), "reviewed_profiles": list(catalog),
               "fully_qualified_vendor_replacements": 0, "complete_public_rule_count": None})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=DATA)
    a = p.parse_args()
    build(a.cache, a.out)
