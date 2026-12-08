"""Attach actual tests and separately dated public issue evidence to the rule ledger."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
from .corpus import git
from .profiles import PRIORITY
from .records import DATA, digest, read, rows, write_json, write_rows

AXES = ("positive", "illegal", "fanout", "shape", "precision", "capacity", "unseen_composition")
GTEST = re.compile(rb"(?m)^\s*TEST(?:_F|_P)?\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)")
EXPECT = re.compile(rb"\b(?:ASSERT|EXPECT)_(?:TRUE|FALSE|EQ|NE|LE|GE|GT|LT)\s*\(")


def feature_key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def run(cache, out=DATA):
    profiles = read(out / "profiles.json")
    issue_matches = defaultdict(lambda: defaultdict(set))
    for repo in read(out / "pins.json"):
        raw = cache / "issue-archive" / repo
        for pattern in ("page-*.json.gz", "discussion-page-*.json.gz"):
            for page in raw.glob(pattern):
                for obj in json.loads(gzip.decompress(page.read_bytes())):
                    num = obj.get("number") or ((obj.get("target") or {}).get("issue") or {}).get("number")
                    if not num:
                        continue
                    key = feature_key((obj.get("title") or "") + " " + (obj.get("body") or ""))
                    for name in profiles:
                        if feature_key(name) in key:
                            issue_matches[name][(repo, str(num))].add("issue" if "number" in obj else "comment")
    details = {}
    bench = list(rows(out / "benchmark-cases.jsonl.gz"))
    for name, entry in profiles.items():
        repo = cache / (entry["repo"] + ".git")
        tests = []
        for f in entry["supporting"]:
            path = f["path"]
            compact = feature_key(path)
            if "test" not in f["roles"] or "fusionpass" not in compact or not path.endswith((".cc", ".cpp")):
                continue
            # mat_mul_v3 contains several distinct fusion-pass UTs; retain only this pass's test file.
            if test_stem(PRIORITY[name]["pass"]) != test_stem(path):
                continue
            data = git(repo, "show", f"{entry['commit']}:{path}")
            matches = list(GTEST.finditer(data))
            for i, m in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(data)
                chunk = data[m.start():end]
                direction = "unclassified_expectations"
                if re.search(rb"EXPECT_FALSE\s*\(\s*HasFusedOp", chunk):
                    direction = "asserts_fused_op_absent"
                elif re.search(rb"EXPECT_TRUE\s*\(\s*HasFusedOp", chunk):
                    direction = "asserts_fused_op_present"
                elif re.search(rb"EXPECT_EQ\s*\(\s*(?:status|Run\(graph\))\s*,\s*GRAPH_NOT_CHANGED\s*\)", chunk):
                    direction = "asserts_graph_unchanged"
                elif (re.search(rb"EXPECT_NE\s*\(\s*status\s*,\s*GRAPH_NOT_CHANGED", chunk)
                      and re.search(rb'CountNodes\([^,]+,\s*"(?:Add|BiasAdd)"\),\s*0', chunk)):
                    direction = "asserts_epilogue_removed"
                elif re.search(rb"EXPECT_TRUE\s*\(isFound\)", chunk) and re.search(rb"EXPECT_EQ\s*\(status,\s*SUCCESS", chunk):
                    direction = "asserts_pass_success_and_target_found"
                tests.append({"path": path, "file_sha256": f["sha256"], "test": m[2].decode(),
                              "line": 1 + data.count(b"\n", 0, m.start(2)), "assertions": len(EXPECT.findall(chunk)),
                              "polarity": direction})
        details[name] = {"source_tests": tests,
                         "issue_mentions": [{"repo": r, "number": n, "fields": sorted(fields)}
                                            for (r, n), fields in sorted(issue_matches[name].items())],
                         "evidence_limit": "identifier mentions including comments; issue claims do not prove rules"}
    write_json(out / "priority-tests-and-issues.json", details)
    result = []
    for dec in rows(out / "declarations.jsonl.gz"):
        if dec["role"] != "source":
            continue
        name = dec.get("profile")
        fixtures = [r for r in bench if name and r["profile"] == name]
        axes = {k: ("tested_on_RKF_materialization" if fixtures and k != "unseen_composition" else "unresolved")
                for k in AXES}
        result.append({**dec, "independent_benchmark": axes, "fixture_count": len(fixtures),
                       "checked_vendor_equivalence": False,
                       "blocker": "replacement semantics or guards await independent validation"})
    write_rows(out / "rule-obligations.jsonl.gz", result)


def test_stem(path):
    return Path(path).stem.removeprefix("test_")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path, default=DATA)
    a = p.parse_args()
    run(a.cache, a.out)
