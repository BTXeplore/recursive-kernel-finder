"""Scan the repository-wide public comment feed, including comments on unmatched issue titles/bodies."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from .issues import TOPIC, download
from .records import DATA, digest, encoded, read, rows, write_json, write_rows


def collect(cache, repo, out, workers):
    endpoint = f"https://gitcode.com/api/v5/repos/cann/{repo}/issues/comments"
    limited = Event()
    def page(n):
        return download(cache / "issue-archive" / repo, f"discussion-page-{n:05}",
                        endpoint + f"?per_page=100&page={n}&sort=created&direction=asc", limited)
    first, receipt = page(1)
    pages = [receipt]
    unique = {}
    duplicates = []
    def ingest(values):
        for item in values:
            key = item["id"]
            if key in unique:
                duplicates.append(key)
            target = (item.get("target") or {}).get("issue") or {}
            unique[key] = {"id": key, "issue": target.get("number"),
                           "sha256": digest(encoded(item)), "topic_match": bool(TOPIC.search(item.get("body") or ""))}
    ingest(first)
    total = receipt.get("total_at_read")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for values, meta in pool.map(page, range(2, ((total or 0) + 99) // 100 + 1)):
            pages.append(meta)
            ingest(values)
    records = list(sorted(unique.values(), key=lambda i: i["id"]))
    write_rows(out / f"{repo}-comments.jsonl.gz", records)
    counts = Counter(str(i["issue"]) for i in records if i["issue"] is not None)
    by_comment = {str(i["issue"]) for i in records if i["topic_match"]}
    listed = list(rows(out / f"{repo}-issues.jsonl.gz"))
    mismatch = [i["number"] for i in listed if counts[i["number"]] != i["comments"]]
    write_json(out / f"{repo}-discussions.json", {
        "first_page_total": total, "fetched_unique": len(records), "pages": pages, "duplicate_ids": duplicates,
        "unbound_comments": sum(i["issue"] is None for i in records),
        "issues_matching_title_body_or_comment": sum(i["topic_match"] or i["number"] in by_comment for i in listed),
        "issues_matching_only_comments": sum(not i["topic_match"] and i["number"] in by_comment for i in listed),
        "per_issue_count_mismatch": mismatch,
        "complete_page_walk": total is not None and len(records) == total and not duplicates and all("sha256" in p for p in pages),
        "index_sha256": digest((out / f"{repo}-comments.jsonl.gz").read_bytes())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--repo", choices=list(read(DATA / "pins.json")))
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    for r in [a.repo] if a.repo else read(DATA / "pins.json"):
        collect(a.cache, r, a.out, a.workers)
