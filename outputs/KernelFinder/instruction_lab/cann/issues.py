"""Acquire public GitCode issue pages outside the RKF tree; publish identifiers and receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
from http.client import HTTPException
import json
from pathlib import Path
import re
import time
from threading import Event
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .records import DATA, atomic, digest, encoded, read, write_json, write_rows

TOPIC = re.compile(r"fus(?:ion|e[ds]?)|decompos|pattern.?pass|融合|图优化|图改写|分解|rms.?norm|mat.?mul.?bias|add.?layer.?norm|mul.?addn", re.I)


def download(root, key, url, limited):
    path = root / (key + ".json.gz")
    meta = root / (key + ".receipt")
    if path.exists() and meta.exists():
        data = gzip.decompress(path.read_bytes())
        receipt = read(meta)
        if digest(data) != receipt["sha256"]:
            raise ValueError(f"raw archive mismatch: {path}")
        return json.loads(data), receipt
    if limited.is_set():
        return [], {"url": url, "unresolved": "public API rate limit; retry from the local archive"}
    for retry in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "RKF-public-fusion-research/1.0"}), timeout=32) as reply:
                data = reply.read()
                payload = json.loads(data)
                if not isinstance(payload, list):
                    raise ValueError("unexpected API response")
                count = reply.headers.get("total_count")
            break
        except HTTPError as exc:
            if exc.code == 429:
                limited.set()
                return [], {"url": url, "unresolved": "HTTP 429", "retry_after": exc.headers.get("Retry-After")}
            if retry == 3:
                return [], {"url": url, "unresolved": str(exc)}
            time.sleep(2 ** retry)
        except (OSError, HTTPException, ValueError) as exc:
            if retry == 3:
                return [], {"url": url, "unresolved": str(exc)}
            time.sleep(2 ** retry)
    receipt = {"url": url, "sha256": digest(data), "count": len(payload),
               "total_at_read": int(count) if count is not None else None,
               "utc": datetime.now(timezone.utc).isoformat()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic(path) as tmp:
        tmp.write_bytes(gzip.compress(data, mtime=0))
    write_json(meta, receipt)
    return payload, receipt


def snapshot(cache, repo, workers, out):
    root = cache / "issue-archive" / repo
    base = f"https://gitcode.com/api/v5/repos/cann/{repo}/issues"
    limited = Event()
    def page(number):
        return download(root, f"page-{number:05}", base + f"?state=all&sort=created&direction=asc&per_page=100&page={number}", limited)

    first, receipt = page(1)
    pages = [receipt]
    items = list(first)
    gaps = []
    total = receipt.get("total_at_read")
    if total is None:
        gaps.append("missing initial page total")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for values, record in pool.map(page, range(2, ((total or 0) + 99) // 100 + 1)):
            items.extend(values)
            pages.append(record)
    index = {}
    for item in items:
        num = item["number"]
        if num in index:
            gaps.append(f"duplicate #{num} across pages")
        topic = bool(TOPIC.search((item.get("title") or "") + "\n" + (item.get("body") or "")))
        index[num] = {"number": num, "topic_match": topic, "utc_updated": item.get("updated_at"),
                      "issue_sha256": digest(encoded(item)), "comments": item.get("comments", 0)}
    if len(index) != total:
        gaps.append(f"{len(index)} unique issues vs first-page total {total}")
    gaps.extend(p["unresolved"] for p in pages if "unresolved" in p)
    filename = f"{repo}-issues.jsonl.gz"
    write_rows(out / filename, sorted(index.values(), key=lambda x: int(x["number"])))
    write_json(out / f"{repo}-issue-pages.json", {"pages": pages, "issues": len(index), "initial_total": total,
               "topic_matches": sum(i["topic_match"] for i in index.values()), "unresolved": gaps,
               "selection": "all issue types, title/body keyword triage; repository-wide comments are indexed by discussions.py",
               "index_sha256": digest((out / filename).read_bytes())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repo", choices=list(read(DATA / "pins.json")))
    args = parser.parse_args()
    for repo in [args.repo] if args.repo else read(DATA / "pins.json"):
        snapshot(args.cache, repo, args.workers, args.out)
