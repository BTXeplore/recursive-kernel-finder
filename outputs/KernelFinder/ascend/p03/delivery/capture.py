"""Slice instrumented server logs using formal Prometheus counters. Host only."""
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
import sys
import gzip

KEYS = ("iteration_tokens_total_count", "generation_tokens_total",
        "spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total",
        "spec_decode_num_draft_tokens_total")


def counters(path):
    text = path.read_text(encoding="utf8")
    result = []
    for key in KEYS:
        samples = re.findall(r"^vllm:" + key + r"(?:\{[^}\n]*\})?\s+(\S+)$", text, re.M)
        if len(samples) != 1:
            raise ValueError(f"single engine required for {key}")
        value = Decimal(samples[0])
        if not value.is_finite() or value != int(value) or value < 0:
            raise ValueError(f"bad counter {key}")
        result.append(int(value))
    return result


def export(root):
    src = (root/"delivery.jsonl").read_bytes()
    all_rows = list(map(json.loads, src.splitlines()))
    if [r[0] for r in all_rows] != list(range(1, len(all_rows)+1)):
        raise ValueError("nonconsecutive server trace")
    summary = json.loads((root/"summary.json").read_bytes())
    rounds = []
    for entry in summary["rounds"]:
        path, = (root/entry["run"]).rglob("before-formal.prom")
        before = counters(path)
        after = counters(path.with_name("after-formal.prom"))
        rows = all_rows[before[0]:after[0]]
        if not rows or len(rows) != after[0]-before[0]:
            raise ValueError("window incomplete")
        first = rows[0]
        mapping = {}
        compact = []
        for seq, engine, api, clock, n, p, q, a, f, running, waiting, batch in rows:
            if engine != 0:
                raise ValueError("multiple engines")
            cells = [[mapping.setdefault(j, len(mapping)), size, done] for j, size, done in batch]
            compact.append([seq, api-first[2], clock-first[3], n, p, q, a, f, running, waiting, cells])
        rounds.append(dict(run=entry["run"], before=before, after=after, rows=compact))
    return dict(tag=summary["tag"], log_sha256=sha256(src).hexdigest(), rounds=rounds)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    out = export(path)
    stream = (json.dumps(out, separators=(",", ":"), allow_nan=False)+"\n").encode()
    (path/"counts.json.gz").write_bytes(gzip.compress(stream, mtime=0))
    for r in out["rounds"]:
        print(r["run"], len(r["rows"]), [a-b for a, b in zip(r["after"], r["before"])],
              [sum(x[k] for x in r["rows"]) for k in (3, 5, 6, 7)])
