"""Extract aggregate Python counters and snapshot lengths without prompt or reply text."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

COUNTERS = ("calls","candidate_hits","delegate_hits","fallbacks","extra_copies","host_syncs")
IDS = {"det_math","det_code","det_fact","det_long32k"}


def inspect_boot(path, summary):
    logs = (path / "counters.log").read_text(encoding="utf-8").splitlines()
    sockets = [json.loads(line.partition("RKF_socket ")[2]) for line in logs if "RKF_socket " in line]
    if len(sockets)!=8 or not all(type(s[key]) is int and s[key]>=0 for s in sockets for key in COUNTERS):
        raise ValueError("expected eight Python counter observations")
    records = []
    first = {s["id"]:s["sha256"] for s in summary["snapshots"]}
    hashes = [first]+summary["repeat_hashes"]
    if len(hashes)!=3:
        raise ValueError("missing snapshot runs")
    for name,expected in zip(("snapshot","repeat1","repeat2"),hashes):
        answers = json.loads((path/(name+".json")).read_text(encoding="utf-8"))["results"]
        if len(answers)!=4 or set(expected)!=IDS or {r["id"] for r in answers}!=IDS:
            raise ValueError("incomplete snapshots")
        lengths = {}
        for row in answers:
            text = row["preview"]
            question = row["id"]
            if (len(text)!=row["len"] or expected[question]!=sha256(text.encode()).hexdigest()
                    or expected[question]!=row["sha256"]):
                raise ValueError("need full snapshots with matching hashes")
            _,sep,answer = text.partition("===CONTENT===")
            if not sep:
                raise ValueError("unknown answer separator")
            lengths[question] = len(answer.strip())
        records.append(lengths)
    return dict(python_logs=len(sockets), python_sum={k:sum(r[k] for r in sockets) for k in COUNTERS},
                final_characters=records)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("summary", type=Path)
    opts = parser.parse_args()
    print(json.dumps(inspect_boot(opts.source,json.loads(opts.summary.read_text(encoding="utf-8"))),
                     indent=2,sort_keys=True))
