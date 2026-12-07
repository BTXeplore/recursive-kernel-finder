"""Export scout receipts without private machine paths and replay the published comparison."""

import argparse
import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from . import offline_campaign as campaign
from . import scout

BUNDLE = scout.HERE / "evidence/scout-20261207"
STUDIES = ("archive-calibration", "archive-holdout", "live-holdout")


def require(condition, what):
    if not condition:
        raise ValueError(what)


def paired_hit(row):
    arm = row["strongest"]
    samples = row["paired_cpu_region_ns"]
    require(set(samples) == {arm, "generated"}, "unmatched comparator")
    a, b = samples[arm], samples["generated"]
    require(
        len(a) == len(b) == 6 and all(type(x) is int and x > 0 for x in a + b),
        "malformed paired timings",
    )
    return median(Fraction(y, x) for x, y in zip(a, b, strict=True)) <= Fraction(
        95, 100
    )


def pack(states, out, cpu):
    out.mkdir(exist_ok=False, parents=True)
    manifests, records = {}, []
    for name in STUDIES:
        path = states / name
        with closing(
            sqlite3.connect(
                (path / "search.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
            )
        ) as db:
            state, pool, history = scout.state(db)
            require(
                scout.status(db, path)["state"] == "finished", "study is still active"
            )
            orders = {p: [k for k, _ in trials] for p, trials in history.items()}
            manifests[name] = {"orders": orders, "revision": state["revision"]}
            if state["source"] == "live":
                manifests[name]["runtime"] = state["runtime"][:4]
                for k in dict.fromkeys(
                    k for turn in zip(*orders.values(), strict=True) for k in turn
                ):
                    (row,) = db.execute(
                        "SELECT receipt FROM scout_observations WHERE id=?", (k,)
                    ).fetchone()
                    records.append({"seed_offset": 0, "receipt": json.loads(row)})
                for k in scout.audit_keys(pool):
                    (blob,) = db.execute(
                        "SELECT receipts FROM scout_audits WHERE id=?", (k,)
                    ).fetchone()
                    for row in json.loads(blob):
                        offset = row.pop("seed_offset")
                        records.append({"seed_offset": offset, "receipt": row})
    raw = gzip.compress(
        "".join(scout.packed(r) + "\n" for r in records).encode(), mtime=0
    )
    (out / "live-cpu.jsonl.gz").write_bytes(raw)
    meta = {
        "studies": manifests,
        "live_cpu": cpu,
        "live_packet_sha256": hashlib.sha256(raw).hexdigest(),
    }
    (out / "nominations.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    (out / "protocol.json").write_bytes((BUNDLE / "protocol.json").read_bytes())


def verify(root):
    protocol = json.loads((root / "protocol.json").read_bytes())
    manifest = json.loads((root / "nominations.json").read_bytes())
    raw = (root / "live-cpu.jsonl.gz").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == manifest["live_packet_sha256"],
        "changed CPU packet",
    )
    require(
        protocol["archive"] == scout.ARCHIVE_SHA
        and set(manifest["studies"]) == set(STUDIES),
        "unexpected studies",
    )
    live = {}
    for line in gzip.decompress(raw).splitlines():
        rec = json.loads(line)
        off, row = rec["seed_offset"], rec["receipt"]
        key = row["id"]
        require((key, off) not in live, "duplicate measurement")
        expected = campaign.selection(
            scout.index_for(key), lambda: None, seed_offset=off
        )
        for field in (
            "id",
            "domain",
            "prices",
            "costs",
            "strongest",
            "observed_materialization",
            "output_sha256",
        ):
            require(
                scout.packed(row[field]) == scout.packed(expected[field]),
                "CPU output or program diverged: " + field,
            )
        live[key, off] = paired_hit(row)

    results = {}
    for name in STUDIES:
        is_live = name == "live-holdout"
        if is_live:
            fresh = protocol["prospective_study"]
            ids = [
                campaign.permute(i, campaign.SELECTION_LIMIT, scout.STRIDE)
                for i in range(
                    fresh["start"], fresh["start"] + fresh["size_before_fold_filter"]
                )
            ]
            ids = [k for k in ids if k % 4 >= 2]
            screened = {k: hit for (k, off), hit in live.items() if off == 0}
        else:
            screened = {
                r["id"]: paired_hit(r) for r in scout.archive_cases(name.split("-")[1])
            }
            ids = list(screened)
        pool = {k: scout.proposal(k) for k in ids}
        same = {k for k, p in pool.items() if p["equivalent_program"]}
        labels = screened
        if is_live:
            audit = scout.audit_keys(pool)
            offsets = protocol["validation"]["input_seed_offsets"]
            require(
                set(live)
                == {(k, off) for k in audit for off in offsets}
                | {(k, 0) for k in screened},
                "missing or extra audit",
            )
            labels = {k: all(live[k, off] for off in offsets) for k in audit}
        orders = manifest["studies"][name]["orders"]
        require(
            set(orders) == set(protocol["policies"]) == set(scout.POLICIES),
            "unmatched policies",
        )
        if is_live:
            require(
                set(screened) == {k for order in orders.values() for k in order},
                "unaccounted screen",
            )
        strategies = {}
        for policy, order in orders.items():
            history = []
            require(len(order) == protocol["nominations_per_policy"], "unequal budget")
            for k in order:
                require(
                    k == scout.pick(pool, history, policy),
                    "nomination changed before feedback",
                )
                history.append((k, screened[k]))
            strategies[policy] = {
                "nominated": len(order),
                "screen_hits": sum(screened[k] for k in order),
                "two_seed_hits": sum(labels[k] for k in order) if is_live else None,
            }
        matrix = Counter(dict.fromkeys(("tp", "fp", "fn", "tn"), 0))
        for k, hit in labels.items():
            if k in same:
                continue
            p = pool[k]
            predicted = (
                p["baseline_cost"] > 0
                and 100 * p["proposed_cost"] <= 95 * p["baseline_cost"]
            )
            matrix[
                "tp"
                if predicted and hit
                else "fp"
                if predicted
                else "fn"
                if hit
                else "tn"
            ] += 1
        results[name] = {
            "pool": len(pool),
            "identical_pruned": len(same),
            "eligible": len(pool) - len(same),
            "eligible_positives": sum(
                hit for k, hit in labels.items() if k not in same
            ),
            "identical_controls_tested": len(same & labels.keys()),
            "identical_controls_positive": sum(labels[k] for k in same & labels.keys()),
            "proxy_confusion": dict(matrix),
            "policies": strategies,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pack",
        type=Path,
        help="parent of archive-calibration, archive-holdout and live-holdout state directories",
    )
    parser.add_argument("--directory", type=Path, default=BUNDLE)
    parser.add_argument("--cpu", help="public CPU model for a fresh export")
    args = parser.parse_args()
    if args.pack:
        if not args.cpu or args.directory.exists():
            parser.error("--pack requires --cpu and a new --directory")
        args.directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.directory.parent) as tmp:
            stage = Path(tmp) / "packet"
            pack(args.pack, stage, args.cpu)
            result = verify(stage)
            stage.rename(args.directory)
    else:
        result = verify(args.directory)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
