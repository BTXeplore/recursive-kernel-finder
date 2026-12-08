"""Bounded, resumable scouts for the ranked-summary generator. CPU evidence only."""

import gzip
import hashlib
import io
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from . import offline_campaign as campaign
from .summary_search import synthesize

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "evidence/offline-20261207/run/cases.jsonl.gz"
ARCHIVE_SHA = "dfd91ba8a1b830ffd09cc70e1ce9ba2817ed92350a3b3e61432a4ccaae30f1c5"
POLICIES = ("fifo", "proxy", "coverage", "ucb")
STRIDE = 129971
EVIDENCE_KIND = "paired_cpu_reference_region"
SOURCES = ("scout.py", "summary_search.py", "offline_campaign.py")
SCHEMA = """
CREATE TABLE IF NOT EXISTS scout_study(id INTEGER PRIMARY KEY CHECK(id=1), spec TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scout_pool(id INTEGER PRIMARY KEY, seq INTEGER UNIQUE NOT NULL, proposal TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scout_observations(id INTEGER PRIMARY KEY REFERENCES scout_pool(id), hit INTEGER NOT NULL, receipt TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scout_visits(policy TEXT NOT NULL, turn INTEGER NOT NULL,
    id INTEGER NOT NULL REFERENCES scout_observations(id), PRIMARY KEY(policy,turn), UNIQUE(policy,id));
CREATE TABLE IF NOT EXISTS scout_audits(id INTEGER PRIMARY KEY REFERENCES scout_pool(id),
    replicated INTEGER NOT NULL, receipts TEXT NOT NULL);
"""


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def revision():
    return digest(
        packed({f: (HERE / f).read_text(encoding="utf8") for f in SOURCES}).encode()
    )


def source_commit():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=HERE, stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()

    try:
        if git("status", "--porcelain", "--", *SOURCES):
            return None
        return git("rev-parse", "--verify", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return None


def archive_cases(fold):
    raw = ARCHIVE.read_bytes()
    if digest(raw) != ARCHIVE_SHA:
        raise ValueError("archived CPU receipts have changed")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for line in stream:
            row = json.loads(line)
            if (
                row["type"] == "selection"
                and row["fold"] == fold
                and "paired_cpu_region_ns" in row
            ):
                yield row


def index_for(key):
    limit = campaign.SELECTION_LIMIT
    origin = campaign.permute(0, limit, STRIDE)
    return (key - origin) * pow(STRIDE, -1, limit) % limit


def proposal(key):
    domain, price = campaign.selection_input(key)
    plans = synthesize(domain, price)
    control = min(campaign.CONTROL_NAMES, key=lambda n: price.key(plans[n].cost))
    ref, new = plans[control], plans["generated"]
    if new.cost.messages < ref.cost.messages:
        group = "fewer_messages"
    elif new.cost.wire < ref.cost.wire:
        group = "fewer_bytes"
    else:
        group = "other"
    return {
        "id": key,
        "control": control,
        "group": group,
        "equivalent_program": new.groups == ref.groups,
        "baseline_cost": price.key(ref.cost)[0],
        "proposed_cost": price.key(new.cost)[0],
        "plan_sha256": digest(packed([ref.groups, new.groups]).encode()),
    }


def pick(pool, history, policy):
    """Receives proposal features and this policy's past observations only."""
    visited = {case for case, _ in history}
    remaining = [
        p
        for p in pool.values()
        if not p["equivalent_program"] and p["id"] not in visited
    ]
    if not remaining:
        return None
    if policy == "fifo":
        return remaining[0]["id"]

    def gain(p):
        return Fraction(
            p["baseline_cost"] - p["proposed_cost"], max(1, p["baseline_cost"])
        )

    if policy == "proxy":
        return max(remaining, key=gain)["id"]
    counts, hits = Counter(), Counter()
    for case, hit in history:
        group = pool[case]["group"]
        counts[group] += 1
        hits[group] += hit

    def priority(p):
        g = p["group"]
        if policy == "coverage":
            return -counts[g], gain(p)
        if policy != "ucb":
            raise ValueError("unknown scout policy")
        n = counts[g]
        bound = (
            hits[g] / n + math.sqrt(2 * math.log(len(history)) / n) if n else math.inf
        )
        return bound, gain(p)

    return max(remaining, key=priority)["id"]


def cpu_hit(row):
    samples = row["paired_cpu_region_ns"]
    reference, candidate = samples[row["strongest"]], samples["generated"]
    if (
        len(reference) != 6
        or len(candidate) != 6
        or any(type(v) is not int or v <= 0 for v in [*reference, *candidate])
    ):
        raise ValueError("expected six positive paired nanosecond samples per program")
    return median(
        Fraction(a - b, a) for a, b in zip(reference, candidate, strict=True)
    ) >= Fraction(1, 20)


def runtime():
    return [
        platform.python_implementation(),
        platform.python_version(),
        sys.platform,
        platform.machine(),
        digest(platform.node().encode()),
    ]


def init(db, args):
    if db.execute("SELECT 1 FROM scout_study").fetchone():
        raise ValueError("state already contains a scout study; use status or step")
    if args.budget < 1 or args.size is not None and args.size < 1:
        raise ValueError("budget and pool size must be positive")
    if args.source == "replay":
        keys = [r["id"] for r in archive_cases(args.fold)]
        if args.start is not None:
            raise ValueError("--start is for new live cases")
        if args.size:
            keys = keys[: args.size]
        start = None
    else:
        start = 16384 if args.start is None else args.start
        size = 128 if args.size is None else args.size
        if not (0 <= start < start + size <= campaign.SELECTION_LIMIT):
            raise ValueError("fresh pool interval is outside the generator")
        keys = [
            campaign.permute(i, campaign.SELECTION_LIMIT, STRIDE)
            for i in range(start, start + size)
        ]
        keys = [k for k in keys if (k % 4 >= 2) == (args.fold == "holdout")]
    spec = {
        "source": args.source,
        "fold": args.fold,
        "start": start,
        "size": args.size,
        "budget_per_policy": args.budget,
        "revision": revision(),
        "source_commit": source_commit(),
        "reward": EVIDENCE_KIND,
        "archive_sha256": ARCHIVE_SHA if args.source == "replay" else None,
        "runtime": runtime() if args.source == "live" else None,
    }
    with db:
        db.execute("INSERT INTO scout_study VALUES(1,?)", (packed(spec),))
        for seq, key in enumerate(keys):
            db.execute(
                "INSERT INTO scout_pool VALUES(?,?,?)",
                (key, seq, packed(proposal(key))),
            )


def state(db):
    meta = db.execute("SELECT spec FROM scout_study WHERE id=1").fetchone()
    if not meta:
        raise ValueError("initialise a scout study first")
    spec = json.loads(meta[0])
    pool = {
        r[0]: json.loads(r[1])
        for r in db.execute("SELECT id,proposal FROM scout_pool ORDER BY seq")
    }
    histories = {p: [] for p in POLICIES}
    for policy, case, hit in db.execute(
        "SELECT policy,id,hit FROM scout_visits JOIN scout_observations USING(id) ORDER BY turn"
    ):
        histories[policy].append((case, hit))
    return spec, pool, histories


def next_cases(spec, pool, histories):
    return {
        p: pick(pool, h, p)
        for p, h in histories.items()
        if len(h) < spec["budget_per_policy"]
    }


def checked_observation(key, p, archive):
    i = index_for(key)
    fresh = campaign.selection(i, lambda: None, physical_replay=archive is None)
    if fresh["id"] != key or fresh["strongest"] != p["control"] or proposal(key) != p:
        raise ValueError("proposal contract changed")
    if archive is not None:
        historical = archive[key]
        for field in (
            "domain",
            "prices",
            "strongest",
            "costs",
            "output_sha256",
            "observed_materialization",
        ):
            if packed(historical[field]) != packed(fresh[field]):
                raise ValueError(
                    f"independent CPU output or wire replay disagrees: {field}"
                )
        fresh["paired_cpu_region_ns"] = historical["paired_cpu_region_ns"]
    return fresh, int(cpu_hit(fresh))


def resume_issue(spec):
    if spec["revision"] != revision():
        return "restore the recorded source revision before continuing"
    if spec["runtime"] is not None and spec["runtime"] != runtime():
        return "resume on the recorded CPU host and interpreter"
    return None


def check_runtime(spec):
    issue = resume_issue(spec)
    if issue:
        raise ValueError(issue)


def step(db, count):
    if count < 1:
        raise ValueError("step count must be positive")
    spec, pool, histories = state(db)
    check_runtime(spec)
    archive = None
    for _ in range(count):
        decisions = {
            p: k for p, k in next_cases(spec, pool, histories).items() if k is not None
        }
        if not decisions:
            break
        # Seal all nominations before looking up any new outcome. A crash may leave
        # a checked receipt in cache; only visits feed a policy's next decision.
        if spec["source"] == "replay" and archive is None:
            archive = {r["id"]: r for r in archive_cases(spec["fold"])}
        hits = {}
        for key in dict.fromkeys(decisions.values()):
            old = db.execute(
                "SELECT hit FROM scout_observations WHERE id=?", (key,)
            ).fetchone()
            if old:
                hits[key] = old[0]
            else:
                row, hits[key] = checked_observation(key, pool[key], archive)
                with db:
                    db.execute(
                        "INSERT INTO scout_observations VALUES(?,?,?)",
                        (key, hits[key], packed(row)),
                    )
        with db:
            for policy, key in decisions.items():
                history = histories[policy]
                db.execute(
                    "INSERT INTO scout_visits VALUES(?,?,?)",
                    (policy, len(history) + 1, key),
                )
                history.append((key, hits[key]))


def audit_keys(pool):
    eligible = [k for k, p in pool.items() if not p["equivalent_program"]]
    controls = [k for k, p in pool.items() if p["equivalent_program"]][:12]
    return sorted(eligible + controls, key=lambda k: digest(str(k).encode()))


def audit(db, count):
    spec, pool, histories = state(db)
    check_runtime(spec)
    if (
        count < 1
        or spec["source"] != "live"
        or any(k is not None for k in next_cases(spec, pool, histories).values())
    ):
        raise ValueError(
            "audit requires a sealed live nomination and a positive case budget"
        )
    done = {r[0] for r in db.execute("SELECT id FROM scout_audits")}
    pending = [k for k in audit_keys(pool) if k not in done]
    for k in pending[:count]:
        rows = []
        for offset in (1_000_003, 2_000_033):
            r = campaign.selection(
                index_for(k), lambda: None, physical_replay=True, seed_offset=offset
            )
            if r["id"] != k or r["strongest"] != pool[k]["control"]:
                raise ValueError("audit contract changed")
            rows.append({**r, "seed_offset": offset})
        replicated = all(cpu_hit(row) for row in rows)
        with db:
            db.execute(
                "INSERT INTO scout_audits VALUES(?,?,?)",
                (k, int(replicated), packed(rows)),
            )


def status(db, path):
    spec, pool, h = state(db)
    choices = next_cases(spec, pool, h)
    runnable = any(k is not None for k in choices.values())
    same = sum(p["equivalent_program"] for p in pool.values())
    audited = dict(db.execute("SELECT id,replicated FROM scout_audits"))
    audit_total = len(audit_keys(pool)) if spec["source"] == "live" else 0
    stage = "step" if runnable else "audit" if len(audited) < audit_total else None
    issue = resume_issue(spec) if stage else None
    return {
        "study": spec,
        "resume_issue": issue,
        "state": "ready" if runnable else "auditing" if stage else "finished",
        "pool": len(pool),
        "identical_plans_pruned": same,
        "eligible": len(pool) - same,
        "audit": {
            "done": len(audited),
            "total": audit_total,
            "replicated_distinct": sum(
                v for k, v in audited.items() if not pool[k]["equivalent_program"]
            ),
            "replicated_identical": sum(
                v for k, v in audited.items() if pool[k]["equivalent_program"]
            ),
        },
        "distinct_receipts": db.execute(
            "SELECT count(*) FROM scout_observations"
        ).fetchone()[0],
        "policies": {
            p: {
                "visits": len(items),
                "positive_cpu_screens": sum(hit for _, hit in items),
                "independently_audited": sum(k in audited for k, _ in items),
                "replicated_cpu_positives": sum(audited.get(k, 0) for k, _ in items)
                if audited
                else None,
                "case_ids": [k for k, _ in items],
                "next": choices.get(p),
            }
            for p, items in h.items()
        },
        "next_argv": [
            sys.executable,
            str(HERE.parent / "finder.py"),
            "--state",
            str(path),
            "scout",
            stage,
        ]
        if stage and not issue
        else None,
    }


def add_arguments(sub):
    parser = sub.add_parser(
        "scout", help="resume bounded CPU proposal search from SQLite"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser(
        "init", help="register a finite undispatched candidate pool"
    )
    start.add_argument("--source", choices=("replay", "live"), default="replay")
    start.add_argument("--fold", choices=("calibration", "holdout"), default="holdout")
    start.add_argument(
        "--start", type=int, help="first index of an unmeasured live input interval"
    )
    start.add_argument(
        "--size",
        type=int,
        help="live interval length before fold filtering, or replay pool limit",
    )
    start.add_argument(
        "--budget", type=int, default=12, help="maximum nominations per policy"
    )
    take = actions.add_parser(
        "step", help="advance each policy within the declared budget"
    )
    take.add_argument("--count", type=int, default=1)
    audit_parser = actions.add_parser(
        "audit",
        help="after all nominations, test two additional input seeds and A/A controls",
    )
    audit_parser.add_argument("--count", type=int, default=1)
    actions.add_parser("status", help="machine-readable handoff for the next process")
    actions.add_parser(
        "run",
        help="finish this finite nomination and optional live audit without a controller",
    )
    view = actions.add_parser("show", help="proposal and checked samples for one case")
    view.add_argument("id", type=int)


def exists(db):
    schema = db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='scout_study'"
    ).fetchone()
    return bool(
        schema and db.execute("SELECT 1 FROM scout_study WHERE id=1").fetchone()
    )


def dispatch(db, path, args, worker_lock):
    if args.action == "init":
        with worker_lock(path, "scout.lock"):
            db.executescript(SCHEMA)
            init(db, args)
    else:
        if not exists(db):
            raise ValueError("initialise a scout study first")
        if args.action == "run":
            with worker_lock(path, "scout.lock"):
                spec, pool, histories = state(db)
                if any(
                    k is not None for k in next_cases(spec, pool, histories).values()
                ):
                    step(db, spec["budget_per_policy"])
                if spec["source"] == "live":
                    total = len(audit_keys(pool))
                    if (
                        db.execute("SELECT count(*) FROM scout_audits").fetchone()[0]
                        < total
                    ):
                        audit(db, total)
        elif args.action in ("step", "audit"):
            with worker_lock(path, "scout.lock"):
                (step if args.action == "step" else audit)(db, args.count)
        elif args.action == "show":
            row = db.execute(
                "SELECT proposal,receipt,receipts FROM scout_pool LEFT JOIN scout_observations USING(id) LEFT JOIN scout_audits USING(id) WHERE id=?",
                (args.id,),
            ).fetchone()
            if not row:
                raise ValueError("case outside registered pool")
            return {
                "proposal": json.loads(row[0]),
                "observation": json.loads(row[1]) if row[1] else None,
                "audit": json.loads(row[2]) if row[2] else None,
            }
    with db:
        db.execute("BEGIN")
        return status(db, path)
