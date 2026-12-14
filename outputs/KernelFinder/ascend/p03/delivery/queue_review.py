"""Independent, offline audit of the post-G2 experiment on synthetic token budgets."""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from ..abba.model import digest
from ..forecast.graph import check
from ..forecast.model import LIMITS
from .capture import KEYS
from .model import integer
from .queue_client import COUNTERS
from .queue_plans import MODES, WIDTH, plans
from .trace import COUNT, inspect_cohort

HERE = Path(__file__).parent
CLIENT = "0bb307cf0cb6511c2cc6ab30f5ca6e535f2994cd2698ffa9696a613618efb0fa"
PLAN = "3c6c4cfae7534e164ff9bcb84207d2a16a3550de969df6f77d3826cf571b09a5"


def schedule():
    client = (HERE/"queue_client.py").read_text(encoding="utf8").encode()
    p = plans()
    encoded = (json.dumps(p, separators=(",", ":"))+"\n").encode()
    check(sha256(client).hexdigest() == CLIENT and sha256(encoded).hexdigest() == PLAN, "protocol changed")
    return p


def verify_times(plan, times, duration):
    """Check lane order. A receive time precedes parsing and taking the next queue item."""
    check(len(times) == COUNT, "client count")
    lanes = [[] for _ in range(WIDTH)]
    by_id = {}
    for job, lane, start, stop, h in times:
        integer(job, 0, COUNT-1)
        integer(lane, 0, WIDTH-1)
        integer(start)
        integer(stop, start+1, duration)
        check(job not in by_id and digest(h), "duplicate job or invalid digest")
        by_id[job] = (start, stop, h)
        lanes[lane].append((start, stop, job))
    check(max(v[1] for v in by_id.values()) == duration, "inexact wall boundary")
    order = plan["queue"]
    assignments, free, allocated = [], {}, {}
    for k, lane in enumerate(lanes):
        check(bool(lane), "missing lane")
        lane.sort()
        prev = 0
        assignment = []
        for start, stop, job in lane:
            check(start >= prev, "overlap on one lane")
            free[job] = prev
            allocated[job] = start
            prev = stop
            assignment.append(job)
        assignments.append(assignment)
    if order is None:
        check(assignments == plan["lanes"], "changed static plan")
    else:
        check([v[0] for v in assignments] == order[:WIDTH], "wrong initial wave")
        # Actual cursor advances under a lock, sometime between previous receipt
        # and next send. Find nondecreasing claim times within those intervals.
        cursor = 0
        pos = {j:i for i, j in enumerate(order)}
        for lane in assignments:
            check(lane == sorted(lane, key=pos.get), "out of order on lane")
        for j in order[WIDTH:]:
            cursor = max(cursor, free[j])
            check(cursor <= allocated[j], "impossible queue order")
    return [by_id[i][2] for i in range(COUNT)]


def assess(plan, client, trace):
    check(client["plan"] == plan, "unexpected plan")
    label = f"{plan['seed']}/{plan['mode']}"
    duration = integer(client["duration_ns"], 1)
    hashes = verify_times(plan, client["times"], duration)
    for phase in ("before", "after"):
        values = client[phase]
        check(set(values) == set(COUNTERS) and trace[phase] == [values[k] for k in KEYS],
              "counter boundary")
    delta = {k: integer(client["after"][k])-integer(client["before"][k]) for k in COUNTERS}
    check(min(delta.values()) >= 0 and delta == client["counters"], "counter reset or mismatch")
    tokens = sum(plan["demand"])
    check(delta["generation_tokens_total"] == tokens and delta["prompt_tokens_total"] == COUNT*128
          and not any(delta[k] for k in ("num_preemptions_total", "prefix_cache_hits_total",
                                          "prompt_tokens_cached_total")), "different work")
    check(client["tok_s"] == 1e9*tokens/duration, "client throughput")
    reference = dict(run=label, total_steps=delta[KEYS[0]], drafts=delta[KEYS[2]], accepted=delta[KEYS[3]])
    counts = inspect_cohort(reference, trace, plan["demand"])
    check(counts["observed_span_ns"] <= duration, "client shorter than observed service")
    counts.pop("lifetimes")
    return dict(counts, seed=plan["seed"], mode=plan["mode"], tokens=tokens,
                duration_ns=duration, tok_s=client["tok_s"], hashes=hashes)


def summarize(data):
    groups = defaultdict(dict)
    for row in data:
        groups[row["seed"]][row["mode"]] = row
    pairs = []
    totals = {}
    columns = ("duration_ns", "tokens", "steps", "output_events", "internal_gaps", "pre_tail_vacancy",
               "tail_vacancy", "accepted", "drafts")
    for mode in MODES.values():
        group = [r[mode] for r in groups.values()]
        stats = {k:sum(r[k] for r in group) for k in columns}
        stats["tok_s"] = 1e9*stats["tokens"]/stats["duration_ns"]
        totals[mode] = stats
    for seed, group in groups.items():
        for first, second in (("fifo", "packed"), ("fifo", "longest"), ("longest", "packed")):
            a, b = group[first], group[second]
            matches = sum(x == y for x,y in zip(a["hashes"], b["hashes"], strict=True))
            pairs.append(dict(seed=seed, base=first, policy=second, identical=matches,
                              gain=a["duration_ns"]/b["duration_ns"]-1))
    comparisons = []
    for first, second in dict.fromkeys((p["base"],p["policy"]) for p in pairs):
        subset = [p for p in pairs if p["base"] == first and p["policy"] == second]
        comparisons.append(dict(base=first, policy=second, wins=sum(p["gain"] > 0 for p in subset),
                                groups=len(subset), identical=sum(p["identical"] for p in subset),
                                comparisons=COUNT*len(subset),
                                gain=totals[first]["duration_ns"]/totals[second]["duration_ns"]-1))
    return dict(boundary="single G2 service, synthetic post-hot32 workload", totals=totals,
                rounds=[{k:v for k,v in r.items() if k != "hashes"} for r in data],
                comparisons=comparisons, pairs=pairs, **LIMITS)


def review(folder=HERE/"evidence"):
    content = (folder/"queue.jsonl").read_bytes().replace(b"\r\n", b"\n")
    trace = json.loads(gzip.decompress((folder/"queue.json.gz").read_bytes()))
    check(trace["tag"] == "queue" and digest(trace["log_sha256"])
          and trace["client_sha256"] == sha256(content).hexdigest(), "queue digest")
    g2 = json.loads(gzip.decompress((folder/"g2"/"counts.json.gz").read_bytes()))
    last = g2["rounds"][-1]["after"]
    start = trace["rounds"][0]["before"]
    check(g2["tag"] == "gold" and trace["g2_prefix_sha256"] == g2["log_sha256"]
          and last[0] < integer(trace["g2_prefix_steps"]) < start[0]
          and all(a <= b for a,b in zip(last, start, strict=True)), "unproven G2 boundary")
    previous = None
    data = []
    clients = list(map(json.loads, content.splitlines()))
    for plan, row, t in zip(schedule(), clients, trace["rounds"], strict=True):
        check(previous is None or previous == row["before"], "noncontiguous counters")
        data.append(assess(plan, row, t))
        previous = row["after"]
    return summarize(data)


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
