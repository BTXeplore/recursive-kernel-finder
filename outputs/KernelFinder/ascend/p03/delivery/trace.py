"""Exact replay of a closed cohort. Timing intervals are output-to-output only."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import accumulate
import gzip
import json
from pathlib import Path

from ..abba.model import digest, validate
from ..forecast.graph import check
from ..forecast.model import rational
from .model import integer, predict_tail

WIDTH = 12
TARGET = 1024
COUNT = 48


@dataclass
class Job:
    first: int = 0
    last: int = 0
    tokens: int = 0
    events: int = 0
    closed: bool = False

    def record(self, step, n, done):
        check(not self.closed, "output after finish")
        integer(n, 0, 8)
        integer(done, 0, 1)
        if n:
            if not self.events:
                self.first = step
            self.last = step
            self.events += 1
            self.tokens += n
        self.closed = bool(done)
        check(self.tokens <= TARGET, "excess tokens")


def load_boot(root, name, tag):
    folder = Path(root)/name
    summary = json.loads((folder/"summary.json").read_bytes())
    validate(summary, tag)
    trace = json.loads(gzip.decompress((folder/"counts.json.gz").read_bytes()))
    check(trace["tag"] == tag and digest(trace["log_sha256"]), "different trace")
    r1, r2 = trace["rounds"]
    check(r1["after"][0] < r2["before"][0] and
          all(a <= b for a, b in zip(r1["after"], r2["before"], strict=True)), "overlapping rounds")
    return [account(s, t) for s, t in zip(summary["rounds"], trace["rounds"], strict=True)]


def account(summary, trace):
    result = inspect_cohort(summary, trace, [TARGET]*COUNT)
    us = rational(summary["duration_s"])*1_000_000
    check(us.denominator == 1 and us > 0, "unsupported wall time precision")
    return dict(result, wall_us=int(us))


def inspect_cohort(summary, trace, budgets):
    """Anonymous trace. Validate the budget multiset without guessing client IDs."""
    check(len(budgets) == COUNT and all(integer(b, 1, TARGET) for b in budgets), "bad cohort")
    uniform = all(b == TARGET for b in budgets)
    rows = trace["rows"]
    steps = integer(summary["total_steps"], 1)
    check(summary["run"] == trace["run"] and len(rows) == steps, "wrong formal slice")
    before, after = trace["before"], trace["after"]
    totals = [integer(b)-integer(a) for a, b in zip(before, after, strict=True)]
    check(totals[:4] == [steps, sum(budgets), summary["drafts"], summary["accepted"]]
          and len(totals) == 5, "summary and formal counters disagree")
    check([steps]+[sum(r[i] for r in rows) for i in (3,5,6,7)] == totals, "server totals disagree")
    jobs = {}
    prefix = None
    previous = [0, 0]
    first_count = trial_mismatches = bad_first = overhang = finish_mismatches = 0
    for i, row in enumerate(rows, 1):
        seq, api, core, generated, prefill, q, a, f, running, waiting, cells = row
        check(integer(seq) == before[0]+i, "wrong output order")
        integer(api, previous[0])
        integer(core, previous[1])
        check(i > 1 or api == core == 0, "absolute timestamp")
        previous = [api, core]
        for counter in (running, waiting):
            if counter is not None:
                integer(counter)
        integer(prefill)
        integer(q, 0, WIDTH)
        integer(f, 0, 7*q)
        integer(a, 0, f)
        check(0 < len(cells) <= WIDTH and len({c[0] for c in cells}) == len(cells), "duplicate or empty batch")
        first = [n for j, n, _ in cells if n and (j not in jobs or not jobs[j].events)]
        positive = sum(n > 0 for _, n, _ in cells)
        first_count += len(first)
        bad_first += sum(n != 1 for n in first)
        trial_mismatches += int(q != positive-len(first))
        excess = positive+a-generated
        overhang += excess
        finish_mismatches += int(not 0 <= excess <= 7*sum(done for _, _, done in cells))
        for j, n, done in cells:
            integer(j, 0, COUNT-1)
            jobs.setdefault(j, Job()).record(i, n, done)
        check(integer(generated) == sum(n for _, n, _ in cells), "delivery mismatch")
        if prefix is None and len(jobs) == COUNT and all(job.events for job in jobs.values()):
            cut = i
            prefix = {}
            if not uniform:
                continue
            # Prefix-only API intervals between two consecutive decode-only outputs.
            recent = rows[max(0, i-129):i]
            intervals = [y[1]-x[1] for x, y in zip(recent, recent[1:])
                         if x[4] == y[4] == 0 and y[1] > x[1]]
            prefix = predict_tail(i, [[job.tokens, job.events] for job in jobs.values()],
                                  decode_intervals_ns=intervals)
    check(prefix is not None and all(j.closed for j in jobs.values())
          and sorted(j.tokens for j in jobs.values()) == sorted(budgets),
          "not a completed cohort")
    spans = sorted((j.first, j.last, j.events) for j in jobs.values())
    # Occupancy means first-to-last positive emission, not the engine's running queue.
    edges = [0]*(steps+2)
    for first, last, _ in spans:
        edges[first] += 1
        edges[last+1] -= 1
    live = list(accumulate(edges[1:-1]))
    check(max(live) <= WIDTH, "more overlapping lifetimes than client capacity")
    delivered = sum(n for _, _, n in spans)
    gaps = sum(live)-delivered
    front = WIDTH*cut - sum(live[:cut])
    tail = WIDTH*(steps-cut) - sum(live[cut:])
    check(gaps >= 0 and delivered+gaps+front+tail == WIDTH*steps, "inconsistent occupancy")
    check(cut == max(j.first for j in jobs.values()), "bad prefix")
    prefix.update(at_step=cut, actual_steps=steps-cut,
                  api_remaining_ns=rows[-1][1]-rows[cut-1][1],
                  engine_remaining_ns=rows[-1][2]-rows[cut-1][2])
    # Pre-first-iteration time and final client drain are not part of this clock.
    if uniform and cut > 1:
        for k in ("aggregate", "per_request", "common_rate"):
            prefix[k+"_ns"] = round(Q(rows[cut-1][1]*prefix[k+"_steps"], cut-1))
    return dict(steps=steps, output_events=delivered, internal_gaps=gaps,
                pre_tail_vacancy=front, tail_vacancy=tail, tail=prefix,
                drafts=summary["drafts"], accepted=summary["accepted"],
                events_minus_drafts=delivered-summary["drafts"],
                observed_span_ns=rows[-1][1], lifetimes=spans,
                draft_checks=dict(first=first_count, nonunit_first=bad_first,
                                  mismatched_iterations=trial_mismatches,
                                  emissions_plus_accepted_minus_tokens=overhang,
                                  inconsistent_with_finish_cap=finish_mismatches))
