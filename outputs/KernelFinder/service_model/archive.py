"""Replay the 0731 clocks without inventing unmeasured kernel or network timings."""

import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass

from ascend.p03.delivery import queue_review, study
from ascend.p03.delivery.queue_plans import WIDTH
from ascend.p03.forecast.model import LIMITS

from .account import compare_time
from .graph import check
from .occupancy import counter_proxy, factors, occupancy, ratios


@dataclass(frozen=True)
class Sample:
    key: str
    mode: str
    wall: int
    tokens: int
    intervals: tuple
    jobs: tuple
    client: dict | None = None

    @property
    def residual(self):
        return self.wall - sum(d for _, _, d in self.intervals)


def sample(key, mode, wall, trace, client=None):
    """For interval (i-1,i] use positive deliveries and computed prefill at i."""
    previous, intervals = None, []
    sizes, events = Counter(), Counter()
    for row in trace["rows"]:
        n = 0
        for j, amount, _ in row[-1]:
            if amount > 0:
                n += 1
                sizes[j] += amount
                events[j] += 1
        if previous is not None:
            intervals.append((n, int(row[4] > 0), row[1] - previous))
        previous = row[1]
    clock = None
    if client is not None:
        check(client["duration_ns"] == wall, "client wall mismatch")
        spans = [(a, b) for _, _, a, b, _ in client["times"]]
        clock = occupancy(spans, WIDTH, wall)
        # All full intervals lie between the width-th start and the width-th
        # last finish. The converse was assumed by the old window heuristic.
        first = sorted(a for a, _ in spans)[WIDTH - 1]
        last = sorted(b for _, b in spans)[-WIDTH]
        clock["rank_window_ns"] = max(0, last - first)
        clock["underfull_inside_ns"] = clock["rank_window_ns"] - clock["full_ns"]
        check(clock["underfull_inside_ns"] >= 0, "invalid rank window")
    r = Sample(
        key,
        mode,
        wall,
        sum(sizes.values()),
        tuple(intervals),
        tuple((sizes[j], events[j]) for j in sorted(sizes)),
        clock,
    )
    check(
        r.residual >= 0 and len(r.jobs) == 48 and all(t >= 0 for _, _, t in r.intervals),
        "invalid API window",
    )
    return r


def partition(rows):
    amounts = defaultdict(list)
    for r in rows:
        for count, prefill, duration in r.intervals:
            amounts[f"{count}/prefill={prefill}"].append(duration)
    work = (sum(r.tokens for r in rows), sum(r.wall for r in rows))
    return work, {k: (len(v), sum(v)) for k, v in amounts.items()}


def paired(samples, a, b, matches=None):
    groups = [[row for row in samples if row.mode == name] for name in (a, b)]
    check(groups[0] and [r.key for r in groups[0]] == [r.key for r in groups[1]], "unpaired samples")
    for x, y in zip(*groups, strict=True):
        check(sorted(k for k, _ in x.jobs) == sorted(k for k, _ in y.jobs), "workload drift")
    (x, left), (y, right) = map(partition, groups)
    timing = compare_time(x, y, left, right)
    status = (
        "unknown"
        if matches is None
        else "observed_equal"
        if matches["identical"] == matches["comparisons"]
        else "observed_mismatch"
    )
    clients = None
    if matches is not None:
        totals = []
        for rows in groups:
            work = factors(
                sum(r.tokens for r in rows),
                sum(r.wall for r in rows),
                sum(r.client["area_ns"] for r in rows),
            )
            totals.append(
                dict(
                    work,
                    full_ns=sum(r.client["full_ns"] for r in rows),
                    full_runs=sum(r.client["full_runs"] for r in rows),
                    rank_window_ns=sum(r.client["rank_window_ns"] for r in rows),
                    underfull_inside_ns=sum(r.client["underfull_inside_ns"] for r in rows),
                    full_tok_s=None,
                )
            )
        clients = dict(
            reference=totals[0],
            candidate=totals[1],
            ratios=ratios(*totals),
            clock="client send to receive, not accelerator utilization",
        )
    return dict(
        reference=a,
        candidate=b,
        timing=timing,
        outputs=status,
        client=clients,
        identical_sequences=None if matches is None else matches["identical"],
        compared_sequences=0 if matches is None else matches["comparisons"],
        equal_output_model_gain=None,
        operator_times_ns=None,
        communication_overlap_ns=None,
    )


def load(folder=study.EVIDENCE):
    hot = study.review(folder)
    queue = queue_review.review(folder)
    samples = []
    for k, tag in study.ORDER.items():
        trace = json.loads(gzip.decompress((folder / k / "counts.json.gz").read_bytes()))
        for item in trace["rounds"]:
            key = k + "/" + item["run"]
            r = hot["rounds"][key]
            s = sample(key[1:], tag, r["wall_us"] * 1000, item)
            check(
                len(s.intervals) + 1 == r["steps"] and sum(v for _, v in s.jobs) == r["output_events"],
                "delivery replay drift",
            )
            samples.append(s)
    trace = json.loads(gzip.decompress((folder / "queue.json.gz").read_bytes()))
    clients = map(json.loads, (folder / "queue.jsonl").read_bytes().splitlines())
    extra = [
        sample(str(r["seed"]), r["mode"], r["duration_ns"], t, c)
        for r, t, c in zip(queue["rounds"], trace["rounds"], clients, strict=True)
    ]
    return samples, extra, queue["comparisons"]


def rematch():
    """Gemini's three-way comparison from the earlier, separate rematch."""
    rows = study.model_rows(study.REMATCH)[0]
    data = {k: counter_proxy(rows[k], study.TOKENS) for k in "gab"}
    return dict(
        clock="prefill + decode counter proxy, occupancy unverified",
        verified_lifetimes=False,
        counters=data,
        ratios={k: ratios(data["g"], data[k]) for k in "ab"},
    )


def replay():
    from .calibration import cross_validate

    h, q, comparisons = load()
    return dict(
        boundary="0731 API output intervals grouped by positive deliveries and prefill",
        residual="first output, client and unobserved boundaries",
        rematch_counter_proxy=rematch(),
        hot32=paired(h, "gold", "optb"),
        post_g2=[paired(q, x["base"], x["policy"], x) for x in comparisons],
        queue_prediction=cross_validate(q),
        **LIMITS,
    )


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
