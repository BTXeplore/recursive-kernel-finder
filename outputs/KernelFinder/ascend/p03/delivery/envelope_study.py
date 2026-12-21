"""Retrospective occupancy price stress test on the instrumented 0731 archive.

Do not treat a table of sample medians as a deterministic device contract.
"""
from collections import defaultdict
import gzip
import json
from statistics import median

from ..forecast.graph import check
from ..forecast.model import LIMITS
from .envelope import envelope
from .study import EVIDENCE, ORDER
from .trace import load_boot, TARGET, COUNT, WIDTH


def _tails(name):
    verified = load_boot(EVIDENCE, name, ORDER[name])
    runs = json.loads(gzip.decompress((EVIDENCE/name/"counts.json.gz").read_bytes()))["rounds"]
    for run, summary in zip(runs, verified, strict=True):
        rows, start = run["rows"], summary["tail"]["at_step"]
        remaining = [TARGET]*COUNT
        for row in rows[:start]:
            for j, n, _ in row[-1]:
                remaining[j] -= n
        demand = [x for x in remaining if x]
        check(len(demand) == summary["tail"]["outstanding"] and all(x > 0 for x in demand),
              "wrong cohort at the last first delivery")
        times = []
        for prev, row in zip(rows[start-1:-1], rows[start:], strict=True):
            active = {j for j, r in enumerate(remaining) if r}
            check({j for j, n, _ in row[-1] if n} == active and not row[4], "not a closed progressing tail")
            times.append((len(active), row[1]-prev[1]))
            for j, n, _ in row[-1]:
                remaining[j] -= n
                check(remaining[j] >= 0, "token budget")
        check(not any(remaining) and sum(t for _, t in times) == summary["tail"]["api_remaining_ns"],
              "tail ledger mismatch")
        yield demand, times


def _curve(name):
    buckets = defaultdict(list)
    for _, times in _tails(name):
        for width, elapsed in times:
            buckets[width].append(elapsed)
    check(set(buckets) == set(range(1, WIDTH+1)), "sparse calibration")
    prices = [round(median(buckets[i])) for i in range(1, WIDTH+1)]
    return dict(samples=[len(buckets[i]) for i in range(1, WIDTH+1)], median_ns=prices)


def replay():
    reference, candidate = _curve("g1"), _curve("b1")
    cases = {}
    for name in ("b2", "g2"):
        for i, (work, times) in enumerate(_tails(name), 1):
            n = len(work)
            x, y = reference["median_ns"][:n], candidate["median_ns"][:n]
            paired = envelope(work, 8, x, y, "shared_steps")
            free = envelope(work, 8, x, y)
            observed_ns = sum(t for _, t in times)
            # Both prices applied to the SAME observed widths. This is an
            # offline sensitivity calculation, not a second physical run.
            g, b = [sum(table[k-1] for k, _ in times) for table in (x, y)]
            lo, hi = paired["minimum"]["delta_ns"], paired["maximum"]["delta_ns"]
            low, high = free["minimum"]["delta_ns"], free["maximum"]["delta_ns"]
            check(low <= lo <= b-g <= hi <= high, "witness outside conditional envelope")
            slow = paired["single_slow_width_excluding_setup"]
            observed = sum(k == slow["width"] for k, _ in times)
            bound = observed*slow["penalty_ns"]-slow["guaranteed_saving_outside_width_ns"]
            check(b-g <= bound, "slow-width bound")
            cases[f"{name}/r{i}"] = dict(
                single_slow_width=slow, observed_slow_rounds=observed, conditional_upper_ns=bound,
                remaining=work, observed_steps=len(times), observed_api_ns=observed_ns,
                calibration_residual_ns=observed_ns-(g if name == "g2" else b),
                shared_steps_delta_range_ns=[lo, hi], independent_delta_range_ns=[low, high],
                reprice_observed_widths_delta_ns=b-g,
                fastest_witness=paired["minimum"]["candidate_steps"],
                slowest_witness=paired["maximum"]["candidate_steps"])
    return dict(scope="retrospective_0731_output_intervals", calibration=dict(g1=reference, b1=candidate),
                cases=cases, measured_counterfactual=False, physical_cost_guarantee=False, **LIMITS)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
