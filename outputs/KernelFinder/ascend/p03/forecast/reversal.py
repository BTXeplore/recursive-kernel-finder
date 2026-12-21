"""Freeze paired service scenarios, detect step/rate reversals, then audit a result.

No file access in forecast_reversal. The separate replay uses the archived
hot32 summaries as data. All service decisions use exact rational arithmetic.
"""
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

from .graph import check
from .model import HISTORY, LIMITS, Work, bounds, explain, forecast_e2e, pool


FIELDS = ("saving_us", "length_ratio", "residual_ratio")
FAST = "faster_step_slower_run"
SLOW = "slower_step_faster_run"


def _work(record):
    check(type(record) is dict and set(record) == set(Work.__annotations__), "work fields")
    check(all(type(v) is int and v.bit_length() <= 256 for v in record.values()), "invalid counter")
    return Work(**record)


def _historical(base, row):
    """Transfer a whole observation on a relative scale, preserving its dependence."""
    check(type(row) is dict and set(row) == {"baseline", "candidate"}, "historical pair")
    g, t = _work(row["baseline"]), _work(row["candidate"])
    check(g.tokens == t.tokens == base.tokens, "historical output mismatch")
    return dict(saving_us=[base.wall * (1 - t.wall / g.wall)] * 2,
                length_ratio=[t.length / g.length] * 2, residual_ratio=[t.residual / g.residual] * 2)


def _extremes(base, box):
    d, a, o = (box[k] for k in FIELDS)
    # q = relative wall per step, u = relative delivery per step. Rate ratio = u/q.
    q0, q1 = 1 - d[1] / base.wall, 1 - d[0] / base.wall
    u0, u1 = a[0] * o[0], a[1] * o[1]
    # A reversal may occur only inside the wall interval. Testing just its two
    # endpoints misses e.g. q in [0.8, 1.2], u=0.9 and q=0.95.
    possible, forced = set(), set()
    if q0 < 1 and u0 < min(1, q1):
        possible.add(FAST)
    if q1 > 1 and u1 > max(1, q0):
        possible.add(SLOW)
    if u1 < q0 and q1 < 1:
        forced.add(FAST)
    if u0 > q1 and q0 > 1:
        forced.add(SLOW)
    return (base.rate * u0 / q1, base.rate * u1 / q0), possible, forced


def _actual(base, measured):
    check(measured.tokens == base.tokens, "candidate output mismatch")
    d = base.wall - measured.wall
    steps = base.steps - measured.steps
    price = d * (base.steps + measured.steps) / 2
    count = steps * (base.wall + measured.wall) / 2
    net = base.elapsed_us - measured.elapsed_us
    check(price + count == net, "elapsed time identity")
    comparison = explain(base, measured)
    comparison[SLOW] = d < 0 and net > 0
    return dict(**comparison, tok_s=str(measured.rate), step_us_saved=str(d), steps_saved=steps,
                step_component_us=str(price), count_component_us=str(count), net_us_saved=net,
                reversal=FAST if comparison[FAST] else SLOW if comparison[SLOW] else None,
                min_delivery_ratio_both_exclusive=str(measured.wall / base.wall *
                                                       max(1, HISTORY / base.rate)))


def _fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def forecast_reversal(baseline, scenarios=None, history=None, candidate=None, frozen_sha256=None):
    """Freeze before measuring. To audit, repeat the same inputs with candidate and digest.

    Scenarios are the existing forecast_e2e boxes. History contributes one
    additional point scenario per matched pair. No cross-pair products.
    """
    base = _work(baseline)
    check((candidate is None) == (frozen_sha256 is None), "need both candidate and frozen_sha256")
    scenarios = [] if scenarios is None else scenarios
    history = [] if history is None else history
    check(type(scenarios) is list and type(history) is list and len(scenarios) + len(history) <= 4096,
          "scenario list or count")
    boxes = []
    for item in scenarios:
        check(type(item) is dict and set(item) == set(FIELDS), "need joint wall, length and residual bounds")
        boxes.append({k: bounds(item[k]) for k in FIELDS})
    boxes.extend(_historical(base, row) for row in history)
    projection = forecast_e2e(baseline, boxes)
    projection.update(step_alone_sufficient=False, history_pairs=len(history),
                      source="conditional_joint_scenarios")
    if not boxes:
        check(candidate is None, "cannot score an empty forecast")
        return projection
    intervals, possible, forced = zip(*(_extremes(base, b) for b in boxes))
    lo, hi = min(x for x, _ in intervals), max(y for _, y in intervals)
    check(projection["tok_s"] == [str(lo), str(hi)], "rate identity")
    projection.update(possible_reversals=sorted(set.union(*possible)),
                      forced_reversals=sorted(set.intersection(*forced)),
                      reversal_in_every_scenario=all(forced),
                      same_host_direction=("gain" if lo > base.rate else "loss" if hi < base.rate
                                           else "tie" if lo == hi == base.rate else "inconclusive"))
    # Commit to the normalized forecast inputs and output, excluding the outcome.
    seal = _fingerprint(dict(version="rkf.hot32.reversal.v1", baseline=baseline, history=history,
                             history_tok_s=str(HISTORY), projection=projection,
                             boxes=[{k: list(map(str, b[k])) for k in FIELDS} for b in boxes]))
    projection["frozen_sha256"] = seal
    if candidate is not None:
        check(type(frozen_sha256) is str and frozen_sha256 == seal, "forecast digest mismatch")
        measured = _work(candidate)
        actual = _actual(base, measured)
        point = (base.wall - measured.wall, measured.length / base.length, measured.residual / base.residual)
        actual["in_joint_set"] = any(all(box[k][0] <= v <= box[k][1] for k, v in zip(FIELDS, point))
                                     for box in boxes)
        actual["in_rate_union"] = any(x <= measured.rate <= y for x, y in intervals)
        actual["in_rate_hull"] = lo <= measured.rate <= hi
        projection["observed"] = actual
    return projection


# PR 38, docs/math/global-compatibility. Input hashes cover the four complete
# client summaries and the independent grade. No archive code is imported.
GLOBAL = Path(__file__).resolve().parents[5] / "docs" / "math" / "global-compatibility"
# Pins the retrospective inputs and projections, including the older calibration.
PROJECTIONS = "3bd060c4816e5ed7c82e95bf34cb849a1146371081f8281c97d99b47f3afb145"
ARCHIVE = {
    "g1": "42beb068a264a1765557ec7b72ffee28d0381ebdbc9d3093ff567f53c09e6b93",
    "g2": "dcb3ab29762e30c1abdbfb7c7d614f34b6e43fed6ff0a0910e7d53d21ed537fe",
    "t1": "132d080e814a8d43523b0eb18787871a1cfbd4f675fcf1f9097347ccfba282c2",
    "t2": "a3f6073dcf5197e4a4cb26e0753ed2f3bda8fe78539e0242592ec3e7032d8d39",
    "grade": "55ff4bb432b240c9843526389ed1aadc16f3b8dad5bf6448b431e64b0d0f10c2",
}


def _archive(root, label):
    path = root / ("grade.json" if label == "grade" else f"evidence/{label}/summary.json")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    check(sha256(data).hexdigest() == ARCHIVE[label], "archive drift " + label)
    return json.loads(data)


def _rows(root, arm):
    return [r for i in "12" for r in _archive(root, arm + i)["rounds"]]


def global_history():
    """Return the four v21/row2 pairs as sensitivity inputs for a later study."""
    from .study import TOKENS
    return [dict(baseline=vars(pool([g], TOKENS)), candidate=vars(pool([t], TOKENS)))
            for g, t in zip(_rows(GLOBAL, "g"), _rows(GLOBAL, "t"), strict=True)]


def _calibration():
    from .study import ROOT, TOKENS, model_rows
    old = model_rows(ROOT / "rematch")[0]
    return [dict(baseline=vars(pool([g], TOKENS)), candidate=vars(pool([t], TOKENS)))
            for k in ("a", "b") for g, t in zip(old["g"], old[k], strict=True)]


def freeze_archive(root=GLOBAL):
    """Retrospective projection using only previous pairs and the reference arm."""
    from .study import TOKENS
    history = _calibration()
    requests = [dict(baseline=vars(pool([row], TOKENS)), history=history) for row in _rows(root, "g")]
    return [dict(**req, frozen_sha256=forecast_reversal(**req)["frozen_sha256"]) for req in requests]


def replay(root=GLOBAL):
    """Audit the four fixed-output pairs in their original order. No device claim."""
    from .lattice import assess
    from .study import TOKENS
    frozen = freeze_archive(root)
    check(_fingerprint(frozen) == PROJECTIONS, "retrospective projection drift")
    # Check the discrete support before reading any outcomes. The continuous
    # projection and its digest keep every original historical point.
    grids = [assess(req["baseline"], req["history"]) for req in frozen]
    grade = _archive(root, "grade")
    g, t = _rows(root, "g"), _rows(root, "t")
    rounds = {}
    for req, grid, row, ref in zip(frozen, grids, t, grade["pairs"], strict=True):
        scored = forecast_reversal(**req, candidate=vars(pool([row], TOKENS)))
        scored["history_grid"] = grid
        observed = scored["observed"]
        observed["rate_hit_score"] = observed["in_rate_union"] if grid["rate_scorable"] else None
        observed["joint_hit_score"] = observed["in_joint_set"] if grid["joint_scorable"] else None
        check((observed["same_host"], observed["history"], observed["acceptance"]) ==
              (ref["wins_pair"], ref["beats_history"], ref["acceptance_ok"]), "grade mismatch")
        rounds[ref["pair"]] = scored
    check(list(rounds) == ["1/r1", "1/r2", "2/r1", "2/r2"], "pair order")
    gold, trial = pool(g, TOKENS), pool(t, TOKENS)
    total = dict(_actual(gold, trial), baseline_tok_s=str(gold.rate),
                 baseline=vars(gold), candidate=vars(trial))
    reversals = sum(r["observed"]["reversal"] is not None for r in rounds.values())
    both = sum(r["observed"]["same_host"] and r["observed"]["history"] for r in rounds.values())
    accepted = all(r["observed"]["acceptance"] for r in rounds.values())
    check(both == grade["both_count"] and (both == 4) == grade["stable_throughput"]
          and accepted == grade["acceptance_ok"], "service gates")
    # A point is a possible counter tuple. Each round contributes at most one
    # score per metric, regardless of how many such tuples remain possible.
    history_scores = dict(scope="conditional_historical_scenarios",
                          projected_points=sum(len(grid["points"]) for grid in grids),
                          round_count=len(rounds),
                          rate_hull_hits=sum(r["observed"]["in_rate_hull"] for r in rounds.values()))
    for metric in ("rate", "joint"):
        possible = metric + "_points_possible"
        history_scores[possible] = sum(grid[possible] for grid in grids)
        votes = [r["observed"][metric + "_hit_score"] for r in rounds.values()]
        scorable = [v for v in votes if v is not None]
        history_scores[metric + "_scorable_rounds"] = len(scorable)
        history_scores[metric + "_hits"] = sum(scorable) if scorable else None
    return dict(source="hot32_global_reversal", boundary="client_scheduler_steps",
                calibration="retrospective_rematch_8_pairs", candidate=grade["candidate"],
                history_scores=history_scores,
                independent_boot_pairs=2, rounds=rounds, total=total, reversal_count=reversals,
                both_count=both, stable_throughput=grade["stable_throughput"],
                acceptance_ok=grade["acceptance_ok"], unverified=grade["unverified"], **LIMITS)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
