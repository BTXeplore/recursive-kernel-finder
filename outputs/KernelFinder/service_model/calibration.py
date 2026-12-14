"""Retrospective six-fold diagnostic. Exclude every policy of the held-out seed."""

from collections import defaultdict
from random import Random
from statistics import mean

from ascend.p03.delivery.queue_plans import MODES, SEEDS, WIDTH, plans

from .graph import check
from .schedule import simulate

DRAWS = 32


def predict(training, seed, demand):
    """The only held-out inputs are the predeclared seed and token budgets.

    This is a service-time table, with no claimed measurements of operators.
    Per-budget event counts are resampled independently. Policies share draws.
    """
    check(
        len(training) == 15 and all(row.key != str(seed) for row in training), "held-out contamination"
    )
    jobs, costs, walls = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in training:
        walls[row.mode].append(row.wall)
        for target, count in row.jobs:
            jobs[target].append(count)
        for active, _, duration in row.intervals:
            costs[active].append(duration)
    check(
        set(costs) == set(range(1, WIDTH + 1)) and set(demand) <= jobs.keys(),
        "missing training support",
    )
    profiles = {n: dict(wall_ns=round(mean(v))) for n, v in costs.items()}
    # replace the unmeasured first interval with mean whole-window residual
    boundary = round(mean(r.residual for r in training))
    rng = Random(seed)
    wall = defaultdict(list)
    for _ in range(DRAWS):
        chunks = []
        for target in demand:
            n = rng.choice(jobs[target])
            # Only the number of events affects the schedule. No token predictions.
            q, r = divmod(target, n)
            chunks.append([q + 1] * r + [q] * (n - r))
        for mode in MODES.values():
            rec = simulate((), mode, demand, [0] * len(demand), chunks, WIDTH, profiles)
            check(len(rec["first_steps"][0]["deliveries"]) == WIDTH, "incomplete first wave")
            wall[mode].append(rec["wall_ns"] - profiles[WIDTH]["wall_ns"] + boundary)
    return dict(
        constant={k: mean(r.wall for r in training) for k in walls},
        policy_mean={k: mean(v) for k, v in walls.items()},
        resampled={k: mean(v) for k, v in wall.items()},
    )


def cross_validate(rows):
    fixed = {p["seed"]: p["demand"] for p in plans()}
    checks = []
    expected = {(str(j), mode) for j in SEEDS for mode in MODES.values()}
    check(
        len(rows) == len(expected) and {(x.key, x.mode) for x in rows} == expected, "incomplete folds"
    )
    for seed in SEEDS:
        training = [r for r in rows if r.key != str(seed)]
        predictions = predict(training, seed, fixed[seed])
        actual = {r.mode: r.wall for r in rows if r.key == str(seed)}
        checks.append(dict(seed=seed, actual_ns=actual, estimates_ns=predictions))
    scores = {}
    for method in checks[0]["estimates_ns"]:
        errors, wins, ties = [], 0, 0
        for test in checks:
            actual = test["actual_ns"]
            estimate = test["estimates_ns"][method]
            errors.extend(abs(estimate[k] - v) for k, v in actual.items())
            top = [k for k, v in estimate.items() if v == min(estimate.values())]
            if len(top) == 1:
                wins += int(actual[top[0]] == min(actual.values()))
            else:
                ties += 1
        scores[method] = dict(mae_ms=mean(errors) / 10**6, best_policy_hits=wins, ties=ties)
    return dict(
        scope="retrospective, one service, synthetic requests, six seeds",
        draws=DRAWS,
        scores=scores,
        folds=checks,
        independent_hardware_validation=False,
    )
