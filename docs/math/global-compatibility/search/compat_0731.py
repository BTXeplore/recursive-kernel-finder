"""Standalone integer-cost replay for the 0731 bridge. No model, NPU or source tree needed.

    python -B -S compat_0731.py /path/to/evidence --mode cold
    python -B -S compat_0731.py /path/to/evidence --mode hot --request-only

With service_model on the Python path call crosscheck(result, compatibility.solve).
The result is a table calculation, not a transfer estimate or a selection policy.
"""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from statistics import median


CANDIDATES = ("dl1", "dl2", "dl3", "row2", "row4", "dec256")
EDGE_TAGS = ("gold", "mirror", *CANDIDATES)
BYTE_TAGS = (*EDGE_TAGS, "plaina", "swift")
BYTE_ROWS = (1, 8, 24, 25, 32, 33, 64, 65, 95, 96, 97, 128, 240, 255, 256, 257, 384, 385, 513)
WEIGHTS = {"A": 43, "B": 40, "C": 2}
# Per-worker v21 reservations. L0A, L0B and L0C are separate memories.
BUDGET = {"L1": 512*1024, "UB": 192*1024, "L0A": 65536, "L0B": 65536, "L0C": 65536}
BASE = {
    "L1A": ("L1", 256*1024), "L1B": ("L1", 256*1024),
    "gamma": ("UB", 4096*4), "meta": ("UB", 7680), "pool": ("UB", 168*1024),
    **{k: (k, 65536) for k in ("L0A", "L0B", "L0C")},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def load(data):
    return json.loads(data, object_pairs_hook=unique)


def rows(path):
    return [load(line) for line in path.read_bytes().splitlines()]


def bytecases(data, byte_tags=BYTE_TAGS):
    """All declared arms were executed for each size and flag pair. Null slots count as presence tests."""
    expected = [(m, s) for m in BYTE_ROWS for s in "ABCD"]
    for row, (m, side) in zip(data, expected, strict=True):
        require(type(row["rows"]) is int and (row["rows"], row["side"]) == (m, side), "byte case")
        require(set(row["arms"]) == set(byte_tags), "byte arm coverage")
        for tag, result in row["arms"].items():
            bits = result["bits"]
            require(isinstance(bits, list) and len(bits) == 6 and all(b is True for b in bits)
                    and result["inputs"] is True, f"byte mismatch at {m}/{side}/{tag}")
    return dict(cases_per_arm=len(expected), arms=len(byte_tags), defined_outputs_per_arm=19*20,
                absent_slots_per_arm=19*4, inputs_checked_per_case=8,
                boundary="untimed eager, per-call equality to gold and input preservation")


def ticks(value):
    """One tick is 0.1 ns. Reject excess precision, never round the input table."""
    require(type(value) in (int, float, Decimal), "timing type")
    scaled = Fraction(str(value))*10000
    require(scaled > 0 and scaled.denominator == 1, "invalid 0.1 ns timing")
    return scaled.numerator


def table(edges, mode="cold", tags=CANDIDATES):
    """Return both a solver request and a separate direct enumeration of all constant choices."""
    require(mode in ("cold", "hot"), "timing boundary")
    require(tags and len(tags) == len(set(tags)) and set(tags) <= set(EDGE_TAGS), "tag selection")
    selected = [r for r in edges if r["m"] == 96 and r["side"] in WEIGHTS]
    require(len(selected) == 3 and {r["side"] for r in selected} == set(WEIGHTS), "side costs")
    by_side = {r["side"]: r for r in selected}
    medians = {}
    for s in WEIGHTS:
        row = by_side[s]
        require(type(row["m"]) is int and row["profile"] == "normal" and row["graph"] is True
                and type(row["repeat"]) is int and row["repeat"] == 1
                and row["seed"] == 73159+16*4+"ABC".index(s), "edge case")
        require(set(row[mode]) == set(EDGE_TAGS) and set(row["errors"]) == set(EDGE_TAGS)-{"gold"},
                "edge tags")
        mask = (True, True, True, True, s == "A", s == "C")
        for v in row["errors"].values():
            require(len(v) == 6 and all((type(x) in (int, float, Decimal) and x == 0) if present
                                        else x is None for x, present in zip(v, mask)), "slot mismatch")
        require(all(len(v) == 5 for v in row[mode].values()), "sample count")
        medians[s] = {t: median([ticks(v) for v in row[mode][t]]) for t in tags}

    # Calls are serialized. One owner pays shared reservations once for the entire module.
    used = {p: sum(n for pool, n in BASE.values() if pool == p) for p in BUDGET}
    require(all(used[k] <= v for k, v in BUDGET.items()), "v21 budget exceeded")
    consumers = []
    for s, count in WEIGHTS.items():
        options = [dict(id=t, cost=count*medians[s][t], bind={"module": t},
                        use=used.copy() if s == "A" else {}) for t in tags]
        consumers.append(dict(id=s, rows=options))
    local = {s: min(v.values()) for s, v in medians.items()}
    winners = {s: sorted(t for t in tags if medians[s][t] == local[s]) for s in WEIGHTS}
    independent = sum(count*local[s] for s, count in WEIGHTS.items())
    totals = {t: sum(count*medians[s][t] for s, count in WEIGHTS.items()) for t in tags}
    best = min(totals.values())
    shared = sorted(k for k, v in totals.items() if v == best)
    intersection = set.intersection(*(set(v) for v in winners.values()))
    require(best >= independent and bool(intersection) == (best == independent), "inconsistent cost gap")
    return dict(request=dict(consumers=consumers, capacities=BUDGET.copy()), mode=mode, unit="0.1 ns",
                weights=WEIGHTS.copy(), medians=medians, local_winners=winners, totals=totals,
                shared_winners=shared, independent_cost=independent, cost=best, gap=best-independent,
                can_dispatch=False, authorizes_speed_claim=False)


def crosscheck(result, solve):
    """Compare the generic optimizer against the independently enumerated table and its ties."""
    return verify_answer(result, solve(**result["request"]))


def verify_answer(result, answer):
    require(answer["can_dispatch"] is False and answer["authorizes_speed_claim"] is False,
            "unexpected dispatch or speed claim")
    require(answer["status"] == "optimal" and all(result[k] == answer[k] for k in
            ("cost", "independent_cost", "gap")), "solver cost")
    winner = result["shared_winners"][0]
    require(answer["choices"] == {s: winner for s in WEIGHTS} and answer["bindings"] == {"module": winner}
            and answer["optimal_count"] == len(result["shared_winners"]), "solver ties or witness")
    require(answer["usage"] == result["request"]["consumers"][0]["rows"][0]["use"], "solver resources")
    return answer


def replay(folder, mode="cold", tags=CANDIDATES):
    raw = (folder/"edge3/edge.jsonl").read_bytes().splitlines()
    edges = [json.loads(line, parse_float=Decimal, object_pairs_hook=unique) for line in raw]
    return table(edges, mode, tags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs="?", type=Path, default=Path(__file__).resolve().parents[1]/"screen")
    parser.add_argument("--mode", choices=("hot", "cold"), default="cold")
    parser.add_argument("--controls", action="store_true", help="add gold and mirror to the six choices")
    parser.add_argument("--request-only", action="store_true", help="emit only the compatibility.solve input")
    args = parser.parse_args()
    result = replay(args.evidence, args.mode, EDGE_TAGS if args.controls else CANDIDATES)
    if args.request_only:
        result = result["request"]
    else:
        result["bytecheck"] = bytecases(rows(args.evidence/"bytes3/bytes.jsonl"))
    print(json.dumps(result, indent=2, allow_nan=False))
