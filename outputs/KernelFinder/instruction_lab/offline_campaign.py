"""A finite CPU campaign. One receipt per matched ablation or selection workload."""

import gzip
import hashlib
import itertools
import json
import random
import time
from dataclasses import asdict
from math import gcd
from statistics import median

from . import layout_ablation as la
from .summary_search import Domain, Prices, Reader, WireReplay, run, synthesize

GRID = tuple(
    itertools.product(
        (1, 2, 3, 4),
        (128, 256),
        (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384),
        (0, 31, 127, 511, 2047),
        (15, 30, 45, 65, 80, 95, 110),
        (31, 127, 511),
    )
)
SELECTION_LIMIT = 1 << 18
CONTROL_NAMES = ("dense", "local", "star", "balanced")
VERSION = 1


def permute(i, n, multiplier):
    if gcd(n, multiplier) != 1:
        raise ValueError("nonbijective workload traversal")
    return (i * multiplier + 17257) % n


def ablate(i, graphs, check):
    key = permute(i, len(GRID), 1009)
    layers, rows, rate, startup, percent, budget = GRID[key]
    machine = la.Machine(rows, 8, rate, startup, percent)
    ops = graphs[layers]
    model = la.Model(ops, machine)
    arms = list(la.ARMS)
    random.Random(1017 + key).shuffle(arms)
    first = bool(key % 2)
    results = []
    for arm in arms:
        check()
        a = la.bounded(model, arm, budget, first)
        mem = la.bounded(model, arm, budget, first, measure_memory=True)
        if (mem["best"], mem["states"], mem["lower"]) != (
            a["best"],
            a["states"],
            a["lower"],
        ):
            raise RuntimeError(
                "memory instrumentation changed the node-budget decision"
            )
        a["python_peak_bytes"] = mem["python_peak_bytes"]
        # Second comparison has equal soft wall budget, including baseline setup
        # and ending before frontier dating. All observed wall times are retained.
        timed = la.bounded(model, arm, 1 << 18, first, time_budget_ns=2_000_000)
        results.append((a, timed))
    optimum, witness = la.oracle(ops, machine, check)
    if model.complete(witness) != optimum:
        raise ValueError("independent optimum witness does not replay")
    for pair in results:
        for a in pair:
            if (
                not a["lower"] <= optimum <= a["best"]
                or model.complete(a["witness"]) != a["best"]
            ):
                raise ValueError("invalid dual bound or primal candidate")
            a["oracle_gap"] = a["best"] - optimum
            a["witness"] = "".join("1" if v else "0" for v in a["witness"])
    return {
        "type": "ablation",
        "id": key,
        "fold": "holdout" if layers >= 3 else "calibration",
        "layers": layers,
        "machine": asdict(machine),
        "node_budget": budget,
        "local_first": first,
        "oracle": optimum,
        "oracle_bits": list(witness),
        "results": results,
    }


def selection_input(key):
    rng = random.Random(33013 + key)
    p = rng.choice((3, 4, 6, 8))
    k = rng.choice((2, 4, 8, 16, 32, 64, 128, 512))
    family = key % 4
    if family == 0:
        rows = [rng.randrange(max(1, k // 2), 3 * k + 2) for _ in range(p)]
    elif family == 1:
        rows = [
            rng.randrange(0, k + 1) if j % 3 else rng.randrange(3 * k, 9 * k + 1)
            for j in range(p)
        ]
    elif family == 2:
        rows = [
            rng.randrange(0, 3 * k + 1)
            if j != p - 1
            else rng.randrange(4 * k, 8 * k + 1)
            for j in range(p)
        ]
    else:
        rows = [rng.choice((0, 1, k - 1, k, 2 * k, 4 * k)) for _ in range(p)]
    island = rng.randint(2, max(2, p - 1))
    readers = tuple(
        Reader(
            rng.choice((max(1, k // 4), k, 2 * k)),
            rng.randrange(p),
            "q1" if j == 3 and key % 3 == 0 else "q0",
            "v1" if j and key % 5 == 0 else "v0",
        )
        for j in range(2 + key % 3)
    )
    return Domain(tuple(rows), tuple(j // island for j in range(p)), readers), Prices(
        rng.choice((0, 1, 3, 7)), rng.choice((0, 1, 4))
    )


def selection(i, check, *, physical_replay=False, seed_offset=0):
    key = permute(i, SELECTION_LIMIT, 129971)
    d, prices = selection_input(key)
    plans = synthesize(d, prices)
    strong = min(CONTROL_NAMES, key=lambda n: prices.key(plans[n].cost))
    gen, ref = plans["generated"], plans[strong]
    if prices.key(gen.cost) > prices.key(ref.cost):
        raise ValueError("lost a control plan")
    # Predictions and the incumbent are fixed before constructing unseen scores.
    rng = random.Random(16000001 + key + seed_offset)
    scores = {
        q: [rng.randrange(-63, 64) for _ in range(sum(d.rows))]
        for q in sorted({r.score_key for r in d.readers})
    }
    values = {
        v: bytes(rng.randrange(256) for _ in range(sum(d.rows)))
        for v in sorted({r.value_key for r in d.readers})
    }

    def decode(rank, epoch, index):
        byte = values[epoch][index]
        return ((byte & 15) ^ 8) - 8, ((byte >> 4) ^ 8) - 8

    # A separately written full stable sort is the semantics oracle. Ties, empty
    # ranks and distinct table/score epochs are present in held-out cases.
    expected = []
    for r in d.readers:
        v = scores[r.score_key]
        indexes = sorted(range(len(v)), key=lambda j: (-v[j], j))[: r.k]
        expected.append([(j, v[j], decode(r.rank, r.value_key, j)) for j in indexes])
    stats = {}
    for name in (strong, "generated"):
        check()
        wire = WireReplay(d)
        calls = 0

        def counted(rank, epoch, index):
            nonlocal calls
            calls += 1
            return decode(rank, epoch, index)

        got = run(d, plans[name], scores, counted, wire=wire)
        c = plans[name].cost
        if got != expected or (wire.wire, wire.cross, wire.messages) != (
            c.wire,
            c.cross_island,
            c.messages,
        ):
            raise ValueError(
                "observable ports or measured encoded lengths differ from model"
            )
        stats[name] = {
            "wire": wire.wire,
            "cross": wire.cross,
            "messages": wire.messages,
            "decodes": calls,
        }
    scores_cost = {n: prices.key(p.cost)[0] for n, p in plans.items()}
    record = {
        "type": "selection",
        "id": key,
        "fold": "holdout" if key % 4 >= 2 else "calibration",
        "family": key % 4,
        "domain": asdict(d),
        "prices": asdict(prices),
        "strongest": strong,
        "costs": scores_cost,
        "observed_materialization": stats,
        "output_sha256": hashlib.sha256(repr(expected).encode()).hexdigest(),
    }
    if (
        scores_cost["generated"] * 100 <= 95 * scores_cost[strong]
        and scores_cost[strong]
    ):
        record["program"] = [g._asdict() for g in gen.groups]
    if physical_replay:
        # Both paths use exactly the same codec, validation and warmed inputs.
        # The benchmark covers this in-process reference region, without a network.
        timings = {strong: [], "generated": []}
        for j in range(6):
            order = (strong, "generated") if (j + key) % 2 else ("generated", strong)
            for name in order:
                check()
                wire = WireReplay(d)
                start = time.perf_counter_ns()
                got = run(d, plans[name], scores, decode, wire=wire)
                elapsed = time.perf_counter_ns() - start
                if got != expected:
                    raise ValueError("timed output differs")
                timings[name].append(elapsed)
        record["paired_cpu_region_ns"] = timings
        record["median_paired_saving_ns"] = median(
            x - y for x, y in zip(timings[strong], timings["generated"])
        )
    return record


def record(path, row):
    raw = json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with path.open("ab") as f:
        f.write(gzip.compress(raw, compresslevel=4, mtime=0))


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def accumulate(totals, row):
    def add(table, k, value):
        table[k] = table.get(k, 0) + value

    if row["type"] == "selection":
        dest = totals.setdefault("selection", {}).setdefault(row["fold"], {})
        ref = row["strongest"]
        old, new = row["costs"][ref], row["costs"]["generated"]
        a, b = (row["observed_materialization"][k] for k in (ref, "generated"))
        positive = old > 0 and new * 100 <= old * 95
        add(dest, "cases", 1)
        add(dest, "proxy_5pct_wins", positive)
        add(dest, "less_total_wire", b["wire"] < a["wire"])
        add(dest, "less_cross_island", b["cross"] < a["cross"])
        add(
            dest,
            "wins_with_less_wire_and_no_extra_cross",
            positive and b["wire"] < a["wire"] and b["cross"] <= a["cross"],
        )
        if "paired_cpu_region_ns" in row:
            timing = row["paired_cpu_region_ns"]
            actual = (
                median((x - y) / x for x, y in zip(timing[ref], timing["generated"]))
                >= 0.05
            )
            add(dest, "cpu_timed", 1)
            add(dest, "cpu_positive", actual)
            add(dest, "cpu_positive_recalled_by_proxy", actual and positive)
            add(dest, "proxy_predicted_on_cpu_sample", positive)
        return
    truth = row["oracle"]
    for a, b in row["results"]:
        for regime, result in (("node_cap", a), ("wall_cap", b)):
            dest = (
                totals.setdefault("ablation", {})
                .setdefault(row["fold"], {})
                .setdefault(regime, {})
                .setdefault(result["arm"], {})
            )
            good = 100 * truth <= 95 * result["baseline"]
            add(dest, "cases", 1)
            add(dest, "oracle_positives", good)
            add(
                dest,
                "recalled_positives",
                good and 100 * result["best"] <= 95 * result["baseline"],
            )
            add(dest, "found_optimum", result["best"] == truth)
            add(dest, "certified_optimum", result["certified_gap"] == 0)
            for k in (
                "states",
                "assignments",
                "proven_assignments",
                "pending_assignments",
                "search_wall_ns",
                "oracle_gap",
                "certified_gap",
            ):
                add(dest, k, result[k])
            if result["python_peak_bytes"] is not None:
                dest["max_python_peak_bytes"] = max(
                    dest.get("max_python_peak_bytes", 0), result["python_peak_bytes"]
                )
