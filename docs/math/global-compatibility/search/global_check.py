"""Replay direct.sh without a device. The proxy cannot authorize dispatch."""
import argparse
from hashlib import sha256
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import (LOCK, ORDER, PINS, READERS, ROOT, SCREEN, SEEDS, SIDES, TAGS,
                    counterexamples, fuzz, join, require, review, sources, topology)
from compat_0731 import bytecases, load, rows, replay, verify_answer
sys.path.pop(0)

FROZEN = "AAAAAAABAAACAAAAACAAAACAACAAABCA"
EDGE = [1,24,25,26,31,32,47,48,49,50,63,64,65,79,80,95,96,97,128,240,384,385,512,1035,1536]
DIRTY = [20000,3073,3072,1537,385,384,64,15,0,8]
FLAGS = [[True, False], [False, False], [False, True], [True, True]]


def number(value):
    return type(value) in (float, int) and 0 <= value < math.inf


def matches(v, expected):
    return (number(v) and v == 0) if expected else v is None


def outputs(delta, side):
    require(side in "ABCD" and len(side) == 1 and isinstance(delta, list) and len(delta) == 6,
            "six slots required")
    mask = [True]*4 + [side in "AD", side in "CD"]
    require(all(matches(x, m) for x, m in zip(delta, mask)), "nonzero or optional slot drift")


def probe(records):
    """Intersect the same candidate identities across readers, calls and seeds."""
    requirements = []
    for record in records:
        require(record["sides"] == SIDES, "proxy sides")
        for i, slots in enumerate(READERS):
            at_i = {tag: record["deltas"][tag][i] for tag in TAGS}
            require(all(len(row) == 6 for row in at_i.values()), "proxy slot count")
            for slot in (*slots, *sorted(set(range(6))-set(slots))):
                requirements.append({tag for tag, row in at_i.items() if matches(row[slot], slot in slots)})
    common = join(requirements)["feasible"]
    # The original protocol fails the entire run if any arm has bad data, including controls.
    result = review(records)
    tag = result["nominee"]
    paired = [Fraction(row[tag]["over_mirror"]) < 1 for row in result["scores"][1:]]
    constraints = [common, {tag}, {tag} if result["proxy_confirmed"] else set()]
    for scores in result["scores"][1:]:
        constraints.append({name for name in TAGS if Fraction(scores[name]["ratio"]) < 1
                            and Fraction(scores[name]["over_mirror"]) < 1})
    return dict(frozen=result, full_chain_compatible=common,
                nominee_beats_mirror_paired=paired,
                nominee_after_both_timing_checks=join(constraints)["feasible"])


def suites():
    for name, seed, sizes in (("edge", 73159, EDGE), ("cover", 957771, range(25, 97))):
        yield name, seed, [(m, s, "normal", True) for m in sizes for s in "ABCD"]
    yield "dirty", 3449, [(m, s, "normal" if m else "zero", True) for s in "ABC" for m in DIRTY]
    yield "fuzz", 9551, list(fuzz(9551))


def cases(folder, tags=TAGS):
    counts = {}
    for name, seed, expected in suites():
        data = rows(folder/(name+"3")/(name+".jsonl"))
        for i, (record, case) in enumerate(zip(data, expected, strict=True)):
            fields = tuple(record[k] for k in ("m", "side", "profile", "graph"))
            require(fields == case and type(fields[0]) is int and type(fields[3]) is bool
                    and record["seed"] == seed+i and type(record["seed"]) is int
                    and type(record["repeat"]) is int and record["repeat"] == 1, name+" case")
            require(set(record["errors"]) == set(tags), name+" coverage")
            for delta in record["errors"].values():
                outputs(delta, case[1])
            if name == "edge":
                for mode in ("cold", "hot"):
                    samples = record[mode]
                    require(set(samples) == {"gold", *tags} and all(
                        len(v) == 5 and all(number(t) and t > 0 for t in v) for v in samples.values()),
                        "edge timing records")
        counts[name] = len(data)
    return counts


def fixed(data, tag):
    ratios = []
    for i, (row, side) in enumerate(zip(data, FROZEN, strict=True)):
        require(type(row["case"]) is int and row["case"] == i, "fixed index")
        outputs(row["delta"], side)
        timings = row["timing"]
        if i == 0:
            require(timings == {}, "zero-row timing")
            continue
        require(set(timings) == {tag, "native", "gold"}, "fixed arms")
        for stats in timings.values():
            require(set(stats) == {"cold_p50_us", "cold_p95_us", "hot_p50_us"}
                    and all(number(x) and x > 0 for x in stats.values()), "fixed statistics")
        ratios.append(timings[tag]["cold_p50_us"]/timings["gold"]["cold_p50_us"])
    return dict(cases=len(data), timed=len(ratios), wins=sum(v < 1 for v in ratios),
                median_cold_ratio=median(ratios), worst_cold_ratio=max(ratios))


def invariants(data):
    # Group 1 probes an ideal constraint, separate from equality to the v21 reference.
    expected = [(1, m, x) for m in (1, 24, 96, 385, 1711, 4179) for x in (False, True)]
    expected += [(2, m, None) for m in (17, 96, 385, 1537, 3073, 4179)]
    expected += [(k, m, True) for k, sizes in ((3, (16385, 20000, 32768, 50000)), (4, range(7)),
                                               (5, (96,)), (6, DIRTY)) for m in sizes]
    expected += [(7, m, None) for m in ([12, 96, 240, 512], [512, 240, 96, 12])]
    expected += [(k, m, flags) for m in (96, 4179) for flags in FLAGS for k in (8, 9)]
    expected += [(10, steps, eps) for steps in (1, 5, 20, 40) for eps in (1e-6, 1e-5, 1e-3)]
    failed, graph_bytes, single_row = [0, 0], [], []
    for (k, m, v), (kind, key, field) in zip(data, expected, strict=True):
        require(type(k) is int and k == kind and json.dumps(m) == json.dumps(key), "invariant row")
        if k == 1:
            require(v["extreme"] is field and number(v["residual"]) and type(v["passed"]) is bool
                    and (not v["passed"] or v["residual"] <= 1e-5), "residual")
            failed[int(field)] += int(not v["passed"])
        elif k == 2:
            x, y = v["max_abs"]
            require(len(x) == len(y) == 6 and all(number(z) for z in x+y), "row permutation")
            single_row.append(max(y))
        elif k == 7:
            require(type(v["delta"]) is int, "graph memory")
            graph_bytes.append(v["delta"])
        elif k == 10:
            require(v["eps"] == field and len(v["rel_l2"]) == 6 and all(map(number, v["rel_l2"])),
                    "fp64 comparison")
        else:
            require(json.dumps(v) == json.dumps(field), "invariant value")
    return dict(probes=len(data), normal_failures=failed[0], extreme_failures=failed[1],
                graph_memory_deltas=graph_bytes, max_single_row_difference=max(single_row))


def metadata(meta, controls=None):
    for field in ("control_sha256", "entry", "parser"):
        require(meta[field] == PINS[field], "control drift "+field)
    require(set(meta["sources"]) == set(meta["binaries"]) == set(TAGS), "build coverage")
    stages = [name+"3" for name, _, _ in suites()] + ["direct3", "bytes3"]
    protocol = ROOT/"PROTOCOL.md"
    require(meta["protocol_sha256"] == PINS["protocol_sha256"], "protocol digest")
    if protocol.is_file():
        # A Git checkout may use CRLF. Hash the archived LF representation.
        normalized = protocol.read_text(encoding="utf8").encode()
        require(sha256(normalized).hexdigest() == PINS["protocol_sha256"], "protocol drift")
    for tag in TAGS:
        stages += ["build-"+tag, "fixed"+tag+"3", "invariant"+tag+"3"]
        prefix = "rkf_"+tag
        require(meta["sources"][tag] == PINS["sources"][tag], "source hashes "+tag)
        bins = meta["binaries"][tag]
        require(bins == PINS["binaries"][tag] and set(bins) == {"lib"+prefix+"_kernels.so", "_"+prefix+"_ext.cpython-312-aarch64-linux-gnu.so"}
                and all(re.fullmatch("[a-f0-9]{64}", h) for h in bins.values()), "binaries "+tag)
    if controls is not None:
        for k in ("control_sha256", "entry", "parser", "protocol_sha256", "tests"):
            require(controls[k] == meta[k], "inconsistent controls "+k)
        for k in ("sources", "binaries"):
            require(set(controls[k]) == set(ORDER) and all(controls[k][t] == meta[k][t] for t in TAGS),
                    "control candidates "+k)
        for t in ORDER[:3]:
            require(controls["sources"][t] == PINS["sources"][t], "control source "+t)
            stages.append("build-"+t)
        require(controls["binaries"] == PINS["binaries"], "control binary")
    require(all(type(meta["tests"][k]) is int and meta["tests"][k] == 0 for k in stages),
            "unsuccessful stage")
    return meta["binaries"]


def service_identity(folder, nominee, binaries):
    """Require the actual service to use the proxy nominee, including a failed hold-out nomination."""
    require(binaries is not None, "cannot connect the service to a missing build record")
    reference = PINS["binaries"]["gold"]
    for boot in ("g1", "t1", "t2", "g2"):
        arm = "gold" if boot[0] == "g" else nominee
        graph = load((folder/boot/"graph.json").read_bytes())
        require(graph["namespace"] == ("mk_p0_3" if arm == "gold" else "rkf_"+arm), boot+" namespace")
        topology(graph)
        require(load((folder/boot/"summary.json").read_bytes())["tag"] == arm, boot+" tag")
        require(load((folder/boot/"boot.json").read_bytes())["bin"] ==
                (reference if arm == "gold" else binaries[arm]), boot+" binary drift")
    return dict(boots=4, candidate=nominee, matched_recorded_build=True)


def validate_lock(lock, result, manifest, gaps):
    nominee = result["frozen"]["nominee"]
    baseline = PINS
    require(lock["nominee"] == nominee and lock["proxy"] == result["frozen"] and
            lock["order"] == ["g1", "t1", "t2", "g2"] and lock["can_dispatch"] is False, "locked nominee")
    require(lock["protocol"] == manifest["protocol_sha256"] and lock["source"] == manifest["sources"][nominee]
            and lock["binaries"] == {"gold":baseline["binaries"]["gold"], nominee:manifest["binaries"][nominee]},
            "locked build")
    for mode, table in gaps.items():
        verify_answer(table, lock["deployment_model"][mode])
    return True


def audit(folder=SCREEN, service=None, lock=LOCK):
    counts = cases(folder)
    arms = {tag: dict(fixed=fixed(rows(folder/f"fixed{tag}3/frozen.jsonl"), tag),
                      invariants=invariants(rows(folder/f"invariant{tag}3/inv.jsonl"))) for tag in TAGS}
    result = probe([load((folder/f"direct3/p{seed}.json").read_bytes()) for seed in SEEDS])
    bytecheck = bytecases(rows(folder/"bytes3/bytes.jsonl"))
    gaps = {mode: replay(folder, mode) for mode in ("cold", "hot")}
    manifest = load((folder/"direct.json").read_bytes())
    controls = load((folder/"controls.json").read_bytes())
    binaries = metadata(manifest, controls)
    frozen = validate_lock(load(lock.read_bytes()), result, manifest, gaps)
    identity = service_identity(service, result["frozen"]["nominee"], binaries) if service else None
    return dict(**result, suites=counts, single_arm=arms, bytecheck=bytecheck, six_candidate_table_only=gaps,
                binary_manifest_present=binaries is not None, service_identity=identity, lock_matches=frozen,
                matched_recorded_hashes_and_timing_checks=(
                    result["nominee_after_both_timing_checks"] if binaries else []),
                warnings=["proxy only, external MoE and attention replaced with projections",
                          "byte and input checks apply only to the 76 eager cases, independent numerical probes separate",
                          "recorded build hashes do not attest the loaded binaries on each call"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=SCREEN, help="screening records (default ../screen)")
    parser.add_argument("--service", type=Path, help="optional parent of g1, t1, t2, g2 to bind to the nominee")
    parser.add_argument("--lock", type=Path, default=LOCK, help="selection record (default ../LOCK.json)")
    parser.add_argument("--sources", type=Path, help="optional private source tree with gold/ and direct/")
    parser.add_argument("--static-only", action="store_true", help="skip device records and the lock")
    args = parser.parse_args()
    if args.service and args.static_only:
        parser.error("--service requires screening evidence")
    report = dict(static=sources(args.sources), counterexamples=counterexamples(),
                  device=None if args.static_only else audit(args.evidence, args.service, args.lock),
                  can_dispatch=False, authorizes_speed_claim=False)
    print(json.dumps(report, indent=2, allow_nan=False))
