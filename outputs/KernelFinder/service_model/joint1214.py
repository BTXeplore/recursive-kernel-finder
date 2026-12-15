"""1214 joint-consumer study. Offline only. No Ascend libraries or model access."""
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import median

from ascend.p03.forecast.model import LIMITS
from .graph import check, natural
from .paired import grade
from .transcript import ORDER, identity_digest


ARMS = (
    ("system", "plain", "joint"),
    ("increment", "guided", "joint"),
    ("same_graph", "fair", "joint"),
    ("noise", "plain", "plain"),
)
AXES = ("col",) + ("row", "col") * 19
ROUTING = ("scores", "topK", "weights")


def validate_schedule(events):
    """Arbitrary shuffle of two independent chains, assuming identical pure operators."""
    check(type(events) is list and len(events) == 42, "expected 39 normalizations and three router steps")
    check(tuple(x for x in events if x in ("col", "row")) == AXES, "normalization order")
    check(tuple(x for x in events if x in ROUTING) == ROUTING, "routing order")
    return dict(normalizations=len(AXES), routing_positions=[events.index(x) for x in ROUTING],
                legal_interleavings=comb(len(events), len(ROUTING)),
                scope="identical pure operations, private branch states, no shared writes",
                schedule_preserved=True, bit_exact_verified=False, **LIMITS)


def _read(name):
    return json.loads(Path(__file__).with_name(name).read_bytes())


def _means(probe):
    """Eight changing inputs per sample. Keep rational ns, including the denominator 32."""
    check(len(probe) == 4, "four layer probes required")
    modes = [a+"_"+m for a in ("plain", "guided") for m in ("eager", "native", "single")]
    sums = dict.fromkeys(modes, 0)
    for row, layer in zip(probe, (0, 5, 19, 39), strict=True):
        check(natural(row["layer"]) == layer and row["inputs"] == 8, "probe workload")
        check(set(row["ns"]) == set(modes), "incomplete ablation")
        for key, timings in row["ns"].items():
            check(type(timings) is list and len(timings) == 21, "21 timing samples")
            sums[key] += median(natural(v, 1) for v in timings)
    return {k: Fraction(v, 32) for k, v in sums.items()}


def attribute_joint(plain, guided, calls=1):
    """Three paths through the measured 2 by 3 design, keeping sink after capture.

    Columns are eager, graph with native math, graph with the fused tail.
    Calls is a common denominator for the measured ns. Every adjacent
    difference is signed. Averaging paths is a descriptive weighting choice.
    """
    check(all(type(row) is list and len(row) == 3 for row in (plain, guided)), "two rows of three costs")
    calls = natural(calls, 1)
    a, b, c, d, e, f = [Fraction(natural(x, 1), calls) for x in plain+guided]
    paths = [
        dict(bridge=a-d, graph=d-e, sink=e-f),
        dict(graph=a-b, bridge=b-e, sink=e-f),
        dict(graph=a-b, sink=b-c, bridge=c-f),
    ]
    mean = {k: sum(path[k] for path in paths)/3 for k in paths[0]}
    check(all(sum(path.values()) == a-f for path in [*paths, mean]), "inconsistent marginal savings")

    def encode(row):
        return {k: str(v) for k, v in row.items()}

    return dict(paths_ns=list(map(encode, paths)), mean_ns=encode(mean), total_ns=str(a-f),
                scope="local timing differences only", causal=False, **LIMITS)


def _attribution(times):
    cells = [[int(times[name+"_"+mode]*32) for mode in ("eager", "native", "single")]
             for name in ("plain", "guided")]
    return attribute_joint(*cells, calls=32)


def _pair(event, left, right, tokens):
    results = event["results"]
    check(type(results) is dict and list(results) == list(event["order"]), "execution order")
    pair = dict(order=event["order"])
    for key, alias, arm in (("A", "plain", left), ("B", "guided", right)):
        r = results[key]
        expected = 200 if arm in ("fair", "joint") else 0
        check(natural(r["replays"]) == expected, "wrong replay count")
        steps = r["steps_ns"]
        check(r["tokens"] == tokens and type(steps) is list and len(steps) == len(tokens), "token mismatch")
        check(steps[0] == r["first_ns"] and sum(natural(x, 1) for x in steps) <= natural(r["wall_ns"], 1),
              "step partition")
        pair[alias] = {k: r[k] for k in ("tokens", "wall_ns", "first_ns")}
    return pair


def _prediction(a, calls, left, right):
    """A wall time and independent boundary probes only. Extrapolation, no error bound."""
    saved = (left-right)*calls
    estimate = a-saved
    check(estimate > 0, "nonpositive time estimate")
    return dict(predicted_ns=str(estimate), speedup=str(Fraction(a, estimate)),
                break_even_penalty_ns=str(saved), certified=False)


def review(events, trace, programs, boundary_hash, probe, *, require_release=False):
    """Reject missing controls, changed programs, silent fallback, incomplete or extra requests."""
    check(type(events) is list and all(type(x) is dict and "rejected" not in x for x in events),
          "invalid or rejected run")
    it = iter(events)

    def take(**want):
        row = next(it, None)
        check(type(row) is dict and all(type(row.get(k)) is type(v) and row[k] == v
                                        for k, v in want.items()), "missing or inconsistent receipt")
        return row

    start = take(start=True, chips=4, length=5, seed=121415, device="Ascend910_9382", programs=programs)
    sig = identity_digest(trace)
    tokens = trace["tokens"]
    check(len(tokens) == 5, "five generated tokens")
    tag = dict(consumers=boundary_hash, layers=200, reads=258)
    take(reference=sig, tokens=tokens, spans=2641, **tag)

    def verify(arm, phase):
        take(phase=phase, arm=arm, signature=sig, **tag)

    # This archive requires the selected single-kernel path on all 40 layers of both arms.
    verify("fair", "qualify")
    verify("joint", "qualify")
    allocation = take(selection="single", graphs=80, offload=False)["resident"]
    check(len(allocation) == 4 and all(natural(v, 1) for v in allocation), "partition residency")
    times = _means(probe)
    cost = {"plain": times["plain_eager"], "guided": times["guided_eager"],
            "fair": times["plain_single"], "joint": times["guided_single"]}
    studies = {}
    for label, left, right in ARMS:
        take(study=label, arms=[left, right])
        verify(left, "before")
        verify(right, "before")
        take(ready=True, reads=258, graphs=80, warmups=2, synchronized=True)
        rows = [_pair(take(pair=j, order=o), left, right, tokens) for j, o in enumerate(ORDER)]
        verify(right, "after")
        verify(left, "after")
        take(closed=label, reads=258, graphs=80)
        # The bench asserts pre/post identities and reads, and times synchronized requests.
        result = grade(rows, dict(precheck=True, postcheck=True, sealed=True, synchronized=True))
        a, b = [sum(p[k]["wall_ns"] for p in rows) for k in ("plain", "guided")]
        pred = _prediction(a, 200*len(rows), cost[left], cost[right])
        studies[label] = dict(arms=[left, right], result=result, wall_ns=[a, b], forecast=pred,
                              residual_ns=str(b-Fraction(pred["predicted_ns"])))
    end = take(completed=True, signature=sig, consumers=boundary_hash, reads=258)
    if require_release:
        check(natural(end.get("released")) == 80, "incomplete graph release")
    else:
        check("released" not in end, "unexpected release receipt")
    check(next(it, None) is None, "unexpected extra records")
    return dict(studies=studies, tokens=tokens, signature=sig, boundary_sha256=boundary_hash,
                device=start["device"], stack=start["pt"], calls_per_request=200,
                probe_ns={k: str(v) for k, v in times.items()}, attribution=_attribution(times),
                measured_service=False, **LIMITS)


def replay():
    data = _read("joint1214.json")
    programs = data["programs"]
    source = Path(__file__).resolve().parents[1] / "ascend" / "joint1214"
    for name in ("joint", "sink"):
        raw = (source / (name+".py")).read_bytes().replace(b"\r\n", b"\n")
        check(sha256(raw).hexdigest() == data["release_programs"]["joint1214/"+name],
              "release implementation changed")
    # The replication and four-device run use the same explicit stream
    # binding. The initial single-device probe predates this correction.
    for name in ("joint1214/joint", "joint1214/sink", "plain", "guided"):
        check(data["release_programs"][name] == programs[name], "replication program changed")
    check(data["numeric_controls"]["candidate"] == data["probe_programs"]["joint1214/sink"],
          "numeric witness for another kernel")
    check(data["numeric_controls"]["values"] == 2048
          and data["numeric_controls"]["native_mismatches"] == 1164
          and data["numeric_controls"]["explicit_mismatches"] == 0,
          "missing negative or positive control")
    prior = _read("requests1214.json")["signed"]
    for name in ("plain", "guided", "weights", "ranges", "hashrows"):
        check(programs[name] == prior[0]["programs"][name], "baseline changed")
    schedule = validate_schedule(list(AXES+ROUTING))
    reference = _read("traces1214.json")[prior[-1]["signature"]]
    trace = [row for token in reference["details"] for row in token]
    boundary = data["boundary"]
    check(len(boundary) == len(trace) and all(
        len(row) == 7 and row[:2] == ref[1:3] and all(
            isinstance(h, str) and len(h) == 64 and set(h) <= set("0123456789abcdef") for h in row
        ) for row, ref in zip(boundary, trace)
    ), "consumer digests or reference bridge changed")
    digest = sha256(json.dumps(boundary, separators=(",", ":")).encode()).hexdigest()
    check(digest == data["boundary_sha256"], "consumer identity changed")
    for name in ("plain", "guided", "trial4", "decode"):
        check(data["release_programs"][name] == data["probe_programs"][name], "probe changed")
    check([x["hash"] for x in data["probe"]] == [x["hash"] for x in data["replication"]],
          "probe reference outputs changed")
    result = review(data["events"], reference, programs, digest, data["probe"])
    repeat = data["repeat"]
    next_programs = repeat[0]["programs"]
    check(set(next_programs) == set(programs) | {"joint1214/release"}
          and all(programs[k] == next_programs[k] for k in programs if k != "jointbench"),
          "retest changed the timed implementation")
    raw = (source / "release.py").read_bytes().replace(b"\r\n", b"\n")
    check(sha256(raw).hexdigest() == next_programs["joint1214/release"], "release code changed")
    check(all(repeat[0][k] == data["events"][0][k] for k in ("pt", "runtime")), "retest software changed")
    check(data["exits"] == [{"exit": 0, "destroy_errors": 60}, {"exit": 0, "destroy_errors": 0}],
          "teardown record changed")
    check(data["failed_capture"] == {"rejected": "single", "mismatch": [0, 10, list(range(7))]},
          "capture counterexample changed")
    second = review(repeat, reference, next_programs, digest, data["probe"], require_release=True)
    return dict(result, repeat=second["studies"], exits=data["exits"], failed_capture=data["failed_capture"],
                schedule=schedule, numeric_controls=data["numeric_controls"],
                replica_stack=data["replica_stack"], replica_attribution=_attribution(_means(data["replication"])),
                replication_ns={k: str(v) for k, v in _means(data["replication"]).items()},
                scope="five-token text decode, four sequential device partitions, warm weights")
