"""Bounded instruction-window search for the fused dual RMSNorm."""
import argparse
from array import array
from contextlib import ExitStack
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from random import Random
from statistics import median
import subprocess

from .driver import DevicePtr, GPU
from .evidence import disassemble
from .planner import buffer_shapes, element_count, plan
from .ptx import emit_module
from .reference import evaluate, make_inputs


GUARD_WORDS = 16
GUARD = array("I", [0x5E3279AC] * GUARD_WORDS)
RULES = ("terms-first", "pairwise", "down-broadcast")


class Buffer:
    def __init__(self, gpu, count):
        self.count = count
        self.start = gpu.allocate((count + 2 * GUARD_WORDS) * 4)
        self.data = DevicePtr(self.start.value + GUARD_WORDS * 4)
        self.end = DevicePtr(self.data.value + count * 4)

    def reset_guards(self, gpu):
        gpu.upload(self.start, GUARD)
        gpu.upload(self.end, GUARD)

    def check(self, gpu, name):
        if (gpu.download(self.start, GUARD_WORDS, "I") != GUARD
                or gpu.download(self.end, GUARD_WORDS, "I") != GUARD):
            raise ValueError(f"{name}: a guard region around the allocation changed")


def input_case(recipe, report, shapes, seed, stress):
    dimensions = report["axis_sizes"]
    host = make_inputs(recipe, dimensions, seed)
    if stress:
        width = dimensions["feature"]
        host["x"][:width] = array("f", [0.0] * width)
        host["skip"][:width] = array("f", [0.0] * width)
        # Mix signed near-zero terms and finite larger values in the next row.
        if dimensions["row"] > 1:
            for j in range(width):
                host["x"][width + j] = (-1.0 if j % 2 else 1.0) * 2.0 ** ((j % 21) - 12)
    return host, evaluate(recipe, dimensions, shapes, host)


def upload(gpu, buffers, host):
    for name, values in host.items():
        gpu.upload(buffers[name].data, values)


def verify(gpu, buffers, host, reference, launch):
    for buffer in buffers.values():
        buffer.reset_guards(gpu)
    upload(gpu, buffers, host)
    for name in reference:
        gpu.poison(buffers[name].data, buffers[name].count)
    launch()
    gpu.sync()
    errors = {}
    for name, buffer in buffers.items():
        buffer.check(gpu, name)
        values = gpu.download(buffer.data, buffer.count)
        if name in host:
            if values.tobytes() != host[name].tobytes():
                raise ValueError(f"{name}: a read-only input changed")
            continue
        largest = 0.0
        for got, wanted in zip(values, reference[name]):
            error = abs(got - wanted)
            if not isfinite(error) or error > 2e-5 + 1e-4 * abs(wanted):
                raise ValueError(f"{name}: {got} did not match the FP64 reference {wanted}")
            largest = max(largest, error)
        errors[name] = largest
    return errors


def timed(gpu, graphs, rounds, replays, seed):
    keys = list(graphs)
    records = {name: [] for name in keys}
    rng = Random(seed)
    for i in range(rounds + 4):
        rng.shuffle(keys)
        for name in keys:
            duration = gpu.time_microseconds(graphs[name]) / replays
            if i >= 4:
                records[name].append(duration)
    return {name: {"p50_us_per_launch": median(samples),
                   "p95_us_per_launch": sorted(samples)[ceil(0.95 * len(samples)) - 1],
                   "samples_us_per_launch": samples}
            for name, samples in records.items()}


def candidate_ptx(gpu, destination, tools, recipe, report, shapes, stage, rules, probe=False,
                  vector_io=False):
    destination.mkdir(parents=True, exist_ok=True)
    ptx = destination / "kernel.ptx"
    ptx.write_text(emit_module(recipe, report, shapes, [stage], gpu.arch,
                               reduction_rules=rules, profile_reductions=probe, vector_io=vector_io),
                   encoding="utf-8")
    cubin = gpu.assemble(ptx)
    details = {"rules": rules, "vector_io": vector_io,
               "cubin_sha256": sha256(cubin.read_bytes()).hexdigest()}
    try:
        details["sass_opcodes"] = disassemble(cubin, tools)[stage.name]
    except (OSError, subprocess.CalledProcessError, KeyError) as exc:
        details["disassembly_error"] = str(exc)
    function = gpu.load(cubin, [stage.name])[stage.name]
    return function, details


def experiment(args, gpu, recipe, report, shapes, stage):
    if stage.equations != ("s", "u", "r", "t", "y") or recipe["outputs"] != ["r", "y"]:
        raise ValueError("this experiment expects the archived dual RMSNorm")
    dims = report["axis_sizes"]
    rows = dims["row"]
    buffer_names = stage.reads + stage.writes
    buffers = {name: Buffer(gpu, element_count(shapes[name], dims)) for name in buffer_names}
    pointers = tuple(buffers[name].data for name in buffer_names)
    host, reference = input_case(recipe, report, shapes, 1009, False)

    trace, probe = candidate_ptx(gpu, args.out / "probe", args.tools,
                                 recipe, report, shapes, stage, {}, probe=True)
    windows = 2
    cycle_ptr = gpu.allocate(rows * windows * 8)
    probe["max_abs_error"] = verify(gpu, buffers, host, reference,
                                    lambda: gpu.launch(trace, rows, (*pointers, cycle_ptr)))
    spans = gpu.download(cycle_ptr, rows * windows, "Q")
    names = ("s", "t")
    probe["warps"] = {names[i]: list(spans[i::windows]) for i in range(windows)}
    probe["window_medians_cycles"] = {name: median(samples)
                                      for name, samples in probe["warps"].items()}
    order = sorted(range(windows), key=lambda i: -probe["window_medians_cycles"][names[i]])
    probe["visit_order"] = [names[i] for i in order]

    proposals = [("baseline", {})]
    if args.vector_only:
        proposals.append(("vector4-io", {}))
    else:
        proposals.extend((f"{names[i]}-{rule}", {i: rule}) for i in order for rule in RULES)
    candidates = {}
    graphs = {}
    launches = {}
    hashes = {}

    for name, rules in proposals:
        kernel, details = candidate_ptx(gpu, args.out / name, args.tools,
                                       recipe, report, shapes, stage, rules, vector_io=name == "vector4-io")
        candidates[name] = details
        fingerprint = details["cubin_sha256"]
        if fingerprint in hashes:
            details["status"] = "identical_binary"
            details["same_as"] = hashes[fingerprint]
            continue
        hashes[fingerprint] = name

        def launch(function=kernel):
            gpu.launch(function, rows, pointers)

        try:
            details["max_abs_error_screen"] = verify(gpu, buffers, host, reference, launch)
        except ValueError as exc:
            if name == "baseline":
                raise
            details["status"] = "verification_failed"
            details["failure"] = str(exc)
            continue

        def repeat(function=launch):
            for _ in range(args.replays):
                function()

        launches[name] = launch
        graphs[name] = gpu.capture(repeat)
        details["status"] = "screened"

    upload(gpu, buffers, host)
    screening = timed(gpu, graphs, args.rounds, args.replays, 1009)
    nominee = min(screening, key=lambda name: screening[name]["p50_us_per_launch"])
    confirm = []
    for seed in (3011, 5011):
        stress_in_timing = seed == 5011 and not args.vector_only
        host, reference = input_case(recipe, report, shapes, seed, stress_in_timing)
        compare = {name: graphs[name] for name in dict.fromkeys(("baseline", nominee))}
        errors = {"baseline": verify(gpu, buffers, host, reference, launches["baseline"])}
        gate_failure = None
        if nominee != "baseline":
            try:
                errors[nominee] = verify(gpu, buffers, host, reference, launches[nominee])
            except ValueError as exc:
                gate_failure = str(exc)
                del compare[nominee]
                errors["baseline"] = verify(gpu, buffers, host, reference, launches["baseline"])
        record = timed(gpu, compare, args.rounds, args.replays, seed)
        baseline, contender = record["baseline"], record.get(nominee)
        gain = 1 - contender["p50_us_per_launch"] / baseline["p50_us_per_launch"] if contender else None
        confirm.append({"seed": seed, "zero_and_mixed_scale_rows": stress_in_timing,
                        "timings": record, "max_abs_error": errors, "p50_reduction": gain,
                        "p95_not_worse": bool(contender and
                                              contender["p95_us_per_launch"] <= baseline["p95_us_per_launch"]),
                        "candidate_gate_failure": gate_failure})
    stress_check = {}
    if args.vector_only:
        host, reference = input_case(recipe, report, shapes, 5003, True)
        for name, launch in launches.items():
            try:
                stress_check[name] = {"max_abs_error": verify(gpu, buffers, host, reference, launch)}
            except ValueError as exc:
                if name == "baseline":
                    raise
                stress_check[name] = {"failure": str(exc)}
    passed = (nominee != "baseline"
              and all(c["p95_not_worse"] and c["p50_reduction"] >= 0.03 for c in confirm)
              and "failure" not in stress_check.get(nominee, {}))
    return {"device": gpu.name, "architecture": gpu.arch, "shape": dims,
            "stage": stage.name, "kernel_launches_per_sample": args.replays, "rounds": args.rounds,
            "timing_scope": "one warmed graph containing repeated identical launches; divided by launch count",
            "probe_scope": "instrumented per-warp clock64 ranges, including stalls and probe effects",
            "probe": probe, "candidates": candidates, "screening": screening,
            "nominee": nominee, "confirmation": confirm, "extra_stress_check": stress_check,
            "selected": nominee if passed else "baseline",
            "acceptance": "FP64 and guard checks, at least 3% p50 reduction, p95 not worse on each holdout seed"}


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=724)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--replays", type=int, default=32,
                        help="kernel launches captured within one timed graph replay")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--vector-only", action="store_true",
                        help="compare 128-bit vector I/O against the scalar data layout")
    parser.add_argument("--tools", type=Path, help="directory containing nvdisasm")
    parser.add_argument("--out", type=Path, default=here / "window-results")
    args = parser.parse_args()
    if min(args.rows, args.width, args.rounds, args.replays) < 1:
        parser.error("dimensions, rounds and replay count must be positive")
    recipe = json.loads((here.parent / "norm_formula.json").read_text(encoding="utf-8"))
    report, _, plans = plan(recipe, {"row": args.rows, "feature": args.width})
    stage = next(chain[0] for chain in plans.values() if len(chain) == 1)
    shapes = buffer_shapes(recipe, report)
    with ExitStack() as stack:
        report = experiment(args, GPU(stack, args.device), recipe, report, shapes, stage)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(json.dumps({field: report[field] for field in ("device", "shape", "nominee", "selected")}))


if __name__ == "__main__":
    main()
