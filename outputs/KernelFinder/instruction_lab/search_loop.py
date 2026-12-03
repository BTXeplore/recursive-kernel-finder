"""Search joint cut and SM89 schedules against a measured incumbent."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from .driver import GPU
from .pipeline import GuardedBuffer, build_and_disassemble, verify_plan
from .planner import buffer_shapes, element_count, plan_auto
from .ptx import MAX_SLOTS_PER_THREAD, emit_module
from .window_search import input_case, timed, upload


SEEDS = (1009, 3011, 5011)
AUDIT_SEEDS = (7013, 9011)
MIN_GAIN = 0.03
MIN_WINS = 0.8
DEFAULT_CUT = "stage_0_4/stage_4_5"


@dataclass(frozen=True)
class Candidate:
    cut: str
    block: int = 256
    vector_io: bool = True
    use_fma: bool = True
    reduction: str = "serial"

    @property
    def schedule(self):
        layout = "vec4" if self.vector_io else "scalar"
        math = "fma" if self.use_fma else "mul-add"
        return f"b{self.block}-{layout}-{math}-{self.reduction}"

    @property
    def key(self):
        return f"{self.cut} @ {self.schedule}"


def paired(reference, contender):
    if len(reference) != len(contender) or not reference:
        raise ValueError("timing samples must be paired")
    if any(not isfinite(v) or v <= 0 for v in (*reference, *contender)):
        raise ValueError("timings must be finite and positive")
    gains = [(a - b) / a for a, b in zip(reference, contender)]
    tail = ceil(0.95 * len(reference)) - 1
    return {
        "median_gain": median(gains),
        "faster_fraction": sum(g > 0 for g in gains) / len(gains),
        "p95_ratio": sorted(contender)[tail] / sorted(reference)[tail],
    }


def qualifies(result):
    return (result["median_gain"] >= MIN_GAIN and result["faster_fraction"] >= MIN_WINS
            and result["p95_ratio"] <= 1)


class Trial:
    def __init__(self, gpu, args, recipe, report, stages, plans):
        self.gpu, self.args = gpu, args
        self.recipe, self.report, self.stages, self.plans = recipe, report, stages, plans
        self.shapes = buffer_shapes(recipe, report)
        sizes = report["axis_sizes"]
        self.buffers = {name: GuardedBuffer(gpu, element_count(axes, sizes))
                        for name, axes in self.shapes.items()}
        self.modules = {}
        self.graphs = {}
        self.launches = {}
        self.inputs = {}
        self.descriptions = {}

    def setup(self, candidate):
        if candidate.key in self.launches:
            return
        gpu, args = self.gpu, self.args
        schedule = candidate.schedule
        if schedule not in self.modules:
            source = emit_module(
                self.recipe, self.report, self.shapes, self.stages, gpu.arch,
                vector_io=candidate.vector_io, block=candidate.block, use_fma=candidate.use_fma,
                reduction_rules={i: candidate.reduction for i in range(len(self.recipe["equations"]))},
            )
            self.modules[schedule] = build_and_disassemble(
                gpu, args.out / "kernels" / schedule, source, [stage.name for stage in self.stages], args.tools
            )
        functions, disasm = self.modules[schedule]
        chain = self.plans[candidate.cut]
        launches = [
            (functions[stage.name],
             tuple(self.buffers[n].data for n in (*stage.reads, *stage.writes)))
            for stage in chain
        ]

        def launch():
            for function, pointers in launches:
                gpu.launch(function, args.rows, pointers, block=candidate.block)

        self.launches[candidate.key] = launch
        self.descriptions[candidate.key] = {
            **asdict(candidate),
            "segments": [{"stage": s.name, "equations": s.equations, "reads": s.reads, "writes": s.writes}
                         for s in chain],
            "cubin_sha256": disasm["cubin_sha256"],
            "sass_status": disasm["status"],
            "static_sass": {s.name: disasm.get("stages", {}).get(s.name) for s in chain},
        }

    def measure(self, seed, candidates):
        if seed not in self.inputs:
            stress = seed in (5011, 9011) and all(
                self.recipe["inputs"].get(n) == ["row", "feature"] for n in ("x", "skip")
            )
            self.inputs[seed] = input_case(
                self.recipe, self.report, self.shapes, seed, stress=stress
            )
        host, expected = self.inputs[seed]
        valid, errors, rejected = {}, {}, {}
        for index, candidate in enumerate(candidates):
            name = candidate.key
            self.setup(candidate)
            launch = self.launches[name]
            try:
                errors[name] = verify_plan(self.gpu, self.buffers, host, expected, launch, name, seed)
            except ValueError as exc:
                if index == 0:
                    raise
                rejected[name] = str(exc)
                continue
            if name not in self.graphs:
                def replay():
                    for _ in range(self.args.replays):
                        launch()
                self.graphs[name] = self.gpu.capture(replay)
            valid[name] = self.graphs[name]
        upload(self.gpu, self.buffers, host)
        records = timed(self.gpu, valid, self.args.rounds, self.args.replays, seed)
        for name, record in records.items():
            record["max_abs_error"] = errors[name]
        return {"seed": seed, "timings": records, "rejected": rejected}


def compare(anchor, candidate, runs):
    checks = []
    for run in runs:
        valid = run["timings"]
        if candidate.key in valid:
            baseline = valid[anchor.key]["samples_us_per_launch"]
            other = valid[candidate.key]["samples_us_per_launch"]
            checks.append({"seed": run["seed"], **paired(baseline, other)})
    return {"checks": checks, "confirmed": bool(runs) and len(checks) == len(runs) and all(map(qualifies, checks))}


def search_wave(trial, label, anchor, variants):
    screen = trial.measure(SEEDS[0], [anchor, *variants])
    ranking = sorted(
        (c for c in variants if c.key in screen["timings"]),
        key=lambda c: screen["timings"][c.key]["p50_us_per_launch"],
    )
    nominees = ranking[:2]
    holdouts = [trial.measure(seed, [anchor, *nominees]) for seed in SEEDS[1:]] if nominees else []
    checks = {c.key: compare(anchor, c, holdouts) for c in nominees}
    selected = next((c for c in nominees if checks[c.key]["confirmed"]), anchor)
    return selected, {
        "family": label,
        "anchor": anchor.key,
        "attempted": [c.key for c in variants],
        "screening": screen,
        "holdouts": holdouts,
        "comparisons": checks,
        "selected": selected.key,
    }


def write_report(out, record):
    temporary = out / "search.tmp"
    temporary.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(out / "search.json")


def run(args):
    recipe = json.loads(args.formula.read_text(encoding="utf-8-sig"))
    report, stages, plans, _, mode = plan_auto(
        recipe, {"row": args.rows, "feature": args.width}, max_plans=16,
    )
    initial = Candidate(args.anchor)
    if initial.cut not in plans:
        raise ValueError(f"unknown anchor cut: {initial.cut}")
    full = next(cut for cut, chain in plans.items() if len(chain) == 1)
    seen = {initial}
    with ExitStack() as stack:
        gpu = GPU(stack, args.device)
        trial = Trial(gpu, args, recipe, report, stages, plans)
        result = {
            "shape": report["axis_sizes"], "device": gpu.name, "architecture": gpu.arch,
            "driver_api_version": gpu.driver_version, "planner_mode": mode,
            "initial": initial.key, "rounds": args.rounds, "replays": args.replays,
            "outputs": recipe["outputs"], "min_gain": MIN_GAIN, "min_wins": MIN_WINS,
            "status": "running", "waves": [], "candidates": trial.descriptions,
        }
        current = initial
        for family in ("cut", "cta", "io", "reduction"):
            roots = list(dict.fromkeys((current, replace(current, cut=full))))
            if family == "cut":
                variants = [replace(current, cut=cut) for cut in plans]
            elif family == "cta":
                variants = [replace(c, block=b) for c in roots for b in (128, 256, 512)
                            if ceil(args.width / b) <= MAX_SLOTS_PER_THREAD]
            elif family == "io":
                variants = [replace(c, vector_io=v, use_fma=f) for c in roots
                            for v, f in ((False, False), (True, False), (True, True))]
            else:
                variants = [replace(c, reduction=r) for c in roots for r in ("pairwise", "down-broadcast")]
            variants = [c for c in dict.fromkeys(variants) if c not in seen]
            seen.update(variants)
            if not variants:
                continue
            current, wave = search_wave(trial, family, current, variants)
            result["waves"].append(wave)
            write_report(args.out, result)
            print(f"{family}: {len(variants)} new candidates, {current.key}", flush=True)

        result["audit"] = None
        if current != initial:
            runs = [trial.measure(seed, [initial, current]) for seed in AUDIT_SEEDS]
            assessment = compare(initial, current, runs)
            result["audit"] = {"candidate": current.key, "runs": runs, **assessment}
            if not assessment["confirmed"]:
                current = initial
        result["selected"] = current.key
        terminal = result["waves"][-2:]
        result["status"] = ("frontier_unchanged" if len(terminal) == 2
                            and all(w["comparisons"] and w["selected"] == w["anchor"] for w in terminal)
                            else "neighborhood_finished")
        write_report(args.out, result)
        print(f"{result['status']}: {len(seen) - 1} new candidates, retained {current.key}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=724)
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--formula", type=Path, default=Path(__file__).resolve().parents[1] / "norm_formula.json")
    parser.add_argument("--anchor", default=DEFAULT_CUT)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--replays", type=int, default=32)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tools", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.width, args.rounds, args.replays) < 1 or args.width % 4:
        parser.error("positive shape and batch counts required, and width must be divisible by four")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
