"""Translate concrete generated PTX launch plans to the repository's Lean checker."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .planner import buffer_shapes, element_count, plan


MODEL_SOURCE = (Path(__file__).resolve().parents[3] /
                "formal" / "current" / "RecursiveFuser" / "ExecModel.lean")


def lean_list(values):
    return "[" + ", ".join(map(str, values)) + "]"


def regions(names, lengths):
    return lean_list(f"⟨0, 0, {lengths[name]}⟩" for name in names)


def specification(recipe, report, plans):
    shapes = buffer_shapes(recipe, report)
    lengths = {name: element_count(axes, report["axis_sizes"]) for name, axes in shapes.items()}
    ids = {name: i for i, name in enumerate(shapes)}
    initial = {name: f".init {i}" for i, name in enumerate(recipe["inputs"])}
    outputs = lean_list(f"({ids[name]}, 0)" for name in recipe["outputs"])
    size = sum(lengths.values())
    lines = [
        "import RecursiveFuser.ExecModel", "", "open RecursiveFuser", "",
        "set_option maxRecDepth 4096", "set_option maxHeartbeats 3000000", "",
        "-- One paged memory space. Durations are model ticks, not GPU timings.",
        "def device : Hardware where",
        "  cap := fun _ => 1",
        "  cap_pos := fun _ => by decide",
        "  numSpaces := 1",
        f"  memKind := fun _ => .paged {size}",
        "",
        "def initial : List LiveCopy :=",
        "  " + lean_list(f"⟨{cid}, {ids[name]}, ⟨0, 0, {lengths[name]}⟩⟩"
                        for name, cid in initial.items()),
        "",
        "def makeVariant (actions : Array ActSpec) : Variant device where",
        "  numActs := actions.size",
        "  acts := fun i => actions[i]",
        "  initCopies := initial",
        f"  requiredOutputs := {outputs}",
        "",
        "-- Value IDs: " + ", ".join(f"{name}={value}" for name, value in ids.items()),
    ]
    results = []
    for index, (key, chain) in enumerate(plans.items()):
        lines += ["", f"-- {key}", f"def variant{index} : Variant device := makeVariant #["]
        specifications = []
        commands = []
        live = initial.copy()
        for action, stage in enumerate(chain):
            reads = lean_list(f"({ids[name]}, 0)" for name in stage.reads)
            writes = lean_list(f"({ids[name]}, 0, {lengths[name]})" for name in stage.writes)
            predecessors = lean_list([action - 1] if action else [])
            specifications.append("  { eng := .vec, dur := 1, dur_pos := by decide, "
                                  f"ctrlPreds := {predecessors}, inputs := {reads}, "
                                  f"outputs := {writes}, scratch := [] }}")
            bindings = lean_list(live[name] for name in stage.reads)
            commands += [f".launch {action} {bindings} {regions(stage.writes, lengths)} []", ".tick1"]
            for slot, name in enumerate(stage.writes):
                live[name] = f".prod {action} {slot}"

        lines += [",\n".join(specifications) + "]",
                  f"def trace{index} : List Cmd := {lean_list(commands)}",
                  f"example : checkLegalPlan device variant{index} trace{index} = true := by decide",
                  f"theorem plan{index}_legal : LegalPlan device variant{index} trace{index} :=",
                  "  legalPlan_of_check (by decide)"]
        results.append((index, chain, commands))

    sample = next(((i, c, t) for i, c, t in results
                   if len(c) == 2 and c[0].equations[-1] == "r"), None)
    if sample:
        index, chain, commands = sample
        r_slot = chain[0].writes.index("r")
        r_copy = f".prod 0 {r_slot}"
        bad = {
            "before_publish": commands[:1] + commands[2:],
            "free_before_consumer": commands[:2] + [f".free ({r_copy})"] + commands[2:],
            "free_while_pinned": commands[:3] + [f".free ({r_copy})"] + commands[3:],
            "discard_required_r": commands + [f".free ({r_copy})"],
        }
        for label, steps in bad.items():
            lines += ["", f"def {label} : List Cmd := {lean_list(steps)}",
                      f"example : checkLegalPlan device variant{index} {label} = false := by decide"]
    return "\n".join(lines) + "\n", len(results), len(bad) if sample else 0


def check_lean(lean, root, proof):
    version = subprocess.check_output([str(lean), "--version"], text=True).strip()
    # Kernel-check the original definitions without compiling native executables.
    # The temporary annotation only suppresses code generation for the imported model.
    with TemporaryDirectory(prefix="proof-check-", dir=root) as directory:
        scratch = Path(directory)
        env = {**os.environ, "LEAN_PATH": str(scratch)}
        relative = Path("RecursiveFuser/ExecModel.lean")
        model = scratch / relative
        model.parent.mkdir()
        model.write_text("noncomputable section\n\n" + MODEL_SOURCE.read_text(encoding="utf-8"),
                         encoding="utf-8")
        shutil.copyfile(proof, scratch / proof.name)
        subprocess.run([str(lean), "-o", "RecursiveFuser/ExecModel.olean", relative.as_posix()],
                       cwd=scratch, env=env, check=True)
        subprocess.run([str(lean), proof.name], cwd=scratch, env=env, check=True)
    return version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--formula", type=Path, default=root.parent / "norm_formula.json")
    parser.add_argument("--rows", type=int, default=724)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--archived-plan", type=Path,
                        help="assert plan and stage interfaces match a generated plan.json")
    parser.add_argument("--out", type=Path, default=root / "lean" / "MeasuredPlans.lean")
    parser.add_argument("--lean", type=Path, help="optional path to Lean 4.36.0")
    args = parser.parse_args()
    recipe = json.loads(args.formula.read_text(encoding="utf-8"))
    report, stages, plans = plan(recipe, {"row": args.rows, "feature": args.width})
    if args.archived_plan:
        recorded = json.loads(args.archived_plan.read_text(encoding="utf-8"))
        current = {stage.name: [list(stage.equations), list(stage.reads), list(stage.writes)]
                   for stage in stages}
        saved = {stage["name"]: [stage[k] for k in ("equations", "reads", "writes")]
                 for stage in recorded["stages"]}
        recorded_plans = recorded["plans"]
        current_plans = {key: [list(stage.equations) for stage in chain]
                         for key, chain in plans.items()}
        if current != saved or current_plans != recorded_plans or report != recorded["analysis"]:
            raise ValueError("the computed interfaces do not match the archived launch plan")
    source, cases, negative = specification(recipe, report, plans)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(source, encoding="utf-8")
    result = {"generated_plans": cases, "negative_traces": negative, "lean_checked": False,
              "matches_archived_gpu_plan": bool(args.archived_plan)}
    if args.lean:
        result["lean_version"] = check_lean(args.lean.resolve(), root / "lean", args.out.resolve())
        result["lean_checked"] = True
        result["proof_mode"] = "Lean kernel reduction via decide, no native code generation for the model"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
