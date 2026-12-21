"""Clean Lean 4.36 build, no package resolver and no permanent build products."""
from pathlib import Path
import os
import subprocess
import tempfile
import re
import sys

ROOT = Path(__file__).resolve().parent / "Lean"


def run(cmd, env):
    cp = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if cp.returncode:
        print(cp.stdout)
        raise SystemExit(cp.returncode)
    return cp.stdout


def check():
    files = {p.stem: p for p in ROOT.glob("*.lean")}
    with tempfile.TemporaryDirectory(prefix="rkf-proof-") as tmp:
        env = dict(os.environ, LEAN_PATH=tmp)
        print(run(["lean", "--version"], env).strip())
        needed = ["baseline", "degree_nine", "ninth", "consumer_ninth", "word_ninth",
                  "single_eleven", "joint_eleven", "walsh_upper",
                  "Marker.from_integer",
                  "Marker.Lift.flatCost",
                  "Marker.clean_patch",
                  "Marker.Lift.cleanCoeff",
                  "Marker.Lift.cleanGeometry",
                  "Marker.sampling_frame_of_losses",
                  "Marker.Lift.read_all",
                  "Marker.Frame.rank",
                  "Poly.diag_rank",
                  "Poly.weighted_hit",
                  "Average.Shuffle.shuffled_bound",
                  "Average.Shuffle.marker_misses",
                  "Average.shared_loss",
                  "Average.collision_total",
                  "Average.crossing_misses",
                  "half_limit",
                  "Marker.KernelBounds.finite",
                  "Marker.half_of_kernel_bounds"]
        proved = set()
        done = set()
        active = set()
        expected = {"propext", "Classical.choice", "Quot.sound"}

        def compile_module(name):
            if name in done or name == "Std":
                return
            if name not in files or name in active:
                sys.exit("Invalid dependency: " + name)
            active.add(name)
            src = files[name].read_text(encoding="utf-8-sig")
            if re.search(r"\b(sorry|admit|axiom|native_decide|unsafe|sorryAx)\b", src):
                sys.exit("Review untrusted proof marker in " + name)
            for child in re.findall(r"^import\s+(\w+)", src, re.M):
                compile_module(child)
            output = run(["lean", "-DwarningAsError=true", "-o",
                          str(Path(tmp) / (name + ".olean")), files[name].name], env)
            for decl, ax in re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", output):
                extra = {a.strip() for a in ax.split(",")} - expected
                if extra:
                    sys.exit(f"Unexpected axioms for {decl}: {extra}")
                if decl in {"RKFLimit." + n for n in needed}:
                    proved.add(decl.removeprefix("RKFLimit."))
                    print(decl, ax)
            active.remove(name)
            done.add(name)
            print(f"{len(done):2}/{len(files)} {name} OK", flush=True)

        compile_module("DegreeNine")
        for name in sorted(files):
            compile_module(name)
        if proved != set(needed):
            sys.exit("Missing axiom reports: " + str(set(needed) - proved))
        print("PASS: clean build and axiom checks")


if __name__ == "__main__":
    check()
