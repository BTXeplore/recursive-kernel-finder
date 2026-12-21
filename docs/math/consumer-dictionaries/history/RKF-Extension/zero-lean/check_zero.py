"""Rebuild the substitution bounds and their local RKF dependencies from source."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "deps"
if not DEFAULT.is_dir():
    DEFAULT = HERE.parents[1] / "RKF-Limit" / "Lean"
OWN = {"ZeroBlock", "MaskedLift", "WordDefect"}
EXPECTED = {"propext", "Classical.choice", "Quot.sound"}
NS = "RKFLimit.ZeroBlock."
CHECKS = set("""
    split_zero split_cost rank_bound diagonal_cost diagonal_defect diagonal_zero
    split_forms diagonal_forms selected_length selected_unique masked_defect
    count_above layers_defect fixed_lift perturbed_minor lift_defect word_defect
    word_layers high_dvd quotient_integral word_quotient
""".split())


def check(deps):
    with tempfile.TemporaryDirectory(prefix="lean-", dir=HERE) as tmp:
        env = dict(os.environ, LEAN_PATH=tmp)
        done = set()
        active = set()
        proved = set()

        def lean(*args, cwd=HERE):
            p = subprocess.run(["lean", *args], cwd=cwd, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding="utf-8", errors="replace")
            if p.returncode:
                raise SystemExit(p.stdout)
            return p.stdout

        version = lean("--version").strip()
        print(version, flush=True)
        if "version 4.36.0," not in version:
            raise SystemExit("Expected Lean 4.36.0")

        def build(name):
            if name in done or name == "Std":
                return
            path = (HERE if name in OWN else deps) / (name + ".lean")
            if not path.is_file() or name in active:
                raise SystemExit("Missing or circular dependency: " + str(path))
            active.add(name)
            src = path.read_text(encoding="utf-8-sig")
            if re.search(r"\b(sorry|admit|axiom|native_decide|unsafe|sorryAx)\b", src):
                raise SystemExit("Unexpected proof marker in " + name)
            for child in re.findall(r"^import\s+(\w+)", src, re.M):
                build(child)
            out = lean("-DwarningAsError=true", "-o", str(Path(tmp) / (name + ".olean")),
                       path.name, cwd=path.parent)
            for decl, names in re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", out):
                extra = {a.strip() for a in names.split(",")} - EXPECTED
                if extra:
                    raise SystemExit(f"Unexpected axioms for {decl}: {extra}")
                if name in OWN and decl.startswith(NS):
                    proved.add(decl[len(NS):])
                    print(decl, "[" + names + "]")
            active.remove(name)
            done.add(name)
            print(f"{len(done):2} {name} OK", flush=True)

        build("WordDefect")
        if not CHECKS.issubset(proved):
            raise SystemExit("Missing axiom reports: " + str(CHECKS - proved))
        print(f"PASS: {len(done)} modules built from source, {len(proved)} theorem reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, default=DEFAULT,
                        help="directory of original RKF-Limit Lean sources")
    check(parser.parse_args().deps.resolve())
