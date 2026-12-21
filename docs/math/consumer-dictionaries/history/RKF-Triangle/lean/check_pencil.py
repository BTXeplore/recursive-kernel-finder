"""Rebuild from source and inspect the public proofs using only Python and Lean."""
from pathlib import Path
import os
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
MODULES = "OuterRank Sylvester Generic TwoPoint Pencil Finite Stability".split()
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
REQUIRED = {"RKFLimit.Pencil." + n for n in
            "sylvester generic_pair two_point pencil_bound finite_bound stack_bound stable_bound".split()}


def check():
    with tempfile.TemporaryDirectory(prefix="build-", dir=ROOT) as temp:
        env = dict(os.environ, LEAN_PATH=temp)

        def lean(*args):
            p = subprocess.run(["lean", *args], cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding="utf-8", errors="replace")
            if p.returncode:
                raise SystemExit(p.stdout or "Lean failed")
            return p.stdout

        version = lean("--version").strip()
        print(version, flush=True)
        if "version 4.36.0," not in version:
            raise SystemExit("Expected Lean 4.36.0")
        public = []
        for name in MODULES:
            path = ROOT / (name + ".lean")
            src = path.read_text(encoding="utf-8-sig")
            if re.search(r"\b(sorry|admit|axiom|native_decide|unsafe|sorryAx)\b", src):
                raise SystemExit("Unexpected marker in " + name)
            ns = "RKFLimit." + ("" if name == "OuterRank" else "Pencil.")
            public.extend(ns + decl for decl in re.findall(
                r"^(?:@\[local simp\] )?theorem ([\w.]+)", src, flags=re.M))
            lean("-DwarningAsError=true", "-o", str(Path(temp) / (name + ".olean")), path.name)
            print(name + " OK", flush=True)
        if REQUIRED - set(public):
            raise SystemExit(f"Missing targets {REQUIRED - set(public)}")
        audit = Path(temp) / "Audit.lean"
        audit.write_text("import Stability\n" + "".join("#print axioms " + decl + "\n"
                                                      for decl in public), encoding="utf-8")
        out = lean("-DwarningAsError=true", str(audit))
        seen = set()
        for decl, names in re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", out):
            extra = {name.strip() for name in names.split(",")} - ALLOWED
            if extra:
                raise SystemExit(f"Unexpected axioms for {decl}: {extra}")
            seen.add(decl)
        seen.update(re.findall(r"'([^']+)' does not depend on any axioms", out))
        print(out.strip())
        if seen != set(public):
            raise SystemExit(f"Missing or unexpected reports {seen ^ set(public)}")
        print(f"PASS: {len(MODULES)} modules built from source, {len(seen)} public theorem reports")


if __name__ == "__main__":
    check()
