"""Run the checks for this note. Python 3 with NumPy, SymPy, Lean 4.36.0."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SCRIPTS = [
    "zero-lean/check_zero.py",
    "construct/verify.py",
    "construct/verify_extend.py",
    "obstruction/verify_cross.py",
    "obstruction/verify_stars.py",
    "obstruction/verify_triangle.py",
    "obstruction/verify_stack.py",
    "verify_splice.py",
    "verify_shadow.py",
    "verify_leaves.py",
    "prior/even/verify_stars.py",
]
def run(name):
    script=ROOT/name
    flags = ["-I","-S"] if name in ("zero-lean/check_zero.py","verify_shadow.py") else []
    proc=subprocess.run([sys.executable,*flags,"-X","utf8","-B",script.name],
                        cwd=script.parent,stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    if proc.returncode:
        raise RuntimeError(name + "\n" + proc.stdout)
    return "[PASS] "+name+"\n"+proc.stdout.strip()

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not use optimized Python for assertion checks")
    import os
    if os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("Unset PYTHONOPTIMIZE before testing")
    import numpy, sympy
    print("Python",sys.version.split()[0],"NumPy",numpy.__version__,"SymPy",sympy.__version__)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run,SCRIPTS):
            print(result,flush=True)
    print("PASS:",len(SCRIPTS),"checks")
