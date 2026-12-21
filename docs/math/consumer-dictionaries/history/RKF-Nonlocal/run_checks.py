"""Reproduce the verifications. Run with ordinary Python, NumPy, SymPy and Lean 4.36.0."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, os, subprocess
import numpy, sympy
root=Path(__file__).resolve().parent
checks=["check_lean.py","verify_all.py","next_bit.py","orig/check_mixed.py","A/verify_cube.py",
        "B/verify.py","compute/verify_top.py"]
def run(script):
    path=root/script
    p=subprocess.run([sys.executable,
                      "-B","-X","utf8",path.name],cwd=path.parent,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    if p.returncode:
        raise RuntimeError(f"{script}\n{p.stdout}")
    return "[PASS] "+script+"\n"+p.stdout.strip()
if __name__=="__main__":
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):raise SystemExit("Assertions needed")
    print("Python",sys.version.split()[0],"NumPy",numpy.__version__,"SymPy",sympy.__version__)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run,checks):
            print(result,flush=True)
    print("PASS:",len(checks),"checks")
