"""Reproduce the verifications. Run with ordinary Python, SymPy and Lean 4.36.0."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, os, subprocess
import sympy
root=Path(__file__).resolve().parent
checks=[
    "lean/check_pencil.py","verify_base.py","verify_joint.py","A/verify.py",
    "B/verify_shadow.py","B/verify_completion.py"
]
def run(script):
    path=root/script
    p=subprocess.run([sys.executable,*(["-I","-S"] if script.startswith("lean/") else []),
                      "-B","-X","utf8",path.name],cwd=path.parent,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    if p.returncode:
        raise RuntimeError(f"{script}\n{p.stdout}")
    return "[PASS] "+script+"\n"+p.stdout.strip()
if __name__=="__main__":
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):raise SystemExit("Assertions needed")
    print("Python",sys.version.split()[0],"SymPy",sympy.__version__)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run,checks):
            print(result,flush=True)
    print("PASS:",len(checks),"checks")
