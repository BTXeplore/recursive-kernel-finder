from pathlib import Path
import subprocess
import re
root=Path(__file__).resolve().parent
def lean(*args):
    p=subprocess.run(["lean",*args],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     encoding="utf-8",errors="replace")
    if p.returncode:raise SystemExit(p.stdout)
    return p.stdout.strip()
version=lean("--version")
print(version)
assert "4.36.0" in version
out=lean("-DwarningAsError=true","Nonlocal.lean")
print(out)
assert "sorryAx" not in out
for name in "orbit factor leak correction outer_pair cyclic kernel".split():
    report=next(line for line in out.splitlines() if "RKF.Nonlocal."+name+"'" in line)
    if "does not depend on any axioms" in report:continue
    axioms=set(re.search(r"\[([^]]+)\]",report).group(1).split(", "))
    assert axioms<={"propext","Classical.choice","Quot.sound"}
