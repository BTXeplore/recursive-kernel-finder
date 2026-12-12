"""Emit a ground coefficient witness and quantify over inputs in Lean 4.

No formula text or identifiers enter the Lean source. The TensorFactor library
proves the lift from the finite basis tests to all integer inputs.
"""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .pencil import det, witness_error


def numerals(values):
    if any(type(x) is not int or abs(x)>2 for x in values):
        raise ValueError("expected small integer coefficients")
    return "[" + ", ".join(str(v) for v in values) + "]"


def lower_proof(row, n):
    """Choose small, checkable parameters. Lean checks every supplied premise."""
    if n == 0:
        return "simp [proposed]"
    if n == 1:
        i = next(i for i,x in enumerate(row) if x)
        return f"exact one (t:=target) {i%4//2} {i%2} {i//4} (by decide +kernel) fs same"
    a,b = row[:4],row[4:]
    if n == 2:
        for out, m in enumerate((a,b)):
            if det(m):
                return f"exact two (t:=target) 0 0 0 0 {1-out} {out} (by decide +kernel) fs same"
    for p in (2,3):
        if n == 3:
            roots = int(det(b)%p == 0) + sum(
                det(tuple(x+t*y for x,y in zip(a,b)))%p == 0 for t in range(p))
            if roots >= 2:
                continue
        for i in range(4):
            for j in range(i):
                if (a[i]*b[j]-a[j]*b[i])%p:
                    pos = f"{i//2} {i%2} {j//2} {j%2}"
                    if n == 2:
                        return f"exact two (t:=target) {pos} 0 0 (by decide +kernel) fs same"
                    if n == 3:
                        return (f"exact three (t:=target) {p} (by decide) {pos} "
                                "(by decide +kernel) (by decide +kernel) fs same")
    raise ValueError("no independently checkable integer lower bound")


def word_source(row, factors):
    from .word import cuts, word_program
    terms = word_program(row,factors)

    def vector(values):
        return "[" + ", ".join(map(str,values)) + "]"

    def cut(t):
        return "⟨" + ",".join(map(str,t)) + "⟩"

    fs = ", ".join("⟨" + ", ".join(map(vector,(f.left,f.right,f.output))) + "⟩" for f in terms)
    n = len(terms)
    if n == 0:
        proof = "simp [wordProgram]"
    elif n == 1:
        i = next(i for i,x in enumerate(row) if x)
        proof = f"exact Word.one (t:=target) {i%4//2} {i%2} {i//4} (by decide +kernel) fs same"
    elif n == 2:
        p = next(c for v,c in cuts(row) if v)
        proof = f"exact Word.two (t:=target) {cut(p)} (by decide +kernel) fs same"
    else:
        args = " ".join(cut(c) for _,c in cuts(row))
        proof = f"exact Word.three (t:=target) {args} (by decide +kernel) fs same"
    return f"""def wordProgram : List Factor := [{fs}]

theorem wordReadout (n : Nat) (x y : Nat → Nat → Int) (k : Fin 2) :
    sumN n (fun h => evaluate 2 2 (x h) (y h) k wordProgram) % Word.modulus =
    sumN n (fun h => contract 2 2 (x h) (y h) k target) % Word.modulus := by
  apply Word.allWords
  decide +kernel

theorem wordShortest (fs : List Factor) ({"same" if terms else "_same"} : Word.SameWord fs target) :
    wordProgram.length ≤ fs.length := by
  {proof}

#print axioms wordShortest
#print axioms wordReadout
"""


def source(row, factors):
    if len(row)!=8 or witness_error(row, factors) is not None:
        raise ValueError("coefficient check failed")
    fs = ", ".join("⟨" + ", ".join(map(numerals,(f.left,f.right,f.output))) + "⟩" for f in factors)
    return f"""import ConsumerWord

open TensorFactor TensorFactor.Consumer
namespace RKFConsumer

set_option maxRecDepth 4096
set_option maxHeartbeats 3000000

def coefficients : List Int := {numerals(row)}
def proposed : List Factor := [{fs}]
def target (i j k : Nat) : Int := atIndex coefficients (4*k + 2*i + j)

theorem exactReadout (x y : Nat → Int) (k : Fin 2) :
    evaluate 2 2 x y k proposed = contract 2 2 x y k target := by
  have checked : ∀ i j k : Fin 2, coefficient proposed i j k % (0 : Int) =
      target i j k % (0 : Int) := by decide +kernel
  simpa using check_sound checked x y k

theorem allDepths (n : Nat) (x y : Nat → Nat → Int) (k : Fin 2) :
    sumN n (fun h => evaluate 2 2 (x h) (y h) k proposed) =
    sumN n (fun h => contract 2 2 (x h) (y h) k target) := by
  simp only [exactReadout]

theorem modulo (n : Nat) (x y : Nat → Nat → Int) (k : Fin 2) (d : Int) :
    sumN n (fun h => evaluate 2 2 (x h) (y h) k proposed) % d =
    sumN n (fun h => contract 2 2 (x h) (y h) k target) % d := by
  rw [allDepths]

theorem shortest (fs : List Factor) ({"same" if factors else "_same"} : Same fs target) :
    proposed.length ≤ fs.length := by
  {lower_proof(row,len(factors))}

#print axioms shortest
#print axioms modulo

{word_source(row, factors)}end RKFConsumer
"""


MODULES = ("BilinearCut","TensorFactorSpec","TensorFactorCheck","ConsumerBound","ConsumerWord")
LIB = Path(__file__).resolve().parents[1]/"lean"


def compile_module(out, lean, name, export=False):
    args = [lean, "-j1", "-DwarningAsError=true"]
    if export:
        args.extend(["-o",name+".olean"])
    proc = subprocess.run([*args,name+".lean"],cwd=out,env=dict(os.environ,LEAN_PATH=str(out)),
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf8",errors="replace")
    if proc.returncode or "sorryAx" in proc.stdout:
        errors = [line[:300] for line in proc.stdout.splitlines() if "error" in line or "sorry" in line]
        raise ValueError(f"Lean rejected {name}: {errors[:3] or proc.stdout[-900:]}")
    return proc.stdout.strip()


def prepare(out):
    lean = shutil.which("lean")
    if not lean:
        raise ValueError("Lean 4 is not installed")
    for name in MODULES:
        shutil.copyfile(LIB/(name+".lean"),out/(name+".lean"))
        compile_module(out,lean,name,export=True)
    return lean


def verify(row,factors):
    with TemporaryDirectory() as d:
        out = Path(d)
        lean = prepare(out)
        (out/"Readout.lean").write_bytes(source(row, factors).encode())
        return compile_module(out,lean,"Readout")


def batch_sources(table, size=64):
    """Emit the same statements as individual plans under disjoint names."""
    from .discover import SIZE, target
    if len(table) != SIZE or not 1<=size<=SIZE:
        raise ValueError("expected the complete ternary table")
    for start in range(0,SIZE,size):
        lines = ["import ConsumerWord\n"]
        for i in range(start,min(start+size,SIZE)):
            body = source(target(i),table[i])
            lines.append(body.removeprefix("import ConsumerWord\n").replace("RKFConsumer",f"RKF_{i}"))
        yield f"Batch{start}",len(lines)-1,"\n".join(lines).encode()


def verify_all(table, jobs=1):
    """Check every theorem. A skipped batch, warning or untrusted axiom is fatal."""
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256
    from re import findall
    if type(jobs) is not int or jobs<1:
        raise ValueError("positive worker count required")
    with TemporaryDirectory() as d:
        out = Path(d)
        lean = prepare(out)
        version = subprocess.check_output([lean,"--version"],cwd=out,encoding="utf8").strip()
        def check(item):
            name,n,program = item
            (out/(name+".lean")).write_bytes(program)
            report = compile_module(out,lean,name)
            names = findall(r"'RKF_([0-9]+)\.(shortest|modulo|wordShortest|wordReadout)' depends on axioms: \[([^\]]*)\]",report)
            first = int(name[5:])
            expected = {(str(i),t) for i in range(first,first+n) for t in ("shortest","modulo","wordShortest","wordReadout")}
            if len(names)!=4*n or {(i,t) for i,t,_ in names} != expected:
                raise ValueError(f"incomplete Lean output for {name}")
            axioms = {a.strip() for _,_,text in names for a in text.split(",")}
            if axioms - {"propext","Classical.choice","Quot.sound"}:
                raise ValueError(f"unapproved axioms {axioms}")
            return n,program,axioms

        digest = sha256()
        count = chunks = 0
        deps = set()
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for n,program,axioms in pool.map(check,batch_sources(table)):
                digest.update(program)
                count += n
                chunks += 1
                deps.update(axioms)
        if count!=len(table):
            raise ArithmeticError("incomplete coverage")
        return dict(lean=version, targets=count, batches=chunks, checked_declarations=4*count,
                    axioms=sorted(deps), source_sha256=digest.hexdigest(),
                    imports={k:sha256((out/(k+".lean")).read_text(encoding="utf8").encode()).hexdigest()
                             for k in MODULES})
