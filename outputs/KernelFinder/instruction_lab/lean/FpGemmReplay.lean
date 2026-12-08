import FpGemmPlan

open FpGemm

/-- Compare all reported Python bounds to evaluation of the very function used by
    accepted_budget. Columns are scheme, fusion, precision, padded panel count,
    A magnitude/scale, B magnitude/scale and the expected error in product units. -/
def replayLine (line : String) : IO (Option Nat) := do
  let [scheme,later,wide,n,ac,as_,bc,bs,result] := line.splitOn " "
    | throw (IO.userError s!"invalid row {line}")
  let some [idx,l,w,steps,am,sa,bm,sb] :=
      [scheme,later,wide,n,ac,as_,bc,bs].mapM String.toNat?
    | throw (IO.userError s!"invalid natural {line}")
  let some alg := schemes[idx]? | throw (IO.userError s!"unknown scheme {idx}")
  if l > 1 || w > 1 then throw (IO.userError s!"invalid flag {line}")
  let expected ← if result == "overflow" then pure none else
    match result.toNat? with
    | some v => pure (some v)
    | none => throw (IO.userError s!"invalid bound {result}")
  let got := worst alg ⟨am,sa,bm,sb⟩ (l == 1) (w == 1) steps
  let agrees := match got, expected with
    | none, none => true
    | some a, some b => a == b
    | _, _ => false
  unless agrees do throw (IO.userError s!"Lean error bound disagrees with row {line}")
  return got

def replayMinimum (caps : Array (Option Nat)) (line : String) : IO Unit := do
  let budget :: regs :: radix :: winner :: rows := line.splitOn " " | throw (IO.userError "invalid policy")
  let some [b,r,m] := [budget,regs,radix].mapM String.toNat? | throw (IO.userError "invalid limits")
  let candidates ← rows.mapM fun row => do
    let some [idx,n,t,j] := (row.splitOn ",").mapM String.toNat? | throw (IO.userError "invalid candidate")
    let some cap := caps[idx]? | throw (IO.userError "unknown certificate")
    if j ≥ m then throw (IO.userError "name rank exceeds radix")
    pure (⟨cap,n,t,j⟩ : TimedPlan)
  let got := match minimum b r m candidates with | none => "none" | some n => toString n
  unless got == winner do throw (IO.userError s!"expected family minimum {winner}, got {got}")

def main (args : List String) : IO Unit := do
  let [file,policies] := args | throw (IO.userError "expected certificate and family-policy files")
  let rows := ((← IO.FS.readFile file).splitOn "\n").filter (· != "")
  if rows.isEmpty then throw (IO.userError "certificate file is empty")
  let caps ← rows.mapM replayLine
  let groups := ((← IO.FS.readFile policies).splitOn "\n").filter (· != "")
  if groups.isEmpty then throw (IO.userError "policy file is empty")
  groups.forM (replayMinimum caps.toArray)
  IO.println s!"Lean recomputed {rows.length} distinct error bounds and {groups.length} family minima."
