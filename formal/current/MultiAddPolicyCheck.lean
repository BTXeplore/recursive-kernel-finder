import Lean.Data.Json.FromToJson.Basic
import Lean.Data.Json.Parser
import Lean.Data.Json.Printer
import RecursiveFuser.MultiAddPolicyEvidence

open Lean MultiAddPolicyEvidence

/-- SHA-256 of the admission request ID and the ordered physical stages of all 17 states.
    policy_replay.py reconstructs this from the production DAG before serializing a plan. -/
private def physicalGraph := "9bd66230f4a9e47bea6cc74018abe765ebb446a8562ae70ff7c068b2a564c408"

/-- Each row is [capacity, null] or [capacity, [traffic, peak, localEdgeIndices]].
    The graph, root and exact frontier are pinned by this module. -/
private def checkRow (row : Json) : Except String Bool := do
  match ← row.getArr? with
  | #[cap, .null] =>
    return checkClaim (← cap.getNat?) none
  | #[cap, .arr #[traffic, peak, path]] =>
    return checkClaim (← cap.getNat?)
      (some (⟨← traffic.getNat?, ← peak.getNat?⟩, ← fromJson? path))
  | _ => throw "invalid budget claim"

def main : IO UInt32 := do
  let input ← (← IO.getStdin).readToEnd
  let results := do
    match ← (← Json.parse input).getArr? with
    | #[.str graphId, .arr rows] =>
      unless graphId == physicalGraph do throw "physical graph identity mismatch"
      rows.mapM checkRow
    | _ => throw "expected [physicalGraphSha256, claims]"
  match results with
  | .ok flags => IO.println (toJson flags).compress; return 0
  | .error reason => (← IO.getStderr).putStrLn reason; return 2
