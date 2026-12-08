import RecursiveFuser.FusionAdmission
import Lean.Data.Json.Parser
import Lean.Data.Json.Printer

open Lean RecursiveFuser.FusionAdmission

/-- Reject unknown fields at the wire boundary, including unmodelled effects and layouts. -/
private def fields (j : Json) (expected : List String) : Except String Unit := do
  let obj ← j.getObj?
  unless obj.size == expected.length && expected.all obj.contains do throw "unexpected_protocol_fields"

private def tensorFields (j : Json) := fields j ["dtype", "shape", "layout"]

private def nodeFields (j : Json) : Except String Unit := do
  fields j ["op", "inputs", "outputs", "epsilonBits"]
  for o in ← (← j.getObjVal? "outputs").getArr? do tensorFields o

private def runRequest (j : Json) : Except String Json := do
  fields j ["version", "capacityBytes", "graph", "patches"]
  unless (← j.getObjValAs? Nat "version") == 1 do throw "unsupported_protocol_version"
  let raw ← j.getObjVal? "graph"
  fields raw ["inputs", "nodes", "outputs"]
  for d in ← (← raw.getObjVal? "inputs").getArr? do tensorFields d
  for n in ← (← raw.getObjVal? "nodes").getArr? do nodeFields n
  let g ← prepare (← fromJson? raw)
  let capacity ← j.getObjValAs? (Option Nat) "capacityBytes"
  let mut result := #[]
  let mut ids := Std.HashSet.emptyWithCapacity (α := String)
  for item in ← (← j.getObjVal? "patches").getArr? do
    fields item ["id", "group", "imports", "body", "slots", "bindings"]
    for n in ← (← item.getObjVal? "body").getArr? do nodeFields n
    let p : Patch ← fromJson? item
    if ids.contains p.id then throw "duplicate_patch_id"
    ids := ids.insert p.id
    let (status, reason, bytes) := verdict g p capacity
    result := result.push <| Json.mkObj [("id", toJson p.id), ("status", toJson status), ("reason", toJson reason),
                                         ("materialized_bytes", toJson bytes)]
  return Json.mkObj [("version", 1), ("results", Json.arr result)]

/-- A prebuilt executable can identify its exact checker sources without Lake on PATH. -/
private def sources := Json.mkObj [
  ("FusionCheckMain.lean", toJson (include_str "FusionCheckMain.lean")),
  ("RecursiveFuser/FusionRule.lean", toJson (include_str "RecursiveFuser"/"FusionRule.lean")),
  ("RecursiveFuser/FusionCheck.lean", toJson (include_str "RecursiveFuser"/"FusionCheck.lean")),
  ("RecursiveFuser/FusionAdmission.lean", toJson (include_str "RecursiveFuser"/"FusionAdmission.lean")),
  ("lean-toolchain", toJson (include_str "lean-toolchain"))]

def main (args : List String) : IO UInt32 := do
  if args == ["--sources"] then IO.println sources.compress; return 0
  unless args.isEmpty do return 2
  let data ← (← IO.getStdin).readToEnd
  match Json.parse data >>= runRequest with
  | .ok response => IO.println response.compress; return 0
  | .error reason =>
    IO.println (Json.mkObj [("error", toJson reason)]).compress
    return 2
