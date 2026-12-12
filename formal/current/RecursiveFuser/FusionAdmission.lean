import RecursiveFuser.FusionCheck
import Lean.Data.Json.FromToJson.Basic

namespace RecursiveFuser.FusionAdmission
open FusionRule FusionCheck Lean
deriving instance FromJson for Tensor

/-- Producer 0 denotes inputs. Nodes start at 1. Output slots start at 0. -/
structure Node where
  op : String
  inputs : List Port
  outputs : List Tensor
  epsilonBits : Option Nat
  deriving FromJson, Inhabited

structure Graph where
  inputs : List Tensor
  nodes : List Node
  outputs : List Port
  deriving FromJson

structure Patch where
  id : String
  group : List Nat
  imports : List Port
  body : List Node
  /-- Physical output slot to local result and source port to physical slot. -/
  slots : List (Nat × Port)
  bindings : List (Port × Nat)
  deriving FromJson

private def require (p : Bool) (reason : String) : Except String Unit :=
  if p then pure () else throw reason

private def need (x : Option α) (reason : String) : Except String α :=
  match x with | some a => pure a | none => throw reason

private def floatType (d : String) := ["f16", "bf16", "f32"].contains d
private def validType (t : Tensor) :=
  t.layout == "ND" && (floatType t.dtype || t.dtype == "i8") && t.shape.all (· > 0)
private def tensor (s : List Nat) (d : String) : Tensor := ⟨d, s, "ND"⟩

private def broadcastRev : List Nat → List Nat → Option (List Nat)
  | [], b => some b
  | a, [] => some a
  | x :: xs, y :: ys => do
    guard (x == y || x == 1 || y == 1)
    return max x y :: (← broadcastRev xs ys)

private def broadcast (x y : List Nat) :=
  (broadcastRev x.reverse y.reverse).map List.reverse

private def expected (n : Node) (ts : List Tensor) : Except String (List Tensor) := do
  let a ← need ts.head? "missing_operand"
  require (n.op == "view" || floatType a.dtype) "float_operand_required"
  -- The single optional natural is reinterpreted per operator: normalizations carry the
  -- IEEE-754 bits of epsilon, matmul carries the HF32 truncation width.
  if n.op == "rms_add" || n.op == "layer_norm" || n.op == "normalize_rows" || n.op == "normalize_cols" then
    let eps ← need n.epsilonBits "missing_epsilon"
    require (eps > 0 && eps < 0x7ff0000000000000) "invalid_epsilon"
  else if n.op == "matmul" then
    match n.epsilonBits with
    | none => pure ()
    | some bits => require (bits > 0 && bits < 0x7ff0000000000000) "invalid_hf32_bits"
  else
    require n.epsilonBits.isNone "unexpected_attribute"
  let w := a.shape.getLast?.getD 0
  let feature := tensor [w] a.dtype
  match n.op, ts with
  | "add", [x,y] | "mul", [x,y] =>
    require (x.dtype == y.dtype) "elementwise_dtype"
    let shape ← need (broadcast x.shape y.shape) "broadcast_shape"
    return [tensor shape x.dtype]
  | "sum_n", _ =>
    require (ts.length >= 2 && ts.all (· == a)) "sum_n_signature"
    return [a]
  | "bias_add", [x,y] =>
    require (w > 0 && y == feature) "bias_axis"
    return [x]
  | "matmul", [x,y] =>
    match x.shape, y.shape with
    | [m,k], [j,v] =>
      require (k == j && x.dtype == y.dtype) "matmul_signature"
      return [tensor [m,v] x.dtype]
    | _, _ => throw "matmul_rank"
  | "view", [_] =>
    let [o] := n.outputs | throw "view_output"
    require (o.dtype == a.dtype && o.shape.prod == a.shape.prod) "view_storage"
    return [o]
  | "cast", [_] =>
    let [o] := n.outputs | throw "cast_output"
    require (floatType o.dtype && o.shape == a.shape) "cast_signature"
    return [o]
  | "sigmoid", [_] | "exp", [_] => return [a]
  | "softmax_rows", [_] =>
    require (w > 0) "softmax_rank"
    return [a]
  | "normalize_rows", [_] =>
    require (w > 0) "normalize_rank"
    return [a]
  | "normalize_cols", [_] =>
    require (2 ≤ a.shape.length) "normalize_rank"
    return [a]
  | "rms_add", [_,b,g] | "layer_norm", [_,b,g] =>
    let rms := n.op == "rms_add"
    require (w > 0 && g == feature && b == (if rms then a else feature)) "normalization_signature"
    let stat := tensor (a.shape.dropLast ++ [1]) "f32"
    return [a, stat, if rms then a else stat]
  | "quant_rows", _ =>
    require (w > 0 && (ts.length == 1 || ts == [a, feature])) "quant_signature"
    return [tensor a.shape "i8", tensor a.shape.dropLast "f32"]
  | _, _ => throw "unsupported_operation_or_arity"

/-- Only dense views are transparent. All other operators retain evaluated operand order.
    Bias addresses and complete quantization rows depend on trailing width, not outer rank.
    Unary math primitives (sigmoid, exp, softmax_rows, normalize_rows, normalize_cols)
    keep their op name and result descriptor in the plain signature, so no rewrite can
    silently substitute one for another. -/
private def signature (n : Node) (ts : List Tensor) (slot : Nat) : Signature := Id.run do
  let plain : Signature := ⟨n.op, ts, n.outputs, n.epsilonBits, slot⟩
  if n.op == "quant_rows" then
    let feature := tensor [(ts[0]!).shape.getLast?.getD 0] (ts[0]!).dtype
    return {plain with
      operands := ts.map (fun _ => feature)
      results := [tensor feature.shape "i8", tensor [] "f32"]}
  if n.op == "bias_add" || n.op == "add" then
    let [x,y] := ts | return plain
    let output := n.outputs[0]!
    let f := tensor [output.shape.getLast?.getD 0] output.dtype
    if y == f && x == output then
      return {plain with op := n.op ++ "/trailing-right", operands := [f, f], results := [f]}
    if x == f && y == output then
      return {plain with op := n.op ++ "/trailing-left", operands := [f, f], results := [f]}
  return plain

abbrev Types := Array (Array Tensor)

private def lookupType (types : Types) (p : Port) : Except String Tensor := do
  let row ← need types[p.1]? "unknown_producer"
  need row[p.2]? "unknown_output_port"

structure Lowered where
  types : Types
  code : Array (List Equation)

/-- All ports are validated against earlier SSA definitions before any candidate earns a verdict. -/
def lower (inputs : List Tensor) (nodes : List Node) (rename : Port → Port) : Except String Lowered := do
  require (inputs.all validType) "unsupported_input_descriptor"
  let mut types := #[inputs.toArray]
  let mut code := #[]
  for n in nodes do
    require (n.outputs.all validType) "unsupported_output_descriptor"
    let ts ← n.inputs.mapM (lookupType types)
    let want ← expected n ts
    require (want == n.outputs) "wrong_result_descriptor"
    let dst := types.size
    let reads := n.inputs.map rename
    let eqs := (List.range want.length).map fun slot =>
      if n.op == "view" then Equation.copy (rename (dst, slot)) reads[0]!
      else Equation.call (rename (dst, slot)) (signature n ts slot) reads
    code := code.push eqs
    types := types.push want.toArray
  return ⟨types, code⟩

structure Prepared where
  graph : Graph
  ir : Lowered
  compiled : lower graph.inputs graph.nodes id = .ok ir

def prepare (g : Graph) : Except String Prepared := do
  match h : lower g.inputs g.nodes id with
  | .error e => throw e
  | .ok source =>
    for p in g.outputs do discard <| lookupType source.types p
    require (!g.outputs.isEmpty) "missing_graph_observation"
    return ⟨g, source, h⟩

private def sameSet [DecidableEq α] (a b : List α) :=
  a.all b.contains && b.all a.contains

/-- Check the external cut directly from the original graph, including fan-out and graph outputs.
    A path that leaves the group and re-enters it would make the atomic contraction cyclic. -/
private def cut (g : Graph) (part : List Nat) : Except String (List Port × List Port) := do
  require (!part.isEmpty && part.Nodup && part.all (fun i => i > 0 && i <= g.nodes.length)) "invalid_group"
  let member := part.contains
  let mut escaped : Array Bool := #[false]
  let mut imports := []
  let mut live := g.outputs.filter (fun p => member p.1)
  for (node, i) in g.nodes.zipIdx 1 do
    let reaches := node.inputs.any (fun p => escaped[p.1]! || member p.1)
    if member i then
      require (!(node.inputs.any (fun p => escaped[p.1]!))) "contraction_cycle"
      imports := node.inputs.filter (fun p => !member p.1) ++ imports
    else
      live := node.inputs.filter (fun p => member p.1) ++ live
    escaped := escaped.push (!member i && reaches)
  return (imports.eraseDups, live.eraseDups)

private def uniqueKeys [DecidableEq α] (xs : List (α × β)) : Bool := decide (xs.map Prod.fst).Nodup

/-- Avoid exponential expansion in term equality on high fan-out regions. This budget only
    declines the proposed certificate; it never removes the original program from search. -/
private def affordable (left right : List Equation) (obs : List Port) : Bool := Id.run do
  let limit := 65536
  let cost := fun (_ : Signature) (ws : List Nat) => min (limit + 1) (1 + 2 * ws.length + ws.sum)
  let l := execute cost left (fun _ => 1)
  let r := execute cost right (fun _ => 1)
  return (obs.map (fun p => l p + r p)).sum <= limit

private def byteSize (t : Tensor) : Nat :=
  t.shape.prod * (if t.dtype == "i8" then 1 else if t.dtype == "f32" then 4 else 2)

def within (usage : Nat) (budget : Option Nat) : Bool :=
  budget.all (fun b => decide (usage ≤ b))

structure Export where
  port : Port
  sourceType : Tensor
  targetType : Tensor
  sameType : sourceType = targetType

structure Certificate where
  original : List Equation
  candidate : List Equation
  exports : List Export
  checked : checkPorts original candidate (exports.map (·.port)) = true
  materializedBytes : Nat
  capacity : Option Nat
  fits : within materializedBytes capacity = true

theorem Certificate.within_budget (c : Certificate) (limit : Nat) (h : c.capacity = some limit) :
    c.materializedBytes ≤ limit := by simpa [within, h] using c.fits

theorem Certificate.sound (c : Certificate) (input : Env α) (op : Signature → List α → α) :
    Agree (c.exports.map (·.port)) (execute op c.original input) (execute op c.candidate input) :=
  checkPorts_sound _ _ _ c.checked input op

theorem Certificate.typed_sound (c : Certificate) (e : Export) (he : e ∈ c.exports)
    (input : Env α) (op : Signature → List α → α) :
    e.sourceType = e.targetType ∧ execute op c.original input e.port = execute op c.candidate input e.port :=
  ⟨e.sameType, c.sound input op e.port (List.mem_map.mpr ⟨e, he, rfl⟩)⟩

/-- A subsequent pure stage may read certified exports and any untouched context ports. -/
theorem Certificate.in_context (c : Certificate) (tail : List (Instr α)) (obs : List Port)
    (input : Env α) (op : Signature → List α → α)
    (cut : ∀ p ∈ needs tail obs, p ∈ c.exports.map (·.port) ∨
      (∀ e ∈ c.original, p ≠ Equation.destination e) ∧ (∀ e ∈ c.candidate, p ≠ Equation.destination e)) :
    Agree obs (run tail (execute op c.original input)) (run tail (execute op c.candidate input)) := by
  apply replay
  intro p hp
  rcases cut p hp with h | ⟨hl, hr⟩
  · exact c.sound input op p h
  · rw [execute_untouched _ _ _ _ hl, execute_untouched _ _ _ _ hr]

def admit (prepared : Prepared) (p : Patch) (capacity : Option Nat) : Except String Certificate := do
  let g := prepared.graph
  let source := prepared.ir
  let (imports, live) ← cut g p.group
  require (p.imports.Nodup && sameSet p.imports imports) "wrong_imports"
  require (!p.body.isEmpty && !p.bindings.isEmpty) "empty_implementation_or_interface"
  require (uniqueKeys p.bindings && uniqueKeys p.slots) "ambiguous_output_mapping"
  require (live.all (p.bindings.map Prod.fst).contains) "missing_live_export"
  require (sameSet (p.bindings.map Prod.snd) (p.slots.map Prod.fst)) "unbound_abi_slot"
  let n := g.nodes.length
  let ext := p.imports.toArray
  let rename := fun (r : Port) => if r.1 == 0 then ext[r.2]! else (n + r.1, r.2)
  let target ← lower (← p.imports.mapM (lookupType source.types)) p.body rename
  let usage := target.types.foldl (fun total row => row.foldl (fun s t => s + byteSize t) total) 0
  let mut rhs := target.code.toList.flatten
  let mut exports : Array Export := #[]
  for (original, slot) in p.bindings do
    require (p.group.contains original.1) "export_outside_group"
    let result ← need (p.slots.lookup slot) "missing_slot"
    require (result.1 > 0) "slot_must_be_computed"
    let leftType ← lookupType source.types original
    let rightType ← lookupType target.types result
    if h : leftType = rightType then
      exports := exports.push ⟨original, leftType, rightType, h⟩
    else throw "observable_descriptor_changed"
    rhs := rhs ++ [.copy original (rename result)]
  let lhs := (g.nodes.zipIdx 1).flatMap fun (_,i) => if p.group.contains i then source.code[i-1]! else []
  let obs := exports.toList.map (·.port)
  require (affordable lhs rhs obs) "comparison_budget"
  if hc : within usage capacity = true then
    if h : checkPorts lhs rhs obs = true then return ⟨lhs, rhs, exports.toList, h, usage, capacity, hc⟩
    else throw "ordered_semantics_unproved"
  else throw "candidate_capacity"

/-- Share the exact verdict between the native JSON protocol and kernel-reduced receipts. -/
def verdict (prepared : Prepared) (p : Patch) (capacity : Option Nat) : String × String × Option Nat :=
  match admit prepared p capacity with
  | .ok c => ("admitted", "exact_flat_port_semantics", some c.materializedBytes)
  | .error e =>
    let unknown := ["unsupported_operation_or_arity", "comparison_budget", "ordered_semantics_unproved"].contains e
    (if unknown then "unproved" else "rejected", e, none)

def verifies (g : Graph) (p : Patch) (capacity : Option Nat) (receipt : String × String × Option Nat) : Bool :=
  match prepare g with
  | .ok source => decide (verdict source p capacity = receipt)
  | .error _ => false

theorem verifies_admitted {g : Graph} {p : Patch} {capacity : Option Nat} {bytes : Nat}
    (h : verifies g p capacity ("admitted", "exact_flat_port_semantics", some bytes) = true) :
    ∃ s c, prepare g = .ok s ∧ admit s p capacity = .ok c ∧ c.materializedBytes = bytes := by
  cases hs : prepare g with
  | error e => simp [verifies, hs] at h
  | ok s =>
    cases hc : admit s p capacity with
    | ok c => exact ⟨s, c, rfl, hc, by simpa [verifies, verdict, hs, hc] using h⟩
    | error e =>
      simp only [verifies, verdict, hs, hc] at h
      split at h <;> simp_all

end RecursiveFuser.FusionAdmission
