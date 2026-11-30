/-
  RecursiveFuser/ExecModel.lean

  Phase-1 formalization of the static deterministic multi-engine hardware model H0
  and timed transition system (TTS) with:
  - Engines: mat, vec, dma (each with capacity cap e >= 1)
  - Memory spaces: Paged (fungible capacity) and Contiguous (non-overlapping [base, base+len))
  - Implementation variants (finite set of action-instance DAGs per specification)
  - 3-step ownership transfer:
      Launch -> pin explicit input CopyIds, reserve output & scratch regions
      Tick1  -> advance clock by 1, decrement rem, atomically publish outputs as LiveCopy,
                release scratch and unpin inputs
      Free   -> remove an existing unpinned LiveCopy
  - Exact intra-tick event ordering by construction (every action has dur > 0, so Tick1
    processes all completions & releases before any Launch/Free at the new tick).
-/

namespace RecursiveFuser

/-- Hardware execution engines in H0. -/
inductive Engine where
  | mat
  | vec
  | dma
  deriving DecidableEq, Repr

/-- Memory space geometry: either fungible paged capacity or contiguous address range [0, size). -/
inductive MemKind where
  | paged (cap : Nat)
  | contiguous (size : Nat)
  deriving DecidableEq, Repr

/-- Abstract deterministic hardware specification. -/
structure Hardware where
  cap : Engine → Nat
  cap_pos : ∀ e, 0 < cap e
  numSpaces : Nat
  memKind : Fin numSpaces → MemKind

/-- Canonical Phase-1 hardware H0: 1 mat, 1 vec, 1 dma; space 0 contiguous (fast), space 1 paged (slow). -/
def H0 (fastSize slowCap : Nat) : Hardware where
  cap := fun _ => 1
  cap_pos := fun _ => Nat.zero_lt_one
  numSpaces := 2
  memKind := fun
    | ⟨0, _⟩ => .contiguous fastSize
    | ⟨1, _⟩ => .paged slowCap

/-- Globally unique deterministic copy identifier (no hidden counter needed in State). -/
inductive CopyId where
  | init (idx : Nat)
  | prod (act : Nat) (outIdx : Nat)
  deriving DecidableEq, Repr

/-- Physical memory placement region. For paged spaces, base = 0 by convention. -/
structure Region where
  space : Nat
  base : Nat
  len : Nat
  deriving DecidableEq, Repr

/-- A readable, immutable value copy resident in memory. -/
structure LiveCopy where
  cid : CopyId
  val : Nat
  reg : Region
  deriving DecidableEq, Repr

/-- An in-flight action holding pinned inputs, pre-reserved output regions, and transient scratch. -/
structure InFlight where
  act : Nat
  rem : Nat
  pinned : List CopyId
  outRes : List (Nat × Region)
  scratch : List Region
  deriving DecidableEq, Repr

/-- Specification of a single action instance within an implementation variant. -/
structure ActSpec where
  eng : Engine
  dur : Nat
  dur_pos : 0 < dur
  ctrlPreds : List Nat
  inputs : List (Nat × Nat)       -- (valId, spaceId)
  outputs : List (Nat × Nat × Nat) -- (valId, spaceId, size)
  scratch : List (Nat × Nat)       -- (spaceId, size)

/-- A concrete implementation variant (finite action-instance DAG) targeting hardware h. -/
structure Variant (h : Hardware) where
  numActs : Nat
  acts : Fin numActs → ActSpec
  initCopies : List LiveCopy
  requiredOutputs : List (Nat × Nat) -- (valId, spaceId) that must remain readable at goal

/-- Commands in the timed transition system.
    Input bindings and placements are explicit so transitions are 100% deterministic. -/
inductive Cmd where
  | launch (act : Nat) (inBindings : List CopyId) (outRegs : List Region) (scratchRegs : List Region)
  | free (cid : CopyId)
  | tick1
  deriving DecidableEq, Repr

/-- Full execution state. Notice `clock` is separated from the relative frontier state. -/
structure State where
  clock : Nat
  done : List Nat
  liveCopies : List LiveCopy
  inFlight : List InFlight
  deriving DecidableEq, Repr

/-- Initial state for a variant at t = 0. -/
def initState {h : Hardware} (v : Variant h) : State where
  clock := 0
  done := []
  liveCopies := v.initCopies
  inFlight := []

/-- Check whether a region fits within its hardware memory space bounds. -/
def Region.fitsBool (h : Hardware) (r : Region) : Bool :=
  if hr : r.space < h.numSpaces then
    match h.memKind ⟨r.space, hr⟩ with
    | .paged cap => (r.base == 0) && (r.len <= cap)
    | .contiguous size => r.base + r.len <= size
  else
    false

/-- Check whether a region belongs to a contiguous memory space. -/
def Region.isContiguousBool (h : Hardware) (r : Region) : Bool :=
  if hr : r.space < h.numSpaces then
    match h.memKind ⟨r.space, hr⟩ with
    | .contiguous _ => true
    | .paged _ => false
  else
    false

/-- Two regions are disjoint if in different spaces or their half-open intervals do not overlap. -/
def Region.disjointBool (r₁ r₂ : Region) : Bool :=
  (r₁.space != r₂.space) || (r₁.base + r₁.len <= r₂.base) || (r₂.base + r₂.len <= r₁.base)

/-- Pairwise disjointness check for a list of regions. -/
def pairwiseDisjointBool : List Region → Bool
  | [] => true
  | r :: rs => rs.all (Region.disjointBool r) && pairwiseDisjointBool rs

/-- All currently occupied regions: live readable copies + reserved in-flight outputs + scratch. -/
def occupiedRegions (s : State) : List Region :=
  s.liveCopies.map (·.reg) ++
    s.inFlight.flatMap (fun inf => inf.outRes.map (·.2) ++ inf.scratch)

/-- Total bytes used in a specific memory space. -/
def spaceUsed (regs : List Region) (sp : Nat) : Nat :=
  (regs.filter (fun r => r.space == sp)).foldl (fun acc r => acc + r.len) 0

/-- Check whether allocating `newRegs` alongside `existing` satisfies all memory constraints of `h`. -/
def memAllocValidBool (h : Hardware) (existing newRegs : List Region) : Bool :=
  let allFit := newRegs.all (Region.fitsBool h)
  let newContig := newRegs.filter (Region.isContiguousBool h)
  let existContig := existing.filter (Region.isContiguousBool h)
  let contigOk :=
    pairwiseDisjointBool newContig &&
    newContig.all (fun nr => existContig.all (Region.disjointBool nr))
  let pagedOk :=
    (List.finRange h.numSpaces).all (fun sp =>
      match h.memKind sp with
      | .paged cap => spaceUsed (existing ++ newRegs) sp.val <= cap
      | .contiguous _ => true)
  allFit && contigOk && pagedOk

/-- Check explicit input bindings against required (valId, spaceId) inputs.
    Multiple readers may bind/pin the same CopyId without duplicating memory. -/
def bindingsValidBool (live : List LiveCopy) (reqs : List (Nat × Nat)) (bindings : List CopyId) : Bool :=
  (reqs.length == bindings.length) &&
  (reqs.zip bindings).all (fun ((valId, sp), cid) =>
    live.any (fun c => c.cid == cid && c.val == valId && c.reg.space == sp))

/-- Check that proposed output regions match the action's output (valId, spaceId, size) specs. -/
def outRegionsMatchBool (specs : List (Nat × Nat × Nat)) (regs : List Region) : Bool :=
  (specs.length == regs.length) &&
  (specs.zip regs).all (fun ((_, sp, sz), r) => r.space == sp && r.len == sz)

/-- Check that proposed scratch regions match the action's scratch (spaceId, size) specs. -/
def scratchRegionsMatchBool (specs : List (Nat × Nat)) (regs : List Region) : Bool :=
  (specs.length == regs.length) &&
  (specs.zip regs).all (fun ((sp, sz), r) => r.space == sp && r.len == sz)

/-- Engine of an in-flight action (if its id is valid in variant v). -/
def inFlightOnEngine {h : Hardware} (v : Variant h) (s : State) (e : Engine) : Nat :=
  (s.inFlight.filter (fun inf =>
    if ha : inf.act < v.numActs then (v.acts ⟨inf.act, ha⟩).eng == e else false)).length

/-- Convert pre-reserved output regions of a completed action into readable LiveCopies atomically. -/
def makeProdCopies (act : Nat) (outRes : List (Nat × Region)) : List LiveCopy :=
  (List.range outRes.length).zip outRes |>.map (fun (idx, (valId, reg)) =>
    { cid := .prod act idx, val := valId, reg := reg })

/-- Single atomic transition step of the TTS.
    Crucially, guards and relative state updates NEVER inspect `s.clock`. -/
def step (h : Hardware) (v : Variant h) (s : State) (c : Cmd) : Option State :=
  match c with
  | .launch actIdx inBindings outRegs scratchRegs =>
    if ha : actIdx < v.numActs then
      let spec := v.acts ⟨actIdx, ha⟩
      let notStarted := !(s.done.contains actIdx) && !(s.inFlight.any (fun inf => inf.act == actIdx))
      let predsDone := spec.ctrlPreds.all (fun p => s.done.contains p)
      let inputsOk := bindingsValidBool s.liveCopies spec.inputs inBindings
      let engOk := inFlightOnEngine v s spec.eng < h.cap spec.eng
      let outMatch := outRegionsMatchBool spec.outputs outRegs
      let scrMatch := scratchRegionsMatchBool spec.scratch scratchRegs
      let memOk := memAllocValidBool h (occupiedRegions s) (outRegs ++ scratchRegs)
      if notStarted && predsDone && inputsOk && engOk && outMatch && scrMatch && memOk then
        let newInf : InFlight := {
          act := actIdx
          rem := spec.dur
          pinned := inBindings
          outRes := (spec.outputs.map (·.1)).zip outRegs
          scratch := scratchRegs
        }
        some { s with inFlight := newInf :: s.inFlight }
      else
        none
    else
      none
  | .free cid =>
    let existsCopy := s.liveCopies.any (fun c => c.cid == cid)
    let notPinned := !(s.inFlight.any (fun inf => inf.pinned.contains cid))
    if existsCopy && notPinned then
      some { s with liveCopies := s.liveCopies.filter (fun c => c.cid != cid) }
    else
      none
  | .tick1 =>
    let stepped := s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })
    let finished := stepped.filter (fun inf => inf.rem == 0)
    let running := stepped.filter (fun inf => inf.rem != 0)
    let newDone := finished.map (·.act) ++ s.done
    let newCopies := finished.flatMap (fun inf => makeProdCopies inf.act inf.outRes) ++ s.liveCopies
    some {
      clock := s.clock + 1
      done := newDone
      liveCopies := newCopies
      inFlight := running
    }

/-- Execute a finite sequence of commands from state `s`. -/
def exec (h : Hardware) (v : Variant h) : State → List Cmd → Option State
  | s, [] => some s
  | s, c :: cs =>
    match step h v s c with
    | some s' => exec h v s' cs
    | none => none

/-- Elapsed time of a command sequence is the number of `tick1` commands. -/
def deltaTime : List Cmd → Nat
  | [] => 0
  | .tick1 :: cs => 1 + deltaTime cs
  | _ :: cs => deltaTime cs

/-- Goal predicate: all action instances completed, nothing in-flight,
    and all required outputs still readable in `liveCopies`. -/
def isGoalBool {h : Hardware} (v : Variant h) (s : State) : Bool :=
  (List.range v.numActs).all (fun a => s.done.contains a) &&
  s.inFlight.isEmpty &&
  v.requiredOutputs.all (fun (valId, sp) =>
    s.liveCopies.any (fun c => c.val == valId && c.reg.space == sp))

def IsGoal {h : Hardware} (v : Variant h) (s : State) : Prop :=
  isGoalBool v s = true

/-- A trace `cmds` completes variant `v` from state `s`. -/
def CompletesFrom (h : Hardware) (v : Variant h) (s : State) (cmds : List Cmd) : Prop :=
  ∃ s', exec h v s cmds = some s' ∧ IsGoal v s'

/-- A full legal completing plan for variant `v` starting from `initState v`. -/
def LegalPlan (h : Hardware) (v : Variant h) (cmds : List Cmd) : Prop :=
  CompletesFrom h v (initState v) cmds

/-- Executable Boolean checker for `LegalPlan`. -/
def checkLegalPlan (h : Hardware) (v : Variant h) (cmds : List Cmd) : Bool :=
  match exec h v (initState v) cmds with
  | some s => isGoalBool v s
  | none => false

theorem legalPlan_of_check {h : Hardware} {v : Variant h} {cmds : List Cmd}
    (hc : checkLegalPlan h v cmds = true) : LegalPlan h v cmds := by
  simp only [checkLegalPlan] at hc
  cases hex : exec h v (initState v) cmds with
  | none => simp [hex] at hc
  | some s =>
    simp only [hex] at hc
    exact ⟨s, hex, hc⟩

/-! ### Basic execution and clock lemmas -/

theorem exec_append (h : Hardware) (v : Variant h) (s : State) (p q : List Cmd) :
    exec h v s (p ++ q) = (exec h v s p).bind (fun s' => exec h v s' q) := by
  induction p generalizing s with
  | nil => simp [exec]
  | cons c cs ih =>
    simp only [List.cons_append, exec]
    cases hstep : step h v s c with
    | none => simp
    | some s' => exact ih s'

theorem deltaTime_append (p q : List Cmd) :
    deltaTime (p ++ q) = deltaTime p + deltaTime q := by
  induction p with
  | nil => simp [deltaTime]
  | cons c cs ih =>
    cases c <;> simp [deltaTime, ih, Nat.add_assoc]

theorem step_clock (h : Hardware) (v : Variant h) (s s' : State) (c : Cmd)
    (hstep : step h v s c = some s') :
    s'.clock = s.clock + deltaTime [c] := by
  cases c with
  | launch act inB outR scrR =>
    simp only [step] at hstep
    split at hstep
    · split at hstep
      · cases hstep; simp [deltaTime]
      · cases hstep
    · cases hstep
  | free cid =>
    simp only [step] at hstep
    split at hstep
    · cases hstep; simp [deltaTime]
    · cases hstep
  | tick1 =>
    simp only [step] at hstep
    cases hstep
    simp [deltaTime]

theorem exec_clock (h : Hardware) (v : Variant h) (s s' : State) (cmds : List Cmd)
    (hexec : exec h v s cmds = some s') :
    s'.clock = s.clock + deltaTime cmds := by
  induction cmds generalizing s with
  | nil =>
    simp [exec] at hexec
    cases hexec
    simp [deltaTime]
  | cons c cs ih =>
    simp only [exec] at hexec
    cases hstep : step h v s c with
    | none => simp [hstep] at hexec
    | some s1 =>
      simp only [hstep] at hexec
      have hc := step_clock h v s s1 c hstep
      have hrest := ih s1 hexec
      have hdt : deltaTime (c :: cs) = deltaTime [c] + deltaTime cs := by
        cases c <;> simp [deltaTime]
      omega

/-! ### Structural invariants preserved by `step` -/

/-- Well-formedness invariant of reachable states in variant `v`. -/
structure WFState {h : Hardware} (v : Variant h) (s : State) : Prop where
  inFlight_valid : ∀ inf ∈ s.inFlight, inf.act < v.numActs
  inFlight_pos : ∀ inf ∈ s.inFlight, 0 < inf.rem
  inFlight_nodup : (s.inFlight.map (·.act)).Nodup
  done_disjoint_inFlight : ∀ inf ∈ s.inFlight, inf.act ∉ s.done
  engine_cap : ∀ e : Engine, inFlightOnEngine v s e ≤ h.cap e
  preds_started : ∀ inf ∈ s.inFlight, ∀ ha : inf.act < v.numActs,
    ∀ p ∈ (v.acts ⟨inf.act, ha⟩).ctrlPreds, p ∈ s.done
  preds_done : ∀ a ∈ s.done, ∀ ha : a < v.numActs,
    ∀ p ∈ (v.acts ⟨a, ha⟩).ctrlPreds, p ∈ s.done

theorem wf_initState {h : Hardware} (v : Variant h) : WFState v (initState v) where
  inFlight_valid := by intro inf hmem; simp [initState] at hmem
  inFlight_pos := by intro inf hmem; simp [initState] at hmem
  inFlight_nodup := by simp [initState]
  done_disjoint_inFlight := by intro inf hmem; simp [initState] at hmem
  engine_cap := by intro e; simp [initState, inFlightOnEngine]
  preds_started := by intro inf hmem; simp [initState] at hmem
  preds_done := by intro a hmem; simp [initState] at hmem

private theorem list_filter_length_le {α : Type} (p : α → Bool) (l : List α) :
    (l.filter p).length ≤ l.length := List.length_filter_le p l

private theorem filter_map_length_le_filter {α : Type} (f : α → α) (p q : α → Bool)
    (hpq : ∀ x, q (f x) = true → p x = true) (l : List α) :
    ((l.map f).filter q).length ≤ (l.filter p).length := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.filter_cons]
    cases hq : q (f x) with
    | false =>
      cases p x <;> simp <;> omega
    | true =>
      have hp := hpq x hq
      simp [hp]
      omega

private theorem nodup_map_act_unique (l : List InFlight) (hnd : (l.map (·.act)).Nodup)
    {a b : InFlight} (ha : a ∈ l) (hb : b ∈ l) (heq : a.act = b.act) : a = b := by
  induction l with
  | nil => cases ha
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.mem_cons] at ha hb
    rcases ha with rfl | h1
    · rcases hb with rfl | h2
      · rfl
      · exact absurd (List.mem_map.mpr ⟨b, h2, heq.symm⟩) hnd.1
    · rcases hb with rfl | h2
      · exact absurd (List.mem_map.mpr ⟨a, h1, heq⟩) hnd.1
      · exact ih hnd.2 h1 h2

theorem nodup_map_filter_act (l : List InFlight) (p : InFlight → Bool)
    (hnd : (l.map (·.act)).Nodup) : ((l.filter p).map (·.act)).Nodup := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.filter_cons]
    cases hp : p x with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ih hnd.2
    | true =>
      simp only [↓reduceIte, List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hnd.2⟩
      intro hmem
      rcases List.mem_map.mp hmem with ⟨y, hy, heq⟩
      exact hnd.1 (List.mem_map.mpr ⟨y, (List.mem_filter.mp hy).1, heq⟩)

theorem step_wf {h : Hardware} {v : Variant h} {s s' : State} {c : Cmd}
    (hwf : WFState v s) (hstep : step h v s c = some s') :
    WFState v s' := by
  cases c with
  | launch actIdx inB outR scrR =>
    simp only [step] at hstep
    split at hstep
    · rename_i ha
      split at hstep
      · rename_i hcond
        cases hstep
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, List.all_eq_true,
          decide_eq_true_eq, beq_iff_eq, List.contains_eq_mem] at hcond
        rcases hcond with ⟨⟨⟨⟨⟨⟨⟨hnotDone, hnotInf⟩, hpreds⟩, _⟩, heng⟩, _⟩, _⟩, _⟩
        constructor
        · intro inf hmem
          simp only [List.mem_cons] at hmem
          rcases hmem with rfl | hmem
          · exact ha
          · exact hwf.inFlight_valid inf hmem
        · intro inf hmem
          simp only [List.mem_cons] at hmem
          rcases hmem with rfl | hmem
          · exact (v.acts ⟨actIdx, ha⟩).dur_pos
          · exact hwf.inFlight_pos inf hmem
        · simp only [List.map_cons, List.nodup_cons]
          refine ⟨?_, hwf.inFlight_nodup⟩
          intro hmem
          rcases List.mem_map.mp hmem with ⟨inf, hinf, heq⟩
          exact hnotInf inf hinf heq
        · intro inf hmem
          simp only [List.mem_cons] at hmem
          rcases hmem with rfl | hmem
          · exact decide_eq_false_iff_not.mp hnotDone
          · exact hwf.done_disjoint_inFlight inf hmem
        · intro e
          simp only [inFlightOnEngine, List.filter_cons]
          by_cases he : (v.acts ⟨actIdx, ha⟩).eng = e
          · subst he
            simp only [ha, dite_true, beq_self_eq_true]
            exact heng
          · have hne : ((v.acts ⟨actIdx, ha⟩).eng == e) = false := beq_false_of_ne he
            simp only [ha, dite_true, hne]
            exact hwf.engine_cap e
        · intro inf hmem hinf_lt p hp
          simp only [List.mem_cons] at hmem
          rcases hmem with rfl | hmem
          · exact hpreds p hp
          · exact hwf.preds_started inf hmem hinf_lt p hp
        · exact hwf.preds_done
      · cases hstep
    · cases hstep
  | free cid =>
    simp only [step] at hstep
    split at hstep
    · cases hstep
      exact ⟨hwf.inFlight_valid, hwf.inFlight_pos, hwf.inFlight_nodup,
        hwf.done_disjoint_inFlight, hwf.engine_cap, hwf.preds_started, hwf.preds_done⟩
    · cases hstep
  | tick1 =>
    simp only [step] at hstep
    cases hstep
    constructor
    · intro inf hmem
      simp only [List.mem_filter, List.mem_map] at hmem
      rcases hmem with ⟨⟨orig, horig, rfl⟩, _⟩
      exact hwf.inFlight_valid orig horig
    · intro inf hmem
      simp only [List.mem_filter, List.mem_map] at hmem
      rcases hmem with ⟨⟨orig, horig, rfl⟩, hne⟩
      simp only [bne_iff_ne, ne_eq] at hne
      exact Nat.pos_of_ne_zero hne
    · have hmap_eq :
          ((s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
            (fun inf => inf.rem != 0)).map (·.act) =
          (s.inFlight.filter (fun inf => inf.rem - 1 != 0)).map (·.act) := by
        induction s.inFlight with
        | nil => simp
        | cons x xs ih =>
          simp only [List.map_cons, List.filter_cons]
          cases (x.rem - 1 != 0) <;> simp [ih]
      rw [hmap_eq]
      exact nodup_map_filter_act s.inFlight _ hwf.inFlight_nodup
    · intro inf hmem hmemd
      simp only [List.mem_filter, List.mem_map] at hmem
      rcases hmem with ⟨⟨orig, horig, rfl⟩, hrem_ne⟩
      simp only [List.mem_append, List.mem_map, List.mem_filter] at hmemd
      rcases hmemd with ⟨fin, ⟨⟨orig2, horig2, rfl⟩, hrem_eq⟩, heq⟩ | hdone
      · have hsame : orig = orig2 :=
          nodup_map_act_unique s.inFlight hwf.inFlight_nodup horig horig2 heq.symm
        subst hsame
        simp only [bne_iff_ne, beq_iff_eq] at hrem_ne hrem_eq
        exact hrem_ne hrem_eq
      · exact hwf.done_disjoint_inFlight orig horig hdone
    · intro e
      simp only [inFlightOnEngine]
      have hle :
          (((s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
              (fun inf => inf.rem != 0)).filter
            (fun inf => if ha : inf.act < v.numActs then (v.acts ⟨inf.act, ha⟩).eng == e else false)).length
          ≤
          (s.inFlight.filter
            (fun inf => if ha : inf.act < v.numActs then (v.acts ⟨inf.act, ha⟩).eng == e else false)).length := by
        rw [List.filter_filter]
        exact filter_map_length_le_filter
          (fun inf => { inf with rem := inf.rem - 1 })
          (fun inf => if ha : inf.act < v.numActs then (v.acts ⟨inf.act, ha⟩).eng == e else false)
          (fun inf => (if ha : inf.act < v.numActs then (v.acts ⟨inf.act, ha⟩).eng == e else false) && (inf.rem != 0))
          (fun x hx => by
            simp only [Bool.and_eq_true] at hx
            exact hx.1)
          s.inFlight
      exact Nat.le_trans hle (hwf.engine_cap e)
    · intro inf hmem hinf_lt p hp
      simp only [List.mem_filter, List.mem_map] at hmem
      rcases hmem with ⟨⟨orig, horig, rfl⟩, _⟩
      exact List.mem_append_right _ (hwf.preds_started orig horig hinf_lt p hp)
    · intro a hmem ha p hp
      simp only [List.mem_append, List.mem_map, List.mem_filter] at hmem
      rcases hmem with ⟨fin, ⟨⟨orig, horig, rfl⟩, _⟩, rfl⟩ | hdone
      · exact List.mem_append_right _ (hwf.preds_started orig horig ha p hp)
      · exact List.mem_append_right _ (hwf.preds_done a hdone ha p hp)

theorem exec_wf {h : Hardware} {v : Variant h} {s s' : State} {cmds : List Cmd}
    (hwf : WFState v s) (hexec : exec h v s cmds = some s') :
    WFState v s' := by
  induction cmds generalizing s with
  | nil =>
    simp [exec] at hexec
    cases hexec
    exact hwf
  | cons c cs ih =>
    simp only [exec] at hexec
    cases hstep : step h v s c with
    | none => simp [hstep] at hexec
    | some s1 =>
      simp only [hstep] at hexec
      exact ih (step_wf hwf hstep) hexec

end RecursiveFuser
