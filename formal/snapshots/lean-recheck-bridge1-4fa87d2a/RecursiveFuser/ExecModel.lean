/-
  RecursiveFuser/ExecModel.lean

  Phase-1 formalization of the static deterministic multi-engine hardware model H0
  and timed transition system (TTS) with:
  - Engines: mat, vec, dma (each with capacity cap e >= 1)
  - Memory spaces: Paged (fungible capacity) and Contiguous (half-open [base, base+len))
  - Implementation variants (finite set of action-instance DAGs per specification)
    with explicit admission predicate `ValidVariant` checking initial memory validity,
    initial CopyId uniqueness, and `.init`-only initial CopyIds.
  - 3-step ownership transfer:
      Launch -> pin explicit input CopyIds, reserve output & scratch regions
      Tick1  -> advance clock by 1, decrement rem, atomically publish outputs as LiveCopy,
                release scratch and unpin inputs
      Free   -> remove an existing unpinned LiveCopy
  - Reachable invariant `WFState` preserving action bounds, rem > 0, nodup active acts,
    done/inFlight disjointness, engine capacity, predecessor closure, live CopyId uniqueness,
    `.prod`-implies-done, and full memory occupancy validity across every `step`.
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

/-- Physical memory placement region representing half-open `[base, base + len)`.
    For paged spaces, `base = 0` by convention. -/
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
  inputs : List (Nat × Nat)        -- (valId, spaceId)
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

/-- Exact half-open set disjointness for `[base, base + len)`:
    empty intervals (`len = 0`) represent `∅` and are disjoint from every region. -/
def Region.disjointBool (r₁ r₂ : Region) : Bool :=
  (r₁.space != r₂.space) || (r₁.len == 0) || (r₂.len == 0) ||
  (r₁.base + r₁.len <= r₂.base) || (r₂.base + r₂.len <= r₁.base)

/-- Exact set-theoretic semantics of `Region.disjointBool` on half-open intervals. -/
theorem Region.disjointBool_iff_halfOpen (r₁ r₂ : Region) :
    r₁.disjointBool r₂ = true ↔
      (r₁.space = r₂.space →
        ∀ x : Nat, ¬(r₁.base ≤ x ∧ x < r₁.base + r₁.len ∧ r₂.base ≤ x ∧ x < r₂.base + r₂.len)) := by
  simp only [Region.disjointBool, Bool.or_eq_true, bne_iff_ne, beq_iff_eq, decide_eq_true_eq]
  constructor
  · intro h hsp x ⟨h1, h2, h3, h4⟩
    rcases h with (((hne | hl1) | hl2) | hle1) | hle2
    · exact hne hsp
    · omega
    · omega
    · omega
    · omega
  · intro h
    by_cases hsp : r₁.space = r₂.space
    · have hall := h hsp
      by_cases hl1 : r₁.len = 0
      · exact Or.inl (Or.inl (Or.inl (Or.inr hl1)))
      · by_cases hl2 : r₂.len = 0
        · exact Or.inl (Or.inl (Or.inr hl2))
        · by_cases hle1 : r₁.base + r₁.len ≤ r₂.base
          · exact Or.inl (Or.inr hle1)
          · by_cases hle2 : r₂.base + r₂.len ≤ r₁.base
            · exact Or.inr hle2
            · exfalso
              exact hall (max r₁.base r₂.base) ⟨Nat.le_max_left _ _, by omega, Nat.le_max_right _ _, by omega⟩
    · exact Or.inl (Or.inl (Or.inl (Or.inl hsp)))

theorem Region.disjointBool_symm (r₁ r₂ : Region) :
    r₁.disjointBool r₂ = r₂.disjointBool r₁ := by
  cases h1 : r₁.disjointBool r₂ with
  | true =>
    have h := (Region.disjointBool_iff_halfOpen r₁ r₂).mp h1
    symm
    exact (Region.disjointBool_iff_halfOpen r₂ r₁).mpr fun hsp x ⟨a, b, c, d⟩ =>
      h hsp.symm x ⟨c, d, a, b⟩
  | false =>
    cases h2 : r₂.disjointBool r₁ with
    | false => rfl
    | true =>
      have h := (Region.disjointBool_iff_halfOpen r₂ r₁).mp h2
      have h1' : r₁.disjointBool r₂ = true :=
        (Region.disjointBool_iff_halfOpen r₁ r₂).mpr fun hsp x ⟨a, b, c, d⟩ =>
          h hsp.symm x ⟨c, d, a, b⟩
      rw [h1] at h1'; cases h1'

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

/-- Variant admission predicate (Astra Phase-1 review §2):
    initial copies must fit memory bounds & disjointness/capacity, have distinct CopyIds,
    and use only `.init` CopyIds (never colliding with action-produced `.prod` CopyIds). -/
structure ValidVariant {h : Hardware} (v : Variant h) : Prop where
  init_mem_valid : memAllocValidBool h [] (v.initCopies.map (·.reg)) = true
  init_cids_nodup : (v.initCopies.map (·.cid)).Nodup
  init_cids_only_init : ∀ c ∈ v.initCopies, ∃ idx, c.cid = .init idx

def CopyId.isInitBool : CopyId → Bool
  | .init _ => true
  | .prod _ _ => false

def nodupBool {α : Type} [DecidableEq α] : List α → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && nodupBool xs

theorem nodup_of_nodupBool {α : Type} [DecidableEq α] :
    ∀ l : List α, nodupBool l = true → l.Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
    simp only [nodupBool, Bool.and_eq_true, Bool.not_eq_true', List.contains_eq_mem,
      decide_eq_false_iff_not] at h
    exact List.nodup_cons.mpr ⟨h.1, nodup_of_nodupBool xs h.2⟩

/-- Executable checker for `ValidVariant`. -/
def validVariantBool {h : Hardware} (v : Variant h) : Bool :=
  memAllocValidBool h [] (v.initCopies.map (·.reg)) &&
  nodupBool (v.initCopies.map (·.cid)) &&
  v.initCopies.all (fun c => c.cid.isInitBool)

theorem validVariant_of_check {h : Hardware} {v : Variant h}
    (hc : validVariantBool v = true) : ValidVariant v := by
  simp only [validVariantBool, Bool.and_eq_true, List.all_eq_true] at hc
  refine ⟨hc.1.1, nodup_of_nodupBool _ hc.1.2, ?_⟩
  intro c hmem
  have hi := hc.2 c hmem
  cases hcid : c.cid with
  | init idx => exact ⟨idx, rfl⟩
  | prod _ _ => simp [hcid, CopyId.isInitBool] at hi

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

/-! ### Memory validity, CopyId uniqueness, and permutation/sublist preservation lemmas -/

theorem foldl_add_init (l : List Region) (acc : Nat) :
    l.foldl (fun a r => a + r.len) acc = acc + l.foldl (fun a r => a + r.len) 0 := by
  induction l generalizing acc with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (acc + x.len), ih x.len]
    omega

theorem spaceUsed_append (l₁ l₂ : List Region) (sp : Nat) :
    spaceUsed (l₁ ++ l₂) sp = spaceUsed l₁ sp + spaceUsed l₂ sp := by
  simp only [spaceUsed, List.filter_append, List.foldl_append]
  exact foldl_add_init _ _

theorem spaceUsed_cons (r : Region) (rs : List Region) (sp : Nat) :
    spaceUsed (r :: rs) sp = (if r.space == sp then r.len else 0) + spaceUsed rs sp := by
  simp only [spaceUsed, List.filter_cons]
  cases hr : (r.space == sp)
  · simp
  · simp only [↓reduceIte, List.foldl_cons, Nat.zero_add]
    exact foldl_add_init _ _

theorem spaceUsed_perm {l₁ l₂ : List Region} (hp : l₁.Perm l₂) (sp : Nat) :
    spaceUsed l₁ sp = spaceUsed l₂ sp := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp only [spaceUsed_cons, ih]
  | swap x y l => simp only [spaceUsed_cons]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem spaceUsed_sublist {l₁ l₂ : List Region} (hs : l₁.Sublist l₂) (sp : Nat) :
    spaceUsed l₁ sp ≤ spaceUsed l₂ sp := by
  induction hs with
  | slnil => exact Nat.le_refl _
  | cons _ _ ih => simp only [spaceUsed_cons]; omega
  | cons_cons _ _ ih => simp only [spaceUsed_cons]; omega

theorem pairwiseDisjointBool_iff_pairwise (l : List Region) :
    pairwiseDisjointBool l = true ↔ l.Pairwise (fun a b => a.disjointBool b = true) := by
  induction l with
  | nil => simp [pairwiseDisjointBool]
  | cons x xs ih =>
    simp only [pairwiseDisjointBool, Bool.and_eq_true, List.all_eq_true, List.pairwise_cons, ih]

theorem pairwiseDisjointBool_perm {l₁ l₂ : List Region} (hp : l₁.Perm l₂) :
    pairwiseDisjointBool l₁ = true → pairwiseDisjointBool l₂ = true := by
  rw [pairwiseDisjointBool_iff_pairwise, pairwiseDisjointBool_iff_pairwise]
  exact (List.Perm.pairwise_iff (fun {a b} h => by rw [Region.disjointBool_symm]; exact h) hp).mp

theorem pairwiseDisjointBool_sublist {l₁ l₂ : List Region} (hs : l₁.Sublist l₂) :
    pairwiseDisjointBool l₂ = true → pairwiseDisjointBool l₁ = true := by
  rw [pairwiseDisjointBool_iff_pairwise, pairwiseDisjointBool_iff_pairwise]
  exact List.Pairwise.sublist hs

theorem pairwiseDisjointBool_append (l₁ l₂ : List Region) :
    pairwiseDisjointBool (l₁ ++ l₂) = true ↔
      pairwiseDisjointBool l₁ = true ∧ pairwiseDisjointBool l₂ = true ∧
      ∀ a ∈ l₁, ∀ b ∈ l₂, a.disjointBool b = true := by
  rw [pairwiseDisjointBool_iff_pairwise, pairwiseDisjointBool_iff_pairwise,
    pairwiseDisjointBool_iff_pairwise, List.pairwise_append]

theorem memAllocValid_perm {h : Hardware} {l₁ l₂ : List Region} (hp : l₁.Perm l₂)
    (hv : memAllocValidBool h [] l₁ = true) :
    memAllocValidBool h [] l₂ = true := by
  simp only [memAllocValidBool, List.filter_nil, List.all_nil, List.nil_append,
    Bool.and_eq_true, List.all_eq_true] at hv ⊢
  refine ⟨⟨fun r hr => hv.1.1 r (hp.mem_iff.mpr hr),
    ⟨pairwiseDisjointBool_perm (hp.filter _) hv.1.2.1, fun _ _ => trivial⟩⟩, ?_⟩
  intro sp hsp
  have hs := hv.2 sp hsp
  cases hmk : h.memKind sp with
  | contiguous _ => rfl
  | paged cap =>
    simp only [hmk, decide_eq_true_eq] at hs ⊢
    rw [← spaceUsed_perm hp sp.val]
    exact hs

theorem memAllocValid_sublist {h : Hardware} {l₁ l₂ : List Region} (hs : l₁.Sublist l₂)
    (hv : memAllocValidBool h [] l₂ = true) :
    memAllocValidBool h [] l₁ = true := by
  simp only [memAllocValidBool, List.filter_nil, List.all_nil, List.nil_append,
    Bool.and_eq_true, List.all_eq_true] at hv ⊢
  refine ⟨⟨fun r hr => hv.1.1 r (hs.subset hr),
    ⟨pairwiseDisjointBool_sublist (hs.filter _) hv.1.2.1, fun _ _ => trivial⟩⟩, ?_⟩
  intro sp hsp
  have hp := hv.2 sp hsp
  cases hmk : h.memKind sp with
  | contiguous _ => rfl
  | paged cap =>
    simp only [hmk, decide_eq_true_eq] at hp ⊢
    exact Nat.le_trans (spaceUsed_sublist hs sp.val) hp

theorem memAllocValid_union {h : Hardware} {exist newR : List Region}
    (he : memAllocValidBool h [] exist = true)
    (hn : memAllocValidBool h exist newR = true) :
    memAllocValidBool h [] (exist ++ newR) = true := by
  simp only [memAllocValidBool, List.filter_nil, List.all_nil, List.nil_append,
    Bool.and_eq_true, List.all_eq_true] at he hn ⊢
  refine ⟨⟨?_, ⟨?_, fun _ _ => trivial⟩⟩, hn.2⟩
  · intro r hr
    rcases List.mem_append.mp hr with h1 | h2
    · exact he.1.1 r h1
    · exact hn.1.1 r h2
  · rw [List.filter_append, pairwiseDisjointBool_append]
    refine ⟨he.1.2.1, hn.1.2.1, ?_⟩
    intro a ha b hb
    rw [Region.disjointBool_symm]
    exact hn.1.2.2 b hb a ha

theorem makeProdCopies_map_reg (act : Nat) (outRes : List (Nat × Region)) :
    (makeProdCopies act outRes).map (·.reg) = outRes.map (·.2) := by
  simp only [makeProdCopies, List.map_map]
  have hzip : ∀ (is : List Nat) (os : List (Nat × Region)), is.length = os.length →
      (is.zip os).map (fun x => x.2.2) = os.map (·.2) := by
    intro is os hlen
    induction is generalizing os with
    | nil => cases os <;> simp at hlen ⊢
    | cons i is ih =>
      cases os with
      | nil => simp at hlen
      | cons o os =>
        simp only [List.length_cons, Nat.succ.injEq] at hlen
        simp [ih os hlen]
  exact hzip (List.range outRes.length) outRes List.length_range

theorem makeProdCopies_cid (act : Nat) (outRes : List (Nat × Region)) (c : LiveCopy)
    (hc : c ∈ makeProdCopies act outRes) : ∃ i, c.cid = .prod act i := by
  simp only [makeProdCopies, List.mem_map] at hc
  rcases hc with ⟨⟨i, ⟨_, _⟩⟩, _, rfl⟩
  exact ⟨i, rfl⟩

theorem makeProdCopies_nodup_cid (act : Nat) (outRes : List (Nat × Region)) :
    ((makeProdCopies act outRes).map (·.cid)).Nodup := by
  simp only [makeProdCopies, List.map_map]
  have hgen : ∀ (is : List Nat) (os : List (Nat × Region)), is.Nodup →
      ((is.zip os).map (fun x => CopyId.prod act x.1)).Nodup := by
    intro is
    induction is with
    | nil => intro os _; simp
    | cons i is ih =>
      intro os hnd
      cases os with
      | nil => simp
      | cons o os =>
        simp only [List.nodup_cons] at hnd
        simp only [List.zip_cons_cons, List.map_cons, List.nodup_cons]
        refine ⟨?_, ih os hnd.2⟩
        intro hm
        rcases List.mem_map.mp hm with ⟨⟨j, _⟩, hzip, heq⟩
        have hj : j ∈ is := (List.of_mem_zip hzip).1
        injection heq with _ hji
        subst hji
        exact hnd.1 hj
  exact hgen (List.range outRes.length) outRes List.nodup_range

theorem flatMap_makeProdCopies_nodup_cid (l : List InFlight)
    (hnd : (l.map (·.act)).Nodup) :
    ((l.flatMap (fun inf => makeProdCopies inf.act inf.outRes)).map (·.cid)).Nodup := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.flatMap_cons, List.map_append]
    rw [List.nodup_append]
    refine ⟨makeProdCopies_nodup_cid x.act x.outRes, ih hnd.2, ?_⟩
    intro a ha b hb heq
    subst heq
    rcases List.mem_map.mp ha with ⟨c1, hc1, rfl⟩
    rcases List.mem_map.mp hb with ⟨c2, hc2, hcid⟩
    rcases makeProdCopies_cid x.act x.outRes c1 hc1 with ⟨i1, h1⟩
    rcases List.mem_flatMap.mp hc2 with ⟨y, hy, hyc⟩
    rcases makeProdCopies_cid y.act y.outRes c2 hyc with ⟨i2, h2⟩
    rw [h1, h2] at hcid
    injection hcid with hact _
    exact hnd.1 (List.mem_map.mpr ⟨y, hy, hact⟩)

theorem nodup_map_filter_copy (l : List LiveCopy) (p : LiveCopy → Bool)
    (hnd : (l.map (·.cid)).Nodup) : ((l.filter p).map (·.cid)).Nodup := by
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
      intro hm
      rcases List.mem_map.mp hm with ⟨y, hy, heq⟩
      exact hnd.1 (List.mem_map.mpr ⟨y, (List.mem_filter.mp hy).1, heq⟩)

/-! ### Structural invariants preserved by `step` -/

/-- Well-formedness invariant of reachable states in a `ValidVariant`. -/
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
  live_cids_nodup : (s.liveCopies.map (·.cid)).Nodup
  no_prod_unless_done : ∀ c ∈ s.liveCopies, ∀ a i, c.cid = .prod a i → a ∈ s.done
  mem_valid : memAllocValidBool h [] (occupiedRegions s) = true

theorem wf_initState {h : Hardware} {v : Variant h} (hv : ValidVariant v) :
    WFState v (initState v) where
  inFlight_valid := by intro inf hmem; simp [initState] at hmem
  inFlight_pos := by intro inf hmem; simp [initState] at hmem
  inFlight_nodup := by simp [initState]
  done_disjoint_inFlight := by intro inf hmem; simp [initState] at hmem
  engine_cap := by intro e; simp [initState, inFlightOnEngine]
  preds_started := by intro inf hmem; simp [initState] at hmem
  preds_done := by intro a hmem; simp [initState] at hmem
  live_cids_nodup := hv.init_cids_nodup
  no_prod_unless_done := by
    intro c hc a i hcid
    rcases hv.init_cids_only_init c hc with ⟨idx, hinit⟩
    rw [hinit] at hcid
    cases hcid
  mem_valid := by
    simpa [occupiedRegions, initState] using hv.init_mem_valid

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

theorem nodup_map_act_unique (l : List InFlight) (hnd : (l.map (·.act)).Nodup)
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

private theorem zip_map_snd_eq {α β : Type} : ∀ (xs : List α) (ys : List β),
    xs.length = ys.length → (xs.zip ys).map Prod.snd = ys
  | [], [], _ => rfl
  | _ :: xs, _ :: ys, h => by
    simp only [List.length_cons, Nat.succ.injEq] at h
    simp [zip_map_snd_eq xs ys h]

private theorem perm_swap_first_two {α : Type} (a b c : List α) :
    (a ++ (b ++ c)).Perm (b ++ (a ++ c)) := by
  have h1 : (a ++ b ++ c).Perm (b ++ a ++ c) := List.Perm.append_right c List.perm_append_comm
  simpa only [List.append_assoc] using h1

private theorem tick1_occupied_perm_sublist (l : List InFlight) :
    ∃ mid : List Region,
      ((((l.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 })).filter (fun (inf : InFlight) => inf.rem == 0)).flatMap
          (fun (inf : InFlight) => (makeProdCopies inf.act inf.outRes).map LiveCopy.reg)) ++
        (((l.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 })).filter (fun (inf : InFlight) => inf.rem != 0)).flatMap
          (fun (inf : InFlight) => inf.outRes.map Prod.snd ++ inf.scratch))).Perm mid ∧
      mid.Sublist (l.flatMap (fun (inf : InFlight) => inf.outRes.map Prod.snd ++ inf.scratch)) := by
  induction l with
  | nil => exact ⟨[], List.Perm.nil, List.Sublist.slnil⟩
  | cons x xs ih =>
    rcases ih with ⟨mid, hperm, hsub⟩
    simp only [List.map_cons, List.filter_cons, List.flatMap_cons]
    by_cases h0 : x.rem - 1 = 0
    · have hb1 : (x.rem - 1 == 0) = true := beq_iff_eq.mpr h0
      have hb2 : (x.rem - 1 != 0) = false := by simp [h0]
      simp only [hb1, hb2, Bool.false_eq_true, ↓reduceIte, List.flatMap_cons]
      rw [makeProdCopies_map_reg]
      refine ⟨x.outRes.map Prod.snd ++ mid, ?_, ?_⟩
      · rw [List.append_assoc]
        exact List.Perm.append_left _ hperm
      · exact List.Sublist.append (List.sublist_append_left _ _) hsub
    · have hb1 : (x.rem - 1 == 0) = false := beq_false_of_ne h0
      have hb2 : (x.rem - 1 != 0) = true := by simp [h0]
      simp only [hb1, hb2, Bool.false_eq_true, ↓reduceIte, List.flatMap_cons]
      refine ⟨(x.outRes.map Prod.snd ++ x.scratch) ++ mid, ?_, ?_⟩
      · exact (perm_swap_first_two _ _ _).trans (List.Perm.append_left _ hperm)
      · exact List.Sublist.append (List.Sublist.refl _) hsub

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
        rcases hcond with ⟨⟨⟨⟨⟨⟨⟨hnotDone, hnotInf⟩, hpreds⟩, _⟩, heng⟩, houtMatch⟩, _⟩, hmemNew⟩
        have hlen_out : ((v.acts ⟨actIdx, ha⟩).outputs.map (·.1)).length = outR.length := by
          simp only [outRegionsMatchBool, Bool.and_eq_true, beq_iff_eq] at houtMatch
          simp [houtMatch.1]
        have hzip_out : (((v.acts ⟨actIdx, ha⟩).outputs.map (·.1)).zip outR).map (·.2) = outR :=
          zip_map_snd_eq _ _ hlen_out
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
        · exact hwf.live_cids_nodup
        · exact hwf.no_prod_unless_done
        · have hunion := memAllocValid_union hwf.mem_valid hmemNew
          apply memAllocValid_perm _ hunion
          simp only [occupiedRegions, List.flatMap_cons, hzip_out]
          have hp1 :
              ((outR ++ scrR) ++ s.inFlight.flatMap (fun inf => inf.outRes.map (·.2) ++ inf.scratch)).Perm
              (s.inFlight.flatMap (fun inf => inf.outRes.map (·.2) ++ inf.scratch) ++ (outR ++ scrR)) :=
            List.perm_append_comm
          rw [List.append_assoc]
          exact List.Perm.append_left _ hp1.symm
      · cases hstep
    · cases hstep
  | free cid =>
    simp only [step] at hstep
    split at hstep
    · cases hstep
      refine ⟨hwf.inFlight_valid, hwf.inFlight_pos, hwf.inFlight_nodup,
        hwf.done_disjoint_inFlight, hwf.engine_cap, hwf.preds_started, hwf.preds_done,
        nodup_map_filter_copy _ _ hwf.live_cids_nodup,
        fun c hc a i hcid => hwf.no_prod_unless_done c (List.mem_filter.mp hc).1 a i hcid, ?_⟩
      apply memAllocValid_sublist _ hwf.mem_valid
      simp only [occupiedRegions]
      exact List.Sublist.append (List.Sublist.map _ (List.filter_sublist)) (List.Sublist.refl _)
    · cases hstep
  | tick1 =>
    simp only [step] at hstep
    cases hstep
    let fin := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
    have hfin_nd : (fin.map (·.act)).Nodup := by
      have hmap : fin.map (·.act) = (s.inFlight.filter (fun inf => inf.rem - 1 == 0)).map (·.act) := by
        simp only [fin]
        induction s.inFlight with
        | nil => simp
        | cons x xs ih =>
          simp only [List.map_cons, List.filter_cons]
          cases (x.rem - 1 == 0) <;> simp [ih]
      rw [hmap]
      exact nodup_map_filter_act s.inFlight _ hwf.inFlight_nodup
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
      rcases hmemd with ⟨f, ⟨⟨orig2, horig2, rfl⟩, hrem_eq⟩, heq⟩ | hdone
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
      rcases hmem with ⟨f, ⟨⟨orig, horig, rfl⟩, _⟩, rfl⟩ | hdone
      · exact List.mem_append_right _ (hwf.preds_started orig horig ha p hp)
      · exact List.mem_append_right _ (hwf.preds_done a hdone ha p hp)
    · -- live_cids_nodup
      rw [List.map_append, List.nodup_append]
      refine ⟨flatMap_makeProdCopies_nodup_cid fin hfin_nd, hwf.live_cids_nodup, ?_⟩
      intro id1 h1 id2 h2 heq
      subst heq
      rcases List.mem_map.mp h1 with ⟨c1, hc1, rfl⟩
      rcases List.mem_map.mp h2 with ⟨c2, hc2, hcid⟩
      rcases List.mem_flatMap.mp hc1 with ⟨inf', hinf', hc1p⟩
      rcases makeProdCopies_cid inf'.act inf'.outRes c1 hc1p with ⟨i, h1cid⟩
      have hd := hwf.no_prod_unless_done c2 hc2 inf'.act i (hcid.trans h1cid)
      simp only [List.mem_filter, List.mem_map] at hinf'
      rcases hinf' with ⟨⟨orig, horig, rfl⟩, _⟩
      exact hwf.done_disjoint_inFlight orig horig hd
    · -- no_prod_unless_done
      intro c hc a i hcid
      simp only [List.mem_append, List.mem_flatMap, List.mem_map] at hc ⊢
      rcases hc with ⟨inf', hinf', hcp⟩ | hcOld
      · rcases makeProdCopies_cid inf'.act inf'.outRes c hcp with ⟨j, hj⟩
        rw [hj] at hcid
        injection hcid with hact _
        subst hact
        exact Or.inl ⟨inf', hinf', rfl⟩
      · exact Or.inr (hwf.no_prod_unless_done c hcOld a i hcid)
    · -- mem_valid
      rcases tick1_occupied_perm_sublist s.inFlight with ⟨mid, hperm, hsub⟩
      have hvalid_mid : memAllocValidBool h [] (s.liveCopies.map (·.reg) ++ mid) = true :=
        memAllocValid_sublist (List.Sublist.append (List.Sublist.refl _) hsub) hwf.mem_valid
      apply memAllocValid_perm _ hvalid_mid
      simp only [occupiedRegions, List.map_append, List.map_flatMap]
      have hp1 : (s.liveCopies.map (·.reg) ++ mid).Perm
          (s.liveCopies.map (·.reg) ++
            (fin.flatMap (fun inf => (makeProdCopies inf.act inf.outRes).map (·.reg)) ++
             ((s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)).flatMap
               (fun inf => inf.outRes.map (·.2) ++ inf.scratch))) :=
        List.Perm.append_left _ hperm.symm
      refine hp1.trans ?_
      rw [List.append_assoc]
      exact perm_swap_first_two _ _ _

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
