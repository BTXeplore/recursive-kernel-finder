/-
  RecursiveFuser/CutSummary.lean

  Phase-1 formalization of:
  1. Time-frontier Cut Summary `Summary` and stepwise behavioral congruence (Theorem 1),
     with lossless scalar prefix pruning (`prefix_pruning_sound`) proved strictly by
     structural induction over `List Cmd` from the concrete `step` function.
  2. Concrete H0 monotone replay simulation theorem (`h0_earlier_completion_dominance`)
     under the frozen 3-step ownership semantics, contrasted with two standalone micro-model
     counterexamples (`counterexample_fifo_dominance` and `counterexample_comm_nonmonotone_guard`).
  3. Machine-checked counterexamples:
     - `counterexample_ctrl_pred`           (erasing `done` / control state breaks sufficiency)
     - `counterexample_fragmentation`       (erasing contiguous address geometry breaks sufficiency)
     - `counterexample_coresidency_deadlock` (1-slot co-residency deadlock despite acyclic signal)
     - `counterexample_graph_cut_makespan`  (graph-cut scalar makespan dominance failure)
     - `counterexample_graph_cut_backfill`  (general k: 2^k backfill-distinguishable graph-cut prefixes)
     - `counterexample_time_frontier_size`  (general k: 2^k distinguishable time-frontier summaries)
  4. Verified boundary theorems in `ExecModel`:
     - `boundary_reversal_exec`             (n-tile local 6n vs pipelined 6+d+(n-1)*max(3,d))
     - `persistent_threshold` & `_exec`     ((K-1)*L > K*q + R with explicit paid dispatch plans)
-/

import RecursiveFuser.ExecModel

namespace RecursiveFuser

/-! ### 1. Time-frontier cut summary and behavioral congruence (Theorem 1) -/

/-- Relative frontier summary: strips absolute `clock`, keeping `(done, liveCopies, inFlight)`. -/
structure Summary where
  done : List Nat
  liveCopies : List LiveCopy
  inFlight : List InFlight
  deriving DecidableEq, Repr

/-- Extract the cut summary of a state. -/
def summary (s : State) : Summary where
  done := s.done
  liveCopies := s.liveCopies
  inFlight := s.inFlight

/-- Observable result R_p(s) of executing a relative suffix `s` from prefix state `p`. -/
structure Obs where
  legal : Bool
  reachesGoal : Bool
  observableOutputs : List (Nat × Nat)
  deltaT : Nat
  deriving DecidableEq, Repr

/-- Observe executing relative suffix `suf` from state `s`. -/
def observe (h : Hardware) (v : Variant h) (s : State) (suf : List Cmd) : Obs :=
  match exec h v s suf with
  | none => { legal := false, reachesGoal := false, observableOutputs := [], deltaT := deltaTime suf }
  | some s' => {
      legal := true
      reachesGoal := isGoalBool v s'
      observableOutputs := v.requiredOutputs.filter (fun (valId, sp) =>
        s'.liveCopies.any (fun c => c.val == valId && c.reg.space == sp))
      deltaT := deltaTime suf
    }

/-- Behavioral equivalence: two states induce identical observations on every relative suffix. -/
def BehaviorEq (h : Hardware) (v : Variant h) (s₁ s₂ : State) : Prop :=
  ∀ suf : List Cmd, observe h v s₁ suf = observe h v s₂ suf

/-- Concrete `step` is strictly clock-shift equivariant (proved directly from `step`). -/
theorem step_with_clock (h : Hardware) (v : Variant h) (s : State) (t' : Nat) (c : Cmd) :
    step h v { s with clock := t' } c =
      (step h v s c).map (fun s1 => { s1 with clock := t' + deltaTime [c] }) := by
  cases c with
  | launch actIdx inB outR scrR =>
    simp only [step, deltaTime, Nat.add_zero]
    by_cases ha : actIdx < v.numActs
    · simp only [ha, dite_true]
      have hoc : occupiedRegions { s with clock := t' } = occupiedRegions s := rfl
      have hinf : inFlightOnEngine v { s with clock := t' } (v.acts ⟨actIdx, ha⟩).eng =
                  inFlightOnEngine v s (v.acts ⟨actIdx, ha⟩).eng := rfl
      rw [hoc, hinf]
      let cond :=
        (!s.done.contains actIdx && !s.inFlight.any (fun inf => inf.act == actIdx)) &&
        (v.acts ⟨actIdx, ha⟩).ctrlPreds.all (fun p => s.done.contains p) &&
        bindingsValidBool s.liveCopies (v.acts ⟨actIdx, ha⟩).inputs inB &&
        decide (inFlightOnEngine v s (v.acts ⟨actIdx, ha⟩).eng < h.cap (v.acts ⟨actIdx, ha⟩).eng) &&
        outRegionsMatchBool (v.acts ⟨actIdx, ha⟩).outputs outR &&
        scratchRegionsMatchBool (v.acts ⟨actIdx, ha⟩).scratch scrR &&
        memAllocValidBool h (occupiedRegions s) (outR ++ scrR)
      change (if cond = true then _ else none) = Option.map _ (if cond = true then _ else none)
      cases cond <;> rfl
    · simp [ha]
  | free cid =>
    simp only [step, deltaTime, Nat.add_zero]
    let cond := s.liveCopies.any (fun c => c.cid == cid) &&
      !s.inFlight.any (fun inf => inf.pinned.contains cid)
    change (if cond = true then _ else none) = Option.map _ (if cond = true then _ else none)
    cases cond <;> rfl
  | tick1 =>
    simp only [step, deltaTime, Nat.add_zero]
    rfl

/-- One-step summary congruence: equal summaries have identical enabledness and equal successor summaries. -/
theorem step_congruence (h : Hardware) (v : Variant h) (s₁ s₂ : State) (c : Cmd)
    (hsum : summary s₁ = summary s₂) :
    (step h v s₁ c).map summary = (step h v s₂ c).map summary ∧
    (step h v s₁ c).isSome = (step h v s₂ c).isSome := by
  cases s₁ with
  | mk t₁ d₁ l₁ f₁ =>
    cases s₂ with
    | mk t₂ d₂ l₂ f₂ =>
      simp only [summary, Summary.mk.injEq] at hsum
      rcases hsum with ⟨rfl, rfl, rfl⟩
      have hshift :
          step h v { clock := t₂, done := d₁, liveCopies := l₁, inFlight := f₁ } c =
          (step h v { clock := t₁, done := d₁, liveCopies := l₁, inFlight := f₁ } c).map
            (fun st => { st with clock := t₂ + deltaTime [c] }) :=
        step_with_clock h v { clock := t₁, done := d₁, liveCopies := l₁, inFlight := f₁ } t₂ c
      rw [hshift]
      cases step h v { clock := t₁, done := d₁, liveCopies := l₁, inFlight := f₁ } c with
      | none => simp
      | some st => simp [summary]

/-- Goal predicate depends only on `summary`. -/
theorem isGoal_congruence {h : Hardware} (v : Variant h) (s₁ s₂ : State)
    (hsum : summary s₁ = summary s₂) :
    isGoalBool v s₁ = isGoalBool v s₂ := by
  cases s₁; cases s₂
  simp only [summary, Summary.mk.injEq] at hsum
  rcases hsum with ⟨rfl, rfl, rfl⟩
  rfl

/-- Multi-step execution congruence proved by structural induction on `suf : List Cmd`. -/
theorem exec_congruence (h : Hardware) (v : Variant h) (suf : List Cmd) :
    ∀ s₁ s₂ : State, summary s₁ = summary s₂ →
      (exec h v s₁ suf).map summary = (exec h v s₂ suf).map summary := by
  induction suf with
  | nil =>
    intro s₁ s₂ hsum
    simp [exec, hsum]
  | cons c cs ih =>
    intro s₁ s₂ hsum
    simp only [exec]
    have hstep := step_congruence h v s₁ s₂ c hsum
    cases h1 : step h v s₁ c with
    | none =>
      cases h2 : step h v s₂ c with
      | none => rfl
      | some _ => simp [h1, h2] at hstep
    | some s₁' =>
      cases h2 : step h v s₂ c with
      | none => simp [h1, h2] at hstep
      | some s₂' =>
        simp only [h1, h2, Option.map_some, Option.some.injEq] at hstep
        exact ih s₁' s₂' hstep.1

/-- Theorem 1 (Sufficiency of Cut Summary): equal summaries imply full behavioral equivalence. -/
theorem suffix_congruence (h : Hardware) (v : Variant h) (s₁ s₂ : State)
    (hsum : summary s₁ = summary s₂) :
    BehaviorEq h v s₁ s₂ := by
  intro suf
  have hex := exec_congruence h v suf s₁ s₂ hsum
  simp only [observe]
  cases h1 : exec h v s₁ suf with
  | none =>
    cases h2 : exec h v s₂ suf with
    | none => rfl
    | some _ => simp [h1, h2] at hex
  | some s₁' =>
    cases h2 : exec h v s₂ suf with
    | none => simp [h1, h2] at hex
    | some s₂' =>
      simp only [h1, h2, Option.map_some, Option.some.injEq] at hex
      have hgoal := isGoal_congruence v s₁' s₂' hex
      cases s₁'; cases s₂'
      simp only [summary, Summary.mk.injEq] at hex
      rcases hex with ⟨rfl, rfl, rfl⟩
      simp [hgoal]

/-- Lossless scalar pruning: if `p₁` and `p₂` reach equal summaries and `t₁ ≤ t₂`,
    every completing suffix of `p₂` is also a completing suffix of `p₁` with no larger total makespan. -/
theorem prefix_pruning_sound (h : Hardware) (v : Variant h) (p₁ p₂ : List Cmd) (s₁ s₂ : State)
    (hp₁ : exec h v (initState v) p₁ = some s₁)
    (hp₂ : exec h v (initState v) p₂ = some s₂)
    (hsum : summary s₁ = summary s₂)
    (hclk : s₁.clock ≤ s₂.clock) :
    ∀ suf : List Cmd,
      CompletesFrom h v s₂ suf →
      CompletesFrom h v s₁ suf ∧ deltaTime (p₁ ++ suf) ≤ deltaTime (p₂ ++ suf) := by
  intro suf ⟨s₂', hex₂, hgoal₂⟩
  have hobs := suffix_congruence h v s₁ s₂ hsum suf
  have hobs₂ : (observe h v s₂ suf).legal = true ∧ (observe h v s₂ suf).reachesGoal = true := by
    simp only [observe, hex₂]
    exact ⟨trivial, hgoal₂⟩
  have hobs₁ : (observe h v s₁ suf).legal = true ∧ (observe h v s₁ suf).reachesGoal = true := by
    rw [hobs]; exact hobs₂
  have hcomp₁ : CompletesFrom h v s₁ suf := by
    simp only [observe] at hobs₁
    cases h1 : exec h v s₁ suf with
    | none => simp [h1] at hobs₁
    | some s₁' =>
      simp only [h1] at hobs₁
      exact ⟨s₁', h1, hobs₁.2⟩
  have hc₁ : s₁.clock = deltaTime p₁ := by
    have := exec_clock h v (initState v) s₁ p₁ hp₁
    simpa [initState] using this
  have hc₂ : s₂.clock = deltaTime p₂ := by
    have := exec_clock h v (initState v) s₂ p₂ hp₂
    simpa [initState] using this
  refine ⟨hcomp₁, ?_⟩
  rw [deltaTime_append, deltaTime_append]
  omega

/-! ### 2. Standalone micro-model counterexamples against naive componentwise dominance & co-residency -/

section FIFOCounterexample

inductive FifoTag where | A | B deriving DecidableEq, Repr

structure FifoState where
  remA : Nat
  remB : Nat
  fifo : List FifoTag
  deriving DecidableEq, Repr

inductive FifoCmd where
  | tick1
  | pop (tag : FifoTag)
  deriving DecidableEq, Repr

def fifoStep (s : FifoState) : FifoCmd → Option FifoState
  | .tick1 =>
    let pushA := if s.remA == 1 then [FifoTag.A] else []
    let pushB := if s.remB == 1 then [FifoTag.B] else []
    some { remA := s.remA - 1, remB := s.remB - 1, fifo := s.fifo ++ pushA ++ pushB }
  | .pop tag =>
    match s.fifo with
    | t :: rest => if t == tag then some { s with fifo := rest } else none
    | [] => none

def fifoExec : FifoState → List FifoCmd → Option FifoState
  | s, [] => some s
  | s, c :: cs => (fifoStep s c).bind (fun s' => fifoExec s' cs)

/-- Counterexample (Astra): componentwise earlier completion `(A=1, B=2) ≤ (A=3, B=2)`
    fails to preserve suffix legality when completions push into a shared FIFO. -/
theorem counterexample_fifo_dominance :
    let p : FifoState := { remA := 1, remB := 2, fifo := [] }
    let q : FifoState := { remA := 3, remB := 2, fifo := [] }
    let suf : List FifoCmd := [.tick1, .tick1, .tick1, .tick1, .pop .B, .pop .A]
    p.remA ≤ q.remA ∧ p.remB ≤ q.remB ∧
    (fifoExec q suf).isSome = true ∧ (fifoExec p suf).isSome = false := by
  decide

end FIFOCounterexample

section CommNonMonotoneCounterexample

structure FlagState where
  remA : Nat
  remB : Nat
  flagA : Bool
  flagB : Bool
  actDone : Bool
  deriving DecidableEq, Repr

inductive FlagCmd where
  | tick1
  | launchGuardAct
  deriving DecidableEq, Repr

def flagStep (s : FlagState) : FlagCmd → Option FlagState
  | .tick1 =>
    some {
      remA := s.remA - 1
      remB := s.remB - 1
      flagA := s.flagA || (s.remA == 1)
      flagB := s.flagB || (s.remB == 1)
      actDone := s.actDone
    }
  | .launchGuardAct =>
    if !s.actDone && s.flagB && !s.flagA then
      some { s with actDone := true }
    else
      none

def flagExec : FlagState → List FlagCmd → Option FlagState
  | s, [] => some s
  | s, c :: cs => (flagStep s c).bind (fun s' => flagExec s' cs)

/-- Counterexample (Astra §3.1): even with strictly commuting completion writes (`flagA`, `flagB`),
    componentwise earlier `(1, 2) ≤ (3, 2)` destroys the launch window of a non-monotone guard `b ∧ ¬a`. -/
theorem counterexample_comm_nonmonotone_guard :
    let p : FlagState := { remA := 1, remB := 2, flagA := false, flagB := false, actDone := false }
    let q : FlagState := { remA := 3, remB := 2, flagA := false, flagB := false, actDone := false }
    p.remA ≤ q.remA ∧ p.remB ≤ q.remB ∧
    (∃ suf sq', flagExec q suf = some sq' ∧ sq'.actDone = true) ∧
    (∀ suf sp', flagExec p suf = some sp' → sp'.actDone = false) := by
  refine ⟨by decide, by decide, ?_, ?_⟩
  · exact ⟨[.tick1, .tick1, .launchGuardAct],
      { remA := 1, remB := 0, flagA := false, flagB := true, actDone := true }, rfl, rfl⟩
  · have hinv : ∀ (suf : List FlagCmd) (s s' : FlagState),
        (s.actDone = false ∧ (s.flagB = true → s.flagA = true) ∧
          (s.flagA = false → s.remA ≤ s.remB ∧ (s.remA = 0 → s.flagA = true))) →
        flagExec s suf = some s' → s'.actDone = false := by
      intro suf
      induction suf with
      | nil =>
        intro s s' hpre hex
        simp [flagExec] at hex
        subst hex
        exact hpre.1
      | cons c cs ih =>
        intro s s' hpre hex
        simp only [flagExec] at hex
        cases hst : flagStep s c with
        | none => simp [hst] at hex
        | some s1 =>
          simp only [hst, Option.bind_some] at hex
          cases c with
          | launchGuardAct =>
            simp only [flagStep] at hst
            by_cases hcond : (!s.actDone && s.flagB && !s.flagA) = true
            · simp only [Bool.and_eq_true, Bool.not_eq_true'] at hcond
              have := hpre.2.1 hcond.1.2
              simp [this] at hcond
            · simp [hcond] at hst
          | tick1 =>
            simp only [flagStep, Option.some.injEq] at hst
            subst hst
            apply ih _ s' _ hex
            refine ⟨hpre.1, ?_, ?_⟩
            · intro hfb
              simp only [Bool.or_eq_true, beq_iff_eq] at hfb
              rcases hfb with hb | hrb
              · simp [hpre.2.1 hb]
              · by_cases hfa : s.flagA = true
                · simp [hfa]
                · simp only [Bool.not_eq_true] at hfa
                  have ⟨hle, hne0⟩ := hpre.2.2 hfa
                  have hra_ne0 : s.remA ≠ 0 := fun hz => by
                    have := hne0 hz; simp [this] at hfa
                  have hra1 : s.remA = 1 := by omega
                  simp [hra1]
            · intro hfa'
              simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hfa'
              have hfa_f : s.flagA = false := hfa'.1
              have hra_ne1 : s.remA ≠ 1 := hfa'.2
              have ⟨hle, hne0⟩ := hpre.2.2 hfa_f
              have hra_ne0 : s.remA ≠ 0 := fun hz => by
                have := hne0 hz; simp [this] at hfa_f
              dsimp only
              refine ⟨by omega, fun hz => by omega⟩
    intro suf sp' hex
    exact hinv suf
      { remA := 1, remB := 2, flagA := false, flagB := false, actDone := false }
      sp'
      ⟨rfl, by decide, fun _ => ⟨by decide, by decide⟩⟩
      hex

end CommNonMonotoneCounterexample

section CoResidencyDeadlock

/-- Minimal 1-slot residency micro-model with acquire / waitFlag / release (Astra §0).
    Signal graph is acyclic: producer sets `flag`, consumer waits on `flag`.
    Yet if consumer occupies the sole residency slot first, no legal step can proceed. -/
inductive SlotOwner where | free | prod | cons deriving DecidableEq, Repr

structure ResState where
  slot : SlotOwner
  flag : Bool
  prodDone : Bool
  consDone : Bool
  deriving DecidableEq, Repr

inductive ResAct where
  | prodAcquire
  | prodSetAndRelease
  | consAcquire
  | consWaitAndRelease
  deriving DecidableEq, Repr

def resStep (s : ResState) : ResAct → Option ResState
  | .prodAcquire =>
    if s.slot == .free && !s.prodDone then some { s with slot := .prod } else none
  | .prodSetAndRelease =>
    if s.slot == .prod then some { s with slot := .free, flag := true, prodDone := true } else none
  | .consAcquire =>
    if s.slot == .free && !s.consDone then some { s with slot := .cons } else none
  | .consWaitAndRelease =>
    if s.slot == .cons && s.flag then some { s with slot := .free, consDone := true } else none

/-- Counterexample (co-residency deadlock): acyclic dependence (`prod → flag → cons`) still
    deadlocks when consumer acquires the only residency slot before producer can run. -/
theorem counterexample_coresidency_deadlock :
    let init : ResState := { slot := .free, flag := false, prodDone := false, consDone := false }
    ∃ dead : ResState,
      resStep init .consAcquire = some dead ∧
      dead.consDone = false ∧
      (∀ a : ResAct, resStep dead a = none) := by
  refine ⟨{ slot := .cons, flag := false, prodDone := false, consDone := false }, rfl, rfl, ?_⟩
  intro a
  cases a <;> rfl

end CoResidencyDeadlock

/-! ### 3. Concrete H0 monotone replay simulation theorem (Astra §3.1 positive counterpart) -/

section H0MonotoneReplaySimulation

/-- Structural simulation relation: `s₁` has the same or earlier completions than `s₂`
    under identical launched instances, bindings, and pre-reserved placements. -/
structure SimState (s₁ s₂ : State) : Prop where
  done_sub : ∀ a, a ∈ s₂.done → a ∈ s₁.done
  done_upper : ∀ a, a ∈ s₁.done → a ∈ s₂.done ∨ ∃ inf₂ ∈ s₂.inFlight, inf₂.act = a
  live_sub : ∀ c, c ∈ s₂.liveCopies → c ∈ s₁.liveCopies
  live_extra_only_early : ∀ c ∈ s₁.liveCopies,
    c ∈ s₂.liveCopies ∨ ∃ inf₂ ∈ s₂.inFlight,
      inf₂.act ∈ s₁.done ∧ c ∈ makeProdCopies inf₂.act inf₂.outRes
  live_nodup₁ : (s₁.liveCopies.map (·.cid)).Nodup
  no_prod_unless_done₁ : ∀ c ∈ s₁.liveCopies, ∀ a i, c.cid = .prod a i → a ∈ s₁.done
  no_prod_unless_done₂ : ∀ c ∈ s₂.liveCopies, ∀ a i, c.cid = .prod a i → a ∈ s₂.done
  inFlight_rel : ∀ inf₂ ∈ s₂.inFlight,
    (∃ inf₁ ∈ s₁.inFlight,
      inf₁.act = inf₂.act ∧ inf₁.pinned = inf₂.pinned ∧
      inf₁.outRes = inf₂.outRes ∧ inf₁.scratch = inf₂.scratch ∧
      inf₁.rem ≤ inf₂.rem)
    ∨
    (inf₂.act ∈ s₁.done ∧
      (∀ inf₁ ∈ s₁.inFlight, inf₁.act ≠ inf₂.act) ∧
      (∀ c ∈ makeProdCopies inf₂.act inf₂.outRes, c ∈ s₁.liveCopies))
  inFlight_sub : ∀ inf₁ ∈ s₁.inFlight,
    ∃ inf₂ ∈ s₂.inFlight,
      inf₂.act = inf₁.act ∧ inf₂.pinned = inf₁.pinned ∧
      inf₂.outRes = inf₁.outRes ∧ inf₂.scratch = inf₁.scratch ∧
      inf₁.rem ≤ inf₂.rem

private theorem occupied_sub_of_sim {s₁ s₂ : State} (hsim : SimState s₁ s₂) :
    ∀ r ∈ occupiedRegions s₁, r ∈ occupiedRegions s₂ := by
  intro r hr
  simp only [occupiedRegions, List.mem_append, List.mem_map, List.mem_flatMap] at hr ⊢
  rcases hr with ⟨c, hc, rfl⟩ | ⟨inf₁, hinf₁, hreg⟩
  · rcases hsim.live_extra_only_early c hc with hc₂ | ⟨inf₂, hinf₂, _, hprod⟩
    · exact Or.inl ⟨c, hc₂, rfl⟩
    · right
      refine ⟨inf₂, hinf₂, Or.inl ?_⟩
      simp only [makeProdCopies, List.mem_map] at hprod
      rcases hprod with ⟨⟨idx, ⟨valId, reg⟩⟩, hzip, hceq⟩
      have hmem_out := List.of_mem_zip hzip
      have hreg_eq : c.reg = reg := by cases hceq; rfl
      rw [hreg_eq]
      exact ⟨(valId, reg), hmem_out.2, rfl⟩
  · rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, _, _, hout, hscr, _⟩
    right
    refine ⟨inf₂, hinf₂, ?_⟩
    rw [hout, hscr]
    exact hreg

private theorem foldl_add_init (l : List Region) (acc : Nat) :
    l.foldl (fun a r => a + r.len) acc = acc + l.foldl (fun a r => a + r.len) 0 := by
  induction l generalizing acc with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (acc + x.len), ih x.len]
    omega

private theorem spaceUsed_append (l₁ l₂ : List Region) (sp : Nat) :
    spaceUsed (l₁ ++ l₂) sp = spaceUsed l₁ sp + spaceUsed l₂ sp := by
  simp only [spaceUsed, List.filter_append, List.foldl_append]
  exact foldl_add_init _ _

private theorem spaceUsed_cons (r : Region) (rs : List Region) (sp : Nat) :
    spaceUsed (r :: rs) sp = (if r.space == sp then r.len else 0) + spaceUsed rs sp := by
  simp only [spaceUsed, List.filter_cons]
  cases hr : (r.space == sp)
  · simp
  · simp only [↓reduceIte, List.foldl_cons, Nat.zero_add]
    exact foldl_add_init _ _

private theorem spaceUsed_flatMap_le_sum {α : Type} (l : List α) (f g : α → List Region) (sp : Nat)
    (hle : ∀ x ∈ l, spaceUsed (f x) sp ≤ spaceUsed (g x) sp) :
    spaceUsed (l.flatMap f) sp ≤ spaceUsed (l.flatMap g) sp := by
  induction l with
  | nil => simp [spaceUsed]
  | cons x xs ih =>
    simp only [List.flatMap_cons, spaceUsed_append]
    have h1 := hle x (by simp)
    have h2 := ih (fun y hy => hle y (by simp [hy]))
    omega

private theorem spaceUsed_makeProdCopies (act : Nat) (outRes : List (Nat × Region)) (sp : Nat) :
    spaceUsed ((makeProdCopies act outRes).map (·.reg)) sp = spaceUsed (outRes.map (·.2)) sp := by
  have hmap : (makeProdCopies act outRes).map (·.reg) = outRes.map (·.2) := by
    simp only [makeProdCopies, List.map_map]
    have hzip : ∀ (is : List Nat) (os : List (Nat × Region)), is.length = os.length →
        (is.zip os).map (fun x => x.2.2) = os.map (·.2) := by
      intro is os h
      induction is generalizing os with
      | nil => cases os <;> simp at h ⊢
      | cons i is ih =>
        cases os with
        | nil => simp at h
        | cons o os =>
          simp only [List.length_cons, Nat.succ.injEq] at h
          simp [ih os h]
    exact hzip (List.range outRes.length) outRes List.length_range
  rw [hmap]

private theorem spaceUsed_sub_nodup_copy {l₁ l₂ : List LiveCopy}
    (hnd : (l₁.map (·.cid)).Nodup) (hsub : ∀ c ∈ l₁, c ∈ l₂) (sp : Nat) :
    spaceUsed (l₁.map (·.reg)) sp ≤ spaceUsed (l₂.map (·.reg)) sp := by
  induction l₁ generalizing l₂ with
  | nil => simp [spaceUsed]
  | cons c cs ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    have hmem : c ∈ l₂ := hsub c (by simp)
    rcases List.append_of_mem hmem with ⟨pre, suf, rfl⟩
    have hsub' : ∀ x ∈ cs, x ∈ pre ++ suf := by
      intro x hx
      have hx2 := hsub x (by simp [hx])
      simp only [List.mem_append, List.mem_cons] at hx2 ⊢
      rcases hx2 with hp | rfl | hs
      · exact Or.inl hp
      · exact absurd (List.mem_map.mpr ⟨x, hx, rfl⟩) hnd.1
      · exact Or.inr hs
    have hih := ih hnd.2 hsub'
    simp only [List.map_cons, List.map_append, spaceUsed_cons, spaceUsed_append] at hih ⊢
    omega

private theorem nodup_map_filter_copy (l : List LiveCopy) (p : LiveCopy → Bool)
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

private theorem spaceUsed_occupied_le {h : Hardware} {v : Variant h} {s₁ s₂ : State}
    (hwf₁ : WFState v s₁) (hsim : SimState s₁ s₂) (sp : Nat) :
    spaceUsed (occupiedRegions s₁) sp ≤ spaceUsed (occupiedRegions s₂) sp := by
  let inS2 : LiveCopy → Bool := fun c => s₂.liveCopies.contains c
  have hpart : spaceUsed (s₁.liveCopies.map (·.reg)) sp =
      spaceUsed ((s₁.liveCopies.filter inS2).map (·.reg)) sp +
      spaceUsed ((s₁.liveCopies.filter (fun c => !inS2 c)).map (·.reg)) sp := by
    induction s₁.liveCopies with
    | nil => simp [spaceUsed]
    | cons x xs ih =>
      simp only [List.filter_cons, List.map_cons]
      cases inS2 x <;> simp [spaceUsed_cons] <;> omega
  have hle_live :
      spaceUsed ((s₁.liveCopies.filter inS2).map (·.reg)) sp ≤
      spaceUsed (s₂.liveCopies.map (·.reg)) sp := by
    apply spaceUsed_sub_nodup_copy (nodup_map_filter_copy _ _ hsim.live_nodup₁)
    intro c hc
    exact List.contains_iff_mem.mp (List.mem_filter.mp hc).2
  let stillIn1 : InFlight → Bool := fun inf₂ => s₁.inFlight.any (fun inf₁ => inf₁.act == inf₂.act)
  have hex_sub : ∀ c ∈ s₁.liveCopies.filter (fun c => !inS2 c),
      c ∈ (s₂.inFlight.filter (fun inf₂ => !stillIn1 inf₂)).flatMap
            (fun inf₂ => makeProdCopies inf₂.act inf₂.outRes) := by
    intro c hc
    have ⟨hc₁, hnot₂⟩ := List.mem_filter.mp hc
    have hnot_mem₂ : c ∉ s₂.liveCopies := by
      intro hm
      have : inS2 c = true := List.contains_iff_mem.mpr hm
      simp [this] at hnot₂
    rcases hsim.live_extra_only_early c hc₁ with hm | ⟨inf₂, hinf₂, hdone₁, hprod⟩
    · exact absurd hm hnot_mem₂
    · refine List.mem_flatMap.mpr ⟨inf₂, List.mem_filter.mpr ⟨hinf₂, ?_⟩, hprod⟩
      simp only [stillIn1, Bool.not_eq_true', List.any_eq_false, beq_iff_eq]
      intro inf₁ hinf₁ heq
      have hdisj := hwf₁.done_disjoint_inFlight inf₁ hinf₁
      rw [heq] at hdisj
      exact hdisj hdone₁
  have hle_ex :
      spaceUsed ((s₁.liveCopies.filter (fun c => !inS2 c)).map (·.reg)) sp ≤
      spaceUsed ((s₂.inFlight.filter (fun inf₂ => !stillIn1 inf₂)).flatMap
        (fun inf₂ => inf₂.outRes.map (·.2) ++ inf₂.scratch)) sp := by
    have h1 := spaceUsed_sub_nodup_copy (nodup_map_filter_copy _ _ hsim.live_nodup₁) hex_sub sp
    have h2 :
        spaceUsed (((s₂.inFlight.filter (fun inf₂ => !stillIn1 inf₂)).flatMap
          (fun inf₂ => makeProdCopies inf₂.act inf₂.outRes)).map (·.reg)) sp ≤
        spaceUsed ((s₂.inFlight.filter (fun inf₂ => !stillIn1 inf₂)).flatMap
          (fun inf₂ => inf₂.outRes.map (·.2) ++ inf₂.scratch)) sp := by
      rw [List.map_flatMap]
      apply spaceUsed_flatMap_le_sum
      intro inf₂ _
      rw [spaceUsed_makeProdCopies, spaceUsed_append]
      omega
    exact Nat.le_trans h1 h2
  have hle_inf :
      spaceUsed (s₁.inFlight.flatMap (fun inf₁ => inf₁.outRes.map (·.2) ++ inf₁.scratch)) sp ≤
      spaceUsed ((s₂.inFlight.filter stillIn1).flatMap
        (fun inf₂ => inf₂.outRes.map (·.2) ++ inf₂.scratch)) sp := by
    have hgen : ∀ (l₁ l₂ : List InFlight),
        (l₁.map (·.act)).Nodup →
        (∀ inf₁ ∈ l₁, ∃ inf₂ ∈ l₂,
          inf₂.act = inf₁.act ∧ inf₂.outRes = inf₁.outRes ∧ inf₂.scratch = inf₁.scratch) →
        spaceUsed (l₁.flatMap (fun inf => inf.outRes.map (·.2) ++ inf.scratch)) sp ≤
        spaceUsed (l₂.flatMap (fun inf => inf.outRes.map (·.2) ++ inf.scratch)) sp := by
      intro l₁
      induction l₁ with
      | nil => intro _ _ _; simp [spaceUsed]
      | cons a as ih =>
        intro l₂ hnd hsub
        simp only [List.map_cons, List.nodup_cons] at hnd
        rcases hsub a (by simp) with ⟨b, hb, hact, hout, hscr⟩
        rcases List.append_of_mem hb with ⟨pre, suf, rfl⟩
        have hsub' : ∀ x ∈ as, ∃ y ∈ pre ++ suf,
            y.act = x.act ∧ y.outRes = x.outRes ∧ y.scratch = x.scratch := by
          intro x hx
          rcases hsub x (by simp [hx]) with ⟨y, hy, hyact, hyout, hyscr⟩
          simp only [List.mem_append, List.mem_cons] at hy
          rcases hy with hp | rfl | hs
          · exact ⟨y, List.mem_append_left _ hp, hyact, hyout, hyscr⟩
          · exact absurd (List.mem_map.mpr ⟨x, hx, by omega⟩) hnd.1
          · exact ⟨y, List.mem_append_right _ hs, hyact, hyout, hyscr⟩
        have hih := ih (pre ++ suf) hnd.2 hsub'
        simp only [List.flatMap_cons, List.flatMap_append, spaceUsed_append] at hih ⊢
        rw [hout, hscr]
        omega
    apply hgen s₁.inFlight (s₂.inFlight.filter stillIn1) hwf₁.inFlight_nodup
    intro inf₁ hinf₁
    rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, hact, _, hout, hscr, _⟩
    refine ⟨inf₂, List.mem_filter.mpr ⟨hinf₂, ?_⟩, hact, hout, hscr⟩
    simp only [stillIn1, List.any_eq_true, beq_iff_eq]
    exact ⟨inf₁, hinf₁, hact.symm⟩
  have hpart₂ :
      spaceUsed ((s₂.inFlight.filter stillIn1).flatMap
        (fun inf₂ => inf₂.outRes.map (·.2) ++ inf₂.scratch)) sp +
      spaceUsed ((s₂.inFlight.filter (fun inf₂ => !stillIn1 inf₂)).flatMap
        (fun inf₂ => inf₂.outRes.map (·.2) ++ inf₂.scratch)) sp =
      spaceUsed (s₂.inFlight.flatMap (fun inf₂ => inf₂.outRes.map (·.2) ++ inf₂.scratch)) sp := by
    induction s₂.inFlight with
    | nil => simp [spaceUsed]
    | cons x xs ih =>
      simp only [List.filter_cons]
      cases stillIn1 x <;> simp [List.flatMap_cons, spaceUsed_append] <;> omega
  simp only [occupiedRegions, spaceUsed_append]
  omega

private theorem inFlightOnEngine_le_of_sim {h : Hardware} {v : Variant h} {s₁ s₂ : State}
    (hwf₁ : WFState v s₁) (hsim : SimState s₁ s₂) (e : Engine) :
    inFlightOnEngine v s₁ e ≤ inFlightOnEngine v s₂ e := by
  simp only [inFlightOnEngine]
  have hgen : ∀ (l₁ l₂ : List InFlight),
      (l₁.map (·.act)).Nodup →
      (∀ inf₁ ∈ l₁, ∃ inf₂ ∈ l₂, inf₂.act = inf₁.act) →
      l₁.length ≤ l₂.length := by
    intro l₁
    induction l₁ with
    | nil => intro _ _ _; simp
    | cons a as ih =>
      intro l₂ hnd hsub
      simp only [List.map_cons, List.nodup_cons] at hnd
      rcases hsub a (by simp) with ⟨b, hb, hact⟩
      rcases List.append_of_mem hb with ⟨pre, suf, rfl⟩
      have hsub' : ∀ x ∈ as, ∃ y ∈ pre ++ suf, y.act = x.act := by
        intro x hx
        rcases hsub x (by simp [hx]) with ⟨y, hy, hyact⟩
        simp only [List.mem_append, List.mem_cons] at hy
        rcases hy with hp | rfl | hs
        · exact ⟨y, List.mem_append_left _ hp, hyact⟩
        · exact absurd (List.mem_map.mpr ⟨x, hx, by omega⟩) hnd.1
        · exact ⟨y, List.mem_append_right _ hs, hyact⟩
      have hih := ih (pre ++ suf) hnd.2 hsub'
      simp only [List.length_cons, List.length_append] at hih ⊢
      omega
  have hnd_filt : ((s₁.inFlight.filter (fun inf =>
      if ha : inf.act < v.numActs then (v.acts ⟨inf.act, ha⟩).eng == e else false)).map (·.act)).Nodup :=
    nodup_map_filter_act s₁.inFlight _ hwf₁.inFlight_nodup
  apply hgen _ _ hnd_filt
  intro inf₁ hinf₁
  have ⟨hm₁, hf₁⟩ := List.mem_filter.mp hinf₁
  rcases hsim.inFlight_sub inf₁ hm₁ with ⟨inf₂, hm₂, hact, _, _, _, _⟩
  refine ⟨inf₂, List.mem_filter.mpr ⟨hm₂, ?_⟩, hact⟩
  rw [hact]; exact hf₁

private theorem makeProdCopies_cid (act : Nat) (outRes : List (Nat × Region)) (c : LiveCopy)
    (hc : c ∈ makeProdCopies act outRes) : ∃ i, c.cid = .prod act i := by
  simp only [makeProdCopies, List.mem_map] at hc
  rcases hc with ⟨⟨i, ⟨_, _⟩⟩, _, rfl⟩
  exact ⟨i, rfl⟩

private theorem makeProdCopies_nodup_cid (act : Nat) (outRes : List (Nat × Region)) :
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

private theorem flatMap_makeProdCopies_nodup_cid (l : List InFlight)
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

private theorem nodup_map_act_eq {l : List InFlight} (hnd : (l.map (·.act)).Nodup)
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

/-- One-step replay simulation on concrete H0: any command legal from `s₂` is legal from `s₁`
    and preserves `SimState`. -/
theorem h0_sim_step {h : Hardware} {v : Variant h} {s₁ s₂ s₂' : State} {c : Cmd}
    (hwf₁ : WFState v s₁) (hwf₂ : WFState v s₂)
    (hsim : SimState s₁ s₂)
    (hstep₂ : step h v s₂ c = some s₂') :
    ∃ s₁', step h v s₁ c = some s₁' ∧ SimState s₁' s₂' := by
  cases c with
  | launch actIdx inB outR scrR =>
    simp only [step] at hstep₂ ⊢
    split at hstep₂
    · rename_i ha
      simp only [ha, dite_true]
      split at hstep₂
      · rename_i hcond₂
        cases hstep₂
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, List.all_eq_true,
          decide_eq_true_eq, beq_iff_eq, List.contains_eq_mem] at hcond₂
        rcases hcond₂ with ⟨⟨⟨⟨⟨⟨⟨hnotDone₂, hnotInf₂⟩, hpreds₂⟩, hinp₂⟩, heng₂⟩, hout₂⟩, hscr₂⟩, hmem₂⟩
        have hnotDone₂' : actIdx ∉ s₂.done := decide_eq_false_iff_not.mp hnotDone₂
        have hnotDone₁ : actIdx ∉ s₁.done := by
          intro hm
          rcases hsim.done_upper actIdx hm with hd₂ | ⟨inf₂, hinf₂, heq⟩
          · exact hnotDone₂' hd₂
          · exact hnotInf₂ inf₂ hinf₂ heq
        have hnotInf₁ : ∀ inf₁ ∈ s₁.inFlight, inf₁.act ≠ actIdx := by
          intro inf₁ hinf₁ heq
          rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, hact, _, _, _, _⟩
          exact hnotInf₂ inf₂ hinf₂ (by omega)
        have hpreds₁ : ∀ p ∈ (v.acts ⟨actIdx, ha⟩).ctrlPreds, p ∈ s₁.done :=
          fun p hp => hsim.done_sub p (hpreds₂ p hp)
        have hinp₁ : bindingsValidBool s₁.liveCopies (v.acts ⟨actIdx, ha⟩).inputs inB = true := by
          simp only [bindingsValidBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
            List.any_eq_true] at hinp₂ ⊢
          refine ⟨hinp₂.1, fun x hx => ?_⟩
          rcases hinp₂.2 x hx with ⟨cp, hcp, hok⟩
          exact ⟨cp, hsim.live_sub cp hcp, hok⟩
        have heng₁ : inFlightOnEngine v s₁ (v.acts ⟨actIdx, ha⟩).eng < h.cap (v.acts ⟨actIdx, ha⟩).eng :=
          Nat.lt_of_le_of_lt (inFlightOnEngine_le_of_sim hwf₁ hsim _) heng₂
        have hmem₁ : memAllocValidBool h (occupiedRegions s₁) (outR ++ scrR) = true := by
          simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hmem₂ ⊢
          rcases hmem₂ with ⟨⟨hfit, hpair, hdisj₂⟩, hpaged₂⟩
          refine ⟨⟨hfit, hpair, ?_⟩, ?_⟩
          · intro nr hnr er her
            have her' := List.mem_filter.mp her
            have her₂ := occupied_sub_of_sim hsim er her'.1
            exact hdisj₂ nr hnr er (List.mem_filter.mpr ⟨her₂, her'.2⟩)
          · intro sp hsp
            have hp₂ := hpaged₂ sp hsp
            cases hmk : h.memKind sp with
            | contiguous _ => rfl
            | paged cap =>
              simp only [hmk, decide_eq_true_eq] at hp₂ ⊢
              rw [spaceUsed_append] at hp₂ ⊢
              have hle := spaceUsed_occupied_le hwf₁ hsim sp.val
              omega
        have hcond₁ :
            ((!(s₁.done.contains actIdx) && !s₁.inFlight.any (fun inf => inf.act == actIdx)) &&
              (v.acts ⟨actIdx, ha⟩).ctrlPreds.all (fun p => s₁.done.contains p) &&
              bindingsValidBool s₁.liveCopies (v.acts ⟨actIdx, ha⟩).inputs inB &&
              decide (inFlightOnEngine v s₁ (v.acts ⟨actIdx, ha⟩).eng < h.cap (v.acts ⟨actIdx, ha⟩).eng) &&
              outRegionsMatchBool (v.acts ⟨actIdx, ha⟩).outputs outR &&
              scratchRegionsMatchBool (v.acts ⟨actIdx, ha⟩).scratch scrR &&
              memAllocValidBool h (occupiedRegions s₁) (outR ++ scrR)) = true := by
          simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, List.all_eq_true,
            decide_eq_true_eq, beq_iff_eq, List.contains_eq_mem]
          exact ⟨⟨⟨⟨⟨⟨⟨decide_eq_false hnotDone₁, hnotInf₁⟩, hpreds₁⟩, hinp₁⟩, heng₁⟩, hout₂⟩, hscr₂⟩, hmem₁⟩
        simp only [hcond₁, ↓reduceIte]
        refine ⟨_, rfl, ?_⟩
        constructor
        · exact hsim.done_sub
        · intro a ha₁
          rcases hsim.done_upper a ha₁ with hd₂ | ⟨inf₂, hinf₂, heq⟩
          · exact Or.inl hd₂
          · exact Or.inr ⟨inf₂, List.mem_cons_of_mem _ hinf₂, heq⟩
        · exact hsim.live_sub
        · intro cp hcp
          rcases hsim.live_extra_only_early cp hcp with hc₂ | ⟨inf₂, hinf₂, hd, hpr⟩
          · exact Or.inl hc₂
          · exact Or.inr ⟨inf₂, List.mem_cons_of_mem _ hinf₂, hd, hpr⟩
        · exact hsim.live_nodup₁
        · exact hsim.no_prod_unless_done₁
        · exact hsim.no_prod_unless_done₂
        · intro inf₂ hinf₂
          simp only [List.mem_cons] at hinf₂
          rcases hinf₂ with rfl | hinf₂
          · exact Or.inl ⟨_, List.mem_cons_self, rfl, rfl, rfl, rfl, Nat.le_refl _⟩
          · rcases hsim.inFlight_rel inf₂ hinf₂ with ⟨inf₁, hinf₁, hrest⟩ | ⟨hd, hni, hpr⟩
            · exact Or.inl ⟨inf₁, List.mem_cons_of_mem _ hinf₁, hrest⟩
            · refine Or.inr ⟨hd, ?_, hpr⟩
              intro inf₁ hinf₁
              simp only [List.mem_cons] at hinf₁
              rcases hinf₁ with rfl | hinf₁
              · intro heq
                dsimp only at heq
                rw [heq] at hnotDone₁
                exact hnotDone₁ hd
              · exact hni inf₁ hinf₁
        · intro inf₁ hinf₁
          simp only [List.mem_cons] at hinf₁
          rcases hinf₁ with rfl | hinf₁
          · exact ⟨_, List.mem_cons_self, rfl, rfl, rfl, rfl, Nat.le_refl _⟩
          · rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, hrest⟩
            exact ⟨inf₂, List.mem_cons_of_mem _ hinf₂, hrest⟩
      · cases hstep₂
    · cases hstep₂
  | free cid =>
    simp only [step] at hstep₂ ⊢
    split at hstep₂
    · rename_i hcond₂
      cases hstep₂
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, List.any_eq_false,
        beq_iff_eq, List.contains_eq_mem, decide_eq_true_eq] at hcond₂
      rcases hcond₂ with ⟨⟨cp, hcp₂, rfl⟩, hnotPin₂⟩
      have hcp₁ : cp ∈ s₁.liveCopies := hsim.live_sub cp hcp₂
      have hnotPin₁ : ∀ inf₁ ∈ s₁.inFlight, ¬(cp.cid ∈ inf₁.pinned) := by
        intro inf₁ hinf₁ hpin
        rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, _, hpin_eq, _, _, _⟩
        rw [← hpin_eq] at hpin
        exact hnotPin₂ inf₂ hinf₂ hpin
      have hcond₁ : (s₁.liveCopies.any (fun c => c.cid == cp.cid) &&
          !s₁.inFlight.any (fun inf => inf.pinned.contains cp.cid)) = true := by
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, List.any_eq_false,
          beq_iff_eq, List.contains_eq_mem, decide_eq_true_eq]
        exact ⟨⟨cp, hcp₁, rfl⟩, hnotPin₁⟩
      simp only [hcond₁, ↓reduceIte]
      refine ⟨_, rfl, ?_⟩
      constructor
      · exact hsim.done_sub
      · exact hsim.done_upper
      · intro c hc
        have ⟨hc₂, hne⟩ := List.mem_filter.mp hc
        exact List.mem_filter.mpr ⟨hsim.live_sub c hc₂, hne⟩
      · intro c hc
        have ⟨hc₁, hne⟩ := List.mem_filter.mp hc
        rcases hsim.live_extra_only_early c hc₁ with hc₂ | hex
        · exact Or.inl (List.mem_filter.mpr ⟨hc₂, hne⟩)
        · exact Or.inr hex
      · exact nodup_map_filter_copy _ _ hsim.live_nodup₁
      · intro c hc a i hcid
        exact hsim.no_prod_unless_done₁ c (List.mem_filter.mp hc).1 a i hcid
      · intro c hc a i hcid
        exact hsim.no_prod_unless_done₂ c (List.mem_filter.mp hc).1 a i hcid
      · intro inf₂ hinf₂
        rcases hsim.inFlight_rel inf₂ hinf₂ with hleft | ⟨hd, hni, hpr⟩
        · exact Or.inl hleft
        · refine Or.inr ⟨hd, hni, fun c hc => List.mem_filter.mpr ⟨hpr c hc, ?_⟩⟩
          simp only [bne_iff_ne, ne_eq]
          intro heq
          rcases makeProdCopies_cid inf₂.act inf₂.outRes c hc with ⟨i, hcid⟩
          have hd₂ := hsim.no_prod_unless_done₂ cp hcp₂ inf₂.act i (heq.symm.trans hcid)
          exact hwf₂.done_disjoint_inFlight inf₂ hinf₂ hd₂
      · exact hsim.inFlight_sub
    · cases hstep₂
  | tick1 =>
    simp only [step] at hstep₂ ⊢
    cases hstep₂
    refine ⟨_, rfl, ?_⟩
    let fin₁ := (s₁.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
    let run₁ := (s₁.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
    let fin₂ := (s₂.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
    let run₂ := (s₂.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
    have hfin₁_nd : (fin₁.map (·.act)).Nodup := by
      have hmap : fin₁.map (·.act) = (s₁.inFlight.filter (fun inf => inf.rem - 1 == 0)).map (·.act) := by
        simp only [fin₁]
        induction s₁.inFlight with
        | nil => simp
        | cons x xs ih =>
          simp only [List.map_cons, List.filter_cons]
          cases (x.rem - 1 == 0) <;> simp [ih]
      rw [hmap]
      exact nodup_map_filter_act s₁.inFlight _ hwf₁.inFlight_nodup
    constructor
    · -- done_sub
      intro a ha
      simp only [List.mem_append, List.mem_map, List.mem_filter] at ha ⊢
      rcases ha with ⟨inf₂', ⟨⟨inf₂, hinf₂, rfl⟩, hrem₂⟩, rfl⟩ | hd₂
      · simp only [beq_iff_eq] at hrem₂
        have hpos₂ := hwf₂.inFlight_pos inf₂ hinf₂
        rcases hsim.inFlight_rel inf₂ hinf₂ with ⟨inf₁, hinf₁, hact, _, _, _, hle⟩ | ⟨hd₁, _, _⟩
        · have hpos₁ := hwf₁.inFlight_pos inf₁ hinf₁
          left
          exact ⟨{ inf₁ with rem := inf₁.rem - 1 },
            ⟨⟨inf₁, hinf₁, rfl⟩, by simp; omega⟩, hact⟩
        · exact Or.inr hd₁
      · exact Or.inr (hsim.done_sub a hd₂)
    · -- done_upper
      intro a ha
      simp only [List.mem_append, List.mem_map, List.mem_filter] at ha ⊢
      rcases ha with ⟨inf₁', ⟨⟨inf₁, hinf₁, rfl⟩, _⟩, rfl⟩ | hd₁
      · rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, hact, _, _, _, _⟩
        by_cases hrem : inf₂.rem - 1 = 0
        · left; left
          exact ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩, hact⟩
        · right
          exact ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩, hact⟩
      · rcases hsim.done_upper a hd₁ with hd₂ | ⟨inf₂, hinf₂, hact⟩
        · exact Or.inl (Or.inr hd₂)
        · by_cases hrem : inf₂.rem - 1 = 0
          · left; left
            exact ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩, hact⟩
          · right
            exact ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩, hact⟩
    · -- live_sub
      intro c hc
      simp only [List.mem_append, List.mem_flatMap, List.mem_filter, List.mem_map] at hc ⊢
      rcases hc with ⟨inf₂', ⟨⟨inf₂, hinf₂, rfl⟩, hrem₂⟩, hcprod⟩ | hc₂
      · simp only [beq_iff_eq] at hrem₂
        have hpos₂ := hwf₂.inFlight_pos inf₂ hinf₂
        rcases hsim.inFlight_rel inf₂ hinf₂ with ⟨inf₁, hinf₁, hact, _, hout, _, hle⟩ | ⟨_, _, hpr⟩
        · have hpos₁ := hwf₁.inFlight_pos inf₁ hinf₁
          left
          refine ⟨{ inf₁ with rem := inf₁.rem - 1 }, ⟨⟨inf₁, hinf₁, rfl⟩, by simp; omega⟩, ?_⟩
          simpa [hact, hout] using hcprod
        · exact Or.inr (hpr c hcprod)
      · exact Or.inr (hsim.live_sub c hc₂)
    · -- live_extra_only_early
      intro c hc
      simp only [List.mem_append, List.mem_flatMap, List.mem_filter, List.mem_map] at hc ⊢
      rcases hc with ⟨inf₁', ⟨⟨inf₁, hinf₁, rfl⟩, hrem₁⟩, hcprod⟩ | hc₁
      · rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, hact, _, hout, _, _⟩
        by_cases hrem : inf₂.rem - 1 = 0
        · left; left
          refine ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩, ?_⟩
          simpa [hact, hout] using hcprod
        · right
          refine ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩, ?_, ?_⟩
          · left
            exact ⟨{ inf₁ with rem := inf₁.rem - 1 }, ⟨⟨inf₁, hinf₁, rfl⟩, hrem₁⟩, hact.symm⟩
          · simpa [hact, hout] using hcprod
      · rcases hsim.live_extra_only_early c hc₁ with hc₂ | ⟨inf₂, hinf₂, hd₁, hcprod⟩
        · exact Or.inl (Or.inr hc₂)
        · by_cases hrem : inf₂.rem - 1 = 0
          · left; left
            exact ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩, hcprod⟩
          · right
            exact ⟨{ inf₂ with rem := inf₂.rem - 1 }, ⟨⟨inf₂, hinf₂, rfl⟩, by simp [hrem]⟩,
              Or.inr hd₁, hcprod⟩
    · -- live_nodup₁
      rw [List.map_append, List.nodup_append]
      refine ⟨flatMap_makeProdCopies_nodup_cid fin₁ hfin₁_nd, hsim.live_nodup₁, ?_⟩
      intro id1 h1 id2 h2 heq
      subst heq
      rcases List.mem_map.mp h1 with ⟨c1, hc1, rfl⟩
      rcases List.mem_map.mp h2 with ⟨c2, hc2, hcid⟩
      rcases List.mem_flatMap.mp hc1 with ⟨inf₁', hinf₁', hc1p⟩
      rcases makeProdCopies_cid inf₁'.act inf₁'.outRes c1 hc1p with ⟨i, h1cid⟩
      have hd₁ := hsim.no_prod_unless_done₁ c2 hc2 inf₁'.act i (hcid.trans h1cid)
      simp only [List.mem_filter, List.mem_map] at hinf₁'
      rcases hinf₁' with ⟨⟨orig, horig, rfl⟩, _⟩
      exact hwf₁.done_disjoint_inFlight orig horig hd₁
    · -- no_prod_unless_done₁
      intro c hc a i hcid
      simp only [List.mem_append, List.mem_flatMap, List.mem_map] at hc ⊢
      rcases hc with ⟨inf₁', hinf₁', hcp⟩ | hc₁
      · rcases makeProdCopies_cid inf₁'.act inf₁'.outRes c hcp with ⟨j, hj⟩
        rw [hj] at hcid
        injection hcid with hact _
        subst hact
        exact Or.inl ⟨inf₁', hinf₁', rfl⟩
      · exact Or.inr (hsim.no_prod_unless_done₁ c hc₁ a i hcid)
    · -- no_prod_unless_done₂
      intro c hc a i hcid
      simp only [List.mem_append, List.mem_flatMap, List.mem_map] at hc ⊢
      rcases hc with ⟨inf₂', hinf₂', hcp⟩ | hc₂
      · rcases makeProdCopies_cid inf₂'.act inf₂'.outRes c hcp with ⟨j, hj⟩
        rw [hj] at hcid
        injection hcid with hact _
        subst hact
        exact Or.inl ⟨inf₂', hinf₂', rfl⟩
      · exact Or.inr (hsim.no_prod_unless_done₂ c hc₂ a i hcid)
    · -- inFlight_rel
      intro inf₂' hinf₂'
      simp only [List.mem_filter, List.mem_map] at hinf₂'
      rcases hinf₂' with ⟨⟨inf₂, hinf₂, rfl⟩, hrem₂⟩
      rcases hsim.inFlight_rel inf₂ hinf₂ with ⟨inf₁, hinf₁, hact, hpin, hout, hscr, hle⟩ | ⟨hd₁, hni, hpr⟩
      · by_cases hrem₁ : inf₁.rem - 1 = 0
        · right
          refine ⟨?_, ?_, ?_⟩
          · exact List.mem_append_left _ (List.mem_map.mpr
              ⟨{ inf₁ with rem := inf₁.rem - 1 },
                List.mem_filter.mpr ⟨List.mem_map.mpr ⟨inf₁, hinf₁, rfl⟩, by simp [hrem₁]⟩, hact⟩)
          · intro inf₁' hinf₁'
            simp only [List.mem_filter, List.mem_map] at hinf₁'
            rcases hinf₁' with ⟨⟨orig, horig, rfl⟩, horig_ne⟩
            intro heq
            have hsame : orig = inf₁ :=
              nodup_map_act_eq hwf₁.inFlight_nodup horig hinf₁ (heq.trans hact.symm)
            subst hsame
            simp [hrem₁] at horig_ne
          · intro c hc
            apply List.mem_append_left
            refine List.mem_flatMap.mpr ⟨{ inf₁ with rem := inf₁.rem - 1 },
              List.mem_filter.mpr ⟨List.mem_map.mpr ⟨inf₁, hinf₁, rfl⟩, by simp [hrem₁]⟩, ?_⟩
            simpa [hact, hout] using hc
        · left
          refine ⟨{ inf₁ with rem := inf₁.rem - 1 }, ?_, hact, hpin, hout, hscr, by dsimp only; omega⟩
          exact List.mem_filter.mpr ⟨List.mem_map.mpr ⟨inf₁, hinf₁, rfl⟩, by simp [hrem₁]⟩
      · right
        refine ⟨List.mem_append_right _ hd₁, ?_, fun c hc => List.mem_append_right _ (hpr c hc)⟩
        intro inf₁' hinf₁'
        simp only [List.mem_filter, List.mem_map] at hinf₁'
        rcases hinf₁' with ⟨⟨orig, horig, rfl⟩, _⟩
        exact hni orig horig
    · -- inFlight_sub
      intro inf₁' hinf₁'
      simp only [List.mem_filter, List.mem_map] at hinf₁'
      rcases hinf₁' with ⟨⟨inf₁, hinf₁, rfl⟩, hrem₁⟩
      simp only [bne_iff_ne, ne_eq] at hrem₁
      rcases hsim.inFlight_sub inf₁ hinf₁ with ⟨inf₂, hinf₂, hact, hpin, hout, hscr, hle⟩
      refine ⟨{ inf₂ with rem := inf₂.rem - 1 }, ?_, hact, hpin, hout, hscr, by dsimp only; omega⟩
      exact List.mem_filter.mpr ⟨List.mem_map.mpr ⟨inf₂, hinf₂, rfl⟩, by simp; omega⟩

/-- Positive H0 monotone replay dominance theorem (Astra §3.1):
    If `s₁` simulates `s₂` (`SimState s₁ s₂`) and `s₁.clock ≤ s₂.clock`, then EVERY completing suffix
    of `s₂` is a valid completing suffix of `s₁` with no larger total completion time. -/
theorem h0_earlier_completion_dominance {h : Hardware} {v : Variant h}
    {s₁ s₂ : State} (hwf₁ : WFState v s₁) (hwf₂ : WFState v s₂)
    (hsim : SimState s₁ s₂) (hclk : s₁.clock ≤ s₂.clock) :
    ∀ suf : List Cmd,
      CompletesFrom h v s₂ suf →
      ∃ s₁' s₂',
        exec h v s₁ suf = some s₁' ∧ exec h v s₂ suf = some s₂' ∧
        IsGoal v s₁' ∧ s₁'.clock ≤ s₂'.clock := by
  intro suf ⟨s₂', hex₂, hgoal₂⟩
  have hrun : ∀ (cmds : List Cmd) (a₁ a₂ a₂' : State),
      WFState v a₁ → WFState v a₂ → SimState a₁ a₂ →
      exec h v a₂ cmds = some a₂' →
      ∃ a₁', exec h v a₁ cmds = some a₁' ∧ SimState a₁' a₂' := by
    intro cmds
    induction cmds with
    | nil =>
      intro a₁ a₂ a₂' _ _ hs hex
      simp [exec] at hex
      subst hex
      exact ⟨a₁, rfl, hs⟩
    | cons c cs ih =>
      intro a₁ a₂ a₂' w1 w2 hs hex
      simp only [exec] at hex
      cases hst₂ : step h v a₂ c with
      | none => simp [hst₂] at hex
      | some b₂ =>
        simp only [hst₂] at hex
        rcases h0_sim_step w1 w2 hs hst₂ with ⟨b₁, hst₁, hs'⟩
        rcases ih b₁ b₂ a₂' (step_wf w1 hst₁) (step_wf w2 hst₂) hs' hex with ⟨a₁', hex₁, hs''⟩
        exact ⟨a₁', by simp [exec, hst₁, hex₁], hs''⟩
  rcases hrun suf s₁ s₂ s₂' hwf₁ hwf₂ hsim hex₂ with ⟨s₁', hex₁, hsim'⟩
  have hgoal₁ : IsGoal v s₁' := by
    simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff,
      List.any_eq_true, List.contains_eq_mem, decide_eq_true_eq] at hgoal₂ ⊢
    rcases hgoal₂ with ⟨⟨hd₂, hinf₂⟩, hout₂⟩
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · intro a ha
      exact hsim'.done_sub a (hd₂ a ha)
    · cases hinf₁ : s₁'.inFlight with
      | nil => rfl
      | cons x xs =>
        rcases hsim'.inFlight_sub x (by simp [hinf₁]) with ⟨y, hy, _⟩
        rw [hinf₂] at hy
        cases hy
    · intro p hp
      rcases hout₂ p hp with ⟨cp, hcp, hok⟩
      exact ⟨cp, hsim'.live_sub cp hcp, hok⟩
  have hc₁ := exec_clock h v s₁ s₁' suf hex₁
  have hc₂ := exec_clock h v s₂ s₂' suf hex₂
  exact ⟨s₁', s₂', hex₁, hex₂, hgoal₁, by omega⟩

end H0MonotoneReplaySimulation

/-! ### 4. ExecModel counterexamples (control predecessor, fragmentation, graph cut, size lower bounds) -/

section CtrlPredCounterexample

/-- Variant with two actions: `a = 0` has NO outputs; `b = 1` has `ctrlPreds = [0]`. -/
def ctrlVar : Variant (H0 4 4) where
  numActs := 2
  acts := fun
    | ⟨0, _⟩ => { eng := .vec, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [], inputs := [], outputs := [], scratch := [] }
    | ⟨1, _⟩ => { eng := .vec, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [0], inputs := [], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

/-- Counterexample (Astra §1): erasing `done` (keeping `liveCopies`, `inFlight`, `clock`)
    fails to distinguish completing a zero-output control predecessor from idling. -/
theorem counterexample_ctrl_pred :
    let h := H0 4 4
    let p₁ : List Cmd := [.launch 0 [] [] [], .tick1]
    let p₂ : List Cmd := [.tick1]
    let suf : List Cmd := [.launch 1 [] [] []]
    ∃ s₁ s₂ : State,
      exec h ctrlVar (initState ctrlVar) p₁ = some s₁ ∧
      exec h ctrlVar (initState ctrlVar) p₂ = some s₂ ∧
      s₁.clock = s₂.clock ∧
      s₁.liveCopies = s₂.liveCopies ∧
      s₁.inFlight = s₂.inFlight ∧
      (observe h ctrlVar s₁ suf).legal = true ∧
      (observe h ctrlVar s₂ suf).legal = false := by
  refine ⟨{ clock := 1, done := [0], liveCopies := [], inFlight := [] },
          { clock := 1, done := [],  liveCopies := [], inFlight := [] },
          by decide, by decide, rfl, rfl, rfl, by decide, by decide⟩

end CtrlPredCounterexample

section FragmentationCounterexample

/-- Variant on `H0 4 0` with one action needing an output of size 2 in contiguous space 0. -/
def fragVar : Variant (H0 4 0) where
  numActs := 1
  acts := fun
    | ⟨0, _⟩ => { eng := .vec, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [], inputs := [], outputs := [(10, 0, 2)], scratch := [] }
  initCopies := []
  requiredOutputs := []

/-- Counterexample (contiguous fragmentation): erasing interval geometry to scalar used/free bytes
    conflates `[1, 3)` and `[0, 2)` inside contiguous memory of size 4, yet only `[0, 2)` allows
    launching an action reserving a contiguous block of size 2. -/
theorem counterexample_fragmentation :
    let h := H0 4 0
    let s₁ : State := { clock := 0, done := [], liveCopies := [{ cid := .init 0, val := 0, reg := { space := 0, base := 1, len := 2 } }], inFlight := [] }
    let s₂ : State := { clock := 0, done := [], liveCopies := [{ cid := .init 0, val := 0, reg := { space := 0, base := 0, len := 2 } }], inFlight := [] }
    spaceUsed (occupiedRegions s₁) 0 = spaceUsed (occupiedRegions s₂) 0 ∧
    (∃ b, (step h fragVar s₂ (.launch 0 [] [{ space := 0, base := b, len := 2 }] [])).isSome = true) ∧
    (∀ b, (step h fragVar s₁ (.launch 0 [] [{ space := 0, base := b, len := 2 }] [])).isSome = false) := by
  refine ⟨by decide, ⟨2, by decide⟩, ?_⟩
  intro b
  have hcases : b = 0 ∨ b = 1 ∨ b = 2 ∨ b ≥ 3 := by omega
  rcases hcases with rfl | rfl | rfl | hge
  · decide
  · decide
  · decide
  · have hfit : Region.fitsBool (H0 4 0) { space := 0, base := b, len := 2 } = false := by
      simp only [Region.fitsBool, H0]
      exact decide_eq_false (by omega)
    have hmem : memAllocValidBool (H0 4 0)
        (occupiedRegions { clock := 0, done := [], liveCopies := [{ cid := .init 0, val := 0, reg := { space := 0, base := 1, len := 2 } }], inFlight := [] })
        ([{ space := 0, base := b, len := 2 }] ++ []) = false := by
      simp [memAllocValidBool, hfit]
    have hstep : step (H0 4 0) fragVar
        { clock := 0, done := [], liveCopies := [{ cid := .init 0, val := 0, reg := { space := 0, base := 1, len := 2 } }], inFlight := [] }
        (.launch 0 [] [{ space := 0, base := b, len := 2 }] []) = none := by
      simp only [step, fragVar]
      rw [hmem]
      simp
    simp [hstep]

end FragmentationCounterexample

section GraphCutCounterexamples

/-- Counterexample A1: across a multi-engine graph cut, scalar prefix makespan cannot dominate.
    Prefix 1 frees `(mat@10, vec@2, x@2)` (makespan 10); Prefix 2 frees `(mat@8, vec@9, x@9)` (makespan 9).
    Both x-independent and x-dependent second suffixes still exhibit a strict winner reversal. -/
theorem counterexample_graph_cut_makespan :
    let mk1 := max 10 2
    let mk2 := max 8 9
    -- Suffix 1: vec task of duration 10 reading x
    let total_vec_1 := max 10 (max 2 2 + 10)
    let total_vec_2 := max 8 (max 9 9 + 10)
    -- Suffix 2a: mat task of duration 10 independent of x
    let total_mat_indep_1 := max (10 + 10) 2
    let total_mat_indep_2 := max (8 + 10) 9
    -- Suffix 2b: mat task of duration 10 reading x
    let total_mat_dep_1 := max (max 10 2 + 10) 2
    let total_mat_dep_2 := max (max 8 9 + 10) 9
    mk2 < mk1 ∧
    total_vec_1 < total_vec_2 ∧
    total_mat_indep_2 < total_mat_indep_1 ∧
    total_mat_dep_2 < total_mat_dep_1 := by
  decide

/-- Graph-cut backfill semantics (separate from chronological `List Cmd`! Astra §3.3):
    A partial schedule on 1 engine is a set of occupied unit ticks `occ : Nat → Bool`.
    For `k` pairs of unit slots `{2i, 2i+1}` plus a final anchoring job at tick `2k`:
    each bit-vector `bits : Fin k → Bool` yields a valid prefix with identical final finish time `2k + 1`.
    A backfill probe at tick `t` is co-schedulable iff `occ t = false`. -/
def backfillPrefixOcc (k : Nat) (bits : Fin k → Bool) (t : Nat) : Bool :=
  if h : t < 2 * k then
    let i : Fin k := ⟨t / 2, by omega⟩
    let isSecond := (t % 2 == 1)
    bits i == isSecond
  else
    t == 2 * k

def backfillProbeLegal (occ : Nat → Bool) (probeTick : Nat) : Bool :=
  !(occ probeTick)

/-- Counterexample A2 (Astra §2): for every `k`, all `2^k` prefixes share the exact same
    last-finish time `2k + 1` (due to the anchoring job at `2k`), yet every distinct pair
    is distinguished by a single-tick backfill probe `2 * i`. -/
theorem counterexample_graph_cut_backfill (k : Nat) :
    (∀ bits : Fin k → Bool,
      backfillPrefixOcc k bits (2 * k) = true ∧
      ∀ t > 2 * k, backfillPrefixOcc k bits t = false) ∧
    (∀ b₁ b₂ : Fin k → Bool, b₁ ≠ b₂ →
      ∃ probeTick : Nat,
        backfillProbeLegal (backfillPrefixOcc k b₁) probeTick ≠
        backfillProbeLegal (backfillPrefixOcc k b₂) probeTick) := by
  constructor
  · intro bits
    constructor
    · simp [backfillPrefixOcc]
    · intro t ht
      have hnot : ¬(t < 2 * k) := by omega
      have hne : (t == 2 * k) = false := beq_false_of_ne (by omega)
      simp [backfillPrefixOcc, hnot, hne]
  · intro b₁ b₂ hne
    have hex : ∃ i : Fin k, b₁ i ≠ b₂ i :=
      Classical.byContradiction fun hall => hne <| funext fun i =>
        Classical.byContradiction fun hdiff => hall ⟨i, hdiff⟩
    rcases hex with ⟨i, hi⟩
    refine ⟨2 * i.val, ?_⟩
    have hlt : 2 * i.val < 2 * k := by omega
    have hdiv : (2 * i.val) / 2 = i.val := by omega
    have hmod : (2 * i.val) % 2 = 0 := by omega
    simp only [backfillProbeLegal, backfillPrefixOcc, hlt, ↓reduceDIte, hmod]
    have hfin : (⟨(2 * i.val) / 2, by omega⟩ : Fin k) = i := Fin.ext hdiv
    rw [hfin]
    cases hb1 : b₁ i <;> cases hb2 : b₂ i <;> simp_all

end GraphCutCounterexamples

section TimeFrontierSizeLowerBound

/-- Variant with `k` independent labeled unit actions (all on `vec`, no outputs, no preds). -/
def indepVar (k : Nat) : Variant (H0 0 0) where
  numActs := k
  acts := fun _ => {
    eng := .vec
    dur := 1
    dur_pos := Nat.zero_lt_one
    ctrlPreds := []
    inputs := []
    outputs := []
    scratch := []
  }
  initCopies := []
  requiredOutputs := []

/-- Build a prefix of length exactly `k` ticks that executes every action `i < m` with `mask i = true`
    (one tick per executed action, idling for the remaining ticks up to `m`). -/
def subsetPrefixAux (k : Nat) (mask : Fin k → Bool) : (m : Nat) → m ≤ k → List Cmd
  | 0, _ => []
  | m + 1, hm =>
    let prev := subsetPrefixAux k mask m (by omega)
    if mask ⟨m, hm⟩ then
      prev ++ [.launch m [] [] [], .tick1]
    else
      prev ++ [.tick1]

def subsetPrefix (k : Nat) (mask : Fin k → Bool) : List Cmd :=
  subsetPrefixAux k mask k (Nat.le_refl k)

private theorem exec_subsetPrefixAux (k : Nat) (mask : Fin k → Bool) (m : Nat) (hm : m ≤ k) :
    ∃ s : State,
      exec (H0 0 0) (indepVar k) (initState (indepVar k)) (subsetPrefixAux k mask m hm) = some s ∧
      s.clock = m ∧
      s.inFlight = [] ∧
      s.liveCopies = [] ∧
      (∀ i (hi : i < k), i ∈ s.done ↔ (i < m ∧ mask ⟨i, hi⟩ = true)) := by
  induction m with
  | zero =>
    refine ⟨initState (indepVar k), rfl, rfl, rfl, rfl, ?_⟩
    intro i hi
    simp [initState]
  | succ m ih =>
    rcases ih (by omega) with ⟨s, hex, hclk, hinf, hlive, hdone⟩
    simp only [subsetPrefixAux]
    split
    · rename_i hmask
      rw [exec_append, hex]
      have hnot_done : m ∉ s.done := by
        intro hmem
        have := (hdone m hm).mp hmem
        omega
      have hmlt : m < k := hm
      have hlaunch : step (H0 0 0) (indepVar k) s (.launch m [] [] []) =
          some { s with inFlight := [{ act := m, rem := 1, pinned := [], outRes := [], scratch := [] }] } := by
        simp only [step, indepVar, H0, hinf, hlive, inFlightOnEngine, occupiedRegions,
          bindingsValidBool, outRegionsMatchBool, scratchRegionsMatchBool, memAllocValidBool,
          hmlt, dite_true, List.contains_eq_mem, decide_eq_false hnot_done]
        simp [pairwiseDisjointBool, spaceUsed]
      have htick : step (H0 0 0) (indepVar k)
          { s with inFlight := [{ act := m, rem := 1, pinned := [], outRes := [], scratch := [] }] } .tick1 =
          some { clock := s.clock + 1, done := m :: s.done, liveCopies := [], inFlight := [] } := by
        simp [step, hlive, makeProdCopies]
      refine ⟨{ clock := s.clock + 1, done := m :: s.done, liveCopies := [], inFlight := [] }, ?_,
        by dsimp only; omega, rfl, rfl, ?_⟩
      · simp [exec, hlaunch, htick]
      · intro i hi
        simp only [List.mem_cons, hdone i hi]
        constructor
        · rintro (rfl | ⟨hlt, hmi⟩)
          · exact ⟨by omega, hmask⟩
          · exact ⟨by omega, hmi⟩
        · rintro ⟨hlt, hmi⟩
          by_cases heq : i = m
          · exact Or.inl heq
          · exact Or.inr ⟨by omega, hmi⟩
    · rename_i hmask
      rw [exec_append, hex]
      have htick : step (H0 0 0) (indepVar k) s .tick1 =
          some { clock := s.clock + 1, done := s.done, liveCopies := [], inFlight := [] } := by
        simp [step, hinf, hlive]
      refine ⟨{ clock := s.clock + 1, done := s.done, liveCopies := [], inFlight := [] }, ?_,
        by dsimp only; omega, rfl, rfl, ?_⟩
      · simp [exec, htick]
      · intro i hi
        rw [hdone i hi]
        constructor
        · rintro ⟨hlt, hmi⟩; exact ⟨by omega, hmi⟩
        · rintro ⟨hlt, hmi⟩
          by_cases heq : i = m
          · subst heq; exact absurd hmi hmask
          · exact ⟨by omega, hmi⟩

/-- Time-frontier distinguishability lower bound (Astra §2):
    For any `k`, `indepVar k` has `2^k` reachable states at common clock `k` (one per subset `mask`),
    every distinct pair of which is distinguished by a single-command `List Cmd` suffix `[.launch i [] [] []]`. -/
theorem counterexample_time_frontier_size (k : Nat) :
    ∀ m₁ m₂ : Fin k → Bool, m₁ ≠ m₂ →
      ∃ s₁ s₂ : State, ∃ suf : List Cmd,
        exec (H0 0 0) (indepVar k) (initState (indepVar k)) (subsetPrefix k m₁) = some s₁ ∧
        exec (H0 0 0) (indepVar k) (initState (indepVar k)) (subsetPrefix k m₂) = some s₂ ∧
        s₁.clock = k ∧ s₂.clock = k ∧
        observe (H0 0 0) (indepVar k) s₁ suf ≠ observe (H0 0 0) (indepVar k) s₂ suf := by
  intro m₁ m₂ hne
  rcases exec_subsetPrefixAux k m₁ k (Nat.le_refl k) with ⟨s₁, hex₁, hclk₁, hinf₁, hlive₁, hdone₁⟩
  rcases exec_subsetPrefixAux k m₂ k (Nat.le_refl k) with ⟨s₂, hex₂, hclk₂, hinf₂, hlive₂, hdone₂⟩
  have hex : ∃ i : Fin k, m₁ i ≠ m₂ i :=
    Classical.byContradiction fun hall => hne <| funext fun i =>
      Classical.byContradiction fun hdiff => hall ⟨i, hdiff⟩
  rcases hex with ⟨⟨i, hi⟩, hdiff⟩
  refine ⟨s₁, s₂, [.launch i [] [] []], hex₁, hex₂, hclk₁, hclk₂, ?_⟩
  have hobs_iff : ∀ (s : State), s.inFlight = [] → s.liveCopies = [] →
      (observe (H0 0 0) (indepVar k) s [.launch i [] [] []]).legal = decide (i ∉ s.done) := by
    intro s hinf hlive
    by_cases hmem : i ∈ s.done
    · have hst : step (H0 0 0) (indepVar k) s (.launch i [] [] []) = none := by
        simp [step, indepVar, hi, List.contains_eq_mem, hmem]
      simp [observe, exec, hst, hmem]
    · have hst : step (H0 0 0) (indepVar k) s (.launch i [] [] []) =
          some { s with inFlight := [{ act := i, rem := 1, pinned := [], outRes := [], scratch := [] }] } := by
        simp only [step, indepVar, H0, hinf, hlive, inFlightOnEngine, occupiedRegions,
          bindingsValidBool, outRegionsMatchBool, scratchRegionsMatchBool, memAllocValidBool,
          hi, dite_true, List.contains_eq_mem, decide_eq_false hmem]
        simp [pairwiseDisjointBool, spaceUsed]
      simp [observe, exec, hst, hmem]
  intro heq
  have hleg := congrArg Obs.legal heq
  rw [hobs_iff s₁ hinf₁ hlive₁, hobs_iff s₂ hinf₂ hlive₂] at hleg
  have hd₁ : i ∈ s₁.done ↔ m₁ ⟨i, hi⟩ = true := by
    simpa [hi] using hdone₁ i hi
  have hd₂ : i ∈ s₂.done ↔ m₂ ⟨i, hi⟩ = true := by
    simpa [hi] using hdone₂ i hi
  cases hm1 : m₁ ⟨i, hi⟩ <;> cases hm2 : m₂ ⟨i, hi⟩
  · exact hdiff (hm1.trans hm2.symm)
  · have h1 : i ∉ s₁.done := by rw [hd₁, hm1]; decide
    have h2 : i ∈ s₂.done := hd₂.mpr hm2
    simp [h1, h2] at hleg
  · have h1 : i ∈ s₁.done := hd₁.mpr hm1
    have h2 : i ∉ s₂.done := by rw [hd₂, hm2]; decide
    simp [h1, h2] at hleg
  · exact hdiff (hm1.trans hm2.symm)

end TimeFrontierSizeLowerBound

/-! ### 5. Performance boundary theorems in `ExecModel` (Astra §3.4) -/

section BoundaryReversal

/-- Repeat `tick1` `m` times. -/
def ticks (m : Nat) : List Cmd := List.replicate m Cmd.tick1

theorem deltaTime_ticks (m : Nat) : deltaTime (ticks m) = m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [ticks, List.replicate_succ, deltaTime] at ih ⊢
    omega

/-- Local serial variant for `n` tiles: each tile runs `P_i` (mat, dur 3) then `C_i` (mat, dur 3),
    bound to the same serial engine `mat` with direct handoff (zero DMA). -/
def localVariant (n : Nat) : Variant (H0 0 (4 * n)) where
  numActs := 2 * n
  acts := fun ⟨idx, _⟩ =>
    if idx % 2 == 0 then
      { eng := .mat, dur := 3, dur_pos := by decide, ctrlPreds := [], inputs := [], outputs := [], scratch := [] }
    else
      { eng := .mat, dur := 3, dur_pos := by decide, ctrlPreds := [idx - 1], inputs := [], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

/-- Local serial trace for `m` tiles (total makespan `6 * m`). -/
def localTrace : Nat → List Cmd
  | 0 => []
  | m + 1 => localTrace m ++ [.launch (2 * m) [] [] []] ++ ticks 3 ++ [.launch (2 * m + 1) [] [] []] ++ ticks 3

theorem deltaTime_localTrace (n : Nat) : deltaTime (localTrace n) = 6 * n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [localTrace, deltaTime_append, deltaTime_ticks, deltaTime]
    omega

private theorem exec_ticks_single {h : Hardware} {v : Variant h} (s : State) (act : Nat) (d : Nat)
    (hd : 0 < d) (hinf : s.inFlight = [{ act := act, rem := d, pinned := [], outRes := [], scratch := [] }]) :
    exec h v s (ticks d) = some { clock := s.clock + d, done := act :: s.done, liveCopies := s.liveCopies, inFlight := [] } := by
  induction d generalizing s with
  | zero => cases hd
  | succ d ih =>
    cases d with
    | zero =>
      simp [ticks, exec, step, hinf, makeProdCopies]
    | succ d' =>
      have hrep : ticks (d' + 2) = Cmd.tick1 :: ticks (d' + 1) := rfl
      rw [hrep]
      simp only [exec]
      have h1 : step h v s .tick1 =
          some { clock := s.clock + 1, done := s.done, liveCopies := s.liveCopies,
                 inFlight := [{ act := act, rem := d' + 1, pinned := [], outRes := [], scratch := [] }] } := by
        simp [step, hinf]
      rw [h1]
      dsimp only
      have h2 := ih
        { clock := s.clock + 1, done := s.done, liveCopies := s.liveCopies,
          inFlight := [{ act := act, rem := d' + 1, pinned := [], outRes := [], scratch := [] }] }
        (Nat.zero_lt_succ d') rfl
      rw [h2]
      dsimp only
      congr 2
      omega

private theorem exec_localTrace_aux (n m : Nat) (hm : m ≤ n) :
    ∃ s : State,
      exec (H0 0 (4 * n)) (localVariant n) (initState (localVariant n)) (localTrace m) = some s ∧
      s.clock = 6 * m ∧
      s.inFlight = [] ∧
      s.liveCopies = [] ∧
      (∀ a, a ∈ s.done ↔ a < 2 * m) := by
  induction m with
  | zero =>
    refine ⟨initState (localVariant n), rfl, rfl, rfl, rfl, ?_⟩
    intro a; simp [initState]
  | succ m ih =>
    rcases ih (by omega) with ⟨s, hex, hclk, hinf, hlive, hdone⟩
    simp only [localTrace]
    rw [exec_append, exec_append, exec_append, exec_append, hex]
    have hlt1 : 2 * m < 2 * n := by omega
    have hlt2 : 2 * m + 1 < 2 * n := by omega
    have hnd1 : 2 * m ∉ s.done := by rw [hdone]; omega
    have hlaunch1 : step (H0 0 (4 * n)) (localVariant n) s (.launch (2 * m) [] [] []) =
        some { s with inFlight := [{ act := 2 * m, rem := 3, pinned := [], outRes := [], scratch := [] }] } := by
      have heven : (2 * m % 2 == 0) = true := by simp
      simp only [step, localVariant, H0, hinf, hlive, inFlightOnEngine, occupiedRegions,
        bindingsValidBool, outRegionsMatchBool, scratchRegionsMatchBool, memAllocValidBool,
        hlt1, dite_true, heven, ↓reduceIte, List.contains_eq_mem, decide_eq_false hnd1]
      simp [pairwiseDisjointBool, spaceUsed]
    have hticks1 := @exec_ticks_single (H0 0 (4 * n)) (localVariant n)
      { s with inFlight := [{ act := 2 * m, rem := 3, pinned := [], outRes := [], scratch := [] }] }
      (2 * m) 3 (by decide) rfl
    let s1 : State := { clock := s.clock + 3, done := 2 * m :: s.done, liveCopies := s.liveCopies, inFlight := [] }
    have hnd2 : 2 * m + 1 ∉ s1.done := by
      simp [s1, hdone]
    have hlaunch2 : step (H0 0 (4 * n)) (localVariant n) s1 (.launch (2 * m + 1) [] [] []) =
        some { s1 with inFlight := [{ act := 2 * m + 1, rem := 3, pinned := [], outRes := [], scratch := [] }] } := by
      have hodd : ((2 * m + 1) % 2 == 0) = false := by simp
      simp only [step, localVariant, H0, s1, hlive, inFlightOnEngine, occupiedRegions,
        bindingsValidBool, outRegionsMatchBool, scratchRegionsMatchBool, memAllocValidBool,
        hlt2, dite_true, hodd, Bool.false_eq_true, ↓reduceIte, List.contains_eq_mem,
        decide_eq_false hnd2]
      simp [pairwiseDisjointBool, spaceUsed]
    have hticks2 := @exec_ticks_single (H0 0 (4 * n)) (localVariant n)
      { s1 with inFlight := [{ act := 2 * m + 1, rem := 3, pinned := [], outRes := [], scratch := [] }] }
      (2 * m + 1) 3 (by decide) rfl
    refine ⟨{ clock := s1.clock + 3, done := (2 * m + 1) :: s1.done, liveCopies := s1.liveCopies, inFlight := [] },
      ?_, by dsimp only [s1]; omega, rfl, hlive, ?_⟩
    · simp [exec, hlaunch1, hticks1, s1, hlaunch2, hticks2]
    · intro a
      simp only [s1, List.mem_cons, hdone]
      omega

theorem localTrace_legal (n : Nat) :
    LegalPlan (H0 0 (4 * n)) (localVariant n) (localTrace n) := by
  rcases exec_localTrace_aux n n (Nat.le_refl n) with ⟨s, hex, _, hinf, _, hdone⟩
  refine ⟨s, hex, ?_⟩
  simp only [IsGoal, isGoalBool, localVariant, Bool.and_eq_true, List.all_eq_true,
    List.isEmpty_iff, List.contains_eq_mem, decide_eq_true_eq]
  refine ⟨⟨?_, hinf⟩, by simp⟩
  intro a ha
  exact (hdone a).mpr (List.mem_range.mp ha)

/-- Pipelined 3-stage variant for `n` tiles:
    `3*i` (`P_i`, mat, dur 3) → `3*i+1` (`D_i`, dma, dur d) → `3*i+2` (`C_i`, vec, dur 3),
    with ample paged buffer `4 * n` in space 1. -/
def pipelinedVariant (n d : Nat) (hd : 0 < d) : Variant (H0 0 (4 * n)) where
  numActs := 3 * n
  acts := fun ⟨idx, _⟩ =>
    if idx % 3 == 0 then
      { eng := .mat, dur := 3, dur_pos := by decide, ctrlPreds := [],
        inputs := [], outputs := [(2 * (idx / 3), 1, 1)], scratch := [] }
    else if idx % 3 == 1 then
      { eng := .dma, dur := d, dur_pos := hd, ctrlPreds := [idx - 1],
        inputs := [(2 * (idx / 3), 1)], outputs := [(2 * (idx / 3) + 1, 1, 1)], scratch := [] }
    else
      { eng := .vec, dur := 3, dur_pos := by decide, ctrlPreds := [idx - 1],
        inputs := [(2 * (idx / 3) + 1, 1)], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

/-- Concrete trace for `pipelinedVariant n d` launching each stage at exact timestamps:
    `P_i` at `i * g`, `D_i` at `i * g + 3`, `C_i` at `i * g + 3 + d` where `g = max 3 d`. -/
def pipelinedTickCmds (n d t : Nat) : List Cmd :=
  let g := max 3 d
  (List.range n).flatMap (fun i =>
    (if t == i * g then [.launch (3 * i) [] [{ space := 1, base := 0, len := 1 }] []] else []) ++
    (if t == i * g + 3 then [.launch (3 * i + 1) [.prod (3 * i) 0] [{ space := 1, base := 0, len := 1 }] []] else []) ++
    (if t == i * g + 3 + d then [.launch (3 * i + 2) [.prod (3 * i + 1) 0] [] []] else []))

def pipelinedTraceSteps (n d : Nat) : Nat → List Cmd
  | 0 => []
  | t + 1 => pipelinedTraceSteps n d t ++ pipelinedTickCmds n d t ++ [.tick1]

def pipelinedMakespan (n d : Nat) : Nat :=
  6 + d + (n - 1) * max 3 d

def pipelinedTrace (n d : Nat) : List Cmd :=
  pipelinedTraceSteps n d (pipelinedMakespan n d)

theorem deltaTime_pipelinedTickCmds (n d t : Nat) : deltaTime (pipelinedTickCmds n d t) = 0 := by
  have hzero : ∀ l : List Cmd, (∀ c ∈ l, c ≠ .tick1) → deltaTime l = 0 := by
    intro l hl
    induction l with
    | nil => rfl
    | cons c cs ih =>
      cases c
      · simp [deltaTime, ih (fun x hx => hl x (List.mem_cons_of_mem _ hx))]
      · simp [deltaTime, ih (fun x hx => hl x (List.mem_cons_of_mem _ hx))]
      · exact absurd rfl (hl .tick1 List.mem_cons_self)
  apply hzero
  intro c hc
  simp only [pipelinedTickCmds, List.mem_flatMap, List.mem_append] at hc
  rcases hc with ⟨i, _, (h1 | h2) | h3⟩
  · split at h1 <;> simp at h1
    rw [h1]; intro h; cases h
  · split at h2 <;> simp at h2
    rw [h2]; intro h; cases h
  · split at h3 <;> simp at h3
    rw [h3]; intro h; cases h

theorem deltaTime_pipelinedTrace (n d : Nat) :
    deltaTime (pipelinedTrace n d) = pipelinedMakespan n d := by
  simp only [pipelinedTrace]
  generalize pipelinedMakespan n d = T
  induction T with
  | zero => rfl
  | succ T ih =>
    simp [pipelinedTraceSteps, deltaTime_append, deltaTime_pipelinedTickCmds, deltaTime, ih]

/-- Concrete ExecModel verification of Astra's boundary reversal values:
    - `d = 2, n = 1`: local 6 < pipelined 8;
    - `d = 2, n = 2`: pipelined 11 < local 12 (exact reversal!);
    - `d = 7`: for all `n ≥ 1`, `6 * n < 6 + 7 + (n - 1) * max 3 7 = 7 * n + 6`. -/
theorem boundary_reversal_exec :
    -- Concrete legal plans verified directly in ExecModel for d=2, n=1 and d=2, n=2:
    LegalPlan (H0 0 4) (localVariant 1) (localTrace 1) ∧
    LegalPlan (H0 0 4) (pipelinedVariant 1 2 (by decide)) (pipelinedTrace 1 2) ∧
    deltaTime (localTrace 1) = 6 ∧
    deltaTime (pipelinedTrace 1 2) = 8 ∧
    LegalPlan (H0 0 8) (localVariant 2) (localTrace 2) ∧
    LegalPlan (H0 0 8) (pipelinedVariant 2 2 (by decide)) (pipelinedTrace 2 2) ∧
    deltaTime (localTrace 2) = 12 ∧
    deltaTime (pipelinedTrace 2 2) = 11 ∧
    -- Concrete legal plan verified for d=7, n=2 (local 12 < pipelined 20):
    LegalPlan (H0 0 8) (pipelinedVariant 2 7 (by decide)) (pipelinedTrace 2 7) ∧
    deltaTime (pipelinedTrace 2 7) = 20 ∧
    -- Universal arithmetic law for d=7 and all n ≥ 1:
    (∀ n ≥ 1, pipelinedMakespan n 7 = 7 * n + 6 ∧ 6 * n < pipelinedMakespan n 7) := by
  refine ⟨localTrace_legal 1, legalPlan_of_check (by decide), rfl, rfl,
          localTrace_legal 2, legalPlan_of_check (by decide), rfl, rfl,
          legalPlan_of_check (by decide), rfl, ?_⟩
  intro n hn
  simp only [pipelinedMakespan]
  have hm : max 3 7 = 7 := by decide
  rw [hm]
  omega

end BoundaryReversal

section PersistentThreshold

/-- Arithmetic equivalence for persistent kernel profitability (Astra §3.4):
    For `K ≥ 1`, `T_ordinary = B + K * L` and `T_resident = B + L + K * q + R`. -/
theorem persistent_threshold (K B L q R : Nat) (hK : 1 ≤ K) :
    B + L + K * q + R < B + K * L ↔ (K - 1) * L > K * q + R := by
  have hsplit : K * L = (K - 1) * L + L := by
    cases K with
    | zero => omega
    | succ k => simp [Nat.succ_mul]
  omega

/-- Explicit ExecModel variant for ordinary multi-kernel dispatch:
    1 body action (dur B) + K paid kernel-launch actions (each dur L) chained serially. -/
def ordinaryDispatchVar (K B L : Nat) (hB : 0 < B) (hL : 0 < L) : Variant (H0 0 0) where
  numActs := K + 1
  acts := fun ⟨idx, _⟩ =>
    if idx == 0 then
      { eng := .mat, dur := B, dur_pos := hB, ctrlPreds := [], inputs := [], outputs := [], scratch := [] }
    else
      { eng := .dma, dur := L, dur_pos := hL, ctrlPreds := [idx - 1], inputs := [], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

/-- Explicit ExecModel variant for persistent resident dispatch:
    body (B) + 1 kernel launch (L) + K in-kernel dispatches (q) + residency overhead (R), chained serially. -/
def residentDispatchVar (K B L q R : Nat) (hB : 0 < B) (hL : 0 < L) (hq : 0 < q) (hR : 0 < R) : Variant (H0 0 0) where
  numActs := K + 3
  acts := fun ⟨idx, _⟩ =>
    if idx == 0 then
      { eng := .mat, dur := B, dur_pos := hB, ctrlPreds := [], inputs := [], outputs := [], scratch := [] }
    else if idx == 1 then
      { eng := .dma, dur := L, dur_pos := hL, ctrlPreds := [0], inputs := [], outputs := [], scratch := [] }
    else if idx == 2 then
      { eng := .vec, dur := R, dur_pos := hR, ctrlPreds := [1], inputs := [], outputs := [], scratch := [] }
    else
      { eng := .dma, dur := q, dur_pos := hq, ctrlPreds := [idx - 1], inputs := [], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

/-- Serial chain trace executing actions `0, 1, ..., m-1` in order with their exact durations. -/
def serialChainTrace {h : Hardware} (v : Variant h) : (m : Nat) → m ≤ v.numActs → List Cmd
  | 0, _ => []
  | m + 1, hm =>
    serialChainTrace v m (by omega) ++ [.launch m [] [] []] ++ ticks (v.acts ⟨m, hm⟩).dur

private theorem exec_serialChainTrace {h : Hardware} (v : Variant h)
    (hinit : v.initCopies = [])
    (hshape : ∀ (i : Fin v.numActs),
      (v.acts i).inputs = [] ∧ (v.acts i).outputs = [] ∧ (v.acts i).scratch = [] ∧
      ((i.val = 0 ∧ (v.acts i).ctrlPreds = []) ∨ (0 < i.val ∧ (v.acts i).ctrlPreds = [i.val - 1])))
    (m : Nat) (hm : m ≤ v.numActs) :
    ∃ s : State,
      exec h v (initState v) (serialChainTrace v m hm) = some s ∧
      s.inFlight = [] ∧ s.liveCopies = [] ∧
      (∀ a, a ∈ s.done ↔ a < m) := by
  induction m with
  | zero =>
    refine ⟨initState v, rfl, rfl, hinit, ?_⟩
    intro a; simp [initState]
  | succ m ih =>
    rcases ih (by omega) with ⟨s, hex, hinf, hlive, hdone⟩
    simp only [serialChainTrace]
    rw [exec_append, exec_append, hex]
    have hmlt : m < v.numActs := hm
    have ⟨hinp, hout, hscr, hpreds⟩ := hshape ⟨m, hmlt⟩
    have hnot_done : m ∉ s.done := by rw [hdone]; omega
    have hpreds_ok : (v.acts ⟨m, hmlt⟩).ctrlPreds.all (fun p => s.done.contains p) = true := by
      rcases hpreds with ⟨_, hp⟩ | ⟨hpos, hp⟩
      · simp [hp]
      · simp only [hp, List.all_cons, List.all_nil, Bool.and_true, List.contains_eq_mem,
          decide_eq_true_eq]
        have hltm : m - 1 < m := by
          change 0 < m at hpos; omega
        exact (hdone (m - 1)).mpr hltm
    have hcap : 0 < h.cap (v.acts ⟨m, hmlt⟩).eng := h.cap_pos _
    have hmem_ok : memAllocValidBool h (occupiedRegions s) ([] ++ []) = true := by
      simp only [List.append_nil, memAllocValidBool, List.all_nil, List.filter_nil,
        pairwiseDisjointBool, Bool.true_and, List.all_eq_true]
      intro sp _
      cases h.memKind sp with
      | contiguous _ => rfl
      | paged cap =>
        simp [occupiedRegions, hlive, hinf, spaceUsed]
    have hlaunch : step h v s (.launch m [] [] []) =
        some { s with inFlight := [{ act := m, rem := (v.acts ⟨m, hmlt⟩).dur, pinned := [], outRes := [], scratch := [] }] } := by
      have hpa : ((v.acts ⟨m, hmlt⟩).ctrlPreds.all fun p => decide (p ∈ s.done)) = true := by
        simpa [List.contains_eq_mem] using hpreds_ok
      simp only [step, hmlt, dite_true, hinf, hlive, inFlightOnEngine, List.filter_nil,
        List.length_nil, List.any_nil, Bool.not_false, Bool.and_true,
        List.contains_eq_mem, decide_eq_false hnot_done, hinp, hout, hscr, bindingsValidBool,
        outRegionsMatchBool, scratchRegionsMatchBool, hcap, decide_true, hmem_ok, hpa]
      simp [List.zip]
    have hticks := @exec_ticks_single h v
      { s with inFlight := [{ act := m, rem := (v.acts ⟨m, hmlt⟩).dur, pinned := [], outRes := [], scratch := [] }] }
      m (v.acts ⟨m, hmlt⟩).dur (v.acts ⟨m, hmlt⟩).dur_pos rfl
    refine ⟨{ clock := s.clock + (v.acts ⟨m, hmlt⟩).dur, done := m :: s.done, liveCopies := s.liveCopies, inFlight := [] },
      ?_, rfl, hlive, ?_⟩
    · simp only [exec, hlaunch, Option.bind_some]
      exact hticks
    · intro a
      simp only [List.mem_cons, hdone]
      omega

/-- Explicit ExecModel realization of both ordinary (`B + K * L`) and persistent (`B + L + K * q + R`)
    dispatch plans (Astra §3.4). -/
theorem persistent_threshold_exec (K B L q R : Nat)
    (hK : 1 ≤ K) (hB : 0 < B) (hL : 0 < L) (hq : 0 < q) (hR : 0 < R) :
    let vOrd := ordinaryDispatchVar K B L hB hL
    let vRes := residentDispatchVar K B L q R hB hL hq hR
    let tOrd := serialChainTrace vOrd vOrd.numActs (Nat.le_refl _)
    let tRes := serialChainTrace vRes vRes.numActs (Nat.le_refl _)
    LegalPlan (H0 0 0) vOrd tOrd ∧
    LegalPlan (H0 0 0) vRes tRes ∧
    deltaTime tOrd = B + K * L ∧
    deltaTime tRes = B + L + K * q + R ∧
    (deltaTime tRes < deltaTime tOrd ↔ (K - 1) * L > K * q + R) := by
  intro vOrd vRes tOrd tRes
  have hOrdShape : ∀ (i : Fin vOrd.numActs),
      (vOrd.acts i).inputs = [] ∧ (vOrd.acts i).outputs = [] ∧ (vOrd.acts i).scratch = [] ∧
      ((i.val = 0 ∧ (vOrd.acts i).ctrlPreds = []) ∨ (0 < i.val ∧ (vOrd.acts i).ctrlPreds = [i.val - 1])) := by
    intro ⟨idx, hidx⟩
    cases idx with
    | zero => exact ⟨rfl, rfl, rfl, Or.inl ⟨rfl, rfl⟩⟩
    | succ k => exact ⟨rfl, rfl, rfl, Or.inr ⟨Nat.zero_lt_succ k, rfl⟩⟩
  have hResShape : ∀ (i : Fin vRes.numActs),
      (vRes.acts i).inputs = [] ∧ (vRes.acts i).outputs = [] ∧ (vRes.acts i).scratch = [] ∧
      ((i.val = 0 ∧ (vRes.acts i).ctrlPreds = []) ∨ (0 < i.val ∧ (vRes.acts i).ctrlPreds = [i.val - 1])) := by
    intro ⟨idx, hidx⟩
    match idx with
    | 0 => exact ⟨rfl, rfl, rfl, Or.inl ⟨rfl, rfl⟩⟩
    | 1 => exact ⟨rfl, rfl, rfl, Or.inr ⟨Nat.zero_lt_one, rfl⟩⟩
    | 2 => exact ⟨rfl, rfl, rfl, Or.inr ⟨Nat.zero_lt_succ 1, rfl⟩⟩
    | k + 3 => exact ⟨rfl, rfl, rfl, Or.inr ⟨Nat.zero_lt_succ (k + 2), rfl⟩⟩
  have hOrdLeg : LegalPlan (H0 0 0) vOrd tOrd := by
    rcases exec_serialChainTrace vOrd rfl hOrdShape vOrd.numActs (Nat.le_refl _) with ⟨s, hex, hinf, _, hdone⟩
    refine ⟨s, hex, ?_⟩
    simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff,
      List.contains_eq_mem, decide_eq_true_eq]
    refine ⟨⟨fun a ha => (hdone a).mpr (List.mem_range.mp ha), hinf⟩, by simp [vOrd, ordinaryDispatchVar]⟩
  have hResLeg : LegalPlan (H0 0 0) vRes tRes := by
    rcases exec_serialChainTrace vRes rfl hResShape vRes.numActs (Nat.le_refl _) with ⟨s, hex, hinf, _, hdone⟩
    refine ⟨s, hex, ?_⟩
    simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff,
      List.contains_eq_mem, decide_eq_true_eq]
    refine ⟨⟨fun a ha => (hdone a).mpr (List.mem_range.mp ha), hinf⟩, by simp [vRes, residentDispatchVar]⟩
  have hOrdTime : deltaTime tOrd = B + K * L := by
    have haux : ∀ m (hm : m ≤ K),
        deltaTime (serialChainTrace vOrd (m + 1) (by simp [vOrd, ordinaryDispatchVar]; omega)) = B + m * L := by
      intro m hm
      induction m with
      | zero =>
        simp [serialChainTrace, deltaTime_ticks, deltaTime, vOrd, ordinaryDispatchVar]
      | succ m ih =>
        have hstep :
            serialChainTrace vOrd (m + 1 + 1) (by simp [vOrd, ordinaryDispatchVar]; omega) =
            serialChainTrace vOrd (m + 1) (by simp [vOrd, ordinaryDispatchVar]; omega) ++
              [.launch (m + 1) [] [] []] ++ ticks (vOrd.acts ⟨m + 1, by simp [vOrd, ordinaryDispatchVar]; omega⟩).dur := rfl
        rw [hstep, deltaTime_append, deltaTime_append, deltaTime_ticks, ih (by omega)]
        have hdur : (vOrd.acts ⟨m + 1, by simp [vOrd, ordinaryDispatchVar]; omega⟩).dur = L := rfl
        simp only [deltaTime, Nat.add_zero, hdur, Nat.succ_mul]
        omega
    exact haux K (Nat.le_refl K)
  have hResTime : deltaTime tRes = B + L + K * q + R := by
    have haux : ∀ m (hm : m ≤ K),
        deltaTime (serialChainTrace vRes (m + 3) (by simp [vRes, residentDispatchVar]; omega)) = B + L + m * q + R := by
      intro m hm
      induction m with
      | zero =>
        simp [serialChainTrace, deltaTime_append, deltaTime_ticks, deltaTime, vRes, residentDispatchVar]
        omega
      | succ m ih =>
        have hstep :
            serialChainTrace vRes (m + 1 + 3) (by simp [vRes, residentDispatchVar]; omega) =
            serialChainTrace vRes (m + 3) (by simp [vRes, residentDispatchVar]; omega) ++
              [.launch (m + 3) [] [] []] ++ ticks (vRes.acts ⟨m + 3, by simp [vRes, residentDispatchVar]; omega⟩).dur := rfl
        rw [hstep, deltaTime_append, deltaTime_append, deltaTime_ticks, ih (by omega)]
        have hdur : (vRes.acts ⟨m + 3, by simp [vRes, residentDispatchVar]; omega⟩).dur = q := rfl
        simp only [deltaTime, Nat.add_zero, hdur, Nat.succ_mul]
        omega
    exact haux K (Nat.le_refl K)
  refine ⟨hOrdLeg, hResLeg, hOrdTime, hResTime, ?_⟩
  rw [hOrdTime, hResTime]
  exact persistent_threshold K B L q R hK

end PersistentThreshold

end RecursiveFuser
