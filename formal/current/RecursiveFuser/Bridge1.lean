/-
  RecursiveFuser/Bridge1.lean

  Phase-2 / Bridge 1 formalization (frozen specification signed off with Astra):
  0. B0: Permutation/set equivalence `StatePermEq` and behavioral equivalence
     (`statePermEq_behaviorEq`, `statePermEq_prefix_pruning`).
  1. Bridge 1A: Full-barrier cut normalization (`barrier_cut_normalization`),
     frontier state recovery (`barrier_frontier_recovery`), physical-interface Bellman
     decomposition (`barrier_bellman_decomposition`), and single-point paged degeneration
     under unique physical source & slot (`barrier_unique_interface_bellman`), plus
     Astra's multi-slot paged witness (`one_producer_two_paged_interfaces`).
  2. Bridge 1B: Homogeneous K-stage paged streaming pipeline (`PipeSpec`):
     - Macro-step eager-free + rank-relabeling normalization (`monotone_pipeline_normalization`)
       preserving exact makespan under arbitrary (tight or loose) paged capacity M;
     - Cleaned macro-step frontier recovery (`monotone_pipeline_frontier_recovery`) with exact
       occupancy formula `frontierMemUsed`;
     - Explicit parametric finite frontier count upper bound (`enumFrontierTuples_length`)
       showing O(n) growth for fixed (K, M, b_r, d_r), paired with the quadratic
       `unbounded_pool_quadratic_frontiers` tightness witness when M = 4*n.
  3. Boundary witnesses & counterexamples:
     - Astra's microstate & terminal policy witnesses (`eager_free_has_two_distinct_microstates`,
       `optional_terminal_needs_a_policy`);
     - Counterexample B1 (`counterexample_4machine_nonperm`): standalone 4-machine flow-shop
       where non-permutation achieves 12 < 14 over every permutation schedule;
     - Counterexample B2 (`pipelinedCleanTrace_legal` & `counterexample_barrier_loses_pipelining`):
       cleaned monotone streaming trace (3n+5, 0 leaked intermediates) strictly beating every
       tile-barriered schedule (≥ 8n) for all n ≥ 2.
-/

import RecursiveFuser.ExecModel
import RecursiveFuser.CutSummary
import RecursiveFuser.SoundPruning

namespace RecursiveFuser

/-! ### 0. B0: Permutation / Set Equivalence of States (`StatePermEq`) -/

section StatePermEquivalence

/-- Structural equivalence modulo list order:
    - `done` has identical membership;
    - `liveCopies` is a permutation;
    - `inFlight` is a permutation (preserving each individual `InFlight`'s internal bindings & slots).
    Absolute `clock` is intentionally excluded (preserve earliest arrival time separately for optimality). -/
structure StatePermEq (s₁ s₂ : State) : Prop where
  done_iff : ∀ a, a ∈ s₁.done ↔ a ∈ s₂.done
  live_perm : s₁.liveCopies.Perm s₂.liveCopies
  inFlight_perm : s₁.inFlight.Perm s₂.inFlight

theorem statePermEq_refl (s : State) : StatePermEq s s where
  done_iff := fun _ => Iff.rfl
  live_perm := List.Perm.refl _
  inFlight_perm := List.Perm.refl _

theorem statePermEq_symm {s₁ s₂ : State} (h : StatePermEq s₁ s₂) : StatePermEq s₂ s₁ where
  done_iff := fun a => (h.done_iff a).symm
  live_perm := h.live_perm.symm
  inFlight_perm := h.inFlight_perm.symm

theorem statePermEq_trans {s₁ s₂ s₃ : State}
    (h12 : StatePermEq s₁ s₂) (h23 : StatePermEq s₂ s₃) : StatePermEq s₁ s₃ where
  done_iff := fun a => (h12.done_iff a).trans (h23.done_iff a)
  live_perm := h12.live_perm.trans h23.live_perm
  inFlight_perm := h12.inFlight_perm.trans h23.inFlight_perm

private theorem perm_any_eq {α : Type} {l₁ l₂ : List α} (hp : l₁.Perm l₂) (p : α → Bool) :
    l₁.any p = l₂.any p := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l => simp [Bool.or_left_comm]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem perm_all_eq {α : Type} {l₁ l₂ : List α} (hp : l₁.Perm l₂) (p : α → Bool) :
    l₁.all p = l₂.all p := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l => simp [Bool.and_left_comm]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem list_all_congr_bool {α : Type} (l : List α) (f g : α → Bool)
    (heq : ∀ x ∈ l, f x = g x) : l.all f = l.all g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.all_cons]
    rw [heq x List.mem_cons_self, ih (fun y hy => heq y (List.mem_cons_of_mem _ hy))]

private theorem list_filter_congr_bool {α : Type} (l : List α) (f g : α → Bool)
    (heq : ∀ x ∈ l, f x = g x) : l.filter f = l.filter g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.filter_cons]
    rw [heq x List.mem_cons_self, ih (fun y hy => heq y (List.mem_cons_of_mem _ hy))]

theorem perm_flatMap {α β : Type} {l₁ l₂ : List α} (hp : l₁.Perm l₂) (f : α → List β) :
    (l₁.flatMap f).Perm (l₂.flatMap f) := by
  induction hp with
  | nil => exact List.Perm.nil
  | cons x _ ih =>
    simp only [List.flatMap_cons]
    exact List.Perm.append_left _ ih
  | swap x y l =>
    simp only [List.flatMap_cons]
    rw [← List.append_assoc, ← List.append_assoc]
    exact List.Perm.append_right _ List.perm_append_comm
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem occupiedRegions_perm {s₁ s₂ : State} (hp : StatePermEq s₁ s₂) :
    (occupiedRegions s₁).Perm (occupiedRegions s₂) := by
  simp only [occupiedRegions]
  exact (hp.live_perm.map _).append (perm_flatMap hp.inFlight_perm _)

private theorem inFlightOnEngine_eq_of_perm {h : Hardware} {v : Variant h} {s₁ s₂ : State}
    (hp : StatePermEq s₁ s₂) (e : Engine) :
    inFlightOnEngine v s₁ e = inFlightOnEngine v s₂ e := by
  simp only [inFlightOnEngine]
  exact (hp.inFlight_perm.filter _).length_eq

private theorem bindingsValidBool_perm {l₁ l₂ : List LiveCopy} (hp : l₁.Perm l₂)
    (reqs : List (Nat × Nat)) (bs : List CopyId) :
    bindingsValidBool l₁ reqs bs = bindingsValidBool l₂ reqs bs := by
  simp only [bindingsValidBool]
  congr 1
  apply list_all_congr_bool
  intro p _
  exact perm_any_eq hp _

theorem memAllocValidBool_perm_existing {h : Hardware} {e₁ e₂ newR : List Region}
    (hp : e₁.Perm e₂) :
    memAllocValidBool h e₁ newR = memAllocValidBool h e₂ newR := by
  simp only [memAllocValidBool]
  congr 1
  · congr 1
    congr 1
    apply list_all_congr_bool
    intro nr _
    exact perm_all_eq (hp.filter _) _
  · apply list_all_congr_bool
    intro sp _
    cases h.memKind sp with
    | contiguous _ => rfl
    | paged cap =>
      rw [spaceUsed_perm (hp.append_right newR) sp.val]

theorem memAllocValidBool_sublist_existing {h : Hardware} {e₁ e₂ newR : List Region}
    (hs : e₁.Sublist e₂) (hv : memAllocValidBool h e₂ newR = true) :
    memAllocValidBool h e₁ newR = true := by
  simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hv ⊢
  refine ⟨⟨hv.1.1, hv.1.2.1, ?_⟩, ?_⟩
  · intro nr hnr er her
    exact hv.1.2.2 nr hnr er ((hs.filter _).subset her)
  · intro sp hsp
    have hp := hv.2 sp hsp
    cases hmk : h.memKind sp with
    | contiguous _ => rfl
    | paged cap =>
      simp only [hmk, decide_eq_true_eq] at hp ⊢
      exact Nat.le_trans (spaceUsed_sublist (hs.append (List.Sublist.refl newR)) sp.val) hp

/-- One-step permutation congruence (B0). -/
theorem step_perm_congruence {h : Hardware} {v : Variant h} {s₁ s₂ : State}
    (hp : StatePermEq s₁ s₂) (c : Cmd) :
    (step h v s₁ c).isSome = (step h v s₂ c).isSome ∧
    (∀ s₁' s₂', step h v s₁ c = some s₁' → step h v s₂ c = some s₂' → StatePermEq s₁' s₂') := by
  cases c with
  | launch actIdx inB outR scrR =>
    simp only [step]
    by_cases ha : actIdx < v.numActs
    · simp only [ha, dite_true]
      have hdone_c : s₁.done.contains actIdx = s₂.done.contains actIdx := by
        simp only [List.contains_eq_mem]
        by_cases hm : actIdx ∈ s₁.done
        · simp [hm, (hp.done_iff actIdx).mp hm]
        · have hm2 : actIdx ∉ s₂.done := fun h2 => hm ((hp.done_iff actIdx).mpr h2)
          simp [hm, hm2]
      have hinf_a : s₁.inFlight.any (fun inf => inf.act == actIdx) =
          s₂.inFlight.any (fun inf => inf.act == actIdx) :=
        perm_any_eq hp.inFlight_perm _
      have hpreds : (v.acts ⟨actIdx, ha⟩).ctrlPreds.all (fun p => s₁.done.contains p) =
          (v.acts ⟨actIdx, ha⟩).ctrlPreds.all (fun p => s₂.done.contains p) := by
        apply list_all_congr_bool
        intro p _
        simp only [List.contains_eq_mem]
        by_cases hm : p ∈ s₁.done
        · simp [hm, (hp.done_iff p).mp hm]
        · have hm2 : p ∉ s₂.done := fun h2 => hm ((hp.done_iff p).mpr h2)
          simp [hm, hm2]
      have hbind := bindingsValidBool_perm hp.live_perm (v.acts ⟨actIdx, ha⟩).inputs inB
      have heng := inFlightOnEngine_eq_of_perm (v := v) hp (v.acts ⟨actIdx, ha⟩).eng
      have hmem := memAllocValidBool_perm_existing (h := h) (newR := outR ++ scrR) (occupiedRegions_perm hp)
      rw [hdone_c, hinf_a, hpreds, hbind, heng, hmem]
      split
      · refine ⟨rfl, ?_⟩
        intro s₁' s₂' h1 h2
        cases h1; cases h2
        exact ⟨hp.done_iff, hp.live_perm, List.Perm.cons _ hp.inFlight_perm⟩
      · refine ⟨rfl, ?_⟩
        intro _ _ h1; cases h1
    · simp only [ha, dite_false]
      exact ⟨trivial, fun _ _ h1 => by cases h1⟩
  | free cid =>
    simp only [step]
    have hex : s₁.liveCopies.any (fun c => c.cid == cid) =
        s₂.liveCopies.any (fun c => c.cid == cid) :=
      perm_any_eq hp.live_perm _
    have hpin : s₁.inFlight.any (fun inf => inf.pinned.contains cid) =
        s₂.inFlight.any (fun inf => inf.pinned.contains cid) :=
      perm_any_eq hp.inFlight_perm _
    rw [hex, hpin]
    split
    · refine ⟨rfl, ?_⟩
      intro s₁' s₂' h1 h2
      cases h1; cases h2
      exact ⟨hp.done_iff, hp.live_perm.filter _, hp.inFlight_perm⟩
    · exact ⟨rfl, fun _ _ h1 => by cases h1⟩
  | tick1 =>
    simp only [step]
    refine ⟨rfl, ?_⟩
    intro s₁' s₂' h1 h2
    cases h1; cases h2
    have hstep_p := hp.inFlight_perm.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 })
    have hfin_p := hstep_p.filter (fun (inf : InFlight) => inf.rem == 0)
    have hrun_p := hstep_p.filter (fun (inf : InFlight) => inf.rem != 0)
    refine ⟨?_, ?_, hrun_p⟩
    · intro a
      simp only [List.mem_append, List.mem_map]
      constructor
      · rintro (⟨inf, hinf, rfl⟩ | hd)
        · exact Or.inl ⟨inf, hfin_p.mem_iff.mp hinf, rfl⟩
        · exact Or.inr ((hp.done_iff a).mp hd)
      · rintro (⟨inf, hinf, rfl⟩ | hd)
        · exact Or.inl ⟨inf, hfin_p.mem_iff.mpr hinf, rfl⟩
        · exact Or.inr ((hp.done_iff a).mpr hd)
    · exact (perm_flatMap hfin_p (fun inf => makeProdCopies inf.act inf.outRes)).append hp.live_perm

theorem isGoal_perm_congruence {h : Hardware} (v : Variant h) {s₁ s₂ : State}
    (hp : StatePermEq s₁ s₂) :
    isGoalBool v s₁ = isGoalBool v s₂ := by
  simp only [isGoalBool]
  have hd : (List.range v.numActs).all (fun a => s₁.done.contains a) =
      (List.range v.numActs).all (fun a => s₂.done.contains a) := by
    apply list_all_congr_bool
    intro a _
    simp only [List.contains_eq_mem]
    by_cases hm : a ∈ s₁.done
    · simp [hm, (hp.done_iff a).mp hm]
    · have hm2 : a ∉ s₂.done := fun h2 => hm ((hp.done_iff a).mpr h2)
      simp [hm, hm2]
  have hinf : s₁.inFlight.isEmpty = s₂.inFlight.isEmpty := by
    cases h1 : s₁.inFlight with
    | nil =>
      have h2 := hp.inFlight_perm
      rw [h1] at h2
      rw [List.Perm.nil_eq h2]
    | cons x xs =>
      cases h2 : s₂.inFlight with
      | nil =>
        have hlen := hp.inFlight_perm.length_eq
        rw [h1, h2] at hlen
        simp at hlen
      | cons y ys => rfl
  have hout : v.requiredOutputs.all (fun (valId, sp) =>
        s₁.liveCopies.any (fun c => c.val == valId && c.reg.space == sp)) =
      v.requiredOutputs.all (fun (valId, sp) =>
        s₂.liveCopies.any (fun c => c.val == valId && c.reg.space == sp)) := by
    apply list_all_congr_bool
    intro p _
    exact perm_any_eq hp.live_perm _
  rw [hd, hinf, hout]

/-- Multi-step permutation congruence proved by structural induction on `suf : List Cmd`. -/
theorem exec_perm_congruence {h : Hardware} {v : Variant h} (suf : List Cmd) :
    ∀ {s₁ s₂ : State}, StatePermEq s₁ s₂ →
      (exec h v s₁ suf).isSome = (exec h v s₂ suf).isSome ∧
      (∀ s₁' s₂', exec h v s₁ suf = some s₁' → exec h v s₂ suf = some s₂' → StatePermEq s₁' s₂') := by
  induction suf with
  | nil =>
    intro s₁ s₂ hp
    refine ⟨rfl, ?_⟩
    intro s₁' s₂' h1 h2
    simp only [exec, Option.some.injEq] at h1 h2
    subst h1; subst h2
    exact hp
  | cons c cs ih =>
    intro s₁ s₂ hp
    have hst := step_perm_congruence (h := h) (v := v) hp c
    simp only [exec]
    cases h1 : step h v s₁ c with
    | none =>
      cases h2 : step h v s₂ c with
      | none => exact ⟨rfl, fun _ _ hx => by cases hx⟩
      | some _ => simp [h1, h2] at hst
    | some a₁ =>
      cases h2 : step h v s₂ c with
      | none => simp [h1, h2] at hst
      | some a₂ =>
        exact ih (hst.2 a₁ a₂ h1 h2)

/-- B0 (`statePermEq_behaviorEq`): list-reordering equivalent states have identical observations
    on every explicit relative suffix `suf : List Cmd`. -/
theorem statePermEq_behaviorEq {h : Hardware} {v : Variant h} {s₁ s₂ : State}
    (hp : StatePermEq s₁ s₂) :
    BehaviorEq h v s₁ s₂ := by
  intro suf
  have hex := exec_perm_congruence (h := h) (v := v) suf hp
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
      have hp' := hex.2 s₁' s₂' h1 h2
      have hgoal := isGoal_perm_congruence v hp'
      have houts :
          v.requiredOutputs.filter (fun (valId, sp) =>
            s₁'.liveCopies.any (fun c => c.val == valId && c.reg.space == sp)) =
          v.requiredOutputs.filter (fun (valId, sp) =>
            s₂'.liveCopies.any (fun c => c.val == valId && c.reg.space == sp)) := by
        apply list_filter_congr_bool
        intro p _
        exact perm_any_eq hp'.live_perm _
      simp [hgoal, houts]

/-- Lossless prefix pruning modulo `StatePermEq`: preserving earliest arrival clock `s₁.clock ≤ s₂.clock`. -/
theorem statePermEq_prefix_pruning {h : Hardware} {v : Variant h}
    (p₁ p₂ : List Cmd) (s₁ s₂ : State)
    (hp₁ : exec h v (initState v) p₁ = some s₁)
    (hp₂ : exec h v (initState v) p₂ = some s₂)
    (heq : StatePermEq s₁ s₂) (hclk : s₁.clock ≤ s₂.clock) :
    ∀ suf : List Cmd,
      CompletesFrom h v s₂ suf →
      CompletesFrom h v s₁ suf ∧ deltaTime (p₁ ++ suf) ≤ deltaTime (p₂ ++ suf) := by
  intro suf ⟨s₂', hex₂, hgoal₂⟩
  have hex := exec_perm_congruence (h := h) (v := v) suf heq
  cases h1 : exec h v s₁ suf with
  | none =>
    have hnone := hex.1
    simp [h1, hex₂] at hnone
  | some s₁' =>
    have hp' := hex.2 s₁' s₂' h1 hex₂
    have hgoal₁ : IsGoal v s₁' := by
      unfold IsGoal at hgoal₂ ⊢
      rw [isGoal_perm_congruence v hp']
      exact hgoal₂
    have hc₁ : s₁.clock = deltaTime p₁ := by
      have := exec_clock h v (initState v) s₁ p₁ hp₁
      simpa [initState] using this
    have hc₂ : s₂.clock = deltaTime p₂ := by
      have := exec_clock h v (initState v) s₂ p₂ hp₂
      simpa [initState] using this
    refine ⟨⟨s₁', h1, hgoal₁⟩, ?_⟩
    rw [deltaTime_append, deltaTime_append]
    omega

end StatePermEquivalence

/-! ### 1. Bridge 1A: Full-Barrier Cut Normalization, Interface Recovery & Bellman Decomposition -/

section Bridge1A

/-- Transitive control dependency path `a →⁺ b` in variant `v`. -/
inductive CtrlReach {h : Hardware} (v : Variant h) : Nat → Nat → Prop where
  | step (a b : Nat) (hb : b < v.numActs) (hpred : a ∈ (v.acts ⟨b, hb⟩).ctrlPreds) : CtrlReach v a b
  | trans (a b c : Nat) (h1 : CtrlReach v a b) (h2 : CtrlReach v b c) : CtrlReach v a c

theorem wf_ctrlReach_done {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    {a b : Nat} (hreach : CtrlReach v a b) (hbdone : b ∈ s.done) : a ∈ s.done := by
  induction hreach with
  | step x y hy hpred => exact hwf.preds_done y hbdone hy x hpred
  | trans x y z _ _ ih1 ih2 => exact ih1 (ih2 hbdone)

theorem wf_ctrlReach_started {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    {a : Nat} {inf : InFlight} (hinf : inf ∈ s.inFlight) (hreach : CtrlReach v a inf.act) :
    a ∈ s.done := by
  generalize hb : inf.act = b at hreach
  induction hreach generalizing inf with
  | step x y hy hpred =>
    subst hb
    exact hwf.preds_started inf hinf hy x hpred
  | trans x y z h1 h2 _ ih2 =>
    have hy : y ∈ s.done := ih2 hinf hb
    exact wf_ctrlReach_done hwf h1 hy

/-- A transitive full-barrier bipartition `V = A ⊔ B`: every right action `b ∈ B` transitively
    depends on every left action `a ∈ A`. -/
structure BarrierCut {h : Hardware} (v : Variant h) where
  isLeft : Fin v.numActs → Bool
  barrier : ∀ (a b : Fin v.numActs), isLeft a = true → isLeft b = false → CtrlReach v a.val b.val

def BarrierCut.memLeft {h : Hardware} {v : Variant h} (cut : BarrierCut v) (a : Nat) : Bool :=
  if ha : a < v.numActs then cut.isLeft ⟨a, ha⟩ else false

def BarrierCut.memRight {h : Hardware} {v : Variant h} (cut : BarrierCut v) (a : Nat) : Bool :=
  if ha : a < v.numActs then !cut.isLeft ⟨a, ha⟩ else false

/-- Logical cut interface: `(valId, space)` pairs either needed as an input of some right action `b ∈ B`
    or required as a final output of `v`. -/
def inCutInterface {h : Hardware} (v : Variant h) (cut : BarrierCut v) (valId sp : Nat) : Bool :=
  ((List.finRange v.numActs).any (fun b =>
    !cut.isLeft b && (v.acts b).inputs.contains (valId, sp))) ||
  v.requiredOutputs.contains (valId, sp)

def allLeftDoneBool {h : Hardware} (v : Variant h) (cut : BarrierCut v) (s : State) : Bool :=
  (List.finRange v.numActs).all (fun a => !cut.isLeft a || s.done.contains a.val)

theorem allLeftDoneBool_iff {h : Hardware} (v : Variant h) (cut : BarrierCut v) (s : State) :
    allLeftDoneBool v cut s = true ↔
      ∀ a : Fin v.numActs, cut.isLeft a = true → a.val ∈ s.done := by
  simp only [allLeftDoneBool, List.all_eq_true, List.mem_finRange, true_implies,
    Bool.or_eq_true, Bool.not_eq_true', List.contains_eq_mem, decide_eq_true_eq]
  constructor
  · intro hall a hleft
    rcases hall a with hf | hd
    · rw [hleft] at hf; cases hf
    · exact hd
  · intro hall a
    cases hleft : cut.isLeft a with
    | false => exact Or.inl rfl
    | true => exact Or.inr (hall a hleft)

/-- Canonical list of left action IDs. -/
def leftActs {h : Hardware} (v : Variant h) (cut : BarrierCut v) : List Nat :=
  (List.range v.numActs).filter cut.memLeft

/-- Reconstruct a barrier cut state from the cut definition and its physical live interface copies. -/
def reconstructBarrierState {h : Hardware} (v : Variant h) (cut : BarrierCut v)
    (liveIface : List LiveCopy) : State where
  clock := 0
  done := leftActs v cut
  liveCopies := liveIface
  inFlight := []

/-- Split a command trace at the first state where all left actions are completed. -/
def splitAtBarrier {h : Hardware} (v : Variant h) (cut : BarrierCut v) :
    State → List Cmd → List Cmd × List Cmd
  | _, [] => ([], [])
  | s, c :: cs =>
    if allLeftDoneBool v cut s then
      ([], c :: cs)
    else
      match step h v s c with
      | none => ([], c :: cs)
      | some s' =>
        let pq := splitAtBarrier v cut s' cs
        (c :: pq.1, pq.2)

private theorem step_done_mono {h : Hardware} {v : Variant h} {s s' : State} {c : Cmd}
    (hstep : step h v s c = some s') : ∀ a ∈ s.done, a ∈ s'.done := by
  cases c with
  | launch _ _ _ _ =>
    simp only [step] at hstep
    split at hstep
    · split at hstep
      · cases hstep; intro a ha; exact ha
      · cases hstep
    · cases hstep
  | free _ =>
    simp only [step] at hstep
    split at hstep
    · cases hstep; intro a ha; exact ha
    · cases hstep
  | tick1 =>
    simp only [step] at hstep
    cases hstep
    intro a ha
    exact List.mem_append_right _ ha

private theorem exec_done_mono {h : Hardware} {v : Variant h} {s s' : State} {cmds : List Cmd}
    (hex : exec h v s cmds = some s') : ∀ a ∈ s.done, a ∈ s'.done := by
  induction cmds generalizing s with
  | nil =>
    simp only [exec, Option.some.injEq] at hex
    subst hex; intro a ha; exact ha
  | cons c cs ih =>
    simp only [exec] at hex
    cases hst : step h v s c with
    | none => simp [hst] at hex
    | some s1 =>
      simp only [hst] at hex
      intro a ha
      exact ih hex a (step_done_mono hst a ha)

private theorem only_right_launches_after_left_done {h : Hardware} {v : Variant h}
    (cut : BarrierCut v) :
    ∀ (cmds : List Cmd) (s sEnd : State),
      allLeftDoneBool v cut s = true →
      exec h v s cmds = some sEnd →
      ∀ c ∈ cmds, match c with | .launch b _ _ _ => cut.memRight b = true | _ => True := by
  intro cmds
  induction cmds with
  | nil => intro _ _ _ _ _ hm; cases hm
  | cons c cs ih =>
    intro s sEnd hall hex x hx
    simp only [exec] at hex
    cases hst : step h v s c with
    | none => simp [hst] at hex
    | some s1 =>
      simp only [hst] at hex
      have hall1 : allLeftDoneBool v cut s1 = true := by
        rw [allLeftDoneBool_iff] at hall ⊢
        intro a ha
        exact step_done_mono hst a.val (hall a ha)
      simp only [List.mem_cons] at hx
      rcases hx with rfl | hxs
      · cases x with
        | free _ => trivial
        | tick1 => trivial
        | launch b inB outR scrR =>
          dsimp only
          simp only [step] at hst
          split at hst
          · rename_i hb
            split at hst
            · rename_i hcond
              simp only [Bool.and_eq_true, Bool.not_eq_true', List.contains_eq_mem,
                decide_eq_false_iff_not] at hcond
              have hnotDone : b ∉ s.done := hcond.1.1.1.1.1.1.1
              simp only [BarrierCut.memRight, hb, dite_true, Bool.not_eq_true']
              cases hbl : cut.isLeft ⟨b, hb⟩ with
              | false => rfl
              | true =>
                have hd := (allLeftDoneBool_iff v cut s).mp hall ⟨b, hb⟩ hbl
                exact absurd hd hnotDone
            · cases hst
          · cases hst
      · exact ih s1 sEnd hall1 hex x hxs

private theorem splitAtBarrier_spec {h : Hardware} {v : Variant h} (cut : BarrierCut v) :
    ∀ (cmds : List Cmd) (s sEnd : State),
      WFState v s →
      exec h v s cmds = some sEnd →
      allLeftDoneBool v cut sEnd = true →
      (∀ a ∈ s.done, cut.memLeft a = true) →
      (∀ inf ∈ s.inFlight, cut.memLeft inf.act = true) →
      let pq := splitAtBarrier v cut s cmds
      pq.1 ++ pq.2 = cmds ∧
      (∀ c ∈ pq.1, match c with | .launch a _ _ _ => cut.memLeft a = true | _ => True) ∧
      (∀ c ∈ pq.2, match c with | .launch b _ _ _ => cut.memRight b = true | _ => True) ∧
      ∃ sCut : State,
        exec h v s pq.1 = some sCut ∧
        exec h v sCut pq.2 = some sEnd ∧
        WFState v sCut ∧
        sCut.inFlight = [] ∧
        (∀ a, a ∈ sCut.done ↔ cut.memLeft a = true) := by
  intro cmds
  induction cmds with
  | nil =>
    intro s sEnd hwf hex hallEnd hdoneL hinfL
    simp only [exec, Option.some.injEq] at hex; subst hex
    simp only [splitAtBarrier, List.append_nil]
    have hall := (allLeftDoneBool_iff v cut s).mp hallEnd
    have hinf_nil : s.inFlight = [] := by
      cases hif : s.inFlight with
      | nil => rfl
      | cons inf rest =>
        have hmem : inf ∈ s.inFlight := by rw [hif]; exact List.mem_cons_self
        have hlt := hwf.inFlight_valid inf hmem
        have hl := hinfL inf hmem
        simp only [BarrierCut.memLeft, hlt, dite_true] at hl
        exact absurd (hall ⟨inf.act, hlt⟩ hl) (hwf.done_disjoint_inFlight inf hmem)
    refine ⟨trivial, (fun _ hm => by cases hm), (fun _ hm => by cases hm), s, rfl, rfl, hwf, hinf_nil, ?_⟩
    intro a
    constructor
    · exact hdoneL a
    · intro hl
      simp only [BarrierCut.memLeft] at hl
      split at hl
      · rename_i ha; exact hall ⟨a, ha⟩ hl
      · cases hl
  | cons c cs ih =>
    intro s sEnd hwf hex hallEnd hdoneL hinfL
    simp only [splitAtBarrier]
    by_cases hallS : allLeftDoneBool v cut s = true
    · simp only [hallS, ↓reduceIte]
      have hall := (allLeftDoneBool_iff v cut s).mp hallS
      have hinf_nil : s.inFlight = [] := by
        cases hif : s.inFlight with
        | nil => rfl
        | cons inf rest =>
          have hmem : inf ∈ s.inFlight := by rw [hif]; exact List.mem_cons_self
          have hlt := hwf.inFlight_valid inf hmem
          have hl := hinfL inf hmem
          simp only [BarrierCut.memLeft, hlt, dite_true] at hl
          exact absurd (hall ⟨inf.act, hlt⟩ hl) (hwf.done_disjoint_inFlight inf hmem)
      refine ⟨rfl, (fun _ hm => by cases hm),
        only_right_launches_after_left_done cut (c :: cs) s sEnd hallS hex,
        s, rfl, hex, hwf, hinf_nil, ?_⟩
      intro a
      constructor
      · exact hdoneL a
      · intro hl
        simp only [BarrierCut.memLeft] at hl
        split at hl
        · rename_i ha; exact hall ⟨a, ha⟩ hl
        · cases hl
    · rw [ite_eq_right (fun h => absurd h hallS)]
      simp only [exec] at hex
      cases hst : step h v s c with
      | none => simp [hst] at hex
      | some s1 =>
        simp only [hst] at hex
        have hwf1 : WFState v s1 := step_wf hwf hst
        have hcLeft : match c with | .launch a _ _ _ => cut.memLeft a = true | _ => True := by
          cases c with
          | free _ => trivial
          | tick1 => trivial
          | launch a inB outR scrR =>
            dsimp only
            simp only [step] at hst
            split at hst
            · rename_i ha
              split at hst
              · cases hst
                simp only [BarrierCut.memLeft, ha, dite_true]
                cases hleft : cut.isLeft ⟨a, ha⟩ with
                | true => rfl
                | false =>
                  exfalso
                  apply hallS
                  rw [allLeftDoneBool_iff]
                  intro x hxl
                  have hreach : CtrlReach v x.val a := cut.barrier x ⟨a, ha⟩ hxl hleft
                  let newInf : InFlight := {
                    act := a, rem := (v.acts ⟨a, ha⟩).dur, pinned := inB,
                    outRes := ((v.acts ⟨a, ha⟩).outputs.map (·.1)).zip outR, scratch := scrR
                  }
                  have hx1 : x.val ∈ s.done :=
                    wf_ctrlReach_started hwf1 (inf := newInf) List.mem_cons_self hreach
                  exact hx1
              · cases hst
            · cases hst
        have hdone1 : ∀ a ∈ s1.done, cut.memLeft a = true := by
          cases c with
          | launch _ _ _ _ =>
            simp only [step] at hst
            split at hst
            · split at hst
              · cases hst; exact hdoneL
              · cases hst
            · cases hst
          | free _ =>
            simp only [step] at hst
            split at hst
            · cases hst; exact hdoneL
            · cases hst
          | tick1 =>
            simp only [step] at hst; cases hst
            intro a ha
            simp only [List.mem_append, List.mem_map, List.mem_filter] at ha
            rcases ha with ⟨_, ⟨⟨orig, horig, rfl⟩, _⟩, rfl⟩ | hold
            · exact hinfL orig horig
            · exact hdoneL a hold
        have hinf1 : ∀ inf ∈ s1.inFlight, cut.memLeft inf.act = true := by
          cases c with
          | launch a inB outR scrR =>
            simp only [step] at hst
            split at hst
            · split at hst
              · cases hst
                intro inf hinfm
                simp only [List.mem_cons] at hinfm
                rcases hinfm with rfl | hold
                · exact hcLeft
                · exact hinfL inf hold
              · cases hst
            · cases hst
          | free _ =>
            simp only [step] at hst
            split at hst
            · cases hst; exact hinfL
            · cases hst
          | tick1 =>
            simp only [step] at hst; cases hst
            intro inf hinfm
            simp only [List.mem_filter, List.mem_map] at hinfm
            rcases hinfm with ⟨⟨orig, horig, rfl⟩, _⟩
            exact hinfL orig horig
        rcases ih s1 sEnd hwf1 hex hallEnd hdone1 hinf1 with
          ⟨happ, hpL, hqR, sCut, hexP, hexQ, hwfCut, hinfCut, hdoneCut⟩
        refine ⟨by simp [happ], ?_, hqR, sCut, by simp [exec, hst, hexP], hexQ, hwfCut, hinfCut, hdoneCut⟩
        intro x hx
        simp only [List.mem_cons] at hx
        rcases hx with rfl | hxp
        · cases x with
          | launch a _ _ _ => exact hcLeft
          | free _ => trivial
          | tick1 => trivial
        · exact hpL x hxp

private theorem list_filter_true_id {α : Type} (l : List α) : l.filter (fun _ => true) = l := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem list_filter_comm {α : Type} (l : List α) (p q : α → Bool) :
    (l.filter p).filter q = (l.filter q).filter p := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.filter_cons]
    cases hp : p x <;> cases hq : q x <;> simp [hp, hq, ih]

private theorem exec_free_list {h : Hardware} {v : Variant h} :
    ∀ (cids : List CopyId) (s : State),
      s.inFlight = [] →
      cids.Nodup →
      (∀ cid ∈ cids, ∃ c ∈ s.liveCopies, c.cid = cid) →
      exec h v s (cids.map Cmd.free) =
        some { s with liveCopies := s.liveCopies.filter (fun c => !(cids.contains c.cid)) } := by
  intro cids
  induction cids with
  | nil =>
    intro s _ _ _
    simp only [List.map_nil, exec, List.contains_nil, Bool.not_false, list_filter_true_id]
  | cons cid rest ih =>
    intro s hinf hnd hall
    simp only [List.nodup_cons] at hnd
    rcases hall cid List.mem_cons_self with ⟨cp, hcp, hcpid⟩
    have hstep : step h v s (.free cid) =
        some { s with liveCopies := s.liveCopies.filter (fun c => c.cid != cid) } := by
      simp only [step, hinf, List.any_nil, Bool.not_false, Bool.and_true]
      have hany : s.liveCopies.any (fun c => c.cid == cid) = true :=
        List.any_eq_true.mpr ⟨cp, hcp, by simp [hcpid]⟩
      simp [hany]
    simp only [List.map_cons, exec, hstep]
    have hrest : ∀ id' ∈ rest, ∃ c ∈ s.liveCopies.filter (fun c => c.cid != cid), c.cid = id' := by
      intro id' hid'
      rcases hall id' (List.mem_cons_of_mem _ hid') with ⟨c, hc, hcid⟩
      refine ⟨c, List.mem_filter.mpr ⟨hc, ?_⟩, hcid⟩
      simp only [bne_iff_ne, ne_eq]
      intro heq
      rw [hcid] at heq
      exact hnd.1 (heq ▸ hid')
    rw [ih { s with liveCopies := s.liveCopies.filter (fun c => c.cid != cid) } hinf hnd.2 hrest]
    congr 2
    rw [List.filter_filter]
    apply list_filter_congr_bool
    intro c _
    simp only [List.contains_cons, Bool.not_or, bne]
    have hsymm : (c.cid == cid) = (cid == c.cid) := by
      cases h1 : (c.cid == cid) <;> cases h2 : (cid == c.cid)
      · rfl
      · exact absurd (eq_of_beq h2).symm (ne_of_beq_false h1)
      · exact absurd (eq_of_beq h1).symm (ne_of_beq_false h2)
      · rfl
    rw [hsymm]
    cases (cid == c.cid) <;> simp

private theorem deltaTime_map_free (cids : List CopyId) :
    deltaTime (cids.map Cmd.free) = 0 := by
  induction cids with
  | nil => rfl
  | cons _ xs ih => simp [deltaTime, ih]

private theorem replay_without_dead_frees {h : Hardware} {v : Variant h} (cut : BarrierCut v)
    (deadCids : List CopyId)
    (hdead_from_left : ∀ cid ∈ deadCids, ∀ b i, cid = .prod b i → cut.memLeft b = true) :
    ∀ (cmds : List Cmd) (sNew sOld sEnd : State),
      WFState v sOld →
      allLeftDoneBool v cut sOld = true →
      (∀ c ∈ cmds, match c with | .launch b _ _ _ => cut.memRight b = true | _ => True) →
      sNew.clock = sOld.clock →
      sNew.done = sOld.done →
      sNew.inFlight = sOld.inFlight →
      sNew.liveCopies = sOld.liveCopies.filter (fun c => !(deadCids.contains c.cid)) →
      (∀ c ∈ sOld.liveCopies, deadCids.contains c.cid = true →
        inCutInterface v cut c.val c.reg.space = false) →
      exec h v sOld cmds = some sEnd →
      let cmds' := cmds.filter (fun c => match c with | .free cid => !(deadCids.contains cid) | _ => true)
      ∃ sEndNew : State,
        exec h v sNew cmds' = some sEndNew ∧
        deltaTime cmds' = deltaTime cmds ∧
        (∀ c ∈ cmds', match c with | .launch b _ _ _ => cut.memRight b = true | _ => True) ∧
        sEndNew.clock = sEnd.clock ∧
        sEndNew.done = sEnd.done ∧
        sEndNew.inFlight = sEnd.inFlight ∧
        sEndNew.liveCopies = sEnd.liveCopies.filter (fun c => !(deadCids.contains c.cid)) ∧
        (∀ c ∈ sEnd.liveCopies, deadCids.contains c.cid = true →
          inCutInterface v cut c.val c.reg.space = false) := by
  intro cmds
  induction cmds with
  | nil =>
    intro sNew sOld sEnd _ _ _ hclk hdone hinf hlive hdead hex
    simp only [exec, Option.some.injEq] at hex; subst hex
    exact ⟨sNew, rfl, rfl, (fun _ hm => by cases hm), hclk, hdone, hinf, hlive, hdead⟩
  | cons c cs ih =>
    intro sNew sOld sEnd hwfOld hallOld hR hclk hdone hinf hlive hdead hex
    dsimp only
    simp only [exec] at hex
    cases hst : step h v sOld c with
    | none => simp [hst] at hex
    | some sOld1 =>
      simp only [hst] at hex
      have hwfOld1 := step_wf hwfOld hst
      have hallOld1 : allLeftDoneBool v cut sOld1 = true := by
        rw [allLeftDoneBool_iff] at hallOld ⊢
        intro a ha
        exact step_done_mono hst a.val (hallOld a ha)
      have hR_c := hR c List.mem_cons_self
      have hR_cs : ∀ x ∈ cs, match x with | .launch b _ _ _ => cut.memRight b = true | _ => True :=
        fun x hx => hR x (List.mem_cons_of_mem _ hx)
      cases c with
      | launch b inB outR scrR =>
        simp only [List.filter_cons, ↓reduceIte]
        simp only [step] at hst
        split at hst
        · rename_i hb
          split at hst
          · rename_i hcond
            cases hst
            have hbRight : cut.isLeft ⟨b, hb⟩ = false := by
              simp only [BarrierCut.memRight, hb, dite_true, Bool.not_eq_true'] at hR_c
              exact hR_c
            simp only [Bool.and_eq_true] at hcond
            rcases hcond with ⟨⟨⟨⟨⟨⟨hnotSt, hpreds⟩, hbind⟩, heng⟩, hout⟩, hscr⟩, hmem⟩
            have hbindNew : bindingsValidBool sNew.liveCopies (v.acts ⟨b, hb⟩).inputs inB = true := by
              simp only [bindingsValidBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
                List.any_eq_true] at hbind ⊢
              refine ⟨hbind.1, fun p hp => ?_⟩
              rcases hbind.2 p hp with ⟨cp, hcp, hok⟩
              have hp_in : p.1 ∈ (v.acts ⟨b, hb⟩).inputs := (List.of_mem_zip hp).1
              have hiface : inCutInterface v cut cp.val cp.reg.space = true := by
                simp only [inCutInterface, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true,
                  Bool.not_eq_true', List.contains_eq_mem, decide_eq_true_eq]
                left
                refine ⟨⟨b, hb⟩, List.mem_finRange _, hbRight, ?_⟩
                rw [hok.1.2, hok.2]
                exact hp_in
              have hnotDead : deadCids.contains cp.cid = false := by
                cases hd : deadCids.contains cp.cid with
                | false => rfl
                | true =>
                  have hf := hdead cp hcp hd
                  rw [hiface] at hf; cases hf
              exact ⟨cp, by rw [hlive]; exact List.mem_filter.mpr ⟨hcp, by rw [hnotDead]; rfl⟩, hok⟩
            have hocc_sub : (occupiedRegions sNew).Sublist (occupiedRegions sOld) := by
              simp only [occupiedRegions, hlive, hinf]
              exact List.Sublist.append (List.Sublist.map _ List.filter_sublist) (List.Sublist.refl _)
            have hmemNew : memAllocValidBool h (occupiedRegions sNew) (outR ++ scrR) = true :=
              memAllocValidBool_sublist_existing hocc_sub hmem
            have hengNew : inFlightOnEngine v sNew (v.acts ⟨b, hb⟩).eng =
                inFlightOnEngine v sOld (v.acts ⟨b, hb⟩).eng := by
              simp [inFlightOnEngine, hinf]
            let newInf : InFlight := {
              act := b, rem := (v.acts ⟨b, hb⟩).dur, pinned := inB,
              outRes := ((v.acts ⟨b, hb⟩).outputs.map (·.1)).zip outR, scratch := scrR
            }
            have hstepNew : step h v sNew (.launch b inB outR scrR) =
                some { sNew with inFlight := newInf :: sNew.inFlight } := by
              simp only [step, hb, dite_true, hdone, hinf, hengNew, hnotSt, hpreds, hbindNew,
                heng, hout, hscr, hmemNew, Bool.and_true]
              rfl
            have hinf_eq1 : ({ sNew with inFlight := newInf :: sNew.inFlight }).inFlight =
                ({ sOld with inFlight := newInf :: sOld.inFlight }).inFlight := by
              simp [hinf]
            rcases ih { sNew with inFlight := newInf :: sNew.inFlight }
                { sOld with inFlight := newInf :: sOld.inFlight } sEnd
                hwfOld1 hallOld1 hR_cs hclk hdone hinf_eq1 hlive hdead hex with
              ⟨sEndNew, hexNew, hdt, hR', hc', hd', hi', hl', hdead'⟩
            refine ⟨sEndNew, ?_, ?_, ?_, hc', hd', hi', hl', hdead'⟩
            · simp only [exec, hstepNew]; exact hexNew
            · simp only [deltaTime]; exact hdt
            · intro x hx
              simp only [List.mem_cons] at hx
              rcases hx with rfl | hxs
              · exact hR_c
              · exact hR' x hxs
          · cases hst
        · cases hst
      | free cid =>
        simp only [step] at hst
        split at hst
        · rename_i hcond
          cases hst
          simp only [List.filter_cons]
          by_cases hcidDead : deadCids.contains cid = true
          · simp only [hcidDead, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            have hlive' : sNew.liveCopies =
                (sOld.liveCopies.filter (fun c => c.cid != cid)).filter
                  (fun c => !(deadCids.contains c.cid)) := by
              rw [hlive, List.filter_filter]
              apply list_filter_congr_bool
              intro c _
              cases hce : (c.cid == cid) with
              | false => simp only [bne, hce, Bool.not_false, Bool.and_true]
              | true =>
                have heq : c.cid = cid := eq_of_beq hce
                simp only [bne, Bool.not_true, Bool.false_and, heq, hcidDead]
            have hdead' : ∀ c ∈ sOld.liveCopies.filter (fun c => c.cid != cid),
                deadCids.contains c.cid = true → inCutInterface v cut c.val c.reg.space = false :=
              fun c hc hd => hdead c (List.mem_filter.mp hc).1 hd
            rcases ih sNew _ sEnd hwfOld1 hallOld1 hR_cs hclk hdone hinf hlive' hdead' hex with
              ⟨sEndNew, hexNew, hdt, hR', hc', hd', hi', hl', hd''⟩
            exact ⟨sEndNew, hexNew, by simp only [deltaTime]; exact hdt, hR', hc', hd', hi', hl', hd''⟩
          · simp only [Bool.not_eq_true] at hcidDead
            simp only [hcidDead, Bool.not_false, ↓reduceIte]
            simp only [Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hcond
            rcases hcond with ⟨⟨cp, hcp, hcpid⟩, hnotPin⟩
            have hcpNew : cp ∈ sNew.liveCopies := by
              rw [hlive]
              exact List.mem_filter.mpr ⟨hcp, by rw [hcpid, hcidDead]; rfl⟩
            have hstepNew : step h v sNew (.free cid) =
                some { sNew with liveCopies := sNew.liveCopies.filter (fun c => c.cid != cid) } := by
              simp only [step, hinf, hnotPin, Bool.and_true]
              have hany : sNew.liveCopies.any (fun c => c.cid == cid) = true :=
                List.any_eq_true.mpr ⟨cp, hcpNew, by simp [hcpid]⟩
              simp [hany]
            have hlive' : sNew.liveCopies.filter (fun c => c.cid != cid) =
                (sOld.liveCopies.filter (fun c => c.cid != cid)).filter
                  (fun c => !(deadCids.contains c.cid)) := by
              rw [hlive, list_filter_comm]
            have hdead' : ∀ c ∈ sOld.liveCopies.filter (fun c => c.cid != cid),
                deadCids.contains c.cid = true → inCutInterface v cut c.val c.reg.space = false :=
              fun c hc hd => hdead c (List.mem_filter.mp hc).1 hd
            rcases ih { sNew with liveCopies := sNew.liveCopies.filter (fun c => c.cid != cid) }
                { sOld with liveCopies := sOld.liveCopies.filter (fun c => c.cid != cid) } sEnd
                hwfOld1 hallOld1 hR_cs hclk hdone hinf hlive' hdead' hex with
              ⟨sEndNew, hexNew, hdt, hR', hc', hd', hi', hl', hd''⟩
            refine ⟨sEndNew, ?_, ?_, ?_, hc', hd', hi', hl', hd''⟩
            · simp only [exec, hstepNew]; exact hexNew
            · simp only [deltaTime]; exact hdt
            · intro x hx
              simp only [List.mem_cons] at hx
              rcases hx with rfl | hxs
              · trivial
              · exact hR' x hxs
        · cases hst
      | tick1 =>
        simp only [List.filter_cons, ↓reduceIte]
        simp only [step] at hst
        cases hst
        let fin := (sOld.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
        let run := (sOld.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
        let newProds := fin.flatMap (fun inf => makeProdCopies inf.act inf.outRes)
        let sNew1 : State := {
          clock := sNew.clock + 1
          done := fin.map (·.act) ++ sNew.done
          liveCopies := newProds ++ sNew.liveCopies
          inFlight := run
        }
        have hstepNew : step h v sNew .tick1 = some sNew1 := by
          simp [step, hinf, fin, run, newProds, sNew1]
        have hnewNotDead : ∀ c ∈ newProds, deadCids.contains c.cid = false := by
          intro c hc
          cases hd : deadCids.contains c.cid with
          | false => rfl
          | true =>
            exfalso
            have hmemDead : c.cid ∈ deadCids := List.contains_iff_mem.mp hd
            rcases List.mem_flatMap.mp hc with ⟨inf', hinf', hcp⟩
            rcases List.mem_filter.mp hinf' with ⟨hmap, _⟩
            rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
            rcases makeProdCopies_cid orig.act orig.outRes c hcp with ⟨idx, hcid⟩
            have hL := hdead_from_left c.cid hmemDead orig.act idx hcid
            have hlt := hwfOld.inFlight_valid orig horig
            simp only [BarrierCut.memLeft, hlt, dite_true] at hL
            have hdoneOrig := (allLeftDoneBool_iff v cut sOld).mp hallOld ⟨orig.act, hlt⟩ hL
            exact hwfOld.done_disjoint_inFlight orig horig hdoneOrig
        have hfilt_new : newProds.filter (fun c => !(deadCids.contains c.cid)) = newProds := by
          have hgen : ∀ l : List LiveCopy, (∀ c ∈ l, deadCids.contains c.cid = false) →
              l.filter (fun c => !(deadCids.contains c.cid)) = l := by
            intro l
            induction l with
            | nil => intro _; rfl
            | cons x xs ih2 =>
              intro hall
              have hx := hall x List.mem_cons_self
              simp only [List.filter_cons, hx, Bool.not_false, ↓reduceIte,
                ih2 (fun y hy => hall y (List.mem_cons_of_mem _ hy))]
          exact hgen newProds hnewNotDead
        have hlive' : sNew1.liveCopies =
            (newProds ++ sOld.liveCopies).filter (fun c => !(deadCids.contains c.cid)) := by
          simp only [sNew1]
          rw [List.filter_append, hfilt_new, hlive]
        have hdead' : ∀ c ∈ newProds ++ sOld.liveCopies,
            deadCids.contains c.cid = true → inCutInterface v cut c.val c.reg.space = false := by
          intro c hc hd
          rcases List.mem_append.mp hc with hnew | hold
          · have hf := hnewNotDead c hnew
            rw [hf] at hd; cases hd
          · exact hdead c hold hd
        have hclk1 : sNew1.clock = sOld.clock + 1 := by simp only [sNew1]; omega
        have hdone1 : sNew1.done = fin.map (·.act) ++ sOld.done := by simp only [sNew1, hdone]
        rcases ih sNew1 _ sEnd hwfOld1 hallOld1 hR_cs hclk1 hdone1 rfl hlive' hdead' hex with
          ⟨sEndNew, hexNew, hdt, hR', hc', hd', hi', hl', hd''⟩
        refine ⟨sEndNew, ?_, ?_, ?_, hc', hd', hi', hl', hd''⟩
        · simp only [exec, hstepNew]; exact hexNew
        · simp only [deltaTime, hdt]
        · intro x hx
          simp only [List.mem_cons] at hx
          rcases hx with rfl | hxs
          · trivial
          · exact hR' x hxs

/-- Normalized full-barrier plan structure `F_bar`:
    `tA` runs only left actions to completion (`inFlight = []`, `done = A`),
    `tFree` runs only `free` (0 ticks) leaving only `inCutInterface` copies,
    `tB` runs only right actions to goal. -/
def IsBarrierNormPlan (h : Hardware) (v : Variant h) (cut : BarrierCut v)
    (tA tFree tB : List Cmd) : Prop :=
  (∀ c ∈ tA, match c with | .launch a _ _ _ => cut.memLeft a = true | _ => True) ∧
  (∀ c ∈ tFree, match c with | .free _ => True | _ => False) ∧
  (∀ c ∈ tB, match c with | .launch b _ _ _ => cut.memRight b = true | _ => True) ∧
  ∃ sA sCut sEnd : State,
    exec h v (initState v) tA = some sA ∧
    exec h v sA tFree = some sCut ∧
    exec h v sCut tB = some sEnd ∧
    IsGoal v sEnd ∧
    sA.inFlight = [] ∧
    sCut.inFlight = [] ∧
    (∀ a, a ∈ sA.done ↔ cut.memLeft a = true) ∧
    (∀ a, a ∈ sCut.done ↔ cut.memLeft a = true) ∧
    (∀ c ∈ sCut.liveCopies, inCutInterface v cut c.val c.reg.space = true)

/-- Theorem 1A-1 (`barrier_cut_normalization`): for EVERY legal plan `t` of an admitted variant
    with a transitive full-barrier cut `cut`, there exists an eager-cleanup barrier-normalized plan
    `tA ++ tFree ++ tB` with the EXACT SAME makespan (works on mixed contiguous + paged memory). -/
theorem barrier_cut_normalization {h : Hardware} {v : Variant h} (hv : ValidVariant v)
    (cut : BarrierCut v) (t : List Cmd) (hleg : LegalPlan h v t) :
    ∃ tA tFree tB : List Cmd,
      IsBarrierNormPlan h v cut tA tFree tB ∧
      LegalPlan h v (tA ++ tFree ++ tB) ∧
      deltaTime tFree = 0 ∧
      deltaTime (tA ++ tFree ++ tB) = deltaTime t := by
  rcases hleg with ⟨sEnd, hexEnd, hgoalEnd⟩
  have hallEnd : allLeftDoneBool v cut sEnd = true := by
    rw [allLeftDoneBool_iff]
    intro a _
    simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.contains_eq_mem,
      decide_eq_true_eq] at hgoalEnd
    exact hgoalEnd.1.1 a.val (List.mem_range.mpr a.isLt)
  have hsplit := splitAtBarrier_spec cut t (initState v) sEnd (wf_initState hv) hexEnd hallEnd
    (fun a ha => by simp [initState] at ha)
    (fun inf hinf => by simp [initState] at hinf)
  rcases hsplit with ⟨happ, hLA, hRB, sA, hexA, hexB, hwfA, hinfA, hdoneA⟩
  let deadCopies := sA.liveCopies.filter (fun c => !inCutInterface v cut c.val c.reg.space)
  let deadCids := deadCopies.map (·.cid)
  let tFree := deadCids.map Cmd.free
  have hdeadNd : deadCids.Nodup :=
    nodup_map_filter_copy sA.liveCopies (fun c => !inCutInterface v cut c.val c.reg.space) hwfA.live_cids_nodup
  have hdeadMem : ∀ cid ∈ deadCids, ∃ c ∈ sA.liveCopies, c.cid = cid := by
    intro cid hcid
    rcases List.mem_map.mp hcid with ⟨c, hc, rfl⟩
    exact ⟨c, (List.mem_filter.mp hc).1, rfl⟩
  have hexFree := exec_free_list (h := h) (v := v) deadCids sA hinfA hdeadNd hdeadMem
  let sCut : State := { sA with liveCopies := sA.liveCopies.filter (fun c => !(deadCids.contains c.cid)) }
  have hdeadFromLeft : ∀ cid ∈ deadCids, ∀ b i, cid = .prod b i → cut.memLeft b = true := by
    intro cid hcid b i hprod
    rcases hdeadMem cid hcid with ⟨c, hc, hce⟩
    have hbDone := hwfA.no_prod_unless_done c hc b i (hce.trans hprod)
    exact (hdoneA b).mp hbDone
  have hallA : allLeftDoneBool v cut sA = true := by
    rw [allLeftDoneBool_iff]
    intro a ha
    exact (hdoneA a.val).mpr (by simp [BarrierCut.memLeft, a.isLt, ha])
  have hdeadFalse : ∀ c ∈ sA.liveCopies, deadCids.contains c.cid = true →
      inCutInterface v cut c.val c.reg.space = false := by
    intro c hc hd
    have hmem : c.cid ∈ deadCids := List.contains_iff_mem.mp hd
    rcases List.mem_map.mp hmem with ⟨c', hc', hceq⟩
    rcases List.mem_filter.mp hc' with ⟨hc'A, hnotIface⟩
    have hsame : c' = c := by
      have hgen : ∀ l : List LiveCopy, (l.map (·.cid)).Nodup →
          ∀ {x y : LiveCopy}, x ∈ l → y ∈ l → x.cid = y.cid → x = y := by
        intro l
        induction l with
        | nil => intro _ _ _ hx; cases hx
        | cons u us ih =>
          intro hnd x y hx hy hxy
          simp only [List.map_cons, List.nodup_cons] at hnd
          simp only [List.mem_cons] at hx hy
          rcases hx with rfl | hx
          · rcases hy with rfl | hy
            · rfl
            · exact absurd (List.mem_map.mpr ⟨y, hy, hxy.symm⟩) hnd.1
          · rcases hy with rfl | hy
            · exact absurd (List.mem_map.mpr ⟨x, hx, hxy⟩) hnd.1
            · exact ih hnd.2 hx hy hxy
      exact hgen sA.liveCopies hwfA.live_cids_nodup hc'A hc hceq
    subst hsame
    simpa [Bool.not_eq_true'] using hnotIface
  have hrep := replay_without_dead_frees cut deadCids hdeadFromLeft
    (splitAtBarrier v cut (initState v) t).2 sCut sA sEnd
    hwfA hallA hRB rfl rfl rfl rfl hdeadFalse hexB
  rcases hrep with ⟨sEndNew, hexNew, hdtB, hRB', _, hdEnd, hiEnd, hlEnd, hdeadEnd⟩
  have hgoalNew : IsGoal v sEndNew := by
    simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff,
      List.any_eq_true, List.contains_eq_mem, decide_eq_true_eq] at hgoalEnd ⊢
    rcases hgoalEnd with ⟨⟨hd2, hi2⟩, hout2⟩
    refine ⟨⟨by rw [hdEnd]; exact hd2, by rw [hiEnd]; exact hi2⟩, ?_⟩
    intro p hp
    rcases hout2 p hp with ⟨cp, hcp, hok⟩
    have hiface : inCutInterface v cut cp.val cp.reg.space = true := by
      simp only [inCutInterface, Bool.or_eq_true, List.contains_eq_mem, decide_eq_true_eq]
      right
      have hpair : (cp.val, cp.reg.space) = p := Prod.ext (eq_of_beq hok.1) (eq_of_beq hok.2)
      rw [hpair]; exact hp
    have hnotDead : deadCids.contains cp.cid = false := by
      cases hd : deadCids.contains cp.cid with
      | false => rfl
      | true =>
        have hf := hdeadEnd cp hcp hd
        rw [hiface] at hf; cases hf
    refine ⟨cp, ?_, hok⟩
    rw [hlEnd]
    exact List.mem_filter.mpr ⟨hcp, by rw [hnotDead]; rfl⟩
  have hcutIface : ∀ c ∈ sCut.liveCopies, inCutInterface v cut c.val c.reg.space = true := by
    intro c hc
    rcases List.mem_filter.mp hc with ⟨hcA, hnotDead⟩
    cases hi : inCutInterface v cut c.val c.reg.space with
    | true => rfl
    | false =>
      exfalso
      have hmemD : c.cid ∈ deadCids :=
        List.mem_map.mpr ⟨c, List.mem_filter.mpr ⟨hcA, by rw [hi]; rfl⟩, rfl⟩
      have hcont : deadCids.contains c.cid = true := List.contains_iff_mem.mpr hmemD
      rw [hcont] at hnotDead
      cases hnotDead
  let tA := (splitAtBarrier v cut (initState v) t).1
  let tB := (splitAtBarrier v cut (initState v) t).2.filter
      (fun c => match c with | .free cid => !(deadCids.contains cid) | _ => true)
  have hexFull : exec h v (initState v) (tA ++ tFree ++ tB) = some sEndNew := by
    rw [exec_append, exec_append, hexA]
    simp only [Option.bind_some]
    rw [hexFree]
    exact hexNew
  have hdtFree : deltaTime tFree = 0 := deltaTime_map_free deadCids
  have hdtFull : deltaTime (tA ++ tFree ++ tB) = deltaTime t := by
    rw [deltaTime_append, deltaTime_append, hdtFree, hdtB, Nat.add_zero, ← deltaTime_append, happ]
  refine ⟨tA, tFree, tB, ?_, ⟨sEndNew, hexFull, hgoalNew⟩, hdtFree, hdtFull⟩
  refine ⟨hLA, ?_, hRB', sA, sCut, sEndNew, hexA, hexFree, hexNew, hgoalNew,
    hinfA, hinfA, hdoneA, hdoneA, hcutIface⟩
  intro c hc
  rcases List.mem_map.mp hc with ⟨cid, _, rfl⟩
  trivial

/-- Theorem 1A-2 (`barrier_frontier_recovery`): at the barrier cut boundary `sCut` of ANY
    `IsBarrierNormPlan`, `sCut` is permutation-equivalent (and hence behaviorally equivalent)
    to `reconstructBarrierState v cut sCut.liveCopies`, retaining only `inCutInterface` copies. -/
theorem barrier_frontier_recovery {h : Hardware} {v : Variant h} (cut : BarrierCut v)
    {tA tFree tB : List Cmd} (hnorm : IsBarrierNormPlan h v cut tA tFree tB) :
    ∃ sCut : State,
      exec h v (initState v) (tA ++ tFree) = some sCut ∧
      (∀ c ∈ sCut.liveCopies, inCutInterface v cut c.val c.reg.space = true) ∧
      StatePermEq sCut (reconstructBarrierState v cut sCut.liveCopies) ∧
      BehaviorEq h v sCut (reconstructBarrierState v cut sCut.liveCopies) := by
  rcases hnorm with ⟨_, _, _, sA, sCut, _, hexA, hexFree, _, _, _, hinfCut, _, hdoneCut, hiface⟩
  have hperm : StatePermEq sCut (reconstructBarrierState v cut sCut.liveCopies) := by
    refine ⟨?_, List.Perm.refl _, by simp [reconstructBarrierState, hinfCut]⟩
    intro a
    rw [hdoneCut]
    simp only [reconstructBarrierState, leftActs, List.mem_filter, List.mem_range]
    constructor
    · intro hL
      refine ⟨?_, hL⟩
      simp only [BarrierCut.memLeft] at hL
      split at hL
      · assumption
      · cases hL
    · exact fun hp => hp.2
  exact ⟨sCut, by rw [exec_append, hexA]; exact hexFree, hiface, hperm,
    statePermEq_behaviorEq hperm⟩

/-- Theorem 1A-3 (`barrier_bellman_decomposition`): exact physical-interface Bellman optimality
    `OPT = min_L (D_A(L) + V_B(L))` over physical interfaces `L` supported on `inCutInterface`.
    1. Composition (≤): any prefix reaching `StatePermEq` of `reconstructBarrierState L` and any
       completing suffix from `reconstructBarrierState L` compose to a legal plan of summed cost.
    2. Decomposition (≥): every legal plan decomposes through some interface `L` supported on
       `inCutInterface` with identical total makespan. -/
theorem barrier_bellman_decomposition {h : Hardware} {v : Variant h} (hv : ValidVariant v)
    (cut : BarrierCut v) :
    (∀ (L : List LiveCopy) (pA pB : List Cmd) (sA : State),
      exec h v (initState v) pA = some sA →
      StatePermEq sA (reconstructBarrierState v cut L) →
      CompletesFrom h v (reconstructBarrierState v cut L) pB →
      LegalPlan h v (pA ++ pB) ∧ deltaTime (pA ++ pB) = deltaTime pA + deltaTime pB) ∧
    (∀ (t : List Cmd), LegalPlan h v t →
      ∃ (L : List LiveCopy) (pA pB : List Cmd) (sA : State),
        (∀ c ∈ L, inCutInterface v cut c.val c.reg.space = true) ∧
        exec h v (initState v) pA = some sA ∧
        StatePermEq sA (reconstructBarrierState v cut L) ∧
        CompletesFrom h v (reconstructBarrierState v cut L) pB ∧
        deltaTime pA + deltaTime pB = deltaTime t) := by
  constructor
  · intro L pA pB sA hexA hperm ⟨sEndR, hexR, hgoalR⟩
    have hpe := exec_perm_congruence (h := h) (v := v) pB hperm
    cases hexB : exec h v sA pB with
    | none =>
      have hnone := hpe.1
      simp [hexB, hexR] at hnone
    | some sEndA =>
      have hpermEnd := hpe.2 sEndA sEndR hexB hexR
      have hgoalA : IsGoal v sEndA := by
        unfold IsGoal at hgoalR ⊢
        rw [isGoal_perm_congruence v hpermEnd]
        exact hgoalR
      exact ⟨⟨sEndA, by rw [exec_append, hexA]; exact hexB, hgoalA⟩, deltaTime_append pA pB⟩
  · intro t hleg
    rcases barrier_cut_normalization hv cut t hleg with ⟨tA, tFree, tB, hnorm, _, _, hdt⟩
    rcases barrier_frontier_recovery cut hnorm with ⟨sCut, hexCut, hiface, hperm, _⟩
    rcases hnorm with ⟨_, _, _, sA, sCut', sEnd, hexA, hexFree, hexB, hgoalEnd, _, _, _, _, _⟩
    have hsame : sCut = sCut' := by
      have h1 : exec h v (initState v) (tA ++ tFree) = some sCut' := by
        rw [exec_append, hexA]; exact hexFree
      rw [h1] at hexCut
      injection hexCut with heq
      exact heq.symm
    subst hsame
    have hpe := exec_perm_congruence (h := h) (v := v) tB hperm
    cases hexR : exec h v (reconstructBarrierState v cut sCut.liveCopies) tB with
    | none =>
      have hnone := hpe.1
      simp [hexB, hexR] at hnone
    | some sEndR =>
      have hpermEnd := hpe.2 sEnd sEndR hexB hexR
      have hgoalR : IsGoal v sEndR := by
        unfold IsGoal at hgoalEnd ⊢
        rw [← isGoal_perm_congruence v hpermEnd]
        exact hgoalEnd
      refine ⟨sCut.liveCopies, tA ++ tFree, tB, sCut, hiface, hexCut, hperm,
        ⟨sEndR, hexR, hgoalR⟩, ?_⟩
      rw [← deltaTime_append, hdt]

/-- Exact hypotheses required to collapse `barrier_bellman_decomposition` to a SINGLE canonical
    paged interface `canonicalCopies` (tightened per Astra's `one_producer_two_paged_interfaces`):
    1. Distinct `(val, space)` across `canonicalCopies`;
    2. Every initial copy in `inCutInterface` belongs to `canonicalCopies` (no uncatalogued alias);
    3. Every left output slot landing in `inCutInterface` targets a paged space and matches a
       unique entry in `canonicalCopies`;
    4. No right action produces any `(val, space)` of `canonicalCopies`;
    5. Every entry in `canonicalCopies` is mandatory (either in `requiredOutputs` or read by some `b ∈ B`). -/
structure UniquePagedCutSpec {h : Hardware} (v : Variant h) (cut : BarrierCut v) where
  canonicalCopies : List LiveCopy
  canonical_nodup : (canonicalCopies.map (fun c => (c.val, c.reg.space))).Nodup
  canonical_in_iface : ∀ c ∈ canonicalCopies, inCutInterface v cut c.val c.reg.space = true
  init_sub_canonical : ∀ c ∈ v.initCopies,
    inCutInterface v cut c.val c.reg.space = true → c ∈ canonicalCopies
  left_prod_sub_canonical : ∀ (a : Fin v.numActs) (idx valId sp sz : Nat),
    cut.isLeft a = true →
    (v.acts a).outputs[idx]? = some (valId, sp, sz) →
    inCutInterface v cut valId sp = true →
    (∃ (hsp : sp < h.numSpaces) (cap : Nat), h.memKind ⟨sp, hsp⟩ = .paged cap) ∧
    { cid := .prod a.val idx, val := valId, reg := ⟨sp, 0, sz⟩ } ∈ canonicalCopies
  no_right_prod_canonical : ∀ (b : Fin v.numActs) (valId sp sz : Nat),
    cut.isLeft b = false →
    (valId, sp, sz) ∈ (v.acts b).outputs →
    ∀ c ∈ canonicalCopies, (c.val, c.reg.space) ≠ (valId, sp)
  canonical_mandatory : ∀ c ∈ canonicalCopies,
    (c.val, c.reg.space) ∈ v.requiredOutputs ∨
    ∃ b : Fin v.numActs, cut.isLeft b = false ∧ (c.val, c.reg.space) ∈ (v.acts b).inputs

private theorem mem_makeProdCopies_slot (act : Nat) (outSpecs : List (Nat × Nat × Nat))
    (outRegs : List Region)
    (hmatch : outRegionsMatchBool outSpecs outRegs = true) :
    ∀ c ∈ makeProdCopies act ((outSpecs.map (·.1)).zip outRegs),
      ∃ idx valId sp sz,
        outSpecs[idx]? = some (valId, sp, sz) ∧
        c.cid = .prod act idx ∧ c.val = valId ∧ c.reg.space = sp ∧ c.reg.len = sz := by
  simp only [outRegionsMatchBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hmatch
  rcases hmatch with ⟨hlen, hall⟩
  intro c hc
  simp only [makeProdCopies, List.mem_map] at hc
  rcases hc with ⟨⟨idx, ⟨valId, reg⟩⟩, hzip, rfl⟩
  have hlen_zip : ((outSpecs.map (·.1)).zip outRegs).length = outSpecs.length := by
    simp [List.length_zip, hlen]
  have hmem_idx : idx < ((outSpecs.map (·.1)).zip outRegs).length :=
    List.mem_range.mp (List.of_mem_zip hzip).1
  have hlt_specs : idx < outSpecs.length := by omega
  have hlt_regs : idx < outRegs.length := by omega
  -- Prove by indexing into zip that (idx, (valId, reg)) matches outSpecs[idx] and outRegs[idx]
  have hzip_get : ∀ {α β : Type} (xs : List α) (ys : List β) (p : α × β),
      p ∈ xs.zip ys → ∃ k : Nat, xs[k]? = some p.1 ∧ ys[k]? = some p.2 := by
    intro α β xs ys p hp
    induction xs generalizing ys with
    | nil => simp at hp
    | cons x xs ih =>
      cases ys with
      | nil => simp at hp
      | cons y ys =>
        simp only [List.zip_cons_cons, List.mem_cons] at hp
        rcases hp with rfl | hp
        · exact ⟨0, rfl, rfl⟩
        · rcases ih ys hp with ⟨k, hx, hy⟩
          exact ⟨k + 1, hx, hy⟩
  rcases hzip_get (List.range ((outSpecs.map (·.1)).zip outRegs).length)
      ((outSpecs.map (·.1)).zip outRegs) (idx, (valId, reg)) hzip with ⟨k, hk1, hk2⟩
  have hkeq : k = idx := by
    have hlt_k : k < ((outSpecs.map (·.1)).zip outRegs).length := by
      cases hk : (List.range ((outSpecs.map (·.1)).zip outRegs).length)[k]? with
      | none => rw [hk] at hk1; cases hk1
      | some v =>
        by_cases hlt : k < ((outSpecs.map (·.1)).zip outRegs).length
        · exact hlt
        · rw [List.getElem?_eq_none (by simp; omega)] at hk; cases hk
    rw [List.getElem?_eq_getElem (by simp; omega)] at hk1
    simp only [List.getElem_range, Option.some.injEq] at hk1
    exact hk1
  subst hkeq
  have hget_spec : outSpecs[k]? = some outSpecs[k] := List.getElem?_eq_getElem hlt_specs
  have hget_reg : outRegs[k]? = some outRegs[k] := List.getElem?_eq_getElem hlt_regs
  have hzip_k : ((outSpecs.map (·.1)).zip outRegs)[k]? = some ((outSpecs[k]).1, outRegs[k]) := by
    rw [List.getElem?_eq_getElem (by simp [List.length_zip, hlen]; omega)]
    simp [List.getElem_zip, List.getElem_map]
  rw [hzip_k] at hk2
  injection hk2 with hpair
  injection hpair with hv_eq hr_eq
  have hmem_pair : (outSpecs[k], outRegs[k]) ∈ outSpecs.zip outRegs := by
    have hk_zip : k < (outSpecs.zip outRegs).length := by simp [List.length_zip, hlen]; omega
    have hmem := List.getElem_mem hk_zip
    simpa [List.getElem_zip] using hmem
  have hok := hall (outSpecs[k], outRegs[k]) hmem_pair
  rcases hsp_eq : outSpecs[k] with ⟨v0, sp0, sz0⟩
  rw [hsp_eq] at hget_spec hv_eq hok
  exact ⟨k, v0, sp0, sz0, hget_spec, rfl, hv_eq.symm, by rw [← hr_eq]; exact hok.1, by rw [← hr_eq]; exact hok.2⟩

private def CopyOriginLeft {h : Hardware} (v : Variant h) (cut : BarrierCut v) (s : State) : Prop :=
  (∀ c ∈ s.liveCopies,
    c ∈ v.initCopies ∨
    ∃ (a : Fin v.numActs) (idx valId sp sz : Nat),
      cut.isLeft a = true ∧ (v.acts a).outputs[idx]? = some (valId, sp, sz) ∧
      c.cid = .prod a.val idx ∧ c.val = valId ∧ c.reg.space = sp ∧ c.reg.len = sz) ∧
  (∀ inf ∈ s.inFlight,
    ∃ (ha : inf.act < v.numActs), cut.isLeft ⟨inf.act, ha⟩ = true ∧
      ∀ c ∈ makeProdCopies inf.act inf.outRes,
        ∃ (idx valId sp sz : Nat),
          (v.acts ⟨inf.act, ha⟩).outputs[idx]? = some (valId, sp, sz) ∧
          c.cid = .prod inf.act idx ∧ c.val = valId ∧ c.reg.space = sp ∧ c.reg.len = sz)

private theorem copyOriginLeft_exec {h : Hardware} {v : Variant h} (cut : BarrierCut v) :
    ∀ (cmds : List Cmd) (s s' : State),
      CopyOriginLeft v cut s →
      (∀ c ∈ cmds, match c with | .launch a _ _ _ => cut.memLeft a = true | _ => True) →
      exec h v s cmds = some s' →
      CopyOriginLeft v cut s' := by
  intro cmds
  induction cmds with
  | nil =>
    intro s s' horig _ hex
    simp only [exec, Option.some.injEq] at hex; subst hex; exact horig
  | cons c cs ih =>
    intro s s' horig hL hex
    simp only [exec] at hex
    cases hst : step h v s c with
    | none => simp [hst] at hex
    | some s1 =>
      simp only [hst] at hex
      have hL_c := hL c List.mem_cons_self
      have hL_cs : ∀ x ∈ cs, match x with | .launch a _ _ _ => cut.memLeft a = true | _ => True :=
        fun x hx => hL x (List.mem_cons_of_mem _ hx)
      have horig1 : CopyOriginLeft v cut s1 := by
        cases c with
        | launch a inB outR scrR =>
          simp only [step] at hst
          split at hst
          · rename_i ha
            split at hst
            · rename_i hcond
              cases hst
              simp only [BarrierCut.memLeft, ha, dite_true] at hL_c
              simp only [Bool.and_eq_true] at hcond
              have houtM := hcond.1.1.2
              refine ⟨horig.1, ?_⟩
              intro inf hinfm
              simp only [List.mem_cons] at hinfm
              rcases hinfm with rfl | hold
              · refine ⟨ha, hL_c, ?_⟩
                exact mem_makeProdCopies_slot a (v.acts ⟨a, ha⟩).outputs outR houtM
              · exact horig.2 inf hold
            · cases hst
          · cases hst
        | free cid =>
          simp only [step] at hst
          split at hst
          · cases hst
            exact ⟨fun c hc => horig.1 c (List.mem_filter.mp hc).1, horig.2⟩
          · cases hst
        | tick1 =>
          simp only [step] at hst; cases hst
          refine ⟨?_, ?_⟩
          · intro c hc
            simp only [List.mem_append, List.mem_flatMap, List.mem_filter, List.mem_map] at hc
            rcases hc with ⟨inf', ⟨⟨orig, horigM, rfl⟩, _⟩, hcp⟩ | hold
            · rcases horig.2 orig horigM with ⟨ha, hleft, hprods⟩
              rcases hprods c hcp with ⟨idx, valId, sp, sz, hslot, hcid, hv, hsp, hsz⟩
              exact Or.inr ⟨⟨orig.act, ha⟩, idx, valId, sp, sz, hleft, hslot, hcid, hv, hsp, hsz⟩
            · exact horig.1 c hold
          · intro inf' hinf'
            simp only [List.mem_filter, List.mem_map] at hinf'
            rcases hinf' with ⟨⟨orig, horigM, rfl⟩, _⟩
            exact horig.2 orig horigM
      exact ih s1 s' horig1 hL_cs hex

private theorem unproduced_absent_along_right {h : Hardware} {v : Variant h} (cut : BarrierCut v)
    (valId sp : Nat)
    (hnoProd : ∀ (b : Fin v.numActs) (sz : Nat), cut.isLeft b = false → (valId, sp, sz) ∉ (v.acts b).outputs) :
    ∀ (cmds : List Cmd) (s sEnd : State),
      (∀ c ∈ cmds, match c with | .launch b _ _ _ => cut.memRight b = true | _ => True) →
      (∀ c ∈ s.liveCopies, (c.val, c.reg.space) ≠ (valId, sp)) →
      (∀ inf ∈ s.inFlight, ∀ c ∈ makeProdCopies inf.act inf.outRes, (c.val, c.reg.space) ≠ (valId, sp)) →
      (∀ inf ∈ s.inFlight, ∀ ha : inf.act < v.numActs, (valId, sp) ∉ (v.acts ⟨inf.act, ha⟩).inputs) →
      exec h v s cmds = some sEnd →
      (∀ c ∈ sEnd.liveCopies, (c.val, c.reg.space) ≠ (valId, sp)) ∧
      (∀ b : Fin v.numActs, cut.isLeft b = false → (valId, sp) ∈ (v.acts b).inputs →
        b.val ∉ s.done → b.val ∉ sEnd.done) := by
  intro cmds
  induction cmds with
  | nil =>
    intro s sEnd _ hlive _ _ hex
    simp only [exec, Option.some.injEq] at hex; subst hex
    exact ⟨hlive, fun _ _ _ hnd => hnd⟩
  | cons c cs ih =>
    intro s sEnd hR hlive hinf hnoRead hex
    simp only [exec] at hex
    cases hst : step h v s c with
    | none => simp [hst] at hex
    | some s1 =>
      simp only [hst] at hex
      have hR_c := hR c List.mem_cons_self
      have hR_cs : ∀ x ∈ cs, match x with | .launch b _ _ _ => cut.memRight b = true | _ => True :=
        fun x hx => hR x (List.mem_cons_of_mem _ hx)
      cases c with
      | launch b inB outR scrR =>
        simp only [step] at hst
        split at hst
        · rename_i hb
          split at hst
          · rename_i hcond
            cases hst
            simp only [BarrierCut.memRight, hb, dite_true, Bool.not_eq_true'] at hR_c
            simp only [Bool.and_eq_true] at hcond
            have hbind := hcond.1.1.1.1.2
            have houtM := hcond.1.1.2
            have hb_not_reads : (valId, sp) ∉ (v.acts ⟨b, hb⟩).inputs := by
              intro hin
              simp only [bindingsValidBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
                List.any_eq_true] at hbind
              have hmem_zip : ∃ cid, ((valId, sp), cid) ∈ (v.acts ⟨b, hb⟩).inputs.zip inB := by
                have hgen : ∀ {α β : Type} (xs : List α) (ys : List β) (x : α),
                    xs.length = ys.length → x ∈ xs → ∃ y, (x, y) ∈ xs.zip ys := by
                  intro α β xs ys x hlen hx
                  induction xs generalizing ys with
                  | nil => cases hx
                  | cons u us ih2 =>
                    cases ys with
                    | nil => simp at hlen
                    | cons w ws =>
                      simp only [List.length_cons, Nat.succ.injEq] at hlen
                      simp only [List.mem_cons] at hx
                      rcases hx with rfl | hmem
                      · exact ⟨w, List.mem_cons_self⟩
                      · rcases ih2 ws hlen hmem with ⟨y, hy⟩
                        exact ⟨y, List.mem_cons_of_mem _ hy⟩
                exact hgen (v.acts ⟨b, hb⟩).inputs inB (valId, sp) hbind.1 hin
              rcases hmem_zip with ⟨cid, hzip⟩
              rcases hbind.2 ((valId, sp), cid) hzip with ⟨cp, hcp, hok⟩
              exact hlive cp hcp (Prod.ext hok.1.2 hok.2)
            let newInf : InFlight := {
              act := b, rem := (v.acts ⟨b, hb⟩).dur, pinned := inB,
              outRes := ((v.acts ⟨b, hb⟩).outputs.map (·.1)).zip outR, scratch := scrR
            }
            have hinf1 : ∀ inf ∈ newInf :: s.inFlight,
                ∀ x ∈ makeProdCopies inf.act inf.outRes, (x.val, x.reg.space) ≠ (valId, sp) := by
              intro inf hinfm x hx
              simp only [List.mem_cons] at hinfm
              rcases hinfm with rfl | hold
              · rcases mem_makeProdCopies_slot b (v.acts ⟨b, hb⟩).outputs outR houtM x hx with
                  ⟨idx, v0, sp0, sz0, hslot, _, hv0, hsp0, _⟩
                intro hpair
                injection hpair with hv_eq hsp_eq
                have hmem_out : (v0, sp0, sz0) ∈ (v.acts ⟨b, hb⟩).outputs :=
                  List.mem_of_getElem? hslot
                rw [← hv0, hv_eq, ← hsp0, hsp_eq] at hmem_out
                exact hnoProd ⟨b, hb⟩ sz0 hR_c hmem_out
              · exact hinf inf hold x hx
            have hnoRead1 : ∀ inf ∈ newInf :: s.inFlight, ∀ ha : inf.act < v.numActs,
                (valId, sp) ∉ (v.acts ⟨inf.act, ha⟩).inputs := by
              intro inf hinfm ha
              simp only [List.mem_cons] at hinfm
              rcases hinfm with rfl | hold
              · exact hb_not_reads
              · exact hnoRead inf hold ha
            exact ih { s with inFlight := newInf :: s.inFlight } sEnd hR_cs hlive hinf1 hnoRead1 hex
          · cases hst
        · cases hst
      | free cid =>
        simp only [step] at hst
        split at hst
        · cases hst
          have hlive1 : ∀ c ∈ s.liveCopies.filter (fun c => c.cid != cid), (c.val, c.reg.space) ≠ (valId, sp) :=
            fun c hc => hlive c (List.mem_filter.mp hc).1
          exact ih { s with liveCopies := s.liveCopies.filter (fun c => c.cid != cid) } sEnd hR_cs hlive1 hinf hnoRead hex
        · cases hst
      | tick1 =>
        simp only [step] at hst; cases hst
        let fin := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
        let run := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
        have hlive1 : ∀ c ∈ fin.flatMap (fun inf => makeProdCopies inf.act inf.outRes) ++ s.liveCopies,
            (c.val, c.reg.space) ≠ (valId, sp) := by
          intro c hc
          simp only [fin, List.mem_append, List.mem_flatMap, List.mem_filter, List.mem_map] at hc
          rcases hc with ⟨_, ⟨⟨orig, horig, rfl⟩, _⟩, hcp⟩ | hold
          · exact hinf orig horig c hcp
          · exact hlive c hold
        have hinf1 : ∀ inf ∈ run,
            ∀ x ∈ makeProdCopies inf.act inf.outRes, (x.val, x.reg.space) ≠ (valId, sp) := by
          intro inf hinfm x hx
          simp only [run, List.mem_filter, List.mem_map] at hinfm
          rcases hinfm with ⟨⟨orig, horig, rfl⟩, _⟩
          exact hinf orig horig x hx
        have hnoRead1 : ∀ inf ∈ run, ∀ ha : inf.act < v.numActs,
            (valId, sp) ∉ (v.acts ⟨inf.act, ha⟩).inputs := by
          intro inf hinfm ha
          simp only [run, List.mem_filter, List.mem_map] at hinfm
          rcases hinfm with ⟨⟨orig, horig, rfl⟩, _⟩
          exact hnoRead orig horig ha
        have hrec := ih _ sEnd hR_cs hlive1 hinf1 hnoRead1 hex
        refine ⟨hrec.1, ?_⟩
        intro b' hb' hin hnd
        have hnd1 : b'.val ∉ fin.map (·.act) ++ s.done := by
          simp only [fin, List.mem_append, List.mem_map, List.mem_filter, not_or]
          refine ⟨?_, hnd⟩
          rintro ⟨_, ⟨⟨orig, horig, rfl⟩, _⟩, hact⟩
          have hlt : orig.act < v.numActs := hact ▸ b'.isLt
          have hfin_eq : (⟨orig.act, hlt⟩ : Fin v.numActs) = b' := Fin.ext hact
          exact hnoRead orig horig hlt (hfin_eq ▸ hin)
        exact hrec.2 b' hb' hin hnd1

/-- Single-point paged Bellman degeneration (`barrier_unique_interface_bellman`):
    under `UniquePagedCutSpec` (unique physical source & slot in paged memory, no initial alias,
    mandatory cut values not produced by B), EVERY barrier-normalized plan meets at the EXACT SAME
    canonical interface `spec.canonicalCopies` up to `StatePermEq`, collapsing `min_L` to scalar addition. -/
theorem barrier_unique_interface_bellman {h : Hardware} {v : Variant h} (hv : ValidVariant v)
    (cut : BarrierCut v) (spec : UniquePagedCutSpec v cut) :
    ∀ (tA tFree tB : List Cmd),
      IsBarrierNormPlan h v cut tA tFree tB →
      ∃ sCut : State,
        exec h v (initState v) (tA ++ tFree) = some sCut ∧
        StatePermEq sCut (reconstructBarrierState v cut spec.canonicalCopies) ∧
        CompletesFrom h v (reconstructBarrierState v cut spec.canonicalCopies) tB := by
  intro tA tFree tB hnorm
  rcases hnorm with ⟨hLA, hFr, hRB, sA, sCut, sEnd, hexA, hexFree, hexB, hgoalEnd,
    _, hinfCut, _, hdoneCut, hifaceCut⟩
  have hexCut : exec h v (initState v) (tA ++ tFree) = some sCut := by
    rw [exec_append, hexA]; exact hexFree
  have hwfCut : WFState v sCut := exec_wf (wf_initState hv) hexCut
  have hL_all : ∀ c ∈ tA ++ tFree, match c with | .launch a _ _ _ => cut.memLeft a = true | _ => True := by
    intro c hc
    rcases List.mem_append.mp hc with h1 | h2
    · exact hLA c h1
    · have hf := hFr c h2
      cases c with
      | free _ => trivial
      | launch _ _ _ _ => cases hf
      | tick1 => cases hf
  have horigInit : CopyOriginLeft v cut (initState v) :=
    ⟨fun c hc => Or.inl hc, fun _ hinf => by simp [initState] at hinf⟩
  have horigCut : CopyOriginLeft v cut sCut :=
    copyOriginLeft_exec cut (tA ++ tFree) (initState v) sCut horigInit hL_all hexCut
  have hsub_canon : ∀ c ∈ sCut.liveCopies, c ∈ spec.canonicalCopies := by
    intro c hc
    have hif := hifaceCut c hc
    rcases horigCut.1 c hc with hinit | ⟨a, idx, valId, sp, sz, hleft, hslot, hcid, hval, hsp, hsz⟩
    · exact spec.init_sub_canonical c hinit hif
    · rw [hval, hsp] at hif
      rcases spec.left_prod_sub_canonical a idx valId sp sz hleft hslot hif with
        ⟨⟨hsp_lt, cap, hmk⟩, hmemCanon⟩
      have hfit : c.reg.fitsBool h = true := by
        have hmv := hwfCut.mem_valid
        simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hmv
        exact hmv.1.1 c.reg (List.mem_append_left _ (List.mem_map.mpr ⟨c, hc, rfl⟩))
      have hbase0 : c.reg.base = 0 := by
        simp only [Region.fitsBool, hsp, hsp_lt, dite_true, hmk, Bool.and_eq_true, beq_iff_eq] at hfit
        exact hfit.1
      have hceq : c = { cid := .prod a.val idx, val := valId, reg := ⟨sp, 0, sz⟩ } := by
        cases c with
        | mk cid val reg =>
          cases reg with
          | mk r_sp r_base r_len =>
            dsimp only at hcid hval hsp hsz hbase0
            subst hcid; subst hval; subst hsp; subst hsz; subst hbase0
            rfl
      rw [hceq]
      exact hmemCanon
  have hcanon_sub : ∀ c ∈ spec.canonicalCopies, c ∈ sCut.liveCopies := by
    intro c hc
    have hexPair : ∃ x ∈ sCut.liveCopies, (x.val, x.reg.space) = (c.val, c.reg.space) := by
      apply Classical.byContradiction
      intro hno
      have hnone : ∀ x ∈ sCut.liveCopies, (x.val, x.reg.space) ≠ (c.val, c.reg.space) :=
        fun x hx heq => hno ⟨x, hx, heq⟩
      have hnoProd : ∀ (b : Fin v.numActs) (sz : Nat), cut.isLeft b = false →
          (c.val, c.reg.space, sz) ∉ (v.acts b).outputs := by
        intro b sz hb hout
        exact spec.no_right_prod_canonical b c.val c.reg.space sz hb hout c hc rfl
      have habs := unproduced_absent_along_right cut c.val c.reg.space hnoProd
        tB sCut sEnd hRB hnone
        (fun inf hinf => by simp [hinfCut] at hinf)
        (fun inf hinf => by simp [hinfCut] at hinf)
        hexB
      rcases spec.canonical_mandatory c hc with hreq | ⟨b, hbR, hbin⟩
      · simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.any_eq_true,
          beq_iff_eq] at hgoalEnd
        rcases hgoalEnd.2 (c.val, c.reg.space) hreq with ⟨x, hx, hok⟩
        exact habs.1 x hx (Prod.ext hok.1 hok.2)
      · have hbNotDone : b.val ∉ sCut.done := by
          rw [hdoneCut]
          simp [BarrierCut.memLeft, b.isLt, hbR]
        have hbNotEnd := habs.2 b hbR hbin hbNotDone
        simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.contains_eq_mem,
          decide_eq_true_eq] at hgoalEnd
        exact hbNotEnd (hgoalEnd.1.1 b.val (List.mem_range.mpr b.isLt))
    rcases hexPair with ⟨x, hxCut, hpair⟩
    have hxCanon : x ∈ spec.canonicalCopies := hsub_canon x hxCut
    have huniq : ∀ l : List LiveCopy, (l.map (fun y => (y.val, y.reg.space))).Nodup →
        ∀ {u w : LiveCopy}, u ∈ l → w ∈ l → (u.val, u.reg.space) = (w.val, w.reg.space) → u = w := by
      intro l
      induction l with
      | nil => intro _ _ _ hu; cases hu
      | cons z zs ih =>
        intro hnd u w hu hw heq
        simp only [List.map_cons, List.nodup_cons] at hnd
        simp only [List.mem_cons] at hu hw
        rcases hu with rfl | hu
        · rcases hw with rfl | hw
          · rfl
          · exact absurd (List.mem_map.mpr ⟨w, hw, heq.symm⟩) hnd.1
        · rcases hw with rfl | hw
          · exact absurd (List.mem_map.mpr ⟨u, hu, heq⟩) hnd.1
          · exact ih hnd.2 hu hw heq
    have hxc : x = c := huniq spec.canonicalCopies spec.canonical_nodup hxCanon hc hpair
    exact hxc ▸ hxCut
  have nodup_of_map : ∀ {α β : Type} (f : α → β) {l : List α}, (l.map f).Nodup → l.Nodup := by
    intro α β f l
    induction l with
    | nil => intro _; exact List.nodup_nil
    | cons u us ih =>
      intro hnd
      simp only [List.map_cons, List.nodup_cons] at hnd
      exact List.nodup_cons.mpr ⟨fun hm => hnd.1 (List.mem_map.mpr ⟨u, hm, rfl⟩), ih hnd.2⟩
  have hndCut : sCut.liveCopies.Nodup := nodup_of_map LiveCopy.cid hwfCut.live_cids_nodup
  have hndCanon : spec.canonicalCopies.Nodup :=
    nodup_of_map (fun c => (c.val, c.reg.space)) spec.canonical_nodup
  have hlivePerm : sCut.liveCopies.Perm spec.canonicalCopies :=
    (List.perm_ext_iff_of_nodup hndCut hndCanon).mpr (fun c => ⟨hsub_canon c, hcanon_sub c⟩)
  have hperm : StatePermEq sCut (reconstructBarrierState v cut spec.canonicalCopies) := by
    refine ⟨?_, hlivePerm, by simp [reconstructBarrierState, hinfCut]⟩
    intro a
    rw [hdoneCut]
    simp only [reconstructBarrierState, leftActs, List.mem_filter, List.mem_range]
    constructor
    · intro hL
      refine ⟨?_, hL⟩
      simp only [BarrierCut.memLeft] at hL
      split at hL
      · assumption
      · cases hL
    · exact fun hp => hp.2
  have hpe := exec_perm_congruence (h := h) (v := v) tB hperm
  cases hexR : exec h v (reconstructBarrierState v cut spec.canonicalCopies) tB with
  | none =>
    have hnone := hpe.1
    simp [hexB, hexR] at hnone
  | some sEndR =>
    have hpermEnd := hpe.2 sEnd sEndR hexB hexR
    have hgoalR : IsGoal v sEndR := by
      unfold IsGoal at hgoalEnd ⊢
      rw [← isGoal_perm_congruence v hpermEnd]
      exact hgoalEnd
    exact ⟨sCut, hexCut, hperm, ⟨sEndR, hexR, hgoalR⟩⟩

/-- Astra's Bridge 1A multi-slot paged witness: a single left producer with two output slots
    emitting the same paged `(val, space)` yields two distinct physical interfaces with identical
    logical `(val, space)` sets, proving `UniquePagedCutSpec` must constrain output slots as well. -/
def pagedTwoSlotBarrier : Variant (H0 0 2) where
  numActs := 3
  acts := fun
    | ⟨0, _⟩ => {
      eng := .mat, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := []
      inputs := [], outputs := [(7, 1, 1), (7, 1, 1)], scratch := [] }
    | ⟨1, _⟩ => {
      eng := .vec, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [0]
      inputs := [], outputs := [], scratch := [] }
    | ⟨2, _⟩ => {
      eng := .dma, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [1]
      inputs := [(7, 1)], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

theorem one_producer_two_paged_interfaces :
    let h := H0 0 2
    let page : Region := ⟨1, 0, 1⟩
    let cutPrefix (dropSlot : Nat) : List Cmd :=
      [.launch 0 [] [page, page] [], .tick1, .free (.prod 0 dropSlot), .launch 1 [] [] [], .tick1]
    let cutState (keptSlot : Nat) : State :=
      ⟨2, [1, 0], [⟨.prod 0 keptSlot, 7, page⟩], []⟩
    let right (slot : Nat) : List Cmd := [.launch 2 [.prod 0 slot] [] [], .tick1]
    ValidVariant pagedTwoSlotBarrier ∧
    exec h pagedTwoSlotBarrier (initState pagedTwoSlotBarrier) (cutPrefix 1) = some (cutState 0) ∧
    exec h pagedTwoSlotBarrier (initState pagedTwoSlotBarrier) (cutPrefix 0) = some (cutState 1) ∧
    (cutState 0).liveCopies.map (fun c => (c.val, c.reg.space)) =
      (cutState 1).liveCopies.map (fun c => (c.val, c.reg.space)) ∧
    (observe h pagedTwoSlotBarrier (cutState 0) (right 0)).reachesGoal = true ∧
    (observe h pagedTwoSlotBarrier (cutState 1) (right 1)).reachesGoal = true ∧
    (observe h pagedTwoSlotBarrier (cutState 1) (right 0)).legal = false := by
  exact ⟨validVariant_of_check (by decide), by decide, by decide, rfl, by decide, by decide, by decide⟩

end Bridge1A

/-! ### 2. Bridge 1B: Homogeneous K-Stage Paged Pipeline Normalization & Frontier Recovery -/

section Bridge1B

/-- Homogeneous K-stage streaming tile pipeline on hardware `h`:
    - `n` independent isomorphic tiles, each a chain `(i, 0) → (i, 1) → ... → (i, K - 1)`;
    - stages map to pairwise distinct unit-capacity engines (`cap (eng r) = 1`);
    - single paged memory pool `pool` of capacity `poolCap` (tight or ample);
    - intermediate stage `r < K - 1` produces a unique paged output of size `outSize r` consumed
      exclusively by stage `r + 1` of the same tile;
    - terminal stage `K - 1` optionally produces an output (`hasFinalOut`), retained iff `keepFinal`. -/
structure PipeSpec (h : Hardware) where
  K : Nat
  hK : 0 < K
  n : Nat
  pool : Fin h.numSpaces
  poolCap : Nat
  pool_kind : h.memKind pool = .paged poolCap
  eng : Fin K → Engine
  eng_inj : ∀ r₁ r₂, eng r₁ = eng r₂ → r₁ = r₂
  eng_cap1 : ∀ r, h.cap (eng r) = 1
  dur : Fin K → Nat
  dur_pos : ∀ r, 0 < dur r
  outSize : Fin K → Nat
  hasFinalOut : Bool
  keepFinal : Bool
  keepFinal_implies_has : keepFinal = true → hasFinalOut = true
  noFinalOut_zero : hasFinalOut = false → outSize ⟨K - 1, Nat.sub_lt hK Nat.zero_lt_one⟩ = 0

def PipeSpec.stageOf {h : Hardware} (P : PipeSpec h) (a : Nat) : Fin P.K :=
  ⟨a % P.K, Nat.mod_lt a P.hK⟩

def PipeSpec.stageHasOut {h : Hardware} (P : PipeSpec h) (r : Fin P.K) : Bool :=
  decide (r.val + 1 < P.K) || P.hasFinalOut

def PipeSpec.stageOutReg {h : Hardware} (P : PipeSpec h) (r : Fin P.K) : Region where
  space := P.pool.val
  base := 0
  len := P.outSize r

def PipeSpec.actInBindings {h : Hardware} (P : PipeSpec h) (a : Nat) : List CopyId :=
  if a % P.K == 0 then [] else [.prod (a - 1) 0]

def PipeSpec.actOutRegs {h : Hardware} (P : PipeSpec h) (a : Nat) : List Region :=
  let r := P.stageOf a
  if P.stageHasOut r then [P.stageOutReg r] else []

def PipeSpec.actOutRes {h : Hardware} (P : PipeSpec h) (a : Nat) : List (Nat × Region) :=
  let r := P.stageOf a
  if P.stageHasOut r then [(a, P.stageOutReg r)] else []

/-- Canonical `LiveCopy` produced by action `a` in `PipeSpec P`. -/
def PipeSpec.prodCopy {h : Hardware} (P : PipeSpec h) (a : Nat) : LiveCopy where
  cid := .prod a 0
  val := a
  reg := P.stageOutReg (P.stageOf a)

/-- Compile a `PipeSpec h` into a Phase-1 `ExecModel` `Variant h`. -/
def PipeSpec.toVariant {h : Hardware} (P : PipeSpec h) : Variant h where
  numActs := P.K * P.n
  acts := fun ⟨a, _⟩ =>
    let r := P.stageOf a
    {
      eng := P.eng r
      dur := P.dur r
      dur_pos := P.dur_pos r
      ctrlPreds := if r.val == 0 then [] else [a - 1]
      inputs := if r.val == 0 then [] else [(a - 1, P.pool.val)]
      outputs := if P.stageHasOut r then [(a, P.pool.val, P.outSize r)] else []
      scratch := []
    }
  initCopies := []
  requiredOutputs :=
    if P.keepFinal then
      (List.range P.n).map (fun i => (P.K * i + (P.K - 1), P.pool.val))
    else []

theorem PipeSpec.validVariant {h : Hardware} (P : PipeSpec h) : ValidVariant P.toVariant :=
  validVariant_of_nil_init P.toVariant rfl

/-- Macro-level operations for Bridge 1B: launch an action (with its uniquely determined bindings
    and paged placement) or advance 1 tick AND immediately execute all canonical frees for that tick. -/
inductive MacroOp where
  | launch (act : Nat)
  | tickAndClean
  deriving DecidableEq, Repr

/-- Deterministic cleanup `CopyId`s freed immediately when action `a` finishes:
    1. Its consumed intermediate input `.prod (a - 1) 0` (when `a % P.K > 0`);
    2. Its own optional terminal output `.prod a 0` (when `a % P.K = P.K - 1 ∧ hasFinalOut ∧ !keepFinal`). -/
def PipeSpec.cleanupCidsForAct {h : Hardware} (P : PipeSpec h) (a : Nat) : List CopyId :=
  (if a % P.K > 0 then [.prod (a - 1) 0] else []) ++
  (if a % P.K == P.K - 1 && P.hasFinalOut && !P.keepFinal then [.prod a 0] else [])

def PipeSpec.cleanupCidsForFinished {h : Hardware} (P : PipeSpec h) (fin : List InFlight) : List CopyId :=
  fin.flatMap (fun inf => P.cleanupCidsForAct inf.act)

def PipeSpec.cleanupForFinished {h : Hardware} (P : PipeSpec h) (fin : List InFlight) : List Cmd :=
  (P.cleanupCidsForFinished fin).map Cmd.free

/-- Expand a single macro-op at state `s` into concrete Phase-1 `ExecModel` commands. -/
def PipeSpec.expandMacroOp {h : Hardware} (P : PipeSpec h) (s : State) : MacroOp → List Cmd
  | .launch a => [.launch a (P.actInBindings a) (P.actOutRegs a) []]
  | .tickAndClean =>
    let fin := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
    .tick1 :: P.cleanupForFinished fin

def PipeSpec.macroStep {h : Hardware} (P : PipeSpec h) (s : State) (op : MacroOp) : Option State :=
  exec h P.toVariant s (P.expandMacroOp s op)

/-- Expand and execute a sequence of macro-ops into a flat `ExecModel` command trace and final state. -/
def PipeSpec.expandMacroTrace {h : Hardware} (P : PipeSpec h) :
    State → List MacroOp → Option (List Cmd × State)
  | s, [] => some ([], s)
  | s, op :: ops =>
    let cmds1 := P.expandMacroOp s op
    match exec h P.toVariant s cmds1 with
    | none => none
    | some s1 =>
      match P.expandMacroTrace s1 ops with
      | none => none
      | some (cmdsRest, sEnd) => some (cmds1 ++ cmdsRest, sEnd)

def countMacroTicks : List MacroOp → Nat
  | [] => 0
  | .tickAndClean :: rest => 1 + countMacroTicks rest
  | .launch _ :: rest => countMacroTicks rest

theorem expandMacroTrace_exec {h : Hardware} (P : PipeSpec h) :
    ∀ (ops : List MacroOp) (s sEnd : State) (cmds : List Cmd),
      P.expandMacroTrace s ops = some (cmds, sEnd) →
      exec h P.toVariant s cmds = some sEnd ∧ deltaTime cmds = countMacroTicks ops := by
  intro ops
  induction ops with
  | nil =>
    intro s sEnd cmds hex
    simp only [PipeSpec.expandMacroTrace, Option.some.injEq, Prod.mk.injEq] at hex
    rcases hex with ⟨rfl, rfl⟩
    exact ⟨rfl, rfl⟩
  | cons op ops ih =>
    intro s sEnd cmds hex
    simp only [PipeSpec.expandMacroTrace] at hex
    cases h1 : exec h P.toVariant s (P.expandMacroOp s op) with
    | none => simp [h1] at hex
    | some s1 =>
      simp only [h1] at hex
      cases h2 : P.expandMacroTrace s1 ops with
      | none => simp [h2] at hex
      | some p =>
        rcases p with ⟨cmdsRest, sEnd'⟩
        simp only [h2, Option.some.injEq, Prod.mk.injEq] at hex
        rcases hex with ⟨rfl, rfl⟩
        rcases ih s1 sEnd' cmdsRest h2 with ⟨hexRest, hdtRest⟩
        have hdt1 : deltaTime (P.expandMacroOp s op) = match op with | .launch _ => 0 | .tickAndClean => 1 := by
          cases op with
          | launch a => rfl
          | tickAndClean =>
            simp only [PipeSpec.expandMacroOp, PipeSpec.cleanupForFinished, deltaTime, deltaTime_map_free]
        refine ⟨by rw [exec_append, h1]; exact hexRest, ?_⟩
        rw [deltaTime_append, hdt1, hdtRest]
        cases op <;> simp [countMacroTicks]

/-- Exact liveness predicate for a cleaned macro-step state:
    action `a`'s copy should be live iff `a ∈ done` and either `a` is an intermediate stage whose
    immediate successor `a + 1` has not yet finished, or `a` is a required terminal output. -/
def PipeSpec.shouldBeLive {h : Hardware} (P : PipeSpec h) (s : State) (a : Nat) : Prop :=
  a < P.K * P.n ∧ a ∈ s.done ∧
  ((a % P.K + 1 < P.K ∧ (a + 1) ∉ s.done) ∨
   (a % P.K + 1 = P.K ∧ P.keepFinal = true))

/-- Cleaned macro-step state invariant for `PipeSpec P`. -/
structure IsCleanedPipeState {h : Hardware} (P : PipeSpec h) (s : State) : Prop where
  wf : WFState P.toVariant s
  done_valid : ∀ a ∈ s.done, a < P.K * P.n
  live_iff : ∀ c : LiveCopy, c ∈ s.liveCopies ↔ ∃ a, P.shouldBeLive s a ∧ c = P.prodCopy a
  inf_shape : ∀ inf ∈ s.inFlight,
    inf.pinned = P.actInBindings inf.act ∧
    inf.outRes = P.actOutRes inf.act ∧
    inf.scratch = [] ∧
    inf.rem ≤ P.dur (P.stageOf inf.act)

theorem isCleaned_initState {h : Hardware} (P : PipeSpec h) :
    IsCleanedPipeState P (initState P.toVariant) where
  wf := wf_initState P.validVariant
  done_valid := fun _ hm => by simp [initState] at hm
  live_iff := fun c => by
    simp [initState, PipeSpec.toVariant, PipeSpec.shouldBeLive]
  inf_shape := fun _ hm => by simp [initState] at hm

/-- Number of completed tiles on stage `r` in state `s`. -/
def doneCntStage {h : Hardware} (P : PipeSpec h) (s : State) (r : Fin P.K) : Nat :=
  ((List.range P.n).filter (fun i => s.done.contains (P.K * i + r.val))).length

private theorem pipe_act_decomp {h : Hardware} (P : PipeSpec h) {a : Nat} (ha : a < P.K * P.n) :
    a / P.K < P.n ∧ P.K * (a / P.K) + a % P.K = a := by
  have hdiv_lt : a / P.K < P.n := Nat.div_lt_of_lt_mul ha
  have hdm := Nat.div_add_mod a P.K
  exact ⟨hdiv_lt, hdm⟩

private theorem pipe_mul_add_div_mod {h : Hardware} (P : PipeSpec h) (i : Nat) (r : Fin P.K) :
    (P.K * i + r.val) / P.K = i ∧ (P.K * i + r.val) % P.K = r.val := by
  have h1 : (P.K * i + r.val) % P.K = r.val := by
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt r.isLt]
  have h2 : (P.K * i + r.val) / P.K = i := by
    rw [Nat.mul_add_div P.hK, Nat.div_eq_of_lt r.isLt, Nat.add_zero]
  exact ⟨h2, h1⟩

private theorem pipe_mul_add_lt {h : Hardware} (P : PipeSpec h) {i : Nat} (hi : i < P.n) (r : Fin P.K) :
    P.K * i + r.val < P.K * P.n := by
  have h1 : P.K * (i + 1) ≤ P.K * P.n := Nat.mul_le_mul_left P.K hi
  rw [Nat.mul_add, Nat.mul_one] at h1
  have hr := r.isLt
  omega

/-- Because stage engines are pairwise distinct and unit-capacity, at most ONE action per stage
    can be in-flight simultaneously in any `WFState` of `P.toVariant`. -/
theorem pipe_inFlight_stage_unique {h : Hardware} (P : PipeSpec h) {s : State}
    (hwf : WFState P.toVariant s) {inf₁ inf₂ : InFlight}
    (h1 : inf₁ ∈ s.inFlight) (h2 : inf₂ ∈ s.inFlight)
    (hstage : inf₁.act % P.K = inf₂.act % P.K) :
    inf₁ = inf₂ := by
  let r : Fin P.K := P.stageOf inf₁.act
  have hcap := hwf.engine_cap (P.eng r)
  rw [P.eng_cap1 r] at hcap
  simp only [inFlightOnEngine] at hcap
  let pred : InFlight → Bool := fun inf =>
    if ha : inf.act < P.toVariant.numActs then (P.toVariant.acts ⟨inf.act, ha⟩).eng == P.eng r else false
  have hm1 : inf₁ ∈ s.inFlight.filter pred := by
    refine List.mem_filter.mpr ⟨h1, ?_⟩
    have ha1 : inf₁.act < P.K * P.n := hwf.inFlight_valid inf₁ h1
    simp only [pred, PipeSpec.toVariant]
    split
    · simp [r]
    · contradiction
  have hm2 : inf₂ ∈ s.inFlight.filter pred := by
    refine List.mem_filter.mpr ⟨h2, ?_⟩
    have ha2 : inf₂.act < P.K * P.n := hwf.inFlight_valid inf₂ h2
    have hreq : P.stageOf inf₂.act = r := Fin.ext hstage.symm
    simp only [pred, PipeSpec.toVariant]
    split
    · simp [hreq]
    · contradiction
  cases hf : s.inFlight.filter pred with
  | nil => rw [hf] at hm1; cases hm1
  | cons x xs =>
    rw [hf] at hcap hm1 hm2
    cases xs with
    | nil =>
      simp only [List.mem_singleton] at hm1 hm2
      exact hm1.trans hm2.symm
    | cons _ _ =>
      simp at hcap

/-- Engine busy predicate for stage `r` equals `s.inFlight.any (·.act % P.K == r.val)`. -/
private theorem pipe_inFlightOnEngine_eq_zero_iff {h : Hardware} (P : PipeSpec h) {s : State}
    (hwf : WFState P.toVariant s) (r : Fin P.K) :
    inFlightOnEngine P.toVariant s (P.eng r) = 0 ↔
      ∀ inf ∈ s.inFlight, inf.act % P.K ≠ r.val := by
  simp only [inFlightOnEngine, List.length_eq_zero_iff, List.filter_eq_nil_iff]
  constructor
  · intro hall inf hinfm hst
    have hlt : inf.act < P.K * P.n := hwf.inFlight_valid inf hinfm
    have hnf := hall inf hinfm
    have hreq : P.stageOf inf.act = r := Fin.ext hst
    simp only [PipeSpec.toVariant] at hnf
    split at hnf
    · simp [hreq] at hnf
    · contradiction
  · intro hall inf hinfm
    have hlt : inf.act < P.K * P.n := hwf.inFlight_valid inf hinfm
    simp only [PipeSpec.toVariant]
    split
    · simp only [beq_iff_eq]
      intro heq
      have hreq := P.eng_inj (P.stageOf inf.act) r heq
      exact hall inf hinfm (congrArg Fin.val hreq)
    · contradiction

private theorem filter_diff_length {α : Type} (l : List α) (p q : α → Bool)
    (himp : ∀ x ∈ l, q x = true → p x = true) :
    (l.filter (fun x => p x && !q x)).length = (l.filter p).length - (l.filter q).length ∧
    (l.filter q).length ≤ (l.filter p).length := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    have hih := ih (fun y hy => himp y (List.mem_cons_of_mem _ hy))
    simp only [List.filter_cons]
    cases hp : p x <;> cases hq : q x
    · simp; exact hih
    · exfalso
      have := himp x List.mem_cons_self hq
      rw [hp] at this; cases this
    · simp only [Bool.not_false, Bool.and_true, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega
    · simp only [Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega

private theorem filter_prefix_length (n k : Nat) (p : Nat → Bool) (hk : k ≤ n)
    (hiff : ∀ i < n, p i = true ↔ i < k) :
    ((List.range n).filter p).length = k := by
  induction n generalizing k with
  | zero =>
    have : k = 0 := by omega
    subst this; simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append]
    by_cases hkn : k = n + 1
    · subst hkn
      have hpn : p n = true := (hiff n (by omega)).mpr (by omega)
      have hih := ih n (Nat.le_refl n) (fun i hi => by
        rw [hiff i (by omega)]; omega)
      simp [hpn, hih]
    · have hkle : k ≤ n := by omega
      have hpn : p n = false := by
        cases h : p n with
        | false => rfl
        | true =>
          have := (hiff n (by omega)).mp h
          omega
      have hih := ih k hkle (fun i hi => hiff i (by omega))
      simp [hpn, hih]

private theorem filter_add_one_length {α : Type} [DecidableEq α] (l : List α) (hnd : l.Nodup)
    (p q : α → Bool) (w : α) (hw : w ∈ l) (hpw : p w = false) (hqw : q w = true)
    (hother : ∀ x ∈ l, x ≠ w → q x = p x) :
    (l.filter q).length = (l.filter p).length + 1 := by
  induction l with
  | nil => cases hw
  | cons x xs ih =>
    simp only [List.nodup_cons] at hnd
    simp only [List.mem_cons] at hw
    simp only [List.filter_cons]
    rcases hw with rfl | hxs
    · have hsame : xs.filter q = xs.filter p :=
        list_filter_congr_bool xs q p (fun y hy =>
          hother y (List.mem_cons_of_mem _ hy) (fun heq => hnd.1 (heq ▸ hy)))
      simp [hpw, hqw, hsame]
    · have hne : x ≠ w := fun heq => hnd.1 (heq ▸ hxs)
      have hqx := hother x List.mem_cons_self hne
      have hih := ih hnd.2 hxs (fun y hy => hother y (List.mem_cons_of_mem _ hy))
      rw [hqx]
      cases p x <;> simp [hih]

private theorem nodup_of_map_local {α β : Type} (f : α → β) {l : List α} (h : (l.map f).Nodup) :
    l.Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at h
    exact List.nodup_cons.mpr ⟨fun hm => h.1 (List.mem_map.mpr ⟨x, hm, rfl⟩), ih h.2⟩

private theorem flatMap_flatMap_local {α β γ : Type} (l : List α) (f : α → List β) (g : β → List γ) :
    (l.flatMap f).flatMap g = l.flatMap (fun x => (f x).flatMap g) := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [List.flatMap_cons, List.flatMap_append, ih]

private theorem spaceUsed_flatMap_sum {α : Type} (l : List α) (f : α → List Region) (sp : Nat) :
    spaceUsed (l.flatMap f) sp = (l.map (fun x => spaceUsed (f x) sp)).sum := by
  induction l with
  | nil => simp [spaceUsed]
  | cons x xs ih =>
    simp only [List.flatMap_cons, spaceUsed_append, List.map_cons, List.sum_cons, ih]

private theorem spaceUsed_const_reg {α : Type} (l : List α) (r : Region) (sp : Nat)
    (hsp : r.space = sp) :
    spaceUsed (l.map (fun _ => r)) sp = l.length * r.len := by
  induction l with
  | nil => simp [spaceUsed]
  | cons _ xs ih =>
    simp only [List.map_cons, spaceUsed_cons, hsp, beq_self_eq_true, ↓reduceIte, ih,
      List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

private theorem sum_single_fin {K : Nat} (r0 : Fin K) (val : Nat) :
    ((List.finRange K).map (fun r => if r.val == r0.val then val else 0)).sum = val := by
  have hgen : ∀ (l : List (Fin K)), l.Nodup → r0 ∈ l →
      (l.map (fun r => if r.val == r0.val then val else 0)).sum = val := by
    intro l
    induction l with
    | nil => intro _ hm; cases hm
    | cons x xs ih =>
      intro hnd hm
      simp only [List.nodup_cons] at hnd
      simp only [List.mem_cons] at hm
      simp only [List.map_cons, List.sum_cons]
      rcases hm with hxr | hxs
      · subst hxr
        have hzero : (xs.map (fun r => if r.val == r0.val then val else 0)).sum = 0 := by
          have hgen0 : ∀ (ys : List (Fin K)), (∀ y ∈ ys, y ≠ r0) →
              (ys.map (fun r => if r.val == r0.val then val else 0)).sum = 0 := by
            intro ys
            induction ys with
            | nil => intro _; rfl
            | cons y ys ih0 =>
              intro hne
              have hy : (y.val == r0.val) = false :=
                beq_false_of_ne (fun he => hne y List.mem_cons_self (Fin.ext he))
              simp only [List.map_cons, List.sum_cons, hy, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
              exact ih0 (fun z hz => hne z (List.mem_cons_of_mem _ hz))
          exact hgen0 xs (fun y hy heq => hnd.1 (heq ▸ hy))
        simp only [beq_self_eq_true, ↓reduceIte, hzero, Nat.add_zero]
      · have hne : (x.val == r0.val) = false :=
          beq_false_of_ne (fun he => hnd.1 ((Fin.ext he).symm ▸ hxs))
        simp only [hne, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        exact ih hnd.2 hxs
  exact hgen (List.finRange K) (List.nodup_finRange K) (List.mem_finRange r0)

private theorem doneCntStage_mono {h : Hardware} (P : PipeSpec h) {s : State}
    (hwf : WFState P.toVariant s) (r : Fin P.K) (hr : r.val + 1 < P.K) :
    ∀ i ∈ List.range P.n,
      s.done.contains (P.K * i + (r.val + 1)) = true →
      s.done.contains (P.K * i + r.val) = true := by
  intro i hi hdone1
  have hilt : i < P.n := List.mem_range.mp hi
  have hlt1 : P.K * i + (r.val + 1) < P.toVariant.numActs :=
    pipe_mul_add_lt P hilt ⟨r.val + 1, hr⟩
  have hmem1 : P.K * i + (r.val + 1) ∈ s.done := List.contains_iff_mem.mp hdone1
  have hpred : P.K * i + r.val ∈ (P.toVariant.acts ⟨P.K * i + (r.val + 1), hlt1⟩).ctrlPreds := by
    have hmod : (P.K * i + (r.val + 1)) % P.K = r.val + 1 :=
      (pipe_mul_add_div_mod P i ⟨r.val + 1, hr⟩).2
    have hne0 : (r.val + 1 == 0) = false := by simp
    simp only [PipeSpec.toVariant, PipeSpec.stageOf, hmod, hne0, Bool.false_eq_true, ↓reduceIte,
      List.mem_singleton]
    omega
  exact List.contains_iff_mem.mpr (hwf.preds_done _ hmem1 hlt1 _ hpred)

/-- Exact occupancy formula for ANY cleaned macro-step state `s` (even non-monotone!):
    `spaceUsed (occupiedRegions s) pool = Σ_{r<K-1} (c_r - c_{r+1}) b_r + Σ_{r<K} 1_{active_r} b_r + ρ c_{K-1} b_{K-1}`.
    This single identity drives BOTH exact memory preservation in rank-relabeling AND Astra's
    frontier occupancy formula `U(F)`. -/
theorem cleaned_spaceUsed_eq_formula {h : Hardware} (P : PipeSpec h) {s : State}
    (hcl : IsCleanedPipeState P s) :
    spaceUsed (occupiedRegions s) P.pool.val =
      ((List.finRange P.K).map (fun r =>
        if hr : r.val + 1 < P.K then
          (doneCntStage P s r - doneCntStage P s ⟨r.val + 1, hr⟩) * P.outSize r
        else 0)).sum +
      ((List.finRange P.K).map (fun r =>
        if s.inFlight.any (fun inf => inf.act % P.K == r.val) then P.outSize r else 0)).sum +
      (if P.keepFinal then
         doneCntStage P s ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩ *
           P.outSize ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩
       else 0) := by
  let stageLiveCopies : Fin P.K → List LiveCopy := fun r =>
    if hr : r.val + 1 < P.K then
      ((List.range P.n).filter (fun i =>
        s.done.contains (P.K * i + r.val) && !s.done.contains (P.K * i + (r.val + 1)))).map
        (fun i => P.prodCopy (P.K * i + r.val))
    else if P.keepFinal then
      ((List.range P.n).filter (fun i => s.done.contains (P.K * i + r.val))).map
        (fun i => P.prodCopy (P.K * i + r.val))
    else []
  let canonLive : List LiveCopy := (List.finRange P.K).flatMap stageLiveCopies
  have hcanon_nd : canonLive.Nodup := by
    have hstage_nd : ∀ r : Fin P.K, (stageLiveCopies r).Nodup := by
      intro r
      simp only [stageLiveCopies]
      split
      · apply List.Pairwise.map (fun i => P.prodCopy (P.K * i + r.val))
          (fun i j hne heq => by
            have hval := congrArg LiveCopy.val heq
            simp only [PipeSpec.prodCopy] at hval
            have hdiv := (pipe_mul_add_div_mod P i r).1
            have hdiv2 := (pipe_mul_add_div_mod P j r).1
            rw [hval] at hdiv
            exact hne (hdiv.symm.trans hdiv2))
          (List.nodup_range.filter _)
      · split
        · apply List.Pairwise.map (fun i => P.prodCopy (P.K * i + r.val))
            (fun i j hne heq => by
              have hval := congrArg LiveCopy.val heq
              simp only [PipeSpec.prodCopy] at hval
              have hdiv := (pipe_mul_add_div_mod P i r).1
              have hdiv2 := (pipe_mul_add_div_mod P j r).1
              rw [hval] at hdiv
              exact hne (hdiv.symm.trans hdiv2))
            (List.nodup_range.filter _)
        · exact List.nodup_nil
    have hstage_mem_mod : ∀ r c, c ∈ stageLiveCopies r → c.val % P.K = r.val := by
      intro r c hc
      simp only [stageLiveCopies] at hc
      split at hc
      · rcases List.mem_map.mp hc with ⟨i, _, rfl⟩
        exact (pipe_mul_add_div_mod P i r).2
      · split at hc
        · rcases List.mem_map.mp hc with ⟨i, _, rfl⟩
          exact (pipe_mul_add_div_mod P i r).2
        · cases hc
    have hgen : ∀ l : List (Fin P.K), l.Nodup → (l.flatMap stageLiveCopies).Nodup := by
      intro l
      induction l with
      | nil => intro _; exact List.nodup_nil
      | cons r rs ih =>
        intro hnd
        simp only [List.nodup_cons] at hnd
        simp only [List.flatMap_cons]
        rw [List.nodup_append]
        refine ⟨hstage_nd r, ih hnd.2, ?_⟩
        intro c1 hc1 c2 hc2 heq
        subst heq
        rcases List.mem_flatMap.mp hc2 with ⟨r', hr', hc2'⟩
        have hm1 := hstage_mem_mod r c1 hc1
        have hm2 := hstage_mem_mod r' c1 hc2'
        have hreq : r = r' := Fin.ext (hm1.symm.trans hm2)
        exact hnd.1 (hreq ▸ hr')
    exact hgen (List.finRange P.K) (List.nodup_finRange P.K)
  have hlive_perm : s.liveCopies.Perm canonLive := by
    apply (List.perm_ext_iff_of_nodup (nodup_of_map_local LiveCopy.cid hcl.wf.live_cids_nodup) hcanon_nd).mpr
    intro c
    rw [hcl.live_iff]
    simp only [canonLive, List.mem_flatMap, List.mem_finRange, true_and]
    constructor
    · rintro ⟨a, ⟨halt, hadone, hcase⟩, rfl⟩
      rcases pipe_act_decomp P halt with ⟨hi_lt, hdm⟩
      let r : Fin P.K := P.stageOf a
      refine ⟨r, ?_⟩
      simp only [stageLiveCopies]
      have harg : P.K * (a / P.K) + r.val = a := hdm
      rcases hcase with ⟨hrlt, hnotnext⟩ | ⟨hreq, hkeep⟩
      · have hrlt' : r.val + 1 < P.K := hrlt
        simp only [hrlt', dite_true, List.mem_map, List.mem_filter, List.mem_range,
          Bool.and_eq_true, Bool.not_eq_true', List.contains_eq_mem, decide_eq_true_eq,
          decide_eq_false_iff_not]
        have harg1 : P.K * (a / P.K) + (r.val + 1) = a + 1 := by omega
        exact ⟨a / P.K, ⟨hi_lt, by rw [harg]; exact hadone, by rw [harg1]; exact hnotnext⟩, by rw [harg]⟩
      · have hnotlt : ¬(r.val + 1 < P.K) := by change ¬(a % P.K + 1 < P.K); omega
        simp only [hnotlt, dite_false, hkeep, ↓reduceIte, List.mem_map, List.mem_filter,
          List.mem_range, List.contains_eq_mem, decide_eq_true_eq]
        exact ⟨a / P.K, ⟨hi_lt, by rw [harg]; exact hadone⟩, by rw [harg]⟩
    · rintro ⟨r, hcr⟩
      simp only [stageLiveCopies] at hcr
      split at hcr
      · rename_i hrlt
        rcases List.mem_map.mp hcr with ⟨i, hi, rfl⟩
        simp only [List.mem_filter, List.mem_range, Bool.and_eq_true, Bool.not_eq_true',
          List.contains_eq_mem, decide_eq_true_eq, decide_eq_false_iff_not] at hi
        refine ⟨P.K * i + r.val, ⟨pipe_mul_add_lt P hi.1 r, hi.2.1, Or.inl ?_⟩, rfl⟩
        have hmod := (pipe_mul_add_div_mod P i r).2
        refine ⟨by omega, ?_⟩
        have hadd : P.K * i + r.val + 1 = P.K * i + (r.val + 1) := by omega
        rw [hadd]; exact hi.2.2
      · rename_i hnotlt
        split at hcr
        · rename_i hkeep
          rcases List.mem_map.mp hcr with ⟨i, hi, rfl⟩
          simp only [List.mem_filter, List.mem_range, List.contains_eq_mem, decide_eq_true_eq] at hi
          refine ⟨P.K * i + r.val, ⟨pipe_mul_add_lt P hi.1 r, hi.2, Or.inr ?_⟩, rfl⟩
          have hmod := (pipe_mul_add_div_mod P i r).2
          exact ⟨by omega, hkeep⟩
        · cases hcr
  have hlive_sp : spaceUsed (s.liveCopies.map (·.reg)) P.pool.val =
      ((List.finRange P.K).map (fun r =>
        if hr : r.val + 1 < P.K then
          (doneCntStage P s r - doneCntStage P s ⟨r.val + 1, hr⟩) * P.outSize r
        else 0)).sum +
      (if P.keepFinal then
         doneCntStage P s ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩ *
           P.outSize ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩
       else 0) := by
    rw [spaceUsed_perm (hlive_perm.map LiveCopy.reg) P.pool.val]
    simp only [canonLive, List.map_flatMap, spaceUsed_flatMap_sum]
    have hterm : ∀ r : Fin P.K,
        spaceUsed ((stageLiveCopies r).map LiveCopy.reg) P.pool.val =
          (if hr : r.val + 1 < P.K then
             (doneCntStage P s r - doneCntStage P s ⟨r.val + 1, hr⟩) * P.outSize r
           else 0) +
          (if r.val == P.K - 1 then
             (if P.keepFinal then
                doneCntStage P s ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩ *
                  P.outSize ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩
              else 0)
           else 0) := by
      intro r
      simp only [stageLiveCopies]
      by_cases hr : r.val + 1 < P.K
      · have hneLast : (r.val == P.K - 1) = false := beq_false_of_ne (by omega)
        simp only [hr, dite_true, hneLast, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, List.map_map]
        have hconst : ∀ i, LiveCopy.reg (P.prodCopy (P.K * i + r.val)) = P.stageOutReg r := by
          intro i
          have hst : P.stageOf (P.K * i + r.val) = r := Fin.ext (pipe_mul_add_div_mod P i r).2
          simp [PipeSpec.prodCopy, hst]
        have hmap_eq : ((List.range P.n).filter (fun i =>
            s.done.contains (P.K * i + r.val) && !s.done.contains (P.K * i + (r.val + 1)))).map
            (LiveCopy.reg ∘ fun i => P.prodCopy (P.K * i + r.val)) =
          ((List.range P.n).filter (fun i =>
            s.done.contains (P.K * i + r.val) && !s.done.contains (P.K * i + (r.val + 1)))).map
            (fun _ => P.stageOutReg r) := by
          apply List.map_congr_left
          intro i _; exact hconst i
        rw [hmap_eq, spaceUsed_const_reg _ (P.stageOutReg r) P.pool.val rfl]
        have hdiff := (filter_diff_length (List.range P.n)
          (fun i => s.done.contains (P.K * i + r.val))
          (fun i => s.done.contains (P.K * i + (r.val + 1)))
          (doneCntStage_mono P hcl.wf r hr)).1
        rw [hdiff]; rfl
      · have hreq : r = ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩ := Fin.ext (by have := r.isLt; dsimp only; omega)
        have heqLast : (r.val == P.K - 1) = true := beq_iff_eq.mpr (by have := r.isLt; omega)
        simp only [hr, dite_false, heqLast, ↓reduceIte, Nat.zero_add]
        cases hk : P.keepFinal with
        | false => simp [spaceUsed]
        | true =>
          simp only [↓reduceIte, List.map_map]
          have hmap_eq : ((List.range P.n).filter (fun i => s.done.contains (P.K * i + r.val))).map
              (LiveCopy.reg ∘ fun i => P.prodCopy (P.K * i + r.val)) =
            ((List.range P.n).filter (fun i => s.done.contains (P.K * i + r.val))).map
              (fun _ => P.stageOutReg r) := by
            apply List.map_congr_left
            intro i _
            have hst : P.stageOf (P.K * i + r.val) = r := Fin.ext (pipe_mul_add_div_mod P i r).2
            simp [PipeSpec.prodCopy, hst]
          rw [hmap_eq, spaceUsed_const_reg _ (P.stageOutReg r) P.pool.val rfl, hreq]
          rfl
    have hmap_add : ∀ {α : Type} (l : List α) (f g : α → Nat),
        (l.map (fun x => f x + g x)).sum = (l.map f).sum + (l.map g).sum := by
      intro α l f g
      induction l with
      | nil => simp
      | cons x xs ih => simp [ih]; omega
    rw [List.map_congr_left (fun r _ => hterm r), hmap_add]
    congr 1
    exact sum_single_fin ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩ _
  -- In-flight occupancy part
  let stageInf : Fin P.K → List InFlight := fun r =>
    s.inFlight.filter (fun inf => inf.act % P.K == r.val)
  let canonInf : List InFlight := (List.finRange P.K).flatMap stageInf
  have hcanonInf_nd : canonInf.Nodup := by
    have hgen : ∀ l : List (Fin P.K), l.Nodup → (l.flatMap stageInf).Nodup := by
      intro l
      induction l with
      | nil => intro _; exact List.nodup_nil
      | cons r rs ih =>
        intro hnd
        simp only [List.nodup_cons] at hnd
        simp only [List.flatMap_cons]
        rw [List.nodup_append]
        refine ⟨(nodup_of_map_local InFlight.act hcl.wf.inFlight_nodup).filter _, ih hnd.2, ?_⟩
        intro x hx y hy heq
        subst heq
        rcases List.mem_filter.mp hx with ⟨_, hxm⟩
        rcases List.mem_flatMap.mp hy with ⟨r', hr', hy'⟩
        rcases List.mem_filter.mp hy' with ⟨_, hym⟩
        have hreq : r = r' := Fin.ext ((eq_of_beq hxm).symm.trans (eq_of_beq hym))
        exact hnd.1 (hreq ▸ hr')
    exact hgen (List.finRange P.K) (List.nodup_finRange P.K)
  have hinf_perm : s.inFlight.Perm canonInf := by
    apply (List.perm_ext_iff_of_nodup (nodup_of_map_local InFlight.act hcl.wf.inFlight_nodup) hcanonInf_nd).mpr
    intro inf
    simp only [canonInf, stageInf, List.mem_flatMap, List.mem_finRange, true_and, List.mem_filter,
      beq_iff_eq]
    constructor
    · intro hm
      exact ⟨P.stageOf inf.act, hm, rfl⟩
    · rintro ⟨_, hm, _⟩; exact hm
  have hinf_sp :
      spaceUsed (s.inFlight.flatMap (fun inf => inf.outRes.map (·.2) ++ inf.scratch)) P.pool.val =
      ((List.finRange P.K).map (fun r =>
        if s.inFlight.any (fun inf => inf.act % P.K == r.val) then P.outSize r else 0)).sum := by
    rw [spaceUsed_perm (perm_flatMap hinf_perm _) P.pool.val]
    simp only [canonInf, flatMap_flatMap_local, spaceUsed_flatMap_sum]
    congr 1
    apply List.map_congr_left
    intro r _
    cases hst : stageInf r with
    | nil =>
      have hany : s.inFlight.any (fun inf => inf.act % P.K == r.val) = false := by
        simp only [List.any_eq_false]
        intro inf hinfm hbe
        have hm : inf ∈ stageInf r := List.mem_filter.mpr ⟨hinfm, hbe⟩
        rw [hst] at hm; cases hm
      simp [hany, spaceUsed]
    | cons inf rest =>
      have hmem : inf ∈ stageInf r := by rw [hst]; exact List.mem_cons_self
      have hinfm : inf ∈ s.inFlight := (List.mem_filter.mp hmem).1
      have hmod : inf.act % P.K = r.val := eq_of_beq (List.mem_filter.mp hmem).2
      have hrest_nil : rest = [] := by
        cases rest with
        | nil => rfl
        | cons inf2 _ =>
          have hmem2 : inf2 ∈ stageInf r := by rw [hst]; exact List.mem_cons_of_mem _ List.mem_cons_self
          have hinf2m : inf2 ∈ s.inFlight := (List.mem_filter.mp hmem2).1
          have hmod2 : inf2.act % P.K = r.val := eq_of_beq (List.mem_filter.mp hmem2).2
          have heq := pipe_inFlight_stage_unique P hcl.wf hinfm hinf2m (hmod.trans hmod2.symm)
          have hnd : (stageInf r).Nodup :=
            (nodup_of_map_local InFlight.act hcl.wf.inFlight_nodup).filter _
          rw [hst] at hnd
          simp only [List.nodup_cons, List.mem_cons] at hnd
          exact absurd (Or.inl heq) hnd.1
      subst hrest_nil
      have hany : s.inFlight.any (fun x => x.act % P.K == r.val) = true :=
        List.any_eq_true.mpr ⟨inf, hinfm, beq_iff_eq.mpr hmod⟩
      rcases hcl.inf_shape inf hinfm with ⟨_, hout, hscr, _⟩
      have hst_eq : P.stageOf inf.act = r := Fin.ext hmod
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero,
        hout, hscr, List.append_nil, hany, ↓reduceIte, PipeSpec.actOutRes, hst_eq]
      cases hho : P.stageHasOut r with
      | true =>
        simp [PipeSpec.stageOutReg, spaceUsed]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte, List.map_nil, spaceUsed, List.filter_nil,
          List.foldl_nil]
        simp only [PipeSpec.stageHasOut, Bool.or_eq_false_iff, decide_eq_false_iff_not] at hho
        have hreq : r = ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩ := Fin.ext (by have := r.isLt; dsimp only; omega)
        rw [hreq, P.noFinalOut_zero hho.2]
  simp only [occupiedRegions, spaceUsed_append, hlive_sp, hinf_sp]
  omega

/-- Execute a list of unpinned `free` commands in any state (generalizes `exec_free_list`). -/
private theorem exec_free_list_unpinned {h : Hardware} {v : Variant h} :
    ∀ (cids : List CopyId) (s : State),
      cids.Nodup →
      (∀ cid ∈ cids, ∃ c ∈ s.liveCopies, c.cid = cid) →
      (∀ cid ∈ cids, ∀ inf ∈ s.inFlight, cid ∉ inf.pinned) →
      exec h v s (cids.map Cmd.free) =
        some { s with liveCopies := s.liveCopies.filter (fun c => !(cids.contains c.cid)) } := by
  intro cids
  induction cids with
  | nil =>
    intro s _ _ _
    simp only [List.map_nil, exec, List.contains_nil, Bool.not_false, list_filter_true_id]
  | cons cid rest ih =>
    intro s hnd hall hunpin
    simp only [List.nodup_cons] at hnd
    rcases hall cid List.mem_cons_self with ⟨cp, hcp, hcpid⟩
    have hnotPin : s.inFlight.any (fun inf => inf.pinned.contains cid) = false := by
      simp only [List.any_eq_false, List.contains_eq_mem, decide_eq_true_eq]
      exact hunpin cid List.mem_cons_self
    have hstep : step h v s (.free cid) =
        some { s with liveCopies := s.liveCopies.filter (fun c => c.cid != cid) } := by
      simp only [step, hnotPin, Bool.not_false, Bool.and_true]
      have hany : s.liveCopies.any (fun c => c.cid == cid) = true :=
        List.any_eq_true.mpr ⟨cp, hcp, by simp [hcpid]⟩
      simp [hany]
    simp only [List.map_cons, exec, hstep]
    have hrest : ∀ id' ∈ rest, ∃ c ∈ s.liveCopies.filter (fun c => c.cid != cid), c.cid = id' := by
      intro id' hid'
      rcases hall id' (List.mem_cons_of_mem _ hid') with ⟨c, hc, hcid⟩
      refine ⟨c, List.mem_filter.mpr ⟨hc, ?_⟩, hcid⟩
      simp only [bne_iff_ne, ne_eq]
      intro heq
      rw [hcid] at heq
      exact hnd.1 (heq ▸ hid')
    have hunpin' : ∀ id' ∈ rest, ∀ inf ∈ s.inFlight, id' ∉ inf.pinned :=
      fun id' hid' => hunpin id' (List.mem_cons_of_mem _ hid')
    rw [ih { s with liveCopies := s.liveCopies.filter (fun c => c.cid != cid) } hnd.2 hrest hunpin']
    congr 2
    rw [List.filter_filter]
    apply list_filter_congr_bool
    intro c _
    simp only [List.contains_cons, Bool.not_or, bne]
    have hsymm : (c.cid == cid) = (cid == c.cid) := by
      cases h1 : (c.cid == cid) <;> cases h2 : (cid == c.cid)
      · rfl
      · exact absurd (eq_of_beq h2).symm (ne_of_beq_false h1)
      · exact absurd (eq_of_beq h1).symm (ne_of_beq_false h2)
      · rfl
    rw [hsymm]
    cases (cid == c.cid) <;> simp

/-- `macroStep` on `.tickAndClean` ALWAYS succeeds from any cleaned state `s` and produces a
    cleaned state `s'` with exact tick+cleanup transitions. -/
theorem macroStep_tickAndClean_cleaned {h : Hardware} (P : PipeSpec h) {s : State}
    (hcl : IsCleanedPipeState P s) :
    let fin := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
    let run := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
    let cids := P.cleanupCidsForFinished fin
    let sMid : State := {
      clock := s.clock + 1
      done := fin.map (·.act) ++ s.done
      liveCopies := fin.flatMap (fun inf => makeProdCopies inf.act inf.outRes) ++ s.liveCopies
      inFlight := run
    }
    let s' : State := { sMid with liveCopies := sMid.liveCopies.filter (fun c => !(cids.contains c.cid)) }
    P.macroStep s .tickAndClean = some s' ∧ IsCleanedPipeState P s' := by
  intro fin run cids sMid s'
  have htick : step h P.toVariant s .tick1 = some sMid := rfl
  have hwfMid : WFState P.toVariant sMid := step_wf hcl.wf htick
  have hfin_orig : ∀ inf' ∈ fin, ∃ orig ∈ s.inFlight, inf' = { orig with rem := orig.rem - 1 } ∧ orig.rem = 1 := by
    intro inf' hm
    rcases List.mem_filter.mp hm with ⟨hmap, hrem0⟩
    rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
    have hpos := hcl.wf.inFlight_pos orig horig
    simp only [beq_iff_eq] at hrem0
    exact ⟨orig, horig, rfl, by omega⟩
  have hfin_nd : (fin.map (·.act)).Nodup := by
    have hmap : fin.map (·.act) = (s.inFlight.filter (fun inf => inf.rem - 1 == 0)).map (·.act) := by
      simp only [fin]
      induction s.inFlight with
      | nil => simp
      | cons x xs ih =>
        simp only [List.map_cons, List.filter_cons]
        cases (x.rem - 1 == 0) <;> simp [ih]
    rw [hmap]
    exact nodup_map_filter_act s.inFlight _ hcl.wf.inFlight_nodup
  have hcids_nd : cids.Nodup := by
    have hgen : ∀ l : List InFlight, (l.map (·.act)).Nodup →
        (l.flatMap (fun inf => P.cleanupCidsForAct inf.act)).Nodup := by
      intro l
      induction l with
      | nil => intro _; exact List.nodup_nil
      | cons x xs ih =>
        intro hnd
        simp only [List.map_cons, List.nodup_cons] at hnd
        simp only [List.flatMap_cons]
        rw [List.nodup_append]
        have hx_nd : (P.cleanupCidsForAct x.act).Nodup := by
          simp only [PipeSpec.cleanupCidsForAct]
          split <;> split
          · rename_i hpos hlast
            simp only [Bool.and_eq_true, beq_iff_eq] at hlast
            simp only [List.cons_append, List.nil_append, List.nodup_cons, List.mem_singleton,
              List.not_mem_nil, not_false_eq_true, List.nodup_nil, and_true]
            intro heq
            injection heq with hact _
            have hge1 : x.act ≥ 1 := by have := Nat.mod_le x.act P.K; omega
            omega
          · simp
          · simp
          · simp
        refine ⟨hx_nd, ih hnd.2, ?_⟩
        intro c1 hc1 c2 hc2 heq
        subst heq
        rcases List.mem_flatMap.mp hc2 with ⟨y, hy, hyc⟩
        have hne_act : x.act ≠ y.act := fun h => hnd.1 (List.mem_map.mpr ⟨y, hy, h.symm⟩)
        have hmem_case : ∀ a c, c ∈ P.cleanupCidsForAct a →
            (a % P.K > 0 ∧ c = .prod (a - 1) 0) ∨
            (a % P.K = P.K - 1 ∧ P.hasFinalOut = true ∧ P.keepFinal = false ∧ c = .prod a 0) := by
          intro a c hc
          simp only [PipeSpec.cleanupCidsForAct, List.mem_append] at hc
          rcases hc with h1 | h2
          · split at h1
            · rename_i hpos; simp only [List.mem_singleton] at h1; exact Or.inl ⟨hpos, h1⟩
            · cases h1
          · split at h2
            · rename_i hlast
              simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hlast
              simp only [List.mem_singleton] at h2
              exact Or.inr ⟨hlast.1.1, hlast.1.2, hlast.2, h2⟩
            · cases h2
        rcases hmem_case x.act c1 hc1 with ⟨hxpos, h1⟩ | ⟨hxlast, _, _, h1⟩
        · rcases hmem_case y.act c1 hyc with ⟨hypos, h2⟩ | ⟨hylast, _, _, h2⟩
          · rw [h1] at h2; injection h2 with hsub _
            have hxa : x.act ≥ 1 := by have := Nat.mod_le x.act P.K; omega
            have hya : y.act ≥ 1 := by have := Nat.mod_le y.act P.K; omega
            exact hne_act (by omega)
          · rw [h1] at h2; injection h2 with hsub _
            have hmod1 : (x.act - 1) % P.K = x.act % P.K - 1 := by
              have hdm := Nat.div_add_mod x.act P.K
              have heq1 : x.act - 1 = P.K * (x.act / P.K) + (x.act % P.K - 1) := by omega
              rw [heq1, Nat.mul_add_mod, Nat.mod_eq_of_lt (by have := Nat.mod_lt x.act P.hK; omega)]
            have hltK := Nat.mod_lt x.act P.hK
            rw [hsub] at hmod1
            omega
        · rcases hmem_case y.act c1 hyc with ⟨hypos, h2⟩ | ⟨hylast, _, _, h2⟩
          · rw [h1] at h2; injection h2 with hsub _
            have hmod2 : (y.act - 1) % P.K = y.act % P.K - 1 := by
              have hdm := Nat.div_add_mod y.act P.K
              have heq2 : y.act - 1 = P.K * (y.act / P.K) + (y.act % P.K - 1) := by omega
              rw [heq2, Nat.mul_add_mod, Nat.mod_eq_of_lt (by have := Nat.mod_lt y.act P.hK; omega)]
            have hltK := Nat.mod_lt y.act P.hK
            rw [← hsub] at hmod2
            omega
          · rw [h1] at h2; injection h2 with heqa _
            exact hne_act heqa
    exact hgen fin hfin_nd
  have hcids_mem : ∀ cid ∈ cids, ∃ c ∈ sMid.liveCopies, c.cid = cid := by
    intro cid hcid
    rcases List.mem_flatMap.mp hcid with ⟨inf', hinf', hca⟩
    rcases hfin_orig inf' hinf' with ⟨orig, horig, rfl, _⟩
    have hltOrig := hcl.wf.inFlight_valid orig horig
    simp only [PipeSpec.cleanupCidsForAct, List.mem_append] at hca
    rcases hca with h1 | h2
    · split at h1
      · rename_i hpos
        simp only [List.mem_singleton] at h1; subst h1
        have hpredMem : orig.act - 1 ∈ (P.toVariant.acts ⟨orig.act, hltOrig⟩).ctrlPreds := by
          have hne0 : (orig.act % P.K == 0) = false := beq_false_of_ne (by omega)
          simp [PipeSpec.toVariant, PipeSpec.stageOf, hne0]
        have hpredDone : orig.act - 1 ∈ s.done :=
          hcl.wf.preds_started orig horig hltOrig (orig.act - 1) hpredMem
        have hnotDoneOrig : orig.act ∉ s.done := hcl.wf.done_disjoint_inFlight orig horig
        have hpredMod : (orig.act - 1) % P.K = orig.act % P.K - 1 := by
          have hdm := Nat.div_add_mod orig.act P.K
          have heq1 : orig.act - 1 = P.K * (orig.act / P.K) + (orig.act % P.K - 1) := by omega
          rw [heq1, Nat.mul_add_mod, Nat.mod_eq_of_lt (by have := Nat.mod_lt orig.act P.hK; omega)]
        have hltK := Nat.mod_lt orig.act P.hK
        have hsh : P.shouldBeLive s (orig.act - 1) := by
          refine ⟨by change orig.act < P.K * P.n at hltOrig; omega, hpredDone, Or.inl ⟨by omega, ?_⟩⟩
          have hadd : orig.act - 1 + 1 = orig.act := by
            have := Nat.mod_le orig.act P.K; omega
          rw [hadd]; exact hnotDoneOrig
        have hliveOld : P.prodCopy (orig.act - 1) ∈ s.liveCopies :=
          (hcl.live_iff _).mpr ⟨orig.act - 1, hsh, rfl⟩
        exact ⟨P.prodCopy (orig.act - 1), List.mem_append_right _ hliveOld, rfl⟩
      · cases h1
    · split at h2
      · rename_i hlast
        simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hlast
        simp only [List.mem_singleton] at h2; subst h2
        rcases hcl.inf_shape orig horig with ⟨_, hout, _, _⟩
        have hho : P.stageHasOut (P.stageOf orig.act) = true := by
          simp [PipeSpec.stageHasOut, hlast.1.2]
        have hprodMem : P.prodCopy orig.act ∈ makeProdCopies orig.act orig.outRes := by
          simp [hout, PipeSpec.actOutRes, hho, makeProdCopies, PipeSpec.prodCopy]
        refine ⟨P.prodCopy orig.act, List.mem_append_left _ ?_, rfl⟩
        exact List.mem_flatMap.mpr ⟨{ orig with rem := orig.rem - 1 }, hinf', hprodMem⟩
      · cases h2
  have hcids_unpin : ∀ cid ∈ cids, ∀ inf' ∈ sMid.inFlight, cid ∉ inf'.pinned := by
    intro cid hcid infRun hrun hpin
    rcases List.mem_filter.mp hrun with ⟨hmap, _⟩
    rcases List.mem_map.mp hmap with ⟨origRun, horigRun, rfl⟩
    rcases hcl.inf_shape origRun horigRun with ⟨hpinRun, _, _, _⟩
    simp only [hpinRun, PipeSpec.actInBindings] at hpin
    split at hpin
    · cases hpin
    · rename_i hrunPos
      simp only [List.mem_singleton] at hpin
      rcases List.mem_flatMap.mp hcid with ⟨infFin, hinfFin, hca⟩
      rcases hfin_orig infFin hinfFin with ⟨origFin, horigFin, rfl, _⟩
      simp only [PipeSpec.cleanupCidsForAct, List.mem_append] at hca
      rcases hca with h1 | h2
      · split at h1
        · rename_i hfinPos
          simp only [List.mem_singleton] at h1
          rw [h1] at hpin
          injection hpin with hactEq _
          have hfinGe : origFin.act ≥ 1 := by have := Nat.mod_le origFin.act P.K; omega
          have hrunGe : origRun.act ≥ 1 := by
            have hne0 : origRun.act % P.K ≠ 0 := fun hz => hrunPos (beq_iff_eq.mpr hz)
            have := Nat.mod_le origRun.act P.K; omega
          have hsame : origFin.act = origRun.act := by omega
          have hdoneMid : origRun.act ∈ sMid.done :=
            List.mem_append_left _ (List.mem_map.mpr ⟨{ origFin with rem := origFin.rem - 1 }, hinfFin, hsame⟩)
          exact hwfMid.done_disjoint_inFlight { origRun with rem := origRun.rem - 1 } hrun hdoneMid
        · cases h1
      · split at h2
        · rename_i hlast
          simp only [Bool.and_eq_true, beq_iff_eq] at hlast
          simp only [List.mem_singleton] at h2
          rw [h2] at hpin
          injection hpin with hactEq _
          have hne0 : origRun.act % P.K ≠ 0 := fun hz => hrunPos (beq_iff_eq.mpr hz)
          have hmodRun : (origRun.act - 1) % P.K = origRun.act % P.K - 1 := by
            have hdm := Nat.div_add_mod origRun.act P.K
            have heq := Nat.mul_add_mod P.K (origRun.act / P.K) (origRun.act % P.K - 1)
            have h1' : origRun.act - 1 = P.K * (origRun.act / P.K) + (origRun.act % P.K - 1) := by omega
            rw [h1', heq, Nat.mod_eq_of_lt (by have := Nat.mod_lt origRun.act P.hK; omega)]
          have hltK := Nat.mod_lt origRun.act P.hK
          rw [← hactEq] at hmodRun
          omega
        · cases h2
  have hexClean : exec h P.toVariant sMid (cids.map Cmd.free) = some s' :=
    exec_free_list_unpinned cids sMid hcids_nd hcids_mem hcids_unpin
  have hmacro : P.macroStep s .tickAndClean = some s' := by
    simp only [PipeSpec.macroStep, PipeSpec.expandMacroOp, PipeSpec.cleanupForFinished, exec, htick]
    exact hexClean
  refine ⟨hmacro, ?_⟩
  have hwf' : WFState P.toVariant s' := exec_wf hwfMid hexClean
  have hdoneVal' : ∀ a ∈ s'.done, a < P.K * P.n := by
    intro a ha
    rcases List.mem_append.mp ha with hnew | hold
    · rcases List.mem_map.mp hnew with ⟨inf', hinf', rfl⟩
      rcases hfin_orig inf' hinf' with ⟨orig, horig, rfl, _⟩
      exact hcl.wf.inFlight_valid orig horig
    · exact hcl.done_valid a hold
  have hinfShape' : ∀ inf ∈ s'.inFlight,
      inf.pinned = P.actInBindings inf.act ∧ inf.outRes = P.actOutRes inf.act ∧
      inf.scratch = [] ∧ inf.rem ≤ P.dur (P.stageOf inf.act) := by
    intro inf hinfm
    rcases List.mem_filter.mp hinfm with ⟨hmap, _⟩
    rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
    rcases hcl.inf_shape orig horig with ⟨hp, ho, hs, hr⟩
    exact ⟨hp, ho, hs, by dsimp only; omega⟩
  have hliveIff' : ∀ c : LiveCopy, c ∈ s'.liveCopies ↔ ∃ a, P.shouldBeLive s' a ∧ c = P.prodCopy a := by
    intro c
    simp only [s', sMid, List.mem_filter, List.mem_append, List.mem_flatMap, Bool.not_eq_true',
      List.contains_eq_mem, decide_eq_false_iff_not]
    constructor
    · rintro ⟨hnew | hold, hnotFree⟩
      · rcases hnew with ⟨inf', hinf', hcp⟩
        rcases hfin_orig inf' hinf' with ⟨orig, horig, rfl, _⟩
        rcases hcl.inf_shape orig horig with ⟨_, hout, _, _⟩
        simp only [hout, PipeSpec.actOutRes] at hcp
        split at hcp
        · rename_i hho
          simp only [makeProdCopies, List.length_singleton, List.range_succ, List.range_zero,
            List.nil_append, List.zip_cons_cons, List.zip_nil_right, List.map_cons, List.map_nil,
            List.mem_singleton] at hcp
          subst hcp
          have hltOrig : orig.act < P.K * P.n := hcl.wf.inFlight_valid orig horig
          have hdoneOrig : orig.act ∈ fin.map (·.act) ++ s.done :=
            List.mem_append_left _ (List.mem_map.mpr ⟨{ orig with rem := orig.rem - 1 }, hinf', rfl⟩)
          refine ⟨orig.act, ⟨hltOrig, hdoneOrig, ?_⟩, rfl⟩
          by_cases hrlt : orig.act % P.K + 1 < P.K
          · left
            refine ⟨hrlt, ?_⟩
            intro hnextDone
            have hnextLt : orig.act + 1 < P.K * P.n := by
              rcases pipe_act_decomp P hltOrig with ⟨hi, hdm⟩
              have h1 := pipe_mul_add_lt P hi ⟨orig.act % P.K + 1, hrlt⟩
              dsimp only at h1; omega
            have hpredNext : orig.act ∈ (P.toVariant.acts ⟨orig.act + 1, hnextLt⟩).ctrlPreds := by
              have hmod : (orig.act + 1) % P.K = orig.act % P.K + 1 := by
                rcases pipe_act_decomp P hltOrig with ⟨_, hdm⟩
                have heq : orig.act + 1 = P.K * (orig.act / P.K) + (orig.act % P.K + 1) := by omega
                rw [heq, Nat.mul_add_mod, Nat.mod_eq_of_lt hrlt]
              have hne0 : (orig.act % P.K + 1 == 0) = false := by simp
              simp only [PipeSpec.toVariant, PipeSpec.stageOf, hmod, hne0, Bool.false_eq_true,
                ↓reduceIte, List.mem_singleton]
              omega
            rcases List.mem_append.mp hnextDone with hnextFin | hnextOld
            · rcases List.mem_map.mp hnextFin with ⟨infN, hinfN, hactN⟩
              rcases hfin_orig infN hinfN with ⟨origN, horigN, rfl, _⟩
              dsimp only at hactN
              have hltN : origN.act < P.toVariant.numActs := hcl.wf.inFlight_valid origN horigN
              have hpredN : orig.act ∈ (P.toVariant.acts ⟨origN.act, hltN⟩).ctrlPreds := by
                have hfe : (⟨origN.act, hltN⟩ : Fin P.toVariant.numActs) = ⟨orig.act + 1, hnextLt⟩ :=
                  Fin.ext hactN
                rw [hfe]; exact hpredNext
              exact hcl.wf.done_disjoint_inFlight orig horig
                (hcl.wf.preds_started origN horigN hltN orig.act hpredN)
            · exact hcl.wf.done_disjoint_inFlight orig horig
                (hcl.wf.preds_done (orig.act + 1) hnextOld hnextLt orig.act hpredNext)
          · right
            have hltK := Nat.mod_lt orig.act P.hK
            have hlast : orig.act % P.K + 1 = P.K := by omega
            refine ⟨hlast, ?_⟩
            cases hk : P.keepFinal with
            | true => rfl
            | false =>
              exfalso
              have hhas : P.hasFinalOut = true := by
                simp only [PipeSpec.stageHasOut, PipeSpec.stageOf, Bool.or_eq_true] at hho
                rcases hho with hl | hh
                · exact absurd (of_decide_eq_true hl) hrlt
                · exact hh
              apply hnotFree
              refine List.mem_flatMap.mpr ⟨{ orig with rem := orig.rem - 1 }, hinf', ?_⟩
              simp only [PipeSpec.cleanupCidsForAct, List.mem_append]
              right
              have heqL : (orig.act % P.K == P.K - 1 && P.hasFinalOut && !P.keepFinal) = true := by
                simp [hk, hhas]; omega
              simp [heqL]
        · simp [makeProdCopies] at hcp
      · rcases (hcl.live_iff c).mp hold with ⟨a, ⟨halt, hadone, hcase⟩, rfl⟩
        refine ⟨a, ⟨halt, List.mem_append_right _ hadone, ?_⟩, rfl⟩
        rcases hcase with ⟨hrlt, hnotnext⟩ | ⟨hlast, hkeep⟩
        · left
          refine ⟨hrlt, ?_⟩
          intro hnextDone
          rcases List.mem_append.mp hnextDone with hnextFin | hnextOld
          · rcases List.mem_map.mp hnextFin with ⟨infN, hinfN, hactN⟩
            apply hnotFree
            refine List.mem_flatMap.mpr ⟨infN, hinfN, ?_⟩
            simp only [PipeSpec.cleanupCidsForAct, List.mem_append]
            left
            have hmodN : infN.act % P.K > 0 := by
              rw [hactN]
              rcases pipe_act_decomp P halt with ⟨_, hdm⟩
              have heq : a + 1 = P.K * (a / P.K) + (a % P.K + 1) := by omega
              rw [heq, Nat.mul_add_mod, Nat.mod_eq_of_lt hrlt]
              omega
            simp only [hmodN, ↓reduceIte, List.mem_singleton]
            rw [hactN]; simp [PipeSpec.prodCopy]
          · exact hnotnext hnextOld
        · exact Or.inr ⟨hlast, hkeep⟩
    · rintro ⟨a, ⟨halt, hadone', hcase⟩, rfl⟩
      refine ⟨?_, ?_⟩
      · rcases List.mem_append.mp hadone' with hfinA | holdA
        · rcases List.mem_map.mp hfinA with ⟨inf', hinf', hactA⟩
          rcases hfin_orig inf' hinf' with ⟨orig, horig, rfl, _⟩
          dsimp only at hactA; subst hactA
          rcases hcl.inf_shape orig horig with ⟨_, hout, _, _⟩
          have hho : P.stageHasOut (P.stageOf orig.act) = true := by
            simp only [PipeSpec.stageHasOut, PipeSpec.stageOf, Bool.or_eq_true]
            rcases hcase with ⟨hrlt, _⟩ | ⟨_, hkeep⟩
            · exact Or.inl (decide_eq_true hrlt)
            · exact Or.inr (P.keepFinal_implies_has hkeep)
          left
          refine ⟨{ orig with rem := orig.rem - 1 }, hinf', ?_⟩
          simp [hout, PipeSpec.actOutRes, hho, makeProdCopies, PipeSpec.prodCopy]
        · right
          apply (hcl.live_iff _).mpr
          refine ⟨a, ⟨halt, holdA, ?_⟩, rfl⟩
          rcases hcase with ⟨hrlt, hnotnext⟩ | ⟨hlast, hkeep⟩
          · exact Or.inl ⟨hrlt, fun hm => hnotnext (List.mem_append_right _ hm)⟩
          · exact Or.inr ⟨hlast, hkeep⟩
      · intro hmemFree
        rcases List.mem_flatMap.mp hmemFree with ⟨inf', hinf', hca⟩
        simp only [PipeSpec.cleanupCidsForAct, List.mem_append] at hca
        rcases hca with h1 | h2
        · split at h1
          · rename_i hpos
            simp only [List.mem_singleton] at h1
            simp only [PipeSpec.prodCopy] at h1
            injection h1 with hsub _
            have hge1 : inf'.act ≥ 1 := by have := Nat.mod_le inf'.act P.K; omega
            have hnext : inf'.act = a + 1 := by omega
            have hnextDone : a + 1 ∈ fin.map (·.act) ++ s.done :=
              List.mem_append_left _ (List.mem_map.mpr ⟨inf', hinf', hnext⟩)
            rcases hcase with ⟨_, hnotnext⟩ | ⟨hlast, _⟩
            · exact hnotnext hnextDone
            · have hmod1 : (inf'.act - 1) % P.K = inf'.act % P.K - 1 := by
                have hdm := Nat.div_add_mod inf'.act P.K
                have heq : inf'.act - 1 = P.K * (inf'.act / P.K) + (inf'.act % P.K - 1) := by omega
                rw [heq, Nat.mul_add_mod, Nat.mod_eq_of_lt (by have := Nat.mod_lt inf'.act P.hK; omega)]
              have hltK := Nat.mod_lt inf'.act P.hK
              rw [← hsub] at hmod1
              omega
          · cases h1
        · split at h2
          · rename_i hlast
            simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hlast
            simp only [List.mem_singleton] at h2
            simp only [PipeSpec.prodCopy] at h2
            injection h2 with heqa _
            subst heqa
            rcases hcase with ⟨hrlt, _⟩ | ⟨_, hkeep⟩
            · omega
            · rw [hkeep] at hlast; cases hlast.2
          · cases h2
  exact ⟨hwf', hdoneVal', hliveIff', hinfShape'⟩

/-- Forward invariant on arbitrary legal executions of `P.toVariant`:
    every live copy is `P.prodCopy a` for some `a < K * n`, every in-flight action has canonical
    shape, and every pinned CopyId is currently live in `s.liveCopies`. -/
private structure PipeExecShape {h : Hardware} (P : PipeSpec h) (s : State) : Prop where
  done_valid : ∀ a ∈ s.done, a < P.K * P.n
  live_shape : ∀ c ∈ s.liveCopies, ∃ a < P.K * P.n, c = P.prodCopy a
  inf_shape : ∀ inf ∈ s.inFlight,
    inf.pinned = P.actInBindings inf.act ∧
    inf.outRes = P.actOutRes inf.act ∧
    inf.scratch = [] ∧
    inf.rem ≤ P.dur (P.stageOf inf.act)
  pinned_live : ∀ inf ∈ s.inFlight, ∀ cid ∈ inf.pinned, ∃ c ∈ s.liveCopies, c.cid = cid

private theorem pipe_launch_args_unique {h : Hardware} (P : PipeSpec h) {s s' : State}
    (hsh : PipeExecShape P s) {a : Nat} {inB : List CopyId} {outR scrR : List Region}
    (hst : step h P.toVariant s (.launch a inB outR scrR) = some s') :
    a < P.K * P.n ∧ inB = P.actInBindings a ∧ outR = P.actOutRegs a ∧ scrR = [] := by
  simp only [step] at hst
  split at hst
  · rename_i ha
    split at hst
    · rename_i hcond
      cases hst
      simp only [Bool.and_eq_true] at hcond
      rcases hcond with ⟨⟨⟨⟨⟨_, hbind⟩, _⟩, hout⟩, hscr⟩, hmem⟩
      have hscr_eq : scrR = [] := by
        simp only [scratchRegionsMatchBool, PipeSpec.toVariant, List.length_nil, Bool.and_eq_true,
          beq_iff_eq] at hscr
        exact List.eq_nil_of_length_eq_zero hscr.1.symm
      have hout_eq : outR = P.actOutRegs a := by
        simp only [outRegionsMatchBool, PipeSpec.toVariant, PipeSpec.actOutRegs, Bool.and_eq_true,
          beq_iff_eq, List.all_eq_true] at hout ⊢
        cases hho : P.stageHasOut (P.stageOf a) with
        | false =>
          simp only [hho, Bool.false_eq_true, ↓reduceIte, List.length_nil] at hout ⊢
          exact List.eq_nil_of_length_eq_zero hout.1.symm
        | true =>
          simp only [hho, ↓reduceIte, List.length_singleton] at hout ⊢
          cases outR with
          | nil => simp at hout
          | cons reg rest =>
            cases rest with
            | cons _ _ => simp at hout
            | nil =>
              have hregM := hout.2 ((a, P.pool.val, P.outSize (P.stageOf a)), reg) List.mem_cons_self
              simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hmem
              have hfit := hmem.1.1 reg (List.mem_append_left _ List.mem_cons_self)
              cases reg with
              | mk sp b l =>
                dsimp only at hregM
                rcases hregM with ⟨rfl, rfl⟩
                simp only [Region.fitsBool, P.pool.isLt, dite_true, P.pool_kind,
                  Bool.and_eq_true, beq_iff_eq] at hfit
                rcases hfit with ⟨rfl, _⟩
                rfl
      have hinB_eq : inB = P.actInBindings a := by
        simp only [bindingsValidBool, PipeSpec.toVariant, PipeSpec.actInBindings, PipeSpec.stageOf] at hbind ⊢
        cases hz : (a % P.K == 0) with
        | true =>
          simp only [hz, ↓reduceIte, List.length_nil, Bool.and_eq_true, beq_iff_eq] at hbind ⊢
          exact List.eq_nil_of_length_eq_zero hbind.1.symm
        | false =>
          simp only [hz, Bool.false_eq_true, ↓reduceIte, List.length_singleton, Bool.and_eq_true,
            beq_iff_eq, List.all_eq_true, List.any_eq_true] at hbind ⊢
          cases inB with
          | nil => simp at hbind
          | cons cid rest =>
            cases rest with
            | cons _ _ => simp at hbind
            | nil =>
              rcases hbind.2 ((a - 1, P.pool.val), cid) List.mem_cons_self with ⟨cp, hcp, hok⟩
              rcases hsh.live_shape cp hcp with ⟨x, _, rfl⟩
              simp only [PipeSpec.prodCopy] at hok
              have hcid : CopyId.prod x 0 = cid := hok.1.1
              have hval : x = a - 1 := hok.1.2
              rw [← hcid, hval]
      exact ⟨ha, hinB_eq, hout_eq, hscr_eq⟩
    · cases hst
  · cases hst

private theorem pipeExecShape_step {h : Hardware} (P : PipeSpec h) {s s' : State} {c : Cmd}
    (hwf : WFState P.toVariant s) (hsh : PipeExecShape P s)
    (hst : step h P.toVariant s c = some s') :
    PipeExecShape P s' := by
  cases c with
  | launch a inB outR scrR =>
    rcases pipe_launch_args_unique P hsh hst with ⟨ha, rfl, rfl, rfl⟩
    simp only [step] at hst
    split at hst
    · split at hst
      · rename_i hcond
        cases hst
        simp only [Bool.and_eq_true] at hcond
        have hbind := hcond.1.1.1.1.2
        have houtRes_eq : ((P.toVariant.acts ⟨a, ha⟩).outputs.map (·.1)).zip (P.actOutRegs a) = P.actOutRes a := by
          simp only [PipeSpec.toVariant, PipeSpec.actOutRegs, PipeSpec.actOutRes]
          cases P.stageHasOut (P.stageOf a) <;> rfl
        refine ⟨hsh.done_valid, hsh.live_shape, ?_, ?_⟩
        · intro inf hinfm
          simp only [List.mem_cons] at hinfm
          rcases hinfm with rfl | hold
          · exact ⟨rfl, houtRes_eq, rfl, Nat.le_refl _⟩
          · exact hsh.inf_shape inf hold
        · intro inf hinfm cid hcid
          simp only [List.mem_cons] at hinfm
          rcases hinfm with rfl | hold
          · dsimp only at hcid
            simp only [PipeSpec.actInBindings] at hcid
            split at hcid
            · cases hcid
            · rename_i hne0
              simp only [List.mem_singleton] at hcid; subst hcid
              have hzf : (a % P.K == 0) = false := by
                cases h : (a % P.K == 0)
                · rfl
                · exact absurd h hne0
              simp only [bindingsValidBool, PipeSpec.toVariant, PipeSpec.stageOf, PipeSpec.actInBindings,
                hzf, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
                List.any_eq_true] at hbind
              rcases hbind.2 ((a - 1, P.pool.val), .prod (a - 1) 0) List.mem_cons_self with ⟨cp, hcp, hok⟩
              exact ⟨cp, hcp, hok.1.1⟩
          · exact hsh.pinned_live inf hold cid hcid
      · cases hst
    · cases hst
  | free cid =>
    simp only [step] at hst
    split at hst
    · rename_i hcond
      cases hst
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, List.contains_eq_mem,
        decide_eq_true_eq] at hcond
      refine ⟨hsh.done_valid, fun c hc => hsh.live_shape c (List.mem_filter.mp hc).1, hsh.inf_shape, ?_⟩
      intro inf hinfm cid' hcid'
      rcases hsh.pinned_live inf hinfm cid' hcid' with ⟨cp, hcp, hcpid⟩
      refine ⟨cp, List.mem_filter.mpr ⟨hcp, ?_⟩, hcpid⟩
      simp only [bne_iff_ne, ne_eq]
      intro heq
      rw [hcpid] at heq; subst heq
      exact hcond.2 inf hinfm hcid'
    · cases hst
  | tick1 =>
    simp only [step] at hst; cases hst
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro a ha
      simp only [List.mem_append, List.mem_map, List.mem_filter] at ha
      rcases ha with ⟨_, ⟨⟨orig, horig, rfl⟩, _⟩, rfl⟩ | hold
      · exact hwf.inFlight_valid orig horig
      · exact hsh.done_valid a hold
    · intro c hc
      simp only [List.mem_append, List.mem_flatMap, List.mem_filter, List.mem_map] at hc
      rcases hc with ⟨_, ⟨⟨orig, horig, rfl⟩, _⟩, hcp⟩ | hold
      · rcases hsh.inf_shape orig horig with ⟨_, hout, _, _⟩
        simp only [hout, PipeSpec.actOutRes] at hcp
        split at hcp
        · simp only [makeProdCopies, List.length_singleton, List.range_succ, List.range_zero,
            List.nil_append, List.zip_cons_cons, List.zip_nil_right, List.map_cons, List.map_nil,
            List.mem_singleton] at hcp
          exact ⟨orig.act, hwf.inFlight_valid orig horig, hcp⟩
        · simp [makeProdCopies] at hcp
      · exact hsh.live_shape c hold
    · intro inf hinfm
      rcases List.mem_filter.mp hinfm with ⟨hmap, _⟩
      rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
      rcases hsh.inf_shape orig horig with ⟨hp, ho, hs, hr⟩
      exact ⟨hp, ho, hs, by dsimp only; omega⟩
    · intro inf hinfm cid hcid
      rcases List.mem_filter.mp hinfm with ⟨hmap, _⟩
      rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
      rcases hsh.pinned_live orig horig cid hcid with ⟨cp, hcp, hcpid⟩
      exact ⟨cp, List.mem_append_right _ hcp, hcpid⟩

/-- If `a` is already in `s.done` and `P.prodCopy a ∉ s.liveCopies`, then along any execution
    `remCmds` from `s`, no copy of value `a` ever reappears, and action `a + 1` (if not in `done`
    or `inFlight`) can never complete. -/
private theorem missing_done_copy_never_returns {h : Hardware} (P : PipeSpec h) (a : Nat) :
    ∀ (remCmds : List Cmd) (s sEnd : State),
      WFState P.toVariant s →
      PipeExecShape P s →
      a ∈ s.done →
      P.prodCopy a ∉ s.liveCopies →
      exec h P.toVariant s remCmds = some sEnd →
      (P.prodCopy a ∉ sEnd.liveCopies) ∧
      (a % P.K + 1 < P.K → (a + 1) ∉ s.done → (∀ inf ∈ s.inFlight, inf.act ≠ a + 1) →
        (a + 1) ∉ sEnd.done) := by
  intro remCmds
  induction remCmds with
  | nil =>
    intro s sEnd _ _ _ hmiss hex
    simp only [exec, Option.some.injEq] at hex; subst hex
    exact ⟨hmiss, fun _ hnd _ => hnd⟩
  | cons c cs ih =>
    intro s sEnd hwf hsh hadone hmiss hex
    simp only [exec] at hex
    cases hst : step h P.toVariant s c with
    | none => simp [hst] at hex
    | some s1 =>
      simp only [hst] at hex
      have hwf1 := step_wf hwf hst
      have hsh1 := pipeExecShape_step P hwf hsh hst
      have hadone1 : a ∈ s1.done := step_done_mono hst a hadone
      cases c with
      | launch b inB outR scrR =>
        rcases pipe_launch_args_unique P hsh hst with ⟨hb, rfl, rfl, rfl⟩
        simp only [step] at hst
        split at hst
        · split at hst
          · rename_i hcond
            cases hst
            have hb_ne_next : a % P.K + 1 < P.K → b ≠ a + 1 := by
              intro hrlt heq
              subst heq
              simp only [Bool.and_eq_true] at hcond
              have hbind := hcond.1.1.1.1.2
              have hmod : (a + 1) % P.K = a % P.K + 1 := by
                have hdm := Nat.div_add_mod a P.K
                have heq1 : a + 1 = P.K * (a / P.K) + (a % P.K + 1) := by omega
                rw [heq1, Nat.mul_add_mod, Nat.mod_eq_of_lt hrlt]
              have hne0 : ((a + 1) % P.K == 0) = false := beq_false_of_ne (by omega)
              simp only [bindingsValidBool, PipeSpec.toVariant, PipeSpec.stageOf, PipeSpec.actInBindings,
                hne0, Bool.false_eq_true, ↓reduceIte, List.length_singleton, beq_self_eq_true,
                Bool.true_and, List.zip_cons_cons, List.zip_nil_right, List.all_cons, List.all_nil,
                Bool.and_true, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at hbind
              rcases hbind with ⟨cp, hcp, hok⟩
              rcases hsh.live_shape cp hcp with ⟨x, _, rfl⟩
              simp only [PipeSpec.prodCopy] at hok
              have hxa : x = a := by have := hok.1.2; omega
              rw [hxa] at hcp
              exact hmiss hcp
            have hrec := ih _ sEnd hwf1 hsh1 hadone1 hmiss hex
            refine ⟨hrec.1, ?_⟩
            intro hrlt hnd hni
            apply hrec.2 hrlt hnd
            intro inf hinfm
            simp only [List.mem_cons] at hinfm
            rcases hinfm with rfl | hold
            · exact hb_ne_next hrlt
            · exact hni inf hold
          · cases hst
        · cases hst
      | free cid =>
        simp only [step] at hst
        split at hst
        · cases hst
          have hmiss1 : P.prodCopy a ∉ s.liveCopies.filter (fun c => c.cid != cid) :=
            fun hm => hmiss (List.mem_filter.mp hm).1
          exact ih { s with liveCopies := s.liveCopies.filter (fun c => c.cid != cid) } sEnd hwf1 hsh1 hadone1 hmiss1 hex
        · cases hst
      | tick1 =>
        simp only [step] at hst; cases hst
        let fin := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
        let run := (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
        have hmiss1 : P.prodCopy a ∉ fin.flatMap (fun inf => makeProdCopies inf.act inf.outRes) ++ s.liveCopies := by
          simp only [List.mem_append, List.mem_flatMap, not_or]
          refine ⟨?_, hmiss⟩
          rintro ⟨inf', hinf', hcp⟩
          rcases List.mem_filter.mp hinf' with ⟨hmap, _⟩
          rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
          rcases makeProdCopies_cid orig.act orig.outRes (P.prodCopy a) hcp with ⟨_, hcid⟩
          simp only [PipeSpec.prodCopy] at hcid
          injection hcid with hact _
          exact hwf.done_disjoint_inFlight orig horig (hact ▸ hadone)
        have hrec := ih _ sEnd hwf1 hsh1 hadone1 hmiss1 hex
        refine ⟨hrec.1, ?_⟩
        intro hrlt hnd hni
        have hnd1 : a + 1 ∉ fin.map (·.act) ++ s.done := by
          simp only [fin, List.mem_append, List.mem_map, List.mem_filter, not_or]
          refine ⟨?_, hnd⟩
          rintro ⟨_, ⟨⟨orig, horig, rfl⟩, _⟩, hact⟩
          exact hni orig horig hact
        have hni1 : ∀ inf ∈ run, inf.act ≠ a + 1 := by
          intro inf hinfm
          rcases List.mem_filter.mp hinfm with ⟨hmap, _⟩
          rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
          exact hni orig horig
        exact hrec.2 hrlt hnd1 hni1

/-- In any completable state of `P.toVariant`, every copy required by `P.shouldBeLive` MUST still
    be alive in `s.liveCopies`. -/
private theorem needed_copy_alive_in_completable {h : Hardware} (P : PipeSpec h)
    {s sEnd : State} {remCmds : List Cmd}
    (hwf : WFState P.toVariant s) (hsh : PipeExecShape P s)
    (hex : exec h P.toVariant s remCmds = some sEnd) (hgoal : IsGoal P.toVariant sEnd)
    {a : Nat} (hlive : P.shouldBeLive s a) :
    P.prodCopy a ∈ s.liveCopies := by
  apply Classical.byContradiction
  intro hmiss
  rcases hlive with ⟨halt, hadone, hcase⟩
  have hner := missing_done_copy_never_returns P a remCmds s sEnd hwf hsh hadone hmiss hex
  rcases hcase with ⟨hrlt, hnotnext⟩ | ⟨hlast, hkeep⟩
  · by_cases hinfNext : ∃ inf ∈ s.inFlight, inf.act = a + 1
    · rcases hinfNext with ⟨inf, hinfm, hact⟩
      rcases hsh.inf_shape inf hinfm with ⟨hpin, _, _, _⟩
      have hmod : (a + 1) % P.K = a % P.K + 1 := by
        have hdm := Nat.div_add_mod a P.K
        have heq1 : a + 1 = P.K * (a / P.K) + (a % P.K + 1) := by omega
        rw [heq1, Nat.mul_add_mod, Nat.mod_eq_of_lt hrlt]
      have hne0 : ((a + 1) % P.K == 0) = false := beq_false_of_ne (by omega)
      have hcidIn : CopyId.prod a 0 ∈ inf.pinned := by
        rw [hpin, hact]
        simp [PipeSpec.actInBindings, hne0]
      rcases hsh.pinned_live inf hinfm (.prod a 0) hcidIn with ⟨cp, hcp, hcpid⟩
      rcases hsh.live_shape cp hcp with ⟨x, _, rfl⟩
      simp only [PipeSpec.prodCopy] at hcpid
      injection hcpid with hxa _
      rw [hxa] at hcp
      exact hmiss hcp
    · have hni : ∀ inf ∈ s.inFlight, inf.act ≠ a + 1 := fun inf hm he => hinfNext ⟨inf, hm, he⟩
      have hnotEnd := hner.2 hrlt hnotnext hni
      have hnextLt : a + 1 < P.toVariant.numActs := by
        rcases pipe_act_decomp P halt with ⟨hi, hdm⟩
        have h1 := pipe_mul_add_lt P hi ⟨a % P.K + 1, hrlt⟩
        dsimp only at h1; change a + 1 < P.K * P.n; omega
      simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.contains_eq_mem,
        decide_eq_true_eq] at hgoal
      exact hnotEnd (hgoal.1.1 (a + 1) (List.mem_range.mpr hnextLt))
  · simp only [IsGoal, isGoalBool, PipeSpec.toVariant, hkeep, ↓reduceIte, Bool.and_eq_true,
      List.all_eq_true, List.any_eq_true, beq_iff_eq] at hgoal
    rcases pipe_act_decomp P halt with ⟨hi, hdm⟩
    have haEq : P.K * (a / P.K) + (P.K - 1) = a := by omega
    have hreq : (a, P.pool.val) ∈ (List.range P.n).map (fun i => (P.K * i + (P.K - 1), P.pool.val)) :=
      List.mem_map.mpr ⟨a / P.K, List.mem_range.mpr hi, by rw [haEq]⟩
    rcases hgoal.2 (a, P.pool.val) hreq with ⟨cp, hcp, hok⟩
    rcases (pipeExecShape_exec_aux : PipeExecShape P sEnd) with ⟨_, hliveEnd, _, _⟩
    · rcases hliveEnd cp hcp with ⟨x, _, rfl⟩
      simp only [PipeSpec.prodCopy] at hok
      rw [hok.1] at hcp
      exact hner.1 hcp
    where
      pipeExecShape_exec_aux : PipeExecShape P sEnd := by
        have hgen : ∀ (cs : List Cmd) (st st' : State), WFState P.toVariant st →
            PipeExecShape P st → exec h P.toVariant st cs = some st' → PipeExecShape P st' := by
          intro cs
          induction cs with
          | nil => intro st st' _ hs hx; simp only [exec, Option.some.injEq] at hx; subst hx; exact hs
          | cons c cs ih =>
            intro st st' wf hs hx
            simp only [exec] at hx
            cases hst : step h P.toVariant st c with
            | none => simp [hst] at hx
            | some st1 =>
              simp only [hst] at hx
              exact ih st1 st' (step_wf wf hst) (pipeExecShape_step P wf hs hst) hx
        exact hgen remCmds s sEnd hwf hsh hex

/-- Convert any concrete `ExecModel` trace into a macro-op list by dropping `.free` commands
    and promoting `.tick1` to `.tickAndClean`. -/
def traceToMacroOps : List Cmd → List MacroOp
  | [] => []
  | .launch a _ _ _ :: cs => .launch a :: traceToMacroOps cs
  | .free _ :: cs => traceToMacroOps cs
  | .tick1 :: cs => .tickAndClean :: traceToMacroOps cs

theorem countMacroTicks_traceToMacroOps (t : List Cmd) :
    countMacroTicks (traceToMacroOps t) = deltaTime t := by
  induction t with
  | nil => rfl
  | cons c cs ih => cases c <;> simp [traceToMacroOps, countMacroTicks, deltaTime, ih]

private theorem pipe_eager_free_sim {h : Hardware} (P : PipeSpec h) :
    ∀ (t : List Cmd) (sNew sOld sEnd : State),
      IsCleanedPipeState P sNew →
      WFState P.toVariant sOld →
      PipeExecShape P sOld →
      sNew.clock = sOld.clock →
      sNew.done = sOld.done →
      sNew.inFlight = sOld.inFlight →
      exec h P.toVariant sOld t = some sEnd →
      IsGoal P.toVariant sEnd →
      ∃ (cmdsNew : List Cmd) (sEndNew : State),
        P.expandMacroTrace sNew (traceToMacroOps t) = some (cmdsNew, sEndNew) ∧
        IsCleanedPipeState P sEndNew ∧
        IsGoal P.toVariant sEndNew ∧
        sEndNew.clock = sEnd.clock := by
  intro t
  induction t with
  | nil =>
    intro sNew sOld sEnd hclNew hwfOld hshOld hclk hdone hinf hex hgoal
    simp only [exec, Option.some.injEq] at hex; subst hex
    have hgoalNew : IsGoal P.toVariant sNew := by
      simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff,
        List.any_eq_true, List.contains_eq_mem, decide_eq_true_eq, beq_iff_eq] at hgoal ⊢
      refine ⟨⟨by rw [hdone]; exact hgoal.1.1, by rw [hinf]; exact hgoal.1.2⟩, ?_⟩
      intro p hp
      simp only [PipeSpec.toVariant] at hp
      cases hk : P.keepFinal with
      | false => simp [hk] at hp
      | true =>
        simp only [hk, ↓reduceIte, List.mem_map, List.mem_range] at hp
        rcases hp with ⟨i, hi, rfl⟩
        let a := P.K * i + (P.K - 1)
        have halt : a < P.K * P.n := pipe_mul_add_lt P hi ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩
        have hadone : a ∈ sNew.done := by rw [hdone]; exact hgoal.1.1 a (List.mem_range.mpr halt)
        have hmod : a % P.K = P.K - 1 :=
          (pipe_mul_add_div_mod P i ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩).2
        have hsh : P.shouldBeLive sNew a := ⟨halt, hadone, Or.inr ⟨by have := P.hK; omega, hk⟩⟩
        exact ⟨P.prodCopy a, (hclNew.live_iff _).mpr ⟨a, hsh, rfl⟩, rfl, rfl⟩
    exact ⟨[], sNew, rfl, hclNew, hgoalNew, hclk⟩
  | cons c cs ih =>
    intro sNew sOld sEnd hclNew hwfOld hshOld hclk hdone hinf hex hgoal
    simp only [exec] at hex
    cases hst : step h P.toVariant sOld c with
    | none => simp [hst] at hex
    | some sOld1 =>
      simp only [hst] at hex
      have hwfOld1 := step_wf hwfOld hst
      have hshOld1 := pipeExecShape_step P hwfOld hshOld hst
      have hliveSub : ∀ cp ∈ sNew.liveCopies, cp ∈ sOld.liveCopies := by
        intro cp hcp
        rcases (hclNew.live_iff cp).mp hcp with ⟨a, hshA, rfl⟩
        have hshOldA : P.shouldBeLive sOld a := by
          rcases hshA with ⟨h1, h2, h3⟩
          rw [hdone] at h2
          rcases h3 with ⟨hl, hn⟩ | hr
          · exact ⟨h1, h2, Or.inl ⟨hl, by rw [← hdone]; exact hn⟩⟩
          · exact ⟨h1, h2, Or.inr hr⟩
        have hexFull : exec h P.toVariant sOld (c :: cs) = some sEnd := by
          simp [exec, hst, hex]
        exact needed_copy_alive_in_completable P hwfOld hshOld hexFull hgoal hshOldA
      cases c with
      | free cid =>
        simp only [traceToMacroOps]
        simp only [step] at hst
        split at hst
        · cases hst
          exact ih sNew _ sEnd hclNew hwfOld1 hshOld1 hclk hdone hinf hex hgoal
        · cases hst
      | launch a inB outR scrR =>
        rcases pipe_launch_args_unique P hshOld hst with ⟨ha, rfl, rfl, rfl⟩
        simp only [step] at hst
        split at hst
        · split at hst
          · rename_i hcond
            cases hst
            simp only [Bool.and_eq_true] at hcond
            rcases hcond with ⟨⟨⟨⟨⟨⟨hnotSt, hpreds⟩, hbind⟩, heng⟩, hout⟩, hscr⟩, hmem⟩
            have hbindNew : bindingsValidBool sNew.liveCopies (P.toVariant.acts ⟨a, ha⟩).inputs (P.actInBindings a) = true := by
              simp only [bindingsValidBool, PipeSpec.toVariant, PipeSpec.stageOf, PipeSpec.actInBindings]
              cases hz : (a % P.K == 0) with
              | true => rfl
              | false =>
                simp only [Bool.false_eq_true, ↓reduceIte, List.length_singleton, beq_self_eq_true,
                  Bool.true_and, List.zip_cons_cons, List.zip_nil_right, List.all_cons, List.all_nil,
                  Bool.and_true, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
                have hpos : a % P.K > 0 := by
                  have hne0 : a % P.K ≠ 0 := ne_of_beq_false hz
                  omega
                have hpredDone : a - 1 ∈ sNew.done := by
                  simp only [List.all_eq_true, PipeSpec.toVariant, PipeSpec.stageOf, hz,
                    Bool.false_eq_true, ↓reduceIte, List.mem_singleton, List.contains_eq_mem,
                    decide_eq_true_eq] at hpreds
                  rw [hdone]; exact hpreds (a - 1) rfl
                have hnotDoneA : a ∉ sNew.done := by
                  simp only [Bool.not_eq_true', List.contains_eq_mem,
                    decide_eq_false_iff_not] at hnotSt
                  rw [hdone]; exact hnotSt.1
                have hmodPred : (a - 1) % P.K = a % P.K - 1 := by
                  have hdm := Nat.div_add_mod a P.K
                  have heq : a - 1 = P.K * (a / P.K) + (a % P.K - 1) := by omega
                  rw [heq, Nat.mul_add_mod, Nat.mod_eq_of_lt (by have := Nat.mod_lt a P.hK; omega)]
                have hltK := Nat.mod_lt a P.hK
                have hge1 : a ≥ 1 := by have := Nat.mod_le a P.K; omega
                have haddA : a - 1 + 1 = a := by omega
                have hshPred : P.shouldBeLive sNew (a - 1) :=
                  ⟨by change a < P.K * P.n at ha; omega, hpredDone,
                   Or.inl ⟨by omega, by rw [haddA]; exact hnotDoneA⟩⟩
                exact ⟨P.prodCopy (a - 1), (hclNew.live_iff _).mpr ⟨a - 1, hshPred, rfl⟩, ⟨rfl, rfl⟩, rfl⟩
            have hmemNew : memAllocValidBool h (occupiedRegions sNew) (P.actOutRegs a ++ []) = true := by
              simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hmem ⊢
              refine ⟨⟨hmem.1.1, hmem.1.2.1, ?_⟩, ?_⟩
              · intro nr hnr er her
                have hnr_c := (List.mem_filter.mp hnr).2
                have hnr_m := (List.mem_filter.mp hnr).1
                -- All regions in `P.actOutRegs a` live in paged `P.pool`, so `newContig = []`!
                simp only [List.append_nil, PipeSpec.actOutRegs] at hnr_m
                split at hnr_m
                · simp only [List.mem_singleton] at hnr_m; subst hnr_m
                  simp [Region.isContiguousBool, PipeSpec.stageOutReg, P.pool.isLt, P.pool_kind] at hnr_c
                · cases hnr_m
              · intro sp hsp
                have hpOld := hmem.2 sp hsp
                cases hmk : h.memKind sp with
                | contiguous _ => rfl
                | paged cap =>
                  simp only [hmk, decide_eq_true_eq] at hpOld ⊢
                  rw [spaceUsed_append] at hpOld ⊢
                  have hleLive : spaceUsed (sNew.liveCopies.map (·.reg)) sp.val ≤
                      spaceUsed (sOld.liveCopies.map (·.reg)) sp.val := by
                    have hgen : ∀ l₁ l₂ : List LiveCopy, (l₁.map (·.cid)).Nodup →
                        (∀ x ∈ l₁, x ∈ l₂) →
                        spaceUsed (l₁.map (·.reg)) sp.val ≤ spaceUsed (l₂.map (·.reg)) sp.val := by
                      intro l₁
                      induction l₁ with
                      | nil => intro _ _ _; simp [spaceUsed]
                      | cons x xs ih2 =>
                        intro l₂ hnd hsub
                        simp only [List.map_cons, List.nodup_cons] at hnd
                        rcases List.append_of_mem (hsub x List.mem_cons_self) with ⟨pre, suf, rfl⟩
                        have hsub' : ∀ y ∈ xs, y ∈ pre ++ suf := by
                          intro y hy
                          have hy2 := hsub y (List.mem_cons_of_mem _ hy)
                          simp only [List.mem_append, List.mem_cons] at hy2 ⊢
                          rcases hy2 with hp | rfl | hs
                          · exact Or.inl hp
                          · exact absurd (List.mem_map.mpr ⟨y, hy, rfl⟩) hnd.1
                          · exact Or.inr hs
                        have hih2 := ih2 (pre ++ suf) hnd.2 hsub'
                        simp only [List.map_cons, List.map_append, spaceUsed_cons, spaceUsed_append] at hih2 ⊢
                        omega
                    exact hgen sNew.liveCopies sOld.liveCopies hclNew.wf.live_cids_nodup hliveSub
                  simp only [occupiedRegions, spaceUsed_append, hinf] at hpOld ⊢
                  omega
            have hengNew : inFlightOnEngine P.toVariant sNew (P.toVariant.acts ⟨a, ha⟩).eng =
                inFlightOnEngine P.toVariant sOld (P.toVariant.acts ⟨a, ha⟩).eng := by
              simp [inFlightOnEngine, hinf]
            let newInf : InFlight := {
              act := a, rem := (P.toVariant.acts ⟨a, ha⟩).dur, pinned := P.actInBindings a,
              outRes := ((P.toVariant.acts ⟨a, ha⟩).outputs.map (·.1)).zip (P.actOutRegs a),
              scratch := []
            }
            have haV : a < P.toVariant.numActs := ha
            have hstepNew : step h P.toVariant sNew (.launch a (P.actInBindings a) (P.actOutRegs a) []) =
                some { sNew with inFlight := newInf :: sNew.inFlight } := by
              simp only [step, haV, dite_true, hdone, hinf, hengNew, hnotSt, hpreds, hbindNew,
                heng, hout, hscr, hmemNew, Bool.and_true]
              rfl
            have houtRes_eq : newInf.outRes = P.actOutRes a := by
              simp only [newInf, PipeSpec.toVariant, PipeSpec.actOutRegs, PipeSpec.actOutRes]
              cases P.stageHasOut (P.stageOf a) <;> rfl
            have hclNew1 : IsCleanedPipeState P { sNew with inFlight := newInf :: sNew.inFlight } := by
              refine ⟨step_wf hclNew.wf hstepNew, hclNew.done_valid, hclNew.live_iff, ?_⟩
              intro inf hinfm
              simp only [List.mem_cons] at hinfm
              rcases hinfm with rfl | hold
              · exact ⟨rfl, houtRes_eq, rfl, Nat.le_refl _⟩
              · exact hclNew.inf_shape inf hold
            have hinf1 : ({ sNew with inFlight := newInf :: sNew.inFlight }).inFlight =
                ({ sOld with inFlight := newInf :: sOld.inFlight }).inFlight := by
              simp [hinf]
            rcases ih { sNew with inFlight := newInf :: sNew.inFlight }
                { sOld with inFlight := newInf :: sOld.inFlight } sEnd
                hclNew1 hwfOld1 hshOld1 hclk hdone hinf1 hex hgoal with
              ⟨cmdsRest, sEndNew, hexRest, hclEnd, hgoalEnd, hclkEnd⟩
            refine ⟨P.expandMacroOp sNew (.launch a) ++ cmdsRest, sEndNew, ?_, hclEnd, hgoalEnd, hclkEnd⟩
            simp only [traceToMacroOps, PipeSpec.expandMacroTrace, PipeSpec.expandMacroOp, exec,
              hstepNew, hexRest]
          · cases hst
        · cases hst
      | tick1 =>
        simp only [step] at hst; cases hst
        rcases macroStep_tickAndClean_cleaned P hclNew with ⟨hmacro, hclNew1⟩
        have hclk1 : sNew.clock + 1 = sOld.clock + 1 := by omega
        have hdone1 : ((sNew.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
            (fun inf => inf.rem == 0)).map (·.act) ++ sNew.done =
          ((sOld.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
            (fun inf => inf.rem == 0)).map (·.act) ++ sOld.done := by
          rw [hdone, hinf]
        have hinf1 : (sNew.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
            (fun inf => inf.rem != 0) =
          (sOld.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
            (fun inf => inf.rem != 0) := by
          rw [hinf]
        rcases ih _ _ sEnd hclNew1 hwfOld1 hshOld1 hclk1 hdone1 hinf1 hex hgoal with
          ⟨cmdsRest, sEndNew, hexRest, hclEnd, hgoalEnd, hclkEnd⟩
        refine ⟨P.expandMacroOp sNew .tickAndClean ++ cmdsRest, sEndNew, ?_, hclEnd, hgoalEnd, hclkEnd⟩
        simp only [traceToMacroOps, PipeSpec.expandMacroTrace]
        simp only [PipeSpec.macroStep] at hmacro
        rw [hmacro]
        dsimp only at hexRest ⊢
        rw [hexRest]

/-- Phase 1 of Bridge 1B normalization: every legal plan of `P.toVariant` has an equal-makespan
    cleaned macro-step plan (`IsCleanedPipeState` at every macro-step). -/
theorem pipe_eager_free_normalize {h : Hardware} (P : PipeSpec h) (t : List Cmd)
    (hleg : LegalPlan h P.toVariant t) :
    ∃ (ops : List MacroOp) (cmds : List Cmd) (sEnd : State),
      P.expandMacroTrace (initState P.toVariant) ops = some (cmds, sEnd) ∧
      LegalPlan h P.toVariant cmds ∧
      IsCleanedPipeState P sEnd ∧
      deltaTime cmds = deltaTime t := by
  rcases hleg with ⟨sEndOld, hexOld, hgoalOld⟩
  have hshInit : PipeExecShape P (initState P.toVariant) :=
    ⟨fun _ hm => by simp [initState] at hm,
     fun _ hm => by simp [initState, PipeSpec.toVariant] at hm,
     fun _ hm => by simp [initState] at hm,
     fun _ hm => by simp [initState] at hm⟩
  rcases pipe_eager_free_sim P t (initState P.toVariant) (initState P.toVariant) sEndOld
      (isCleaned_initState P) (wf_initState P.validVariant) hshInit rfl rfl rfl hexOld hgoalOld with
    ⟨cmdsNew, sEndNew, hexMacro, hclEnd, hgoalEnd, _⟩
  rcases expandMacroTrace_exec P (traceToMacroOps t) (initState P.toVariant) sEndNew cmdsNew hexMacro with
    ⟨hexCmds, hdtNew⟩
  rw [countMacroTicks_traceToMacroOps] at hdtNew
  exact ⟨traceToMacroOps t, cmdsNew, sEndNew, hexMacro, ⟨sEndNew, hexCmds, hgoalEnd⟩, hclEnd, hdtNew⟩

/-- Astra's rank-relabeling map on macro-ops: preserves every stage's launch slots and ticks,
    assigning the `k`-th launch on stage `r` to tile `k` (`k = 0, 1, ..., n - 1`). -/
def PipeSpec.relabelOpsAux {h : Hardware} (P : PipeSpec h) (cnt : Fin P.K → Nat) :
    List MacroOp → List MacroOp
  | [] => []
  | .tickAndClean :: rest => .tickAndClean :: P.relabelOpsAux cnt rest
  | .launch a :: rest =>
    let r := P.stageOf a
    let k := cnt r
    let cnt' : Fin P.K → Nat := fun r' => if r' = r then k + 1 else cnt r'
    .launch (P.K * k + r.val) :: P.relabelOpsAux cnt' rest

def PipeSpec.relabelOps {h : Hardware} (P : PipeSpec h) (ops : List MacroOp) : List MacroOp :=
  P.relabelOpsAux (fun _ => 0) ops

/-- Engine-monotone launch discipline `F_mono` on macro-ops: on every stage `r`, tiles are launched
    in exact ascending order `0, 1, 2, ...`. -/
def PipeSpec.isEngineMonotoneAux {h : Hardware} (P : PipeSpec h) (nextTile : Fin P.K → Nat) :
    List MacroOp → Prop
  | [] => True
  | .tickAndClean :: rest => P.isEngineMonotoneAux nextTile rest
  | .launch a :: rest =>
    let r := P.stageOf a
    a = P.K * nextTile r + r.val ∧
    P.isEngineMonotoneAux (fun r' => if r' = r then nextTile r + 1 else nextTile r') rest

def PipeSpec.isEngineMonotone {h : Hardware} (P : PipeSpec h) (ops : List MacroOp) : Prop :=
  P.isEngineMonotoneAux (fun _ => 0) ops

theorem relabelOps_isEngineMonotone {h : Hardware} (P : PipeSpec h) (ops : List MacroOp) :
    P.isEngineMonotone (P.relabelOps ops) ∧ countMacroTicks (P.relabelOps ops) = countMacroTicks ops := by
  have hgen : ∀ (ops : List MacroOp) (cnt : Fin P.K → Nat),
      P.isEngineMonotoneAux cnt (P.relabelOpsAux cnt ops) ∧
      countMacroTicks (P.relabelOpsAux cnt ops) = countMacroTicks ops := by
    intro ops
    induction ops with
    | nil => intro _; exact ⟨trivial, rfl⟩
    | cons op rest ih =>
      intro cnt
      cases op with
      | tickAndClean =>
        rcases ih cnt with ⟨hm, hct⟩
        exact ⟨hm, by simp [PipeSpec.relabelOpsAux, countMacroTicks, hct]⟩
      | launch a =>
        simp only [PipeSpec.relabelOpsAux, PipeSpec.isEngineMonotoneAux, countMacroTicks]
        let r := P.stageOf a
        have hst : P.stageOf (P.K * cnt r + r.val) = r := Fin.ext (pipe_mul_add_div_mod P (cnt r) r).2
        rw [hst]
        rcases ih (fun r' => if r' = r then cnt r + 1 else cnt r') with ⟨hm, hct⟩
        exact ⟨⟨rfl, hm⟩, hct⟩
  exact hgen ops (fun _ => 0)

/-- Simulation relation between rank-relabeled cleaned state `sNew` and original cleaned state `sOld`. -/
private structure RankSim {h : Hardware} (P : PipeSpec h) (sNew sOld : State) : Prop where
  clNew : IsCleanedPipeState P sNew
  clOld : IsCleanedPipeState P sOld
  clock_eq : sNew.clock = sOld.clock
  done_prefix : ∀ (r : Fin P.K) (i : Nat), i < P.n →
    (P.K * i + r.val ∈ sNew.done ↔ i < doneCntStage P sOld r)
  inf_match : ∀ (r : Fin P.K) (rem : Nat),
    (∃ inf ∈ sOld.inFlight, inf.act % P.K = r.val ∧ inf.rem = rem) ↔
    (∃ inf' ∈ sNew.inFlight, inf'.act = P.K * doneCntStage P sOld r + r.val ∧ inf'.rem = rem)
  inf_canon : ∀ inf' ∈ sNew.inFlight,
    inf'.act = P.K * doneCntStage P sOld (P.stageOf inf'.act) + (P.stageOf inf'.act).val

private theorem doneCntStage_le_n {h : Hardware} (P : PipeSpec h) (s : State) (r : Fin P.K) :
    doneCntStage P s r ≤ P.n := by
  simp only [doneCntStage]
  exact Nat.le_trans (List.length_filter_le _ _) (by simp)

private theorem rankSim_doneCnt_eq {h : Hardware} (P : PipeSpec h) {sNew sOld : State}
    (hsim : RankSim P sNew sOld) (r : Fin P.K) :
    doneCntStage P sNew r = doneCntStage P sOld r := by
  simp only [doneCntStage]
  apply filter_prefix_length P.n (doneCntStage P sOld r) _ (doneCntStage_le_n P sOld r)
  intro i hi
  simp only [List.contains_eq_mem, decide_eq_true_eq]
  exact hsim.done_prefix r i hi

private theorem rankSim_active_eq {h : Hardware} (P : PipeSpec h) {sNew sOld : State}
    (hsim : RankSim P sNew sOld) (r : Fin P.K) :
    sNew.inFlight.any (fun inf => inf.act % P.K == r.val) =
    sOld.inFlight.any (fun inf => inf.act % P.K == r.val) := by
  cases h1 : sOld.inFlight.any (fun inf => inf.act % P.K == r.val) with
  | true =>
    rcases List.any_eq_true.mp h1 with ⟨inf, hinfm, hmod⟩
    rcases (hsim.inf_match r inf.rem).mp ⟨inf, hinfm, eq_of_beq hmod, rfl⟩ with ⟨inf', hinf'm, hact', _⟩
    exact List.any_eq_true.mpr ⟨inf', hinf'm, beq_iff_eq.mpr (by rw [hact']; exact (pipe_mul_add_div_mod P _ r).2)⟩
  | false =>
    simp only [List.any_eq_false, beq_iff_eq] at h1 ⊢
    intro inf' hinf'm hmod'
    have hreq : P.stageOf inf'.act = r := Fin.ext hmod'
    have hact' := hsim.inf_canon inf' hinf'm
    rw [hreq] at hact'
    rcases (hsim.inf_match r inf'.rem).mpr ⟨inf', hinf'm, hact', rfl⟩ with ⟨inf, hinfm, hmod, _⟩
    exact h1 inf hinfm hmod

private theorem rankSim_spaceUsed_eq {h : Hardware} (P : PipeSpec h) {sNew sOld : State}
    (hsim : RankSim P sNew sOld) :
    spaceUsed (occupiedRegions sNew) P.pool.val = spaceUsed (occupiedRegions sOld) P.pool.val := by
  rw [cleaned_spaceUsed_eq_formula P hsim.clNew, cleaned_spaceUsed_eq_formula P hsim.clOld]
  have h1 : ∀ r : Fin P.K, doneCntStage P sNew r = doneCntStage P sOld r := rankSim_doneCnt_eq P hsim
  have h2 : ∀ r : Fin P.K,
      sNew.inFlight.any (fun inf => inf.act % P.K == r.val) =
      sOld.inFlight.any (fun inf => inf.act % P.K == r.val) := rankSim_active_eq P hsim
  congr 1
  · congr 1
    · congr 1; apply List.map_congr_left; intro r _; split <;> simp [h1]
    · congr 1; apply List.map_congr_left; intro r _; rw [h2]
  · cases P.keepFinal <;> simp [h1]

private def startedCntStage {h : Hardware} (P : PipeSpec h) (s : State) (r : Fin P.K) : Nat :=
  doneCntStage P s r + (if s.inFlight.any (fun inf => inf.act % P.K == r.val) then 1 else 0)

private theorem pipe_rank_relabel_sim {h : Hardware} (P : PipeSpec h) :
    ∀ (ops : List MacroOp) (sNew sOld sEndOld : State) (cmdsOld : List Cmd),
      RankSim P sNew sOld →
      P.expandMacroTrace sOld ops = some (cmdsOld, sEndOld) →
      ∃ (cmdsNew : List Cmd) (sEndNew : State),
        P.expandMacroTrace sNew (P.relabelOpsAux (startedCntStage P sOld) ops) = some (cmdsNew, sEndNew) ∧
        RankSim P sEndNew sEndOld := by
  intro ops
  induction ops with
  | nil =>
    intro sNew sOld sEndOld cmdsOld hsim hex
    simp only [PipeSpec.expandMacroTrace, Option.some.injEq, Prod.mk.injEq] at hex
    rcases hex with ⟨rfl, rfl⟩
    exact ⟨[], sNew, rfl, hsim⟩
  | cons op rest ih =>
    intro sNew sOld sEndOld cmdsOld hsim hex
    simp only [PipeSpec.expandMacroTrace] at hex
    cases h1 : exec h P.toVariant sOld (P.expandMacroOp sOld op) with
    | none => simp [h1] at hex
    | some sOld1 =>
      simp only [h1] at hex
      cases h2 : P.expandMacroTrace sOld1 rest with
      | none => simp [h2] at hex
      | some pOld =>
        rcases pOld with ⟨cmdsRestOld, sEndOld'⟩
        simp only [h2, Option.some.injEq, Prod.mk.injEq] at hex
        rcases hex with ⟨rfl, rfl⟩
        cases op with
        | launch a =>
          simp only [PipeSpec.expandMacroOp, exec] at h1
          cases hstOld : step h P.toVariant sOld (.launch a (P.actInBindings a) (P.actOutRegs a) []) with
          | none => simp [hstOld] at h1
          | some sOld1' =>
            simp only [hstOld, Option.some.injEq] at h1
            subst h1
            have hstOld' := hstOld
            simp only [step] at hstOld
            split at hstOld
            · rename_i ha
              split at hstOld
              · rename_i hcondOld
                cases hstOld
                simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, List.all_eq_true,
                  decide_eq_true_eq, beq_iff_eq, List.contains_eq_mem] at hcondOld
                rcases hcondOld with ⟨⟨⟨⟨⟨⟨⟨hnotDoneOld, hnotInfOld⟩, hpredsOld⟩, hbindOld⟩, hengOld⟩, houtOld⟩, hscrOld⟩, hmemOld⟩
                let r : Fin P.K := P.stageOf a
                have hnotDoneOld' : a ∉ sOld.done := decide_eq_false_iff_not.mp hnotDoneOld
                have heng0Old : inFlightOnEngine P.toVariant sOld (P.eng r) = 0 := by
                  have hc1 := P.eng_cap1 r
                  change inFlightOnEngine P.toVariant sOld (P.eng r) < h.cap (P.eng r) at hengOld
                  omega
                have hnoInfROld : ∀ inf ∈ sOld.inFlight, inf.act % P.K ≠ r.val :=
                  (pipe_inFlightOnEngine_eq_zero_iff P hsim.clOld.wf r).mp heng0Old
                have hanyROld : sOld.inFlight.any (fun inf => inf.act % P.K == r.val) = false := by
                  simp only [List.any_eq_false, beq_iff_eq]; exact hnoInfROld
                have hstartEq : startedCntStage P sOld r = doneCntStage P sOld r := by
                  simp [startedCntStage, hanyROld]
                let k := doneCntStage P sOld r
                -- Prove `k < P.n` (since `a = K * i0 + r` is an unstarted stage-r tile `< n`)
                rcases pipe_act_decomp P ha with ⟨hi0, hdm0⟩
                have hk_lt : k < P.n := by
                  have hlt : ((List.range P.n).filter (fun i => sOld.done.contains (P.K * i + r.val))).length <
                      ((List.range P.n).filter (fun _ => true)).length := by
                    have hgen : ∀ (l : List Nat) (p : Nat → Bool) (w : Nat),
                        w ∈ l → p w = false → (l.filter p).length < l.length := by
                      intro l p w hw hpw
                      induction l with
                      | nil => cases hw
                      | cons x xs ih2 =>
                        simp only [List.mem_cons] at hw
                        simp only [List.filter_cons, List.length_cons]
                        rcases hw with rfl | hxs
                        · simp only [hpw, Bool.false_eq_true, ↓reduceIte]
                          have := List.length_filter_le (p := p) (l := xs)
                          omega
                        · have hih2 := ih2 hxs
                          cases p x
                          · simp only [Bool.false_eq_true, ↓reduceIte]; omega
                          · simp only [↓reduceIte, List.length_cons]; omega
                    have hfilt_true : (List.range P.n).filter (fun _ => true) = List.range P.n :=
                      list_filter_true_id _
                    rw [hfilt_true]
                    apply hgen (List.range P.n) _ (a / P.K) (List.mem_range.mpr hi0)
                    simp only [List.contains_eq_mem, decide_eq_false_iff_not]
                    change a / P.K < P.n at hi0
                    have harg : P.K * (a / P.K) + r.val = a := hdm0
                    rw [harg]; exact hnotDoneOld'
                  simpa [k, doneCntStage, list_filter_true_id] using hlt
                let a' := P.K * k + r.val
                have ha'_lt : a' < P.K * P.n := pipe_mul_add_lt P hk_lt r
                have hst_a' : P.stageOf a' = r := Fin.ext (pipe_mul_add_div_mod P k r).2
                have hnotDoneNew : a' ∉ sNew.done := by
                  rw [hsim.done_prefix r k hk_lt]; omega
                have hnoInfRNew : ∀ inf ∈ sNew.inFlight, inf.act % P.K ≠ r.val := by
                  have hany := rankSim_active_eq P hsim r
                  rw [hanyROld] at hany
                  simp only [List.any_eq_false, beq_iff_eq] at hany
                  exact hany
                have heng0New : inFlightOnEngine P.toVariant sNew (P.eng r) = 0 :=
                  (pipe_inFlightOnEngine_eq_zero_iff P hsim.clNew.wf r).mpr hnoInfRNew
                have hnotInfNew : ∀ inf ∈ sNew.inFlight, inf.act ≠ a' := by
                  intro inf hinfm heq
                  exact hnoInfRNew inf hinfm (by rw [heq]; exact (pipe_mul_add_div_mod P k r).2)
                -- Key Astra inequality: if `r > 0`, `k < doneCntStage P sOld (r - 1)`!
                have hpred_key : r.val > 0 → k < doneCntStage P sOld ⟨r.val - 1, by omega⟩ := by
                  intro hrpos
                  let rPrev : Fin P.K := ⟨r.val - 1, by omega⟩
                  have hprev_lt : rPrev.val + 1 < P.K := by dsimp only [rPrev]; omega
                  have hsub : ∀ i ∈ List.range P.n,
                      sOld.done.contains (P.K * i + r.val) = true →
                      sOld.done.contains (P.K * i + rPrev.val) = true := by
                    intro i hi hd
                    have h1 := doneCntStage_mono P hsim.clOld.wf rPrev hprev_lt i hi
                    have heq : P.K * i + (rPrev.val + 1) = P.K * i + r.val := by dsimp only [rPrev]; omega
                    rw [heq] at h1
                    exact h1 hd
                  -- Witness `i0 = a / P.K` has `rPrev` done (by `hpredsOld`) and `r` NOT done!
                  have hi0_prev : sOld.done.contains (P.K * (a / P.K) + rPrev.val) = true := by
                    have hne0 : (r.val == 0) = false := beq_false_of_ne (by omega)
                    have hmemPred : a - 1 ∈ (P.toVariant.acts ⟨a, ha⟩).ctrlPreds := by
                      simp [PipeSpec.toVariant, r, hne0]
                    have hdPred := hpredsOld (a - 1) hmemPred
                    have heq : P.K * (a / P.K) + rPrev.val = a - 1 := by
                      have hrv : r.val = a % P.K := rfl
                      dsimp only [rPrev]; omega
                    rw [heq]
                    exact List.contains_iff_mem.mpr hdPred
                  have hi0_not : sOld.done.contains (P.K * (a / P.K) + r.val) = false := by
                    have harg : P.K * (a / P.K) + r.val = a := hdm0
                    simp only [List.contains_eq_mem, decide_eq_false_iff_not, harg]
                    exact hnotDoneOld'
                  have hdiff := (filter_diff_length (List.range P.n)
                    (fun i => sOld.done.contains (P.K * i + rPrev.val))
                    (fun i => sOld.done.contains (P.K * i + r.val)) hsub)
                  have hdiff_pos : 0 < ((List.range P.n).filter (fun i =>
                      sOld.done.contains (P.K * i + rPrev.val) && !sOld.done.contains (P.K * i + r.val))).length := by
                    have hmem : a / P.K ∈ (List.range P.n).filter (fun i =>
                        sOld.done.contains (P.K * i + rPrev.val) && !sOld.done.contains (P.K * i + r.val)) :=
                      List.mem_filter.mpr ⟨List.mem_range.mpr hi0, by rw [hi0_prev, hi0_not]; rfl⟩
                    cases hf : (List.range P.n).filter (fun i =>
                        sOld.done.contains (P.K * i + rPrev.val) && !sOld.done.contains (P.K * i + r.val)) with
                    | nil => rw [hf] at hmem; cases hmem
                    | cons _ _ => simp
                  change ((List.range P.n).filter (fun i => sOld.done.contains (P.K * i + r.val))).length <
                         ((List.range P.n).filter (fun i => sOld.done.contains (P.K * i + rPrev.val))).length
                  omega
                have hpredsNew : (P.toVariant.acts ⟨a', ha'_lt⟩).ctrlPreds.all (fun p => sNew.done.contains p) = true := by
                  simp only [PipeSpec.toVariant, hst_a']
                  cases hz : (r.val == 0) with
                  | true => rfl
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte, List.all_cons, List.all_nil, Bool.and_true,
                      List.contains_eq_mem, decide_eq_true_eq]
                    have hrpos : r.val > 0 := by have := ne_of_beq_false hz; omega
                    have hltPrev := hpred_key hrpos
                    have heq : a' - 1 = P.K * k + (r.val - 1) := by dsimp only [a']; omega
                    rw [heq]
                    exact (hsim.done_prefix ⟨r.val - 1, by omega⟩ k hk_lt).mpr hltPrev
                have hbindNew : bindingsValidBool sNew.liveCopies (P.toVariant.acts ⟨a', ha'_lt⟩).inputs (P.actInBindings a') = true := by
                  simp only [bindingsValidBool, PipeSpec.toVariant, PipeSpec.actInBindings, hst_a']
                  have hmodA' : a' % P.K = r.val := (pipe_mul_add_div_mod P k r).2
                  rw [hmodA']
                  cases hz : (r.val == 0) with
                  | true => rfl
                  | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte, List.length_singleton, beq_self_eq_true,
                      Bool.true_and, List.zip_cons_cons, List.zip_nil_right, List.all_cons, List.all_nil,
                      Bool.and_true, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
                    have hrpos : r.val > 0 := by have := ne_of_beq_false hz; omega
                    have hltPrev := hpred_key hrpos
                    have heq : a' - 1 = P.K * k + (r.val - 1) := by dsimp only [a']; omega
                    have hprevDone : a' - 1 ∈ sNew.done := by
                      rw [heq]
                      exact (hsim.done_prefix ⟨r.val - 1, by omega⟩ k hk_lt).mpr hltPrev
                    have hmodPrev : (a' - 1) % P.K = r.val - 1 := by
                      rw [heq]
                      exact (pipe_mul_add_div_mod P k ⟨r.val - 1, by omega⟩).2
                    have ha'Sub : a' - 1 + 1 = a' := by dsimp only [a']; omega
                    have hshPrev : P.shouldBeLive sNew (a' - 1) :=
                      ⟨by omega, hprevDone, Or.inl ⟨by omega, by rw [ha'Sub]; exact hnotDoneNew⟩⟩
                    exact ⟨P.prodCopy (a' - 1), (hsim.clNew.live_iff _).mpr ⟨a' - 1, hshPrev, rfl⟩, ⟨rfl, rfl⟩, rfl⟩
                have houtNew : outRegionsMatchBool (P.toVariant.acts ⟨a', ha'_lt⟩).outputs (P.actOutRegs a') = true := by
                  simp only [PipeSpec.toVariant, PipeSpec.actOutRegs, hst_a']
                  cases P.stageHasOut r <;> simp [outRegionsMatchBool, PipeSpec.stageOutReg]
                have hmemNew : memAllocValidBool h (occupiedRegions sNew) (P.actOutRegs a' ++ []) = true := by
                  have hregsEq : P.actOutRegs a' = P.actOutRegs a := by
                    simp [PipeSpec.actOutRegs, hst_a', r]
                  rw [hregsEq]
                  simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hmemOld ⊢
                  refine ⟨⟨hmemOld.1.1, hmemOld.1.2.1, ?_⟩, ?_⟩
                  · intro nr hnr _ _
                    have hnr_c := (List.mem_filter.mp hnr).2
                    have hnr_m := (List.mem_filter.mp hnr).1
                    simp only [List.append_nil, PipeSpec.actOutRegs] at hnr_m
                    split at hnr_m
                    · simp only [List.mem_singleton] at hnr_m; subst hnr_m
                      simp [Region.isContiguousBool, PipeSpec.stageOutReg, P.pool.isLt, P.pool_kind] at hnr_c
                    · cases hnr_m
                  · intro sp hsp
                    have hpOld := hmemOld.2 sp hsp
                    cases hmk : h.memKind sp with
                    | contiguous _ => rfl
                    | paged cap =>
                      simp only [hmk, decide_eq_true_eq] at hpOld ⊢
                      rw [spaceUsed_append] at hpOld ⊢
                      by_cases hspPool : sp = P.pool
                      · subst hspPool
                        rw [rankSim_spaceUsed_eq P hsim]
                        exact hpOld
                      · -- No region in `occupiedRegions sNew` ever resides in a space `sp ≠ P.pool`!
                        have hspNe : sp.val ≠ P.pool.val := fun he => hspPool (Fin.ext he)
                        have hzeroNew : spaceUsed (occupiedRegions sNew) sp.val = 0 := by
                          have hgen : ∀ rs : List Region, (∀ rg ∈ rs, rg.space = P.pool.val) →
                              spaceUsed rs sp.val = 0 := by
                            intro rs
                            induction rs with
                            | nil => intro _; rfl
                            | cons rg rgs ih2 =>
                              intro hall
                              have hrg := hall rg List.mem_cons_self
                              have hne : (rg.space == sp.val) = false := beq_false_of_ne (by omega)
                              simp [spaceUsed_cons, hne, ih2 (fun x hx => hall x (List.mem_cons_of_mem _ hx))]
                          apply hgen
                          intro rg hrg
                          simp only [occupiedRegions, List.mem_append, List.mem_map, List.mem_flatMap] at hrg
                          rcases hrg with ⟨c, hc, rfl⟩ | ⟨inf, hinfm, hreg⟩
                          · rcases (hsim.clNew.live_iff c).mp hc with ⟨x, _, rfl⟩; rfl
                          · rcases hsim.clNew.inf_shape inf hinfm with ⟨_, hout, hscr, _⟩
                            rw [hout, hscr] at hreg
                            simp only [PipeSpec.actOutRes] at hreg
                            split at hreg
                            · rcases hreg with ⟨p, hp, rfl⟩ | hnil
                              · simp only [List.mem_singleton] at hp; rw [hp]; rfl
                              · cases hnil
                            · simp at hreg
                        rw [hzeroNew]
                        omega
                let newInfNew : InFlight := {
                  act := a', rem := P.dur r, pinned := P.actInBindings a',
                  outRes := ((P.toVariant.acts ⟨a', ha'_lt⟩).outputs.map (·.1)).zip (P.actOutRegs a'),
                  scratch := []
                }
                have hstepNew : step h P.toVariant sNew (.launch a' (P.actInBindings a') (P.actOutRegs a') []) =
                    some { sNew with inFlight := newInfNew :: sNew.inFlight } := by
                  have ha'V : a' < P.toVariant.numActs := ha'_lt
                  have hnotInfBool : sNew.inFlight.any (fun inf => inf.act == a') = false := by
                    simp only [List.any_eq_false, beq_iff_eq]; exact hnotInfNew
                  have hengEq : (P.toVariant.acts ⟨a', ha'V⟩).eng = P.eng r := by
                    simp [PipeSpec.toVariant, hst_a']
                  have hengLt : inFlightOnEngine P.toVariant sNew (P.toVariant.acts ⟨a', ha'V⟩).eng <
                      h.cap (P.toVariant.acts ⟨a', ha'V⟩).eng := by
                    rw [hengEq, heng0New, P.eng_cap1 r]
                    exact Nat.zero_lt_one
                  have hscrNew : scratchRegionsMatchBool (P.toVariant.acts ⟨a', ha'V⟩).scratch [] = true := rfl
                  have hdurEq : (P.toVariant.acts ⟨a', ha'V⟩).dur = P.dur r := by
                    simp [PipeSpec.toVariant, hst_a']
                  simp only [List.contains_eq_mem] at hpredsNew
                  simp only [step, ha'V, dite_true, List.contains_eq_mem,
                    decide_eq_false hnotDoneNew, hnotInfBool, Bool.not_false, Bool.and_true,
                    hpredsNew, hbindNew, hengLt, decide_true, houtNew, hscrNew, hmemNew]
                  simp only [newInfNew, hdurEq, ↓reduceIte]
                -- Prove `RankSim` after launch and updated `startedCntStage`
                let sNew1 : State := { sNew with inFlight := newInfNew :: sNew.inFlight }
                let newInfOld : InFlight := {
                  act := a, rem := P.dur r, pinned := P.actInBindings a,
                  outRes := ((P.toVariant.acts ⟨a, ha⟩).outputs.map (·.1)).zip (P.actOutRegs a),
                  scratch := []
                }
                let sOld1 : State := { sOld with inFlight := newInfOld :: sOld.inFlight }
                have houtResNew : newInfNew.outRes = P.actOutRes a' := by
                  simp only [newInfNew, PipeSpec.toVariant, PipeSpec.actOutRegs, PipeSpec.actOutRes, hst_a']
                  cases P.stageHasOut r <;> rfl
                have houtResOld : newInfOld.outRes = P.actOutRes a := by
                  simp only [newInfOld, PipeSpec.toVariant, PipeSpec.actOutRegs, PipeSpec.actOutRes]
                  cases P.stageHasOut r <;> rfl
                have hclNew1 : IsCleanedPipeState P sNew1 := by
                  refine ⟨step_wf hsim.clNew.wf hstepNew, hsim.clNew.done_valid, hsim.clNew.live_iff, ?_⟩
                  intro inf hinfm
                  simp only [sNew1, List.mem_cons] at hinfm
                  rcases hinfm with rfl | hold
                  · exact ⟨rfl, houtResNew, rfl, by simp [newInfNew, hst_a']⟩
                  · exact hsim.clNew.inf_shape inf hold
                have hclOld1 : IsCleanedPipeState P sOld1 := by
                  refine ⟨step_wf hsim.clOld.wf hstOld', hsim.clOld.done_valid, hsim.clOld.live_iff, ?_⟩
                  intro inf hinfm
                  simp only [sOld1, List.mem_cons] at hinfm
                  rcases hinfm with rfl | hold
                  · exact ⟨rfl, houtResOld, rfl, Nat.le_refl _⟩
                  · exact hsim.clOld.inf_shape inf hold
                have hsim1 : RankSim P sNew1 sOld1 := by
                  refine ⟨hclNew1, hclOld1, hsim.clock_eq, hsim.done_prefix, ?_, ?_⟩
                  · intro r' rem
                    simp only [sOld1, sNew1, List.mem_cons]
                    constructor
                    · rintro ⟨inf, rfl | hold, hmod, hrem⟩
                      · have hreq : r' = r := Fin.ext hmod.symm
                        subst hreq
                        exact ⟨newInfNew, Or.inl rfl, rfl, hrem⟩
                      · rcases (hsim.inf_match r' rem).mp ⟨inf, hold, hmod, hrem⟩ with ⟨inf', hm', ha', hr'⟩
                        exact ⟨inf', Or.inr hm', ha', hr'⟩
                    · rintro ⟨inf', rfl | hold', hact', hrem⟩
                      · have hmod' : a' % P.K = r.val := (pipe_mul_add_div_mod P k r).2
                        have hmodR : a' % P.K = r'.val := by
                          dsimp only [newInfNew] at hact'
                          rw [hact']; exact (pipe_mul_add_div_mod P _ r').2
                        have hreq : r' = r := Fin.ext (hmodR.symm.trans hmod')
                        subst hreq
                        exact ⟨newInfOld, Or.inl rfl, rfl, hrem⟩
                      · rcases (hsim.inf_match r' rem).mpr ⟨inf', hold', hact', hrem⟩ with ⟨inf, hm, hmod, hr⟩
                        exact ⟨inf, Or.inr hm, hmod, hr⟩
                  · intro inf' hinf'm
                    simp only [sNew1, List.mem_cons] at hinf'm
                    rcases hinf'm with rfl | hold'
                    · simp only [newInfNew, hst_a']; rfl
                    · exact hsim.inf_canon inf' hold'
                have hcnt_eq : (fun r' => if r' = r then startedCntStage P sOld r + 1 else startedCntStage P sOld r') =
                    startedCntStage P sOld1 := by
                  funext r'
                  have hdc : doneCntStage P sOld1 r' = doneCntStage P sOld r' := rfl
                  simp only [startedCntStage, hdc, sOld1, List.any_cons, newInfOld]
                  by_cases hreq : r' = r
                  · subst hreq
                    have hmodA : (a % P.K == r.val) = true := beq_iff_eq.mpr rfl
                    simp only [↓reduceIte, hmodA, Bool.true_or, hanyROld, Bool.false_eq_true, Nat.add_zero]
                  · have hneMod : (a % P.K == r'.val) = false :=
                      beq_false_of_ne (fun he => hreq (Fin.ext he.symm))
                    simp only [hreq, ↓reduceIte, hneMod, Bool.false_or]
                rcases ih sNew1 sOld1 sEndOld' cmdsRestOld hsim1 h2 with ⟨cmdsRestNew, sEndNew, hexRest, hsimEnd⟩
                refine ⟨P.expandMacroOp sNew (.launch a') ++ cmdsRestNew, sEndNew, ?_, hsimEnd⟩
                simp only [PipeSpec.relabelOpsAux]
                have hactEq : P.K * startedCntStage P sOld r + r.val = a' := by
                  simp [hstartEq, k, a']
                rw [hactEq, hcnt_eq]
                simp only [PipeSpec.expandMacroTrace, PipeSpec.expandMacroOp, exec, hstepNew]
                dsimp only [sNew1] at hexRest
                rw [hexRest]
              · cases hstOld
            · cases hstOld
        | tickAndClean =>
          rcases macroStep_tickAndClean_cleaned P hsim.clOld with ⟨hmacroOld, hclOld1⟩
          rcases macroStep_tickAndClean_cleaned P hsim.clNew with ⟨hmacroNew, hclNew1⟩
          simp only [PipeSpec.macroStep] at hmacroOld hmacroNew
          rw [hmacroOld] at h1
          injection h1 with hsOldEq; subst hsOldEq
          let finOld := (sOld.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
          let runOld := (sOld.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
          let finNew := (sNew.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem == 0)
          let runNew := (sNew.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
          let sOld1 : State := {
            clock := sOld.clock + 1
            done := finOld.map (·.act) ++ sOld.done
            liveCopies := (finOld.flatMap (fun inf => makeProdCopies inf.act inf.outRes) ++ sOld.liveCopies).filter
              (fun c => !(P.cleanupCidsForFinished finOld).contains c.cid)
            inFlight := runOld
          }
          let sNew1 : State := {
            clock := sNew.clock + 1
            done := finNew.map (·.act) ++ sNew.done
            liveCopies := (finNew.flatMap (fun inf => makeProdCopies inf.act inf.outRes) ++ sNew.liveCopies).filter
              (fun c => !(P.cleanupCidsForFinished finNew).contains c.cid)
            inFlight := runNew
          }
          have hfin_stage_iff : ∀ r : Fin P.K,
              (∃ inf ∈ sOld.inFlight, inf.act % P.K = r.val ∧ inf.rem = 1) ↔
              (∃ inf' ∈ sNew.inFlight, inf'.act = P.K * doneCntStage P sOld r + r.val ∧ inf'.rem = 1) :=
            fun r => hsim.inf_match r 1
          have hdoneCnt_tick : ∀ r : Fin P.K,
              doneCntStage P sOld1 r =
                doneCntStage P sOld r +
                  (if sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) then 1 else 0) := by
            intro r
            by_cases hfinR : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = true
            · simp only [hfinR, ↓reduceIte]
              rcases List.any_eq_true.mp hfinR with ⟨orig, horig, hok⟩
              simp only [Bool.and_eq_true, beq_iff_eq] at hok
              have hlt := hsim.clOld.wf.inFlight_valid orig horig
              rcases pipe_act_decomp P hlt with ⟨hi0, hdm0⟩
              have harg : P.K * (orig.act / P.K) + r.val = orig.act := by rw [← hok.1]; exact hdm0
              simp only [doneCntStage]
              apply filter_add_one_length (List.range P.n) List.nodup_range _ _ (orig.act / P.K)
                (List.mem_range.mpr hi0)
              · simp only [List.contains_eq_mem, decide_eq_false_iff_not, harg]
                exact hsim.clOld.wf.done_disjoint_inFlight orig horig
              · simp only [sOld1, List.contains_eq_mem, decide_eq_true_eq, List.mem_append,
                  List.mem_map, finOld, List.mem_filter]
                left
                exact ⟨{ orig with rem := orig.rem - 1 }, ⟨⟨orig, horig, rfl⟩, by simp [hok.2]⟩, harg.symm⟩
              · intro i hi hne
                by_cases hmem : P.K * i + r.val ∈ sOld.done
                · have hmem1 : P.K * i + r.val ∈ sOld1.done := List.mem_append_right _ hmem
                  simp only [List.contains_eq_mem, decide_eq_true hmem, decide_eq_true hmem1]
                · have hnotMem1 : P.K * i + r.val ∉ sOld1.done := by
                    simp only [sOld1, finOld, List.mem_append, List.mem_map, List.mem_filter, not_or]
                    refine ⟨?_, hmem⟩
                    rintro ⟨_, ⟨⟨orig2, horig2, rfl⟩, _⟩, hact2⟩
                    have hmod2 : orig2.act % P.K = r.val := by
                      rw [hact2]; exact (pipe_mul_add_div_mod P i r).2
                    have hsame := pipe_inFlight_stage_unique P hsim.clOld.wf horig2 horig (hmod2.trans hok.1.symm)
                    subst hsame
                    have hdiv := (pipe_mul_add_div_mod P i r).1
                    rw [← hact2] at hdiv
                    exact hne hdiv.symm
                  simp only [List.contains_eq_mem, decide_eq_false hmem, decide_eq_false hnotMem1]
            · simp only [Bool.not_eq_true] at hfinR
              simp only [hfinR, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, doneCntStage]
              congr 1
              apply list_filter_congr_bool
              intro i _
              by_cases hmem : P.K * i + r.val ∈ sOld.done
              · have hmem1 : P.K * i + r.val ∈ sOld1.done := List.mem_append_right _ hmem
                simp only [List.contains_eq_mem, decide_eq_true hmem, decide_eq_true hmem1]
              · have hnotMem1 : P.K * i + r.val ∉ sOld1.done := by
                  simp only [sOld1, finOld, List.mem_append, List.mem_map, List.mem_filter, not_or]
                  refine ⟨?_, hmem⟩
                  rintro ⟨_, ⟨⟨orig2, horig2, rfl⟩, hrem0⟩, hact2⟩
                  have hpos := hsim.clOld.wf.inFlight_pos orig2 horig2
                  simp only [beq_iff_eq] at hrem0
                  have hrem1 : orig2.rem = 1 := by omega
                  have hmod2 : orig2.act % P.K = r.val := by
                    rw [hact2]; exact (pipe_mul_add_div_mod P i r).2
                  have hanyT : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = true :=
                    List.any_eq_true.mpr ⟨orig2, horig2, by simp [hmod2, hrem1]⟩
                  rw [hanyT] at hfinR; cases hfinR
                simp only [List.contains_eq_mem, decide_eq_false hmem, decide_eq_false hnotMem1]
          have hsim1 : RankSim P sNew1 sOld1 := by
            refine ⟨hclNew1, hclOld1, by simp [sNew1, sOld1, hsim.clock_eq], ?_, ?_, ?_⟩
            · -- done_prefix at sNew1 vs sOld1
              intro r i hi
              rw [hdoneCnt_tick r]
              simp only [sNew1, finNew, List.mem_append, List.mem_map, List.mem_filter, beq_iff_eq]
              rw [hsim.done_prefix r i hi]
              by_cases hfinR : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = true
              · simp only [hfinR, ↓reduceIte]
                rcases List.any_eq_true.mp hfinR with ⟨orig, horig, hok⟩
                simp only [Bool.and_eq_true, beq_iff_eq] at hok
                rcases (hfin_stage_iff r).mp ⟨orig, horig, hok.1, hok.2⟩ with ⟨inf', hinf'm, hact', hrem'⟩
                constructor
                · rintro (⟨_, ⟨⟨o', ho', rfl⟩, hrem0⟩, hactO⟩ | hlt)
                  · have hmodO : o'.act % P.K = r.val := by
                      rw [hactO]; exact (pipe_mul_add_div_mod P i r).2
                    have hreq : P.stageOf o'.act = r := Fin.ext hmodO
                    have hcan := hsim.inf_canon o' ho'
                    rw [hreq] at hcan
                    have hdiv1 := (pipe_mul_add_div_mod P i r).1
                    have hdiv2 := (pipe_mul_add_div_mod P (doneCntStage P sOld r) r).1
                    rw [← hactO, hcan] at hdiv1
                    rw [hdiv2] at hdiv1
                    omega
                  · omega
                · intro hlt
                  by_cases heq : i = doneCntStage P sOld r
                  · subst heq
                    left
                    exact ⟨{ inf' with rem := inf'.rem - 1 }, ⟨⟨inf', hinf'm, rfl⟩, by simp [hrem']⟩, hact'⟩
                  · exact Or.inr (by omega)
              · simp only [Bool.not_eq_true] at hfinR
                simp only [hfinR, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
                constructor
                · rintro (⟨_, ⟨⟨o', ho', rfl⟩, hrem0⟩, hactO⟩ | hlt)
                  · exfalso
                    have hpos := hsim.clNew.wf.inFlight_pos o' ho'
                    have hrem1 : o'.rem = 1 := by dsimp only at hrem0; omega
                    have hmodO : o'.act % P.K = r.val := by
                      rw [hactO]; exact (pipe_mul_add_div_mod P i r).2
                    have hreq : P.stageOf o'.act = r := Fin.ext hmodO
                    have hcan := hsim.inf_canon o' ho'
                    rw [hreq] at hcan
                    rcases (hfin_stage_iff r).mpr ⟨o', ho', hcan, hrem1⟩ with ⟨orig, horig, hm, hr1⟩
                    have hanyT : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = true :=
                      List.any_eq_true.mpr ⟨orig, horig, by simp [hm, hr1]⟩
                    rw [hanyT] at hfinR; cases hfinR
                  · exact hlt
                · exact Or.inr
            · -- inf_match at sNew1 vs sOld1
              intro r rem
              simp only [sOld1, sNew1, runOld, runNew, List.mem_filter, List.mem_map, bne_iff_ne, ne_eq]
              constructor
              · rintro ⟨_, ⟨⟨orig, horig, rfl⟩, hne0⟩, hmod, hrem⟩
                dsimp only at hne0 hmod hrem
                have hgt1 : orig.rem > 1 := by omega
                have hnotFin : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = false := by
                  simp only [List.any_eq_false, Bool.and_eq_true, beq_iff_eq]
                  intro inf2 hinf2 ⟨hm2, hr2⟩
                  have hsame := pipe_inFlight_stage_unique P hsim.clOld.wf hinf2 horig (hm2.trans hmod.symm)
                  subst hsame; omega
                have hdcEq : doneCntStage P sOld1 r = doneCntStage P sOld r := by
                  rw [hdoneCnt_tick r, hnotFin]; simp
                rcases (hsim.inf_match r orig.rem).mp ⟨orig, horig, hmod, rfl⟩ with ⟨inf', hinf'm, hact', hrem'⟩
                refine ⟨{ inf' with rem := inf'.rem - 1 }, ⟨⟨inf', hinf'm, rfl⟩, by dsimp only; omega⟩, ?_, by dsimp only; omega⟩
                rw [hdcEq]; exact hact'
              · rintro ⟨_, ⟨⟨inf', hinf'm, rfl⟩, hne0⟩, hact', hrem⟩
                dsimp only at hne0 hact' hrem
                have hmod' : inf'.act % P.K = r.val := by
                  rw [hact']; exact (pipe_mul_add_div_mod P _ r).2
                have hreq : P.stageOf inf'.act = r := Fin.ext hmod'
                have hcan := hsim.inf_canon inf' hinf'm
                rw [hreq] at hcan
                rcases (hsim.inf_match r inf'.rem).mpr ⟨inf', hinf'm, hcan, rfl⟩ with ⟨orig, horig, hmod, hremO⟩
                exact ⟨{ orig with rem := orig.rem - 1 }, ⟨⟨orig, horig, rfl⟩, by dsimp only; omega⟩, hmod, by dsimp only; omega⟩
            · -- inf_canon at sNew1
              intro inf' hinf'm
              simp only [sNew1, runNew, List.mem_filter, List.mem_map, bne_iff_ne, ne_eq] at hinf'm
              rcases hinf'm with ⟨⟨orig', horig', rfl⟩, hne0⟩
              dsimp only at hne0 ⊢
              let r := P.stageOf orig'.act
              have hcan := hsim.inf_canon orig' horig'
              rcases (hsim.inf_match r orig'.rem).mpr ⟨orig', horig', hcan, rfl⟩ with ⟨orig, horig, hmod, hremO⟩
              have hnotFin : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = false := by
                simp only [List.any_eq_false, Bool.and_eq_true, beq_iff_eq]
                intro inf2 hinf2 ⟨hm2, hr2⟩
                have hsame := pipe_inFlight_stage_unique P hsim.clOld.wf hinf2 horig (hm2.trans hmod.symm)
                subst hsame; omega
              have hdcEq : doneCntStage P sOld1 r = doneCntStage P sOld r := by
                rw [hdoneCnt_tick r, hnotFin]; simp
              rw [hdcEq]
              exact hcan
          -- Crucial invariance: `startedCntStage P sOld1 = startedCntStage P sOld`!
          have hstart_inv : startedCntStage P sOld1 = startedCntStage P sOld := by
            funext r
            simp only [startedCntStage, hdoneCnt_tick r]
            by_cases hfinR : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = true
            · rcases List.any_eq_true.mp hfinR with ⟨orig, horig, hok⟩
              simp only [Bool.and_eq_true, beq_iff_eq] at hok
              have hanyOld : sOld.inFlight.any (fun inf => inf.act % P.K == r.val) = true :=
                List.any_eq_true.mpr ⟨orig, horig, beq_iff_eq.mpr hok.1⟩
              have hanyNew : sOld1.inFlight.any (fun inf => inf.act % P.K == r.val) = false := by
                simp only [sOld1, runOld, List.any_eq_false, List.mem_filter, List.mem_map, bne_iff_ne, ne_eq, beq_iff_eq]
                rintro _ ⟨⟨orig2, horig2, rfl⟩, hne0⟩ hmod2
                have hsame := pipe_inFlight_stage_unique P hsim.clOld.wf horig2 horig (hmod2.trans hok.1.symm)
                subst hsame; dsimp only at hne0; omega
              simp [hfinR, hanyOld, hanyNew]
            · simp only [Bool.not_eq_true] at hfinR
              have hanyEq : sOld1.inFlight.any (fun inf => inf.act % P.K == r.val) =
                  sOld.inFlight.any (fun inf => inf.act % P.K == r.val) := by
                cases h1 : sOld.inFlight.any (fun inf => inf.act % P.K == r.val) with
                | false =>
                  simp only [List.any_eq_false, beq_iff_eq] at h1
                  simp only [sOld1, runOld, List.any_eq_false, List.mem_filter, List.mem_map, beq_iff_eq]
                  rintro _ ⟨⟨orig2, horig2, rfl⟩, _⟩ hmod2
                  exact h1 orig2 horig2 hmod2
                | true =>
                  rcases List.any_eq_true.mp h1 with ⟨orig, horig, hmod⟩
                  have hpos := hsim.clOld.wf.inFlight_pos orig horig
                  have hne1 : orig.rem ≠ 1 := fun hr1 => by
                    have hanyT : sOld.inFlight.any (fun inf => inf.act % P.K == r.val && inf.rem == 1) = true :=
                      List.any_eq_true.mpr ⟨orig, horig, by simp [hmod, hr1]⟩
                    rw [hanyT] at hfinR; cases hfinR
                  simp only [sOld1, runOld, List.any_eq_true, List.mem_filter, List.mem_map, bne_iff_ne, ne_eq, beq_iff_eq]
                  exact ⟨{ orig with rem := orig.rem - 1 }, ⟨⟨orig, horig, rfl⟩, by dsimp only; omega⟩, eq_of_beq hmod⟩
              simp [hfinR, hanyEq]
          rcases ih sNew1 sOld1 sEndOld' cmdsRestOld hsim1 h2 with ⟨cmdsRestNew, sEndNew, hexRest, hsimEnd⟩
          refine ⟨P.expandMacroOp sNew .tickAndClean ++ cmdsRestNew, sEndNew, ?_, hsimEnd⟩
          simp only [PipeSpec.relabelOpsAux, PipeSpec.expandMacroTrace]
          rw [hmacroNew]
          dsimp only [sNew1, finNew, runNew] at hexRest ⊢
          rw [← hstart_inv, hexRest]

/-- Theorem 1B-1 (`monotone_pipeline_normalization`):
    For ANY homogeneous K-stage paged pipeline `P` (under arbitrarily tight or ample `poolCap`)
    and EVERY `LegalPlan h P.toVariant t`, there exists an engine-monotone, eager-free macro-step
    plan `opsMono` expanding to a concrete `LegalPlan h P.toVariant tMono` with the EXACT SAME
    makespan `deltaTime tMono = deltaTime t`. -/
theorem monotone_pipeline_normalization {h : Hardware} (P : PipeSpec h) (t : List Cmd)
    (hleg : LegalPlan h P.toVariant t) :
    ∃ (opsMono : List MacroOp) (tMono : List Cmd) (sEnd : State),
      P.isEngineMonotone opsMono ∧
      P.expandMacroTrace (initState P.toVariant) opsMono = some (tMono, sEnd) ∧
      LegalPlan h P.toVariant tMono ∧
      IsCleanedPipeState P sEnd ∧
      deltaTime tMono = deltaTime t := by
  rcases pipe_eager_free_normalize P t hleg with ⟨ops, cmdsEager, sEndOld, hexEager, hlegEager, hclEndOld, hdtEager⟩
  have hgoalOld : IsGoal P.toVariant sEndOld := by
    rcases expandMacroTrace_exec P ops (initState P.toVariant) sEndOld cmdsEager hexEager with ⟨hex1, _⟩
    rcases hlegEager with ⟨s', hex', hg'⟩
    rw [hex1] at hex'; injection hex' with hs; subst hs; exact hg'
  have hsimInit : RankSim P (initState P.toVariant) (initState P.toVariant) := by
    refine ⟨isCleaned_initState P, isCleaned_initState P, rfl, ?_, ?_, ?_⟩
    · intro r i _
      have h0 : doneCntStage P (initState P.toVariant) r = 0 := by
        simp [doneCntStage, initState]
      rw [h0]
      simp [initState]
    · intro r rem; simp [initState]
    · intro inf hinfm; simp [initState] at hinfm
  have hstartInit : startedCntStage P (initState P.toVariant) = fun _ => 0 := by
    funext r; simp [startedCntStage, doneCntStage, initState]
  have hrel := pipe_rank_relabel_sim P ops (initState P.toVariant) (initState P.toVariant)
    sEndOld cmdsEager hsimInit hexEager
  rw [hstartInit] at hrel
  rcases hrel with ⟨tMono, sEndNew, hexMono, hsimEnd⟩
  rcases expandMacroTrace_exec P (P.relabelOps ops) (initState P.toVariant) sEndNew tMono hexMono with
    ⟨hexCmdsMono, hdtMono⟩
  rcases expandMacroTrace_exec P ops (initState P.toVariant) sEndOld cmdsEager hexEager with
    ⟨_, hdtEager2⟩
  rcases relabelOps_isEngineMonotone P ops with ⟨hmono, hcntEq⟩
  have hgoalNew : IsGoal P.toVariant sEndNew := by
    simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff,
      List.any_eq_true, List.contains_eq_mem, decide_eq_true_eq, beq_iff_eq] at hgoalOld ⊢
    have hdoneAll : ∀ r : Fin P.K, doneCntStage P sEndOld r = P.n := by
      intro r
      simp only [doneCntStage]
      apply filter_prefix_length P.n P.n _ (Nat.le_refl P.n)
      intro i hi
      simp only [List.contains_eq_mem, decide_eq_true_eq, hi, iff_true]
      exact hgoalOld.1.1 (P.K * i + r.val) (List.mem_range.mpr (pipe_mul_add_lt P hi r))
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · intro a ha
      have halt : a < P.K * P.n := List.mem_range.mp ha
      rcases pipe_act_decomp P halt with ⟨hi, hdm⟩
      rw [← hdm]
      exact (hsimEnd.done_prefix (P.stageOf a) (a / P.K) hi).mpr (by rw [hdoneAll]; exact hi)
    · cases hinf : sEndNew.inFlight with
      | nil => rfl
      | cons inf _ =>
        have hmem : inf ∈ sEndNew.inFlight := by rw [hinf]; exact List.mem_cons_self
        have hcan := hsimEnd.inf_canon inf hmem
        rcases (hsimEnd.inf_match (P.stageOf inf.act) inf.rem).mpr ⟨inf, hmem, hcan, rfl⟩ with ⟨orig, horig, _, _⟩
        rw [hgoalOld.1.2] at horig; cases horig
    · intro p hp
      simp only [PipeSpec.toVariant] at hp
      cases hk : P.keepFinal with
      | false => simp [hk] at hp
      | true =>
        simp only [hk, ↓reduceIte, List.mem_map, List.mem_range] at hp
        rcases hp with ⟨i, hi, rfl⟩
        let rLast : Fin P.K := ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩
        let a := P.K * i + rLast.val
        have halt : a < P.K * P.n := pipe_mul_add_lt P hi rLast
        have hadone : a ∈ sEndNew.done :=
          (hsimEnd.done_prefix rLast i hi).mpr (by rw [hdoneAll]; exact hi)
        have hmod : a % P.K = P.K - 1 := (pipe_mul_add_div_mod P i rLast).2
        have hsh : P.shouldBeLive sEndNew a := ⟨halt, hadone, Or.inr ⟨by have := P.hK; omega, hk⟩⟩
        exact ⟨P.prodCopy a, (hsimEnd.clNew.live_iff _).mpr ⟨a, hsh, rfl⟩, rfl, rfl⟩
  refine ⟨P.relabelOps ops, tMono, sEndNew, hmono, hexMono, ⟨sEndNew, hexCmdsMono, hgoalNew⟩,
    hsimEnd.clNew, ?_⟩
  omega

/-! #### Bridge 1B Part 2: Frontier Recovery, Exact Occupancy, Parametric Bound, and Quadratic Witness -/

/-- Cleaned macro-step frontier `F = (c, a)` for a homogeneous K-stage paged pipeline `P`:
    - `doneCnt r`: number of completed tiles on stage `r` (`0 ≤ c_r ≤ n`),
    - `inFlightRem r`: remaining ticks of the unique in-flight tile on stage `r` (if any). -/
structure PipeFrontier {h : Hardware} (P : PipeSpec h) where
  doneCnt : Fin P.K → Nat
  inFlightRem : Fin P.K → Option Nat

/-- Exact paged-pool occupancy formula `U(F)` determined purely by the frontier `F`:
    `U(F) = Σ_{r < K-1} (c_r - c_{r+1}) b_r + Σ_{r < K} 1_{a_r ≠ none} b_r + ρ c_{K-1} b_{K-1}`. -/
def frontierMemUsed {h : Hardware} (P : PipeSpec h) (F : PipeFrontier P) : Nat :=
  ((List.finRange P.K).map (fun r =>
    if hr : r.val + 1 < P.K then
      (F.doneCnt r - F.doneCnt ⟨r.val + 1, hr⟩) * P.outSize r
    else 0)).sum +
  ((List.finRange P.K).map (fun r =>
    match F.inFlightRem r with
    | some _ => P.outSize r
    | none => 0)).sum +
  (if P.keepFinal then
     F.doneCnt ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩ *
       P.outSize ⟨P.K - 1, Nat.sub_lt P.hK Nat.zero_lt_one⟩
   else 0)

/-- Feasibility invariants satisfied by every reachable cleaned engine-monotone frontier. -/
def ValidFrontier {h : Hardware} (P : PipeSpec h) (F : PipeFrontier P) : Prop :=
  (∀ r : Fin P.K, F.doneCnt r ≤ P.n) ∧
  (∀ (r : Fin P.K) (hr : r.val + 1 < P.K), F.doneCnt ⟨r.val + 1, hr⟩ ≤ F.doneCnt r) ∧
  (∀ r : Fin P.K, ∀ rem, F.inFlightRem r = some rem →
    1 ≤ rem ∧ rem ≤ P.dur r ∧ F.doneCnt r < P.n) ∧
  (∀ (r : Fin P.K) (hr : r.val + 1 < P.K), F.inFlightRem ⟨r.val + 1, hr⟩ ≠ none →
    F.doneCnt ⟨r.val + 1, hr⟩ < F.doneCnt r) ∧
  frontierMemUsed P F ≤ P.poolCap

/-- Extract the compact frontier `F = (c, a)` from any macro-step state `s`. -/
def extractFrontier {h : Hardware} (P : PipeSpec h) (s : State) : PipeFrontier P where
  doneCnt := fun r => doneCntStage P s r
  inFlightRem := fun r =>
    match s.inFlight.find? (fun inf => inf.act % P.K == r.val) with
    | some inf => some inf.rem
    | none => none

/-- Canonical state reconstruction `reconstructPipeState P F` from a frontier `F` alone
    (with `clock = 0`, matching any state `s` with frontier `F` up to `StatePermEq` and `BehaviorEq`). -/
def reconstructPipeState {h : Hardware} (P : PipeSpec h) (F : PipeFrontier P) : State where
  clock := 0
  done := (List.finRange P.K).flatMap (fun r =>
    (List.range (F.doneCnt r)).map (fun i => P.K * i + r.val))
  liveCopies := (List.finRange P.K).flatMap (fun r =>
    if hr : r.val + 1 < P.K then
      ((List.range (F.doneCnt r)).filter (fun i => decide (F.doneCnt ⟨r.val + 1, hr⟩ ≤ i))).map
        (fun i => P.prodCopy (P.K * i + r.val))
    else if P.keepFinal then
      (List.range (F.doneCnt r)).map (fun i => P.prodCopy (P.K * i + r.val))
    else [])
  inFlight := (List.finRange P.K).filterMap (fun r =>
    match F.inFlightRem r with
    | none => none
    | some rem =>
      let a := P.K * F.doneCnt r + r.val
      some {
        act := a
        rem := rem
        pinned := P.actInBindings a
        outRes := P.actOutRes a
        scratch := []
      })

private theorem find?_mem_and_pred {α : Type} {p : α → Bool} :
    ∀ {l : List α} {x : α}, l.find? p = some x → x ∈ l ∧ p x = true
  | [], _, h => by simp at h
  | y :: ys, x, h => by
    simp only [List.find?] at h
    cases hp : p y with
    | true =>
      simp only [hp] at h
      injection h with hxy; subst hxy
      exact ⟨List.mem_cons_self, hp⟩
    | false =>
      simp only [hp] at h
      rcases find?_mem_and_pred h with ⟨hm, hpx⟩
      exact ⟨List.mem_cons_of_mem _ hm, hpx⟩

private theorem find?_eq_none_iff_all {α : Type} {p : α → Bool} :
    ∀ {l : List α}, l.find? p = none ↔ ∀ x ∈ l, p x = false
  | [] => by simp
  | y :: ys => by
    simp only [List.find?, List.mem_cons]
    cases hp : p y with
    | true =>
      simp only [reduceCtorEq, false_iff]
      intro hall
      have hy := hall y (Or.inl rfl)
      rw [hp] at hy; cases hy
    | false =>
      simp only [find?_eq_none_iff_all]
      constructor
      · intro hall x hx
        rcases hx with rfl | hxs
        · exact hp
        · exact hall x hxs
      · intro hall x hx
        exact hall x (Or.inr hx)

private theorem pipe_find?_eq_some_iff {h : Hardware} (P : PipeSpec h) {s : State}
    (hwf : WFState P.toVariant s) (r : Fin P.K) (inf : InFlight) :
    s.inFlight.find? (fun x => x.act % P.K == r.val) = some inf ↔
      inf ∈ s.inFlight ∧ inf.act % P.K = r.val := by
  constructor
  · intro hf
    rcases find?_mem_and_pred hf with ⟨hm, hp⟩
    exact ⟨hm, eq_of_beq hp⟩
  · rintro ⟨hm, hmod⟩
    cases hf : s.inFlight.find? (fun x => x.act % P.K == r.val) with
    | none =>
      have hall := find?_eq_none_iff_all.mp hf inf hm
      rw [beq_iff_eq.mpr hmod] at hall
      cases hall
    | some inf' =>
      rcases find?_mem_and_pred hf with ⟨hm', hp'⟩
      have heq := pipe_inFlight_stage_unique P hwf hm' hm ((eq_of_beq hp').trans hmod.symm)
      subst heq; rfl

theorem relabelOpsAux_of_isEngineMonotoneAux {h : Hardware} (P : PipeSpec h)
    (ops : List MacroOp) (cnt : Fin P.K → Nat)
    (hm : P.isEngineMonotoneAux cnt ops) :
    P.relabelOpsAux cnt ops = ops := by
  induction ops generalizing cnt with
  | nil => rfl
  | cons op rest ih =>
    cases op with
    | tickAndClean =>
      simp only [PipeSpec.relabelOpsAux, PipeSpec.isEngineMonotoneAux] at hm ⊢
      rw [ih cnt hm]
    | launch a =>
      simp only [PipeSpec.relabelOpsAux, PipeSpec.isEngineMonotoneAux] at hm ⊢
      rcases hm with ⟨ha, hrest⟩
      rw [← ha, ih _ hrest]

private theorem mono_macroTrace_rankSim {h : Hardware} (P : PipeSpec h)
    (ops : List MacroOp) (cmds : List Cmd) (sEnd : State)
    (hmono : P.isEngineMonotone ops)
    (hex : P.expandMacroTrace (initState P.toVariant) ops = some (cmds, sEnd)) :
    RankSim P sEnd sEnd := by
  have hsimInit : RankSim P (initState P.toVariant) (initState P.toVariant) := by
    refine ⟨isCleaned_initState P, isCleaned_initState P, rfl, ?_, ?_, ?_⟩
    · intro r i _
      have h0 : doneCntStage P (initState P.toVariant) r = 0 := by
        simp [doneCntStage, initState]
      rw [h0]
      simp [initState]
    · intro r rem; simp [initState]
    · intro inf hinfm; simp [initState] at hinfm
  have hstartInit : startedCntStage P (initState P.toVariant) = fun _ => 0 := by
    funext r; simp [startedCntStage, doneCntStage, initState]
  have hrel := pipe_rank_relabel_sim P ops (initState P.toVariant) (initState P.toVariant)
    sEnd cmds hsimInit hex
  rw [hstartInit] at hrel
  have hrelEq : P.relabelOpsAux (fun _ => 0) ops = ops :=
    relabelOpsAux_of_isEngineMonotoneAux P ops (fun _ => 0) hmono
  rw [hrelEq] at hrel
  rcases hrel with ⟨cmdsNew, sEndNew, hexNew, hsimEnd⟩
  rw [hex] at hexNew
  injection hexNew with hpair
  injection hpair with _ hsEq
  subst hsEq
  exact hsimEnd

private theorem rankSim_self_frontier_recovery {h : Hardware} (P : PipeSpec h) {s : State}
    (hsim : RankSim P s s) :
    let F := extractFrontier P s
    let sRec := reconstructPipeState P F
    IsCleanedPipeState P s ∧
    ValidFrontier P F ∧
    spaceUsed (occupiedRegions s) P.pool.val = frontierMemUsed P F ∧
    StatePermEq s sRec ∧
    BehaviorEq h P.toVariant s sRec := by
  intro F sRec
  have hcl := hsim.clNew
  -- 1. Exact occupancy equality with `frontierMemUsed P F`
  have hmemEq : spaceUsed (occupiedRegions s) P.pool.val = frontierMemUsed P F := by
    rw [cleaned_spaceUsed_eq_formula P hcl]
    simp only [frontierMemUsed, F, extractFrontier]
    congr 1
    congr 1
    congr 1
    apply List.map_congr_left
    intro r _
    cases hf : s.inFlight.find? (fun inf => inf.act % P.K == r.val) with
    | none =>
      have hall := find?_eq_none_iff_all.mp hf
      have hany : s.inFlight.any (fun inf => inf.act % P.K == r.val) = false := by
        simp only [List.any_eq_false]
        intro inf hinfm hbe
        rw [hall inf hinfm] at hbe; cases hbe
      simp [hany]
    | some inf =>
      rcases find?_mem_and_pred hf with ⟨hinfm, hbe⟩
      have hany : s.inFlight.any (fun inf => inf.act % P.K == r.val) = true :=
        List.any_eq_true.mpr ⟨inf, hinfm, hbe⟩
      simp [hany]
  -- 2. `ValidFrontier P F`
  have hvalF : ValidFrontier P F := by
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro r; exact doneCntStage_le_n P s r
    · intro r hr
      exact (filter_diff_length (List.range P.n)
        (fun i => s.done.contains (P.K * i + r.val))
        (fun i => s.done.contains (P.K * i + (r.val + 1)))
        (doneCntStage_mono P hcl.wf r hr)).2
    · intro r rem hf
      simp only [F, extractFrontier] at hf
      cases hfind : s.inFlight.find? (fun inf => inf.act % P.K == r.val) with
      | none => rw [hfind] at hf; cases hf
      | some inf =>
        rw [hfind] at hf
        injection hf with hremEq
        subst hremEq
        rcases find?_mem_and_pred hfind with ⟨hinfm, hbe⟩
        have hmod : inf.act % P.K = r.val := eq_of_beq hbe
        have hreq : P.stageOf inf.act = r := Fin.ext hmod
        have hpos := hcl.wf.inFlight_pos inf hinfm
        have hremLe := (hcl.inf_shape inf hinfm).2.2.2
        rw [hreq] at hremLe
        have hcan := hsim.inf_canon inf hinfm
        rw [hreq] at hcan
        have hlt : inf.act < P.K * P.n := hcl.wf.inFlight_valid inf hinfm
        have hdivLt : doneCntStage P s r < P.n := by
          have h1 := (pipe_act_decomp P hlt).1
          have h2 := (pipe_mul_add_div_mod P (doneCntStage P s r) r).1
          rw [← hcan] at h2
          omega
        exact ⟨hpos, hremLe, hdivLt⟩
    · intro r hr hne
      simp only [F, extractFrontier] at hne ⊢
      cases hfind : s.inFlight.find? (fun inf => inf.act % P.K == r.val + 1) with
      | none => rw [hfind] at hne; exact absurd rfl hne
      | some inf =>
        rcases find?_mem_and_pred hfind with ⟨hinfm, hbe⟩
        have hmod : inf.act % P.K = r.val + 1 := eq_of_beq hbe
        let rNext : Fin P.K := ⟨r.val + 1, hr⟩
        have hreq : P.stageOf inf.act = rNext := Fin.ext hmod
        have hcan := hsim.inf_canon inf hinfm
        rw [hreq] at hcan
        have hlt : inf.act < P.toVariant.numActs := hcl.wf.inFlight_valid inf hinfm
        have hne0 : (inf.act % P.K == 0) = false := beq_false_of_ne (by omega)
        have hpredMem : inf.act - 1 ∈ (P.toVariant.acts ⟨inf.act, hlt⟩).ctrlPreds := by
          simp [PipeSpec.toVariant, PipeSpec.stageOf, hne0]
        have hpredDone : inf.act - 1 ∈ s.done :=
          hcl.wf.preds_started inf hinfm hlt (inf.act - 1) hpredMem
        have hpredEq : inf.act - 1 = P.K * doneCntStage P s rNext + r.val := by
          change inf.act = P.K * doneCntStage P s rNext + (r.val + 1) at hcan
          omega
        rw [hpredEq] at hpredDone
        have hltN : doneCntStage P s rNext < P.n := by
          have h1 := (pipe_act_decomp P hlt).1
          have h2 := (pipe_mul_add_div_mod P (doneCntStage P s rNext) rNext).1
          rw [← hcan] at h2
          omega
        exact (hsim.done_prefix r (doneCntStage P s rNext) hltN).mp hpredDone
    · rw [← hmemEq]
      have hmv := hcl.wf.mem_valid
      simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hmv
      have hp := hmv.2 P.pool (List.mem_finRange P.pool)
      simp only [P.pool_kind, decide_eq_true_eq, List.nil_append] at hp
      exact hp
  -- 3. `StatePermEq s sRec`
  have hperm : StatePermEq s sRec := by
    refine ⟨?_, ?_, ?_⟩
    · -- done_iff
      intro a
      simp only [sRec, reconstructPipeState, List.mem_flatMap, List.mem_finRange, true_and,
        List.mem_map, List.mem_range, F, extractFrontier]
      constructor
      · intro hadone
        have halt := hcl.done_valid a hadone
        rcases pipe_act_decomp P halt with ⟨hi, hdm⟩
        let r := P.stageOf a
        have harg : P.K * (a / P.K) + r.val = a := hdm
        refine ⟨r, a / P.K, ?_, harg⟩
        exact (hsim.done_prefix r (a / P.K) hi).mp (harg.symm ▸ hadone)
      · rintro ⟨r, i, hilt, rfl⟩
        have hin : i < P.n := Nat.lt_of_lt_of_le hilt (doneCntStage_le_n P s r)
        exact (hsim.done_prefix r i hin).mpr hilt
    · -- live_perm
      let stageRec : Fin P.K → List LiveCopy := fun r =>
        if hr : r.val + 1 < P.K then
          ((List.range (F.doneCnt r)).filter (fun i => decide (F.doneCnt ⟨r.val + 1, hr⟩ ≤ i))).map
            (fun i => P.prodCopy (P.K * i + r.val))
        else if P.keepFinal then
          (List.range (F.doneCnt r)).map (fun i => P.prodCopy (P.K * i + r.val))
        else []
      have hrec_nd : sRec.liveCopies.Nodup := by
        have hst_nd : ∀ r : Fin P.K, (stageRec r).Nodup := by
          intro r
          simp only [stageRec]
          split
          · apply List.Pairwise.map (fun i => P.prodCopy (P.K * i + r.val))
              (fun i j hne heq => by
                have hval := congrArg LiveCopy.val heq
                simp only [PipeSpec.prodCopy] at hval
                have h1 := (pipe_mul_add_div_mod P i r).1
                have h2 := (pipe_mul_add_div_mod P j r).1
                rw [hval] at h1
                exact hne (h1.symm.trans h2))
              (List.nodup_range.filter _)
          · split
            · apply List.Pairwise.map (fun i => P.prodCopy (P.K * i + r.val))
                (fun i j hne heq => by
                  have hval := congrArg LiveCopy.val heq
                  simp only [PipeSpec.prodCopy] at hval
                  have h1 := (pipe_mul_add_div_mod P i r).1
                  have h2 := (pipe_mul_add_div_mod P j r).1
                  rw [hval] at h1
                  exact hne (h1.symm.trans h2))
                List.nodup_range
            · exact List.nodup_nil
        have hst_mod : ∀ r c, c ∈ stageRec r → c.val % P.K = r.val := by
          intro r c hc
          simp only [stageRec] at hc
          split at hc
          · rcases List.mem_map.mp hc with ⟨i, _, rfl⟩
            exact (pipe_mul_add_div_mod P i r).2
          · split at hc
            · rcases List.mem_map.mp hc with ⟨i, _, rfl⟩
              exact (pipe_mul_add_div_mod P i r).2
            · cases hc
        have hgen : ∀ l : List (Fin P.K), l.Nodup → (l.flatMap stageRec).Nodup := by
          intro l
          induction l with
          | nil => intro _; exact List.nodup_nil
          | cons r rs ih =>
            intro hnd
            simp only [List.nodup_cons] at hnd
            simp only [List.flatMap_cons, List.nodup_append]
            refine ⟨hst_nd r, ih hnd.2, ?_⟩
            intro c1 hc1 c2 hc2 heq
            subst heq
            rcases List.mem_flatMap.mp hc2 with ⟨r', hr', hc2'⟩
            have hreq : r = r' := Fin.ext ((hst_mod r c1 hc1).symm.trans (hst_mod r' c1 hc2'))
            exact hnd.1 (hreq ▸ hr')
        exact hgen (List.finRange P.K) (List.nodup_finRange P.K)
      apply (List.perm_ext_iff_of_nodup (nodup_of_map_local LiveCopy.cid hcl.wf.live_cids_nodup) hrec_nd).mpr
      intro c
      rw [hcl.live_iff]
      change (∃ a, P.shouldBeLive s a ∧ c = P.prodCopy a) ↔ c ∈ (List.finRange P.K).flatMap stageRec
      simp only [List.mem_flatMap, List.mem_finRange, true_and]
      constructor
      · rintro ⟨a, ⟨halt, hadone, hcase⟩, rfl⟩
        rcases pipe_act_decomp P halt with ⟨hi, hdm⟩
        let r := P.stageOf a
        have harg : P.K * (a / P.K) + r.val = a := hdm
        have hilt : a / P.K < F.doneCnt r :=
          (hsim.done_prefix r (a / P.K) hi).mp (harg.symm ▸ hadone)
        refine ⟨r, ?_⟩
        simp only [stageRec]
        rcases hcase with ⟨hrlt, hnotnext⟩ | ⟨hlast, hkeep⟩
        · have hrlt' : r.val + 1 < P.K := hrlt
          simp only [hrlt', dite_true, List.mem_map, List.mem_filter, List.mem_range, decide_eq_true_eq]
          have hge : F.doneCnt ⟨r.val + 1, hrlt'⟩ ≤ a / P.K := by
            apply Classical.byContradiction
            intro hlt2
            have hlt2' : a / P.K < doneCntStage P s ⟨r.val + 1, hrlt'⟩ := by
              change ¬(doneCntStage P s ⟨r.val + 1, hrlt'⟩ ≤ a / P.K) at hlt2; omega
            have hmemN := (hsim.done_prefix ⟨r.val + 1, hrlt'⟩ (a / P.K) hi).mpr hlt2'
            have harg1 : P.K * (a / P.K) + (r.val + 1) = a + 1 := by omega
            rw [harg1] at hmemN
            exact hnotnext hmemN
          exact ⟨a / P.K, ⟨hilt, hge⟩, by rw [harg]⟩
        · have hnotlt : ¬(r.val + 1 < P.K) := by change ¬(a % P.K + 1 < P.K); omega
          simp only [hnotlt, dite_false, hkeep, ↓reduceIte, List.mem_map, List.mem_range]
          exact ⟨a / P.K, hilt, by rw [harg]⟩
      · rintro ⟨r, hcr⟩
        simp only [stageRec] at hcr
        split at hcr
        · rename_i hrlt
          rcases List.mem_map.mp hcr with ⟨i, hi, rfl⟩
          simp only [List.mem_filter, List.mem_range, decide_eq_true_eq] at hi
          have hin : i < P.n := Nat.lt_of_lt_of_le hi.1 (doneCntStage_le_n P s r)
          have hdoneA : P.K * i + r.val ∈ s.done := (hsim.done_prefix r i hin).mpr hi.1
          have hmod := (pipe_mul_add_div_mod P i r).2
          refine ⟨P.K * i + r.val, ⟨pipe_mul_add_lt P hin r, hdoneA, Or.inl ⟨by omega, ?_⟩⟩, rfl⟩
          intro hdoneN
          have hadd : P.K * i + r.val + 1 = P.K * i + (r.val + 1) := by omega
          rw [hadd] at hdoneN
          have hlt2 := (hsim.done_prefix ⟨r.val + 1, hrlt⟩ i hin).mp hdoneN
          have hge : doneCntStage P s ⟨r.val + 1, hrlt⟩ ≤ i := hi.2
          omega
        · rename_i hnotlt
          split at hcr
          · rename_i hkeep
            rcases List.mem_map.mp hcr with ⟨i, hi, rfl⟩
            have hilt : i < F.doneCnt r := List.mem_range.mp hi
            have hin : i < P.n := Nat.lt_of_lt_of_le hilt (doneCntStage_le_n P s r)
            have hdoneA : P.K * i + r.val ∈ s.done := (hsim.done_prefix r i hin).mpr hilt
            have hmod := (pipe_mul_add_div_mod P i r).2
            have hrl := r.isLt
            exact ⟨P.K * i + r.val, ⟨pipe_mul_add_lt P hin r, hdoneA, Or.inr ⟨by omega, hkeep⟩⟩, rfl⟩
          · cases hcr
    · -- inFlight_perm
      let mkInf : Fin P.K → Option InFlight := fun r =>
        match F.inFlightRem r with
        | none => none
        | some rem =>
          let a := P.K * F.doneCnt r + r.val
          some { act := a, rem := rem, pinned := P.actInBindings a, outRes := P.actOutRes a, scratch := [] }
      have hmk_mod : ∀ r inf, mkInf r = some inf → inf.act % P.K = r.val := by
        intro r inf hm
        simp only [mkInf] at hm
        cases hfr : F.inFlightRem r with
        | none => rw [hfr] at hm; cases hm
        | some rem =>
          rw [hfr] at hm; injection hm with heq; subst heq
          exact (pipe_mul_add_div_mod P (F.doneCnt r) r).2
      have hrecInf_nd : sRec.inFlight.Nodup := by
        have hgen : ∀ l : List (Fin P.K), l.Nodup → (l.filterMap mkInf).Nodup := by
          intro l
          induction l with
          | nil => intro _; exact List.nodup_nil
          | cons r rs ih =>
            intro hnd
            simp only [List.nodup_cons] at hnd
            simp only [List.filterMap_cons]
            cases hm : mkInf r with
            | none => exact ih hnd.2
            | some inf =>
              rw [List.nodup_cons]
              refine ⟨?_, ih hnd.2⟩
              intro hmem
              rcases List.mem_filterMap.mp hmem with ⟨r', hr', hm'⟩
              have hreq : r = r' := Fin.ext ((hmk_mod r inf hm).symm.trans (hmk_mod r' inf hm'))
              exact hnd.1 (hreq ▸ hr')
        exact hgen (List.finRange P.K) (List.nodup_finRange P.K)
      apply (List.perm_ext_iff_of_nodup (nodup_of_map_local InFlight.act hcl.wf.inFlight_nodup) hrecInf_nd).mpr
      intro inf
      change inf ∈ s.inFlight ↔ inf ∈ (List.finRange P.K).filterMap mkInf
      simp only [List.mem_filterMap, List.mem_finRange, true_and]
      constructor
      · intro hinfm
        let r := P.stageOf inf.act
        have hfind : s.inFlight.find? (fun x => x.act % P.K == r.val) = some inf :=
          (pipe_find?_eq_some_iff P hcl.wf r inf).mpr ⟨hinfm, rfl⟩
        have hfr : F.inFlightRem r = some inf.rem := by
          simp only [F, extractFrontier, hfind]
        have hcan := hsim.inf_canon inf hinfm
        rcases hcl.inf_shape inf hinfm with ⟨hpin, hout, hscr, _⟩
        refine ⟨r, ?_⟩
        simp only [mkInf, hfr, Option.some.injEq]
        cases inf with
        | mk act rem pinned outRes scratch =>
          dsimp only at hcan hpin hout hscr
          have hactEq : P.K * F.doneCnt r + r.val = act := hcan.symm
          rw [hactEq, hpin, hout, hscr]
      · rintro ⟨r, hmk⟩
        simp only [mkInf] at hmk
        cases hfr : F.inFlightRem r with
        | none => rw [hfr] at hmk; cases hmk
        | some rem =>
          rw [hfr] at hmk; injection hmk with hinfEq
          simp only [F, extractFrontier] at hfr
          cases hfind : s.inFlight.find? (fun x => x.act % P.K == r.val) with
          | none => rw [hfind] at hfr; cases hfr
          | some orig =>
            rw [hfind] at hfr; injection hfr with hremEq
            rcases find?_mem_and_pred hfind with ⟨horig, hbe⟩
            have hreq : P.stageOf orig.act = r := Fin.ext (eq_of_beq hbe)
            have hcan := hsim.inf_canon orig horig
            rw [hreq] at hcan
            rcases hcl.inf_shape orig horig with ⟨hpin, hout, hscr, _⟩
            have heqOrig : orig = inf := by
              rw [← hinfEq]
              cases orig with
              | mk act rem0 pinned outRes scratch =>
                dsimp only at hcan hpin hout hscr hremEq
                subst hremEq
                have hactEq : act = P.K * F.doneCnt r + r.val := hcan
                simp only [hactEq, hpin, hout, hscr]
            exact heqOrig ▸ horig
  exact ⟨hcl, hvalF, hmemEq, hperm, statePermEq_behaviorEq hperm⟩

/-- Theorem 1B-2 (`monotone_pipeline_frontier_recovery`):
    After ANY engine-monotone cleaned macro-op prefix `ops`, the reached state `s` is:
    1. a cleaned pipeline state (`IsCleanedPipeState P s`);
    2. summarized by a feasible frontier `F = extractFrontier P s` (`ValidFrontier P F`);
    3. satisfies the exact paged-pool occupancy identity `spaceUsed (occupiedRegions s) pool = frontierMemUsed P F`;
    4. permutation-equivalent (`StatePermEq`) and behaviorally equivalent (`BehaviorEq`) to
       the canonical state `reconstructPipeState P F` determined solely by `F`. -/
theorem monotone_pipeline_frontier_recovery {h : Hardware} (P : PipeSpec h)
    (ops : List MacroOp) (cmds : List Cmd) (s : State)
    (hmono : P.isEngineMonotone ops)
    (hex : P.expandMacroTrace (initState P.toVariant) ops = some (cmds, s)) :
    let F := extractFrontier P s
    let sRec := reconstructPipeState P F
    IsCleanedPipeState P s ∧
    ValidFrontier P F ∧
    spaceUsed (occupiedRegions s) P.pool.val = frontierMemUsed P F ∧
    StatePermEq s sRec ∧
    BehaviorEq h P.toVariant s sRec :=
  rankSim_self_frontier_recovery P (mono_macroTrace_rankSim P ops cmds s hmono hex)

/-- Two engine-monotone cleaned prefixes reaching the same frontier `F` have behaviorally
    indistinguishable continuation sets (`BehaviorEq`). -/
theorem monotone_pipeline_same_frontier_behaviorEq {h : Hardware} (P : PipeSpec h)
    {ops₁ ops₂ : List MacroOp} {cmds₁ cmds₂ : List Cmd} {s₁ s₂ : State}
    (hm₁ : P.isEngineMonotone ops₁) (hm₂ : P.isEngineMonotone ops₂)
    (hex₁ : P.expandMacroTrace (initState P.toVariant) ops₁ = some (cmds₁, s₁))
    (hex₂ : P.expandMacroTrace (initState P.toVariant) ops₂ = some (cmds₂, s₂))
    (hF : extractFrontier P s₁ = extractFrontier P s₂) :
    StatePermEq s₁ s₂ ∧ BehaviorEq h P.toVariant s₁ s₂ := by
  have h1 := (monotone_pipeline_frontier_recovery P ops₁ cmds₁ s₁ hm₁ hex₁).2.2.2.1
  have h2 := (monotone_pipeline_frontier_recovery P ops₂ cmds₂ s₂ hm₂ hex₂).2.2.2.1
  rw [hF] at h1
  have hperm : StatePermEq s₁ s₂ := statePermEq_trans h1 (statePermEq_symm h2)
  exact ⟨hperm, statePermEq_behaviorEq hperm⟩

/-! #### Parametric Frontier Count Upper Bound -/

/-- Product of a list of natural numbers. -/
def listProd : List Nat → Nat
  | [] => 1
  | x :: xs => x * listProd xs

/-- Constructive Cartesian product enumerating all functions `f : Fin m → α` with `∀ i, f i ∈ dom i`. -/
def enumFinFun {α : Type} : {m : Nat} → (Fin m → List α) → List (Fin m → α)
  | 0, _ => [fun i => Fin.elim0 i]
  | m + 1, dom =>
    (dom ⟨0, Nat.zero_lt_succ m⟩).flatMap (fun v =>
      (enumFinFun (fun i : Fin m => dom i.succ)).map (fun f =>
        fun (j : Fin (m + 1)) =>
          match j with
          | ⟨0, _⟩ => v
          | ⟨k + 1, hk⟩ => f ⟨k, Nat.lt_of_succ_lt_succ hk⟩))

private theorem length_flatMap_const {α β : Type} (l : List α) (f : α → List β) (c : Nat)
    (hc : ∀ x ∈ l, (f x).length = c) :
    (l.flatMap f).length = l.length * c := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons,
      hc x List.mem_cons_self, ih (fun y hy => hc y (List.mem_cons_of_mem _ hy)),
      Nat.add_mul, Nat.one_mul]
    omega

theorem enumFinFun_length {α : Type} : {m : Nat} → (dom : Fin m → List α) →
    (enumFinFun dom).length = listProd ((List.finRange m).map (fun i => (dom i).length))
  | 0, _ => rfl
  | m + 1, dom => by
    simp only [enumFinFun, List.finRange_succ, List.map_cons, List.map_map, listProd]
    rw [length_flatMap_const _ _ (enumFinFun (fun i : Fin m => dom i.succ)).length
      (fun _ _ => List.length_map ..)]
    rw [enumFinFun_length (fun i : Fin m => dom i.succ)]
    rfl

theorem enumFinFun_complete {α : Type} : {m : Nat} → (dom : Fin m → List α) → (f : Fin m → α) →
    (∀ i, f i ∈ dom i) → f ∈ enumFinFun dom
  | 0, _, f, _ => by
    simp only [enumFinFun, List.mem_singleton]
    funext i; exact Fin.elim0 i
  | m + 1, dom, f, hall => by
    simp only [enumFinFun, List.mem_flatMap, List.mem_map]
    refine ⟨f ⟨0, Nat.zero_lt_succ m⟩, hall ⟨0, Nat.zero_lt_succ m⟩,
      fun i : Fin m => f i.succ, enumFinFun_complete _ _ (fun i => hall i.succ), ?_⟩
    funext j
    cases j with
    | mk v hv =>
      cases v with
      | zero => rfl
      | succ k => rfl

/-- Recover monotone stage counts `c_0 ≥ c_1 ≥ ... ≥ c_{K-1}` from `c_0` and non-negative lags
    `Δ_r = c_r - c_{r+1}` (`r < K - 1`). -/
def doneCntFromLags {K : Nat} (c0 : Nat) (lags : Fin (K - 1) → Nat) : Fin K → Nat
  | ⟨0, _⟩ => c0
  | ⟨r + 1, hr⟩ => doneCntFromLags c0 lags ⟨r, by omega⟩ - lags ⟨r, by omega⟩

/-- Explicit finite enumeration of a superset of all `ValidFrontier P F` tuples, factored as:
    `c_0 ∈ [0..n]`, `Δ_r ∈ [0..⌊M/b_r⌋]` for `r < K - 1`, and `a_r ∈ {none, some 1, ..., some d_r}`. -/
def enumFrontierTuples {h : Hardware} (P : PipeSpec h) : List (PipeFrontier P) :=
  (List.range (P.n + 1)).flatMap (fun c0 =>
    (enumFinFun (fun r : Fin (P.K - 1) =>
      List.range (1 + P.poolCap / P.outSize ⟨r.val, by have := P.hK; have := r.isLt; omega⟩))).flatMap (fun lags =>
      (enumFinFun (fun r : Fin P.K =>
        none :: ((List.range (P.dur r)).map (fun t => some (t + 1))))).map (fun rems =>
        { doneCnt := doneCntFromLags c0 lags, inFlightRem := rems })))

/-- Exact cardinality of `enumFrontierTuples P` (Astra's explicit parametric upper bound):
    `(n + 1) * ∏_{r < K-1} (1 + ⌊M / b_r⌋) * ∏_{r < K} (1 + d_r)`.
    For fixed `(K, M, b_r, d_r)`, this is linear `O(n)` in the tile count `n`. -/
theorem enumFrontierTuples_length {h : Hardware} (P : PipeSpec h) :
    (enumFrontierTuples P).length =
      (P.n + 1) *
      listProd ((List.finRange (P.K - 1)).map (fun r =>
        1 + P.poolCap / P.outSize ⟨r.val, by have := P.hK; have := r.isLt; omega⟩)) *
      listProd ((List.finRange P.K).map (fun r => 1 + P.dur r)) := by
  simp only [enumFrontierTuples]
  let remDom : Fin P.K → List (Option Nat) :=
    fun r => none :: ((List.range (P.dur r)).map (fun t => some (t + 1)))
  let lagDom : Fin (P.K - 1) → List Nat :=
    fun r => List.range (1 + P.poolCap / P.outSize ⟨r.val, by have := P.hK; have := r.isLt; omega⟩)
  have hremLen : (enumFinFun remDom).length =
      listProd ((List.finRange P.K).map (fun r => 1 + P.dur r)) := by
    rw [enumFinFun_length]
    congr 1
    apply List.map_congr_left
    intro r _
    simp [remDom, Nat.add_comm]
  have hlagLen : (enumFinFun lagDom).length =
      listProd ((List.finRange (P.K - 1)).map (fun r =>
        1 + P.poolCap / P.outSize ⟨r.val, by have := P.hK; have := r.isLt; omega⟩)) := by
    rw [enumFinFun_length]
    congr 1
    apply List.map_congr_left
    intro r _
    simp [lagDom]
  rw [length_flatMap_const _ _ ((enumFinFun lagDom).length * (enumFinFun remDom).length)
    (fun c0 _ => length_flatMap_const _ _ (enumFinFun remDom).length (fun _ _ => List.length_map ..))]
  rw [List.length_range, hlagLen, hremLen, Nat.mul_assoc]

private theorem mem_le_list_sum {x : Nat} : ∀ {l : List Nat}, x ∈ l → x ≤ l.sum
  | [], h => by cases h
  | y :: ys, h => by
    simp only [List.mem_cons] at h
    simp only [List.sum_cons]
    rcases h with rfl | hys
    · omega
    · have := mem_le_list_sum hys; omega

/-- Completeness of `enumFrontierTuples`: whenever intermediate stages have positive buffer sizes
    (`∀ r < K - 1, 0 < P.outSize r`), EVERY `ValidFrontier P F` belongs to `enumFrontierTuples P`.
    Combined with `monotone_pipeline_frontier_recovery` and `enumFrontierTuples_length`, this proves
    that all reachable cleaned engine-monotone frontiers lie inside an explicit finite set of size
    `(n + 1) * ∏_{r < K-1} (1 + ⌊M / b_r⌋) * ∏_{r < K} (1 + d_r)`. -/
theorem enumFrontierTuples_complete {h : Hardware} (P : PipeSpec h)
    (hpos : ∀ (r : Fin P.K), r.val + 1 < P.K → 0 < P.outSize r)
    (F : PipeFrontier P) (hval : ValidFrontier P F) :
    F ∈ enumFrontierTuples P := by
  rcases hval with ⟨hleN, hmonoC, hinfBnd, _, hmemCap⟩
  let c0 := F.doneCnt ⟨0, P.hK⟩
  let lags : Fin (P.K - 1) → Nat := fun r =>
    F.doneCnt ⟨r.val, by have := P.hK; have := r.isLt; omega⟩ -
    F.doneCnt ⟨r.val + 1, by have := P.hK; have := r.isLt; omega⟩
  simp only [enumFrontierTuples, List.mem_flatMap, List.mem_map, List.mem_range]
  refine ⟨c0, by have := hleN ⟨0, P.hK⟩; omega, lags, ?_, F.inFlightRem, ?_, ?_⟩
  · apply enumFinFun_complete
    intro r
    simp only [List.mem_range]
    let r0 : Fin P.K := ⟨r.val, by have := P.hK; have := r.isLt; omega⟩
    have hrlt : r0.val + 1 < P.K := by dsimp only [r0]; have := P.hK; have := r.isLt; omega
    have htermMem : (F.doneCnt r0 - F.doneCnt ⟨r0.val + 1, hrlt⟩) * P.outSize r0 ∈
        (List.finRange P.K).map (fun r' =>
          if hr' : r'.val + 1 < P.K then
            (F.doneCnt r' - F.doneCnt ⟨r'.val + 1, hr'⟩) * P.outSize r'
          else 0) := by
      refine List.mem_map.mpr ⟨r0, List.mem_finRange r0, ?_⟩
      simp only [hrlt, dite_true]
    have htermLe : (F.doneCnt r0 - F.doneCnt ⟨r0.val + 1, hrlt⟩) * P.outSize r0 ≤ P.poolCap := by
      have h1 := mem_le_list_sum htermMem
      simp only [frontierMemUsed] at hmemCap
      omega
    have hdivLe : F.doneCnt r0 - F.doneCnt ⟨r0.val + 1, hrlt⟩ ≤ P.poolCap / P.outSize r0 :=
      (Nat.le_div_iff_mul_le (hpos r0 hrlt)).mpr htermLe
    change F.doneCnt r0 - F.doneCnt ⟨r0.val + 1, hrlt⟩ < 1 + P.poolCap / P.outSize r0
    omega
  · apply enumFinFun_complete
    intro r
    cases hfr : F.inFlightRem r with
    | none => exact List.mem_cons_self
    | some rem =>
      apply List.mem_cons_of_mem
      rcases hinfBnd r rem hfr with ⟨h1, hd, _⟩
      exact List.mem_map.mpr ⟨rem - 1, List.mem_range.mpr (by omega), by congr 1; omega⟩
  · cases F with
    | mk dc ifr =>
      congr 1
      funext r
      rcases r with ⟨v, hv⟩
      induction v with
      | zero => simp only [doneCntFromLags, c0]
      | succ k ih =>
        have hk : k < P.K := by omega
        have hih := ih hk
        simp only [doneCntFromLags, hih]
        have hle : dc ⟨k + 1, hv⟩ ≤ dc ⟨k, hk⟩ := hmonoC ⟨k, hk⟩ hv
        change dc ⟨k, hk⟩ - (dc ⟨k, hk⟩ - dc ⟨k + 1, hv⟩) = dc ⟨k + 1, hv⟩
        omega

/-! #### Tightness Witness: Unbounded Pool (`M = 4*n`) Admits `Θ(n²)` Reachable Completable Frontiers -/

/-- Canonical 3-stage streaming `PipeSpec` on `H0 0 cap` (MAT 3 → DMA d → VEC 3, intermediate buffers
    of size 1, no final output buffer). -/
def pipelinedPipeSpec (n d cap : Nat) (hd : 0 < d) : PipeSpec (H0 0 cap) where
  K := 3
  n := n
  hK := by decide
  pool := ⟨1, show 1 < 2 by decide⟩
  poolCap := cap
  pool_kind := rfl
  eng := fun r =>
    match r with
    | ⟨0, _⟩ => .mat
    | ⟨1, _⟩ => .dma
    | ⟨2, _⟩ => .vec
  eng_cap1 := fun r => by
    rcases r with ⟨v, hv⟩
    match v, hv with
    | 0, _ => rfl
    | 1, _ => rfl
    | 2, _ => rfl
  eng_inj := fun r₁ r₂ heq => by
    rcases r₁ with ⟨a, ha⟩
    rcases r₂ with ⟨b, hb⟩
    match a, ha, b, hb with
    | 0, _, 0, _ => rfl
    | 1, _, 1, _ => rfl
    | 2, _, 2, _ => rfl
    | 0, _, 1, _ => cases heq
    | 0, _, 2, _ => cases heq
    | 1, _, 0, _ => cases heq
    | 1, _, 2, _ => cases heq
    | 2, _, 0, _ => cases heq
    | 2, _, 1, _ => cases heq
  dur := fun r =>
    match r with
    | ⟨0, _⟩ => 3
    | ⟨1, _⟩ => d
    | ⟨2, _⟩ => 3
  dur_pos := fun r => by
    rcases r with ⟨v, hv⟩
    match v, hv with
    | 0, _ => exact show 0 < 3 by decide
    | 1, _ => exact hd
    | 2, _ => exact show 0 < 3 by decide
  outSize := fun r =>
    match r with
    | ⟨0, _⟩ => 1
    | ⟨1, _⟩ => 1
    | ⟨2, _⟩ => 0
  hasFinalOut := false
  keepFinal := false
  keepFinal_implies_has := fun h => by cases h
  noFinalOut_zero := fun _ => rfl

private def pipeStage0 {n d cap : Nat} {hd : 0 < d} : Fin (pipelinedPipeSpec n d cap hd).K :=
  ⟨0, show 0 < 3 by decide⟩
private def pipeStage1 {n d cap : Nat} {hd : 0 < d} : Fin (pipelinedPipeSpec n d cap hd).K :=
  ⟨1, show 1 < 3 by decide⟩
private def pipeStage2 {n d cap : Nat} {hd : 0 < d} : Fin (pipelinedPipeSpec n d cap hd).K :=
  ⟨2, show 2 < 3 by decide⟩

/-- Run `len` consecutive tiles starting at `start` sequentially on stage `r` (each tile completes
    before the next launches). -/
def runStageRangeOps {h : Hardware} (P : PipeSpec h) (r : Fin P.K) :
    Nat → Nat → List MacroOp
  | _, 0 => []
  | start, len + 1 =>
    (.launch (P.K * start + r.val) :: List.replicate (P.dur r) .tickAndClean) ++
      runStageRangeOps P r (start + 1) len

private theorem isEngineMonotoneAux_append {h : Hardware} (P : PipeSpec h)
    (ops₁ ops₂ : List MacroOp) (cnt₁ cnt₂ : Fin P.K → Nat)
    (h1 : P.isEngineMonotoneAux cnt₁ ops₁)
    (hcnt : ∀ r, cnt₂ r = cnt₁ r + (ops₁.filter (fun op => match op with | .launch a => a % P.K == r.val | .tickAndClean => false)).length)
    (h2 : P.isEngineMonotoneAux cnt₂ ops₂) :
    P.isEngineMonotoneAux cnt₁ (ops₁ ++ ops₂) := by
  induction ops₁ generalizing cnt₁ with
  | nil =>
    have heq : cnt₁ = cnt₂ := funext (fun r => by simp [hcnt r])
    rw [heq]; exact h2
  | cons op rest ih =>
    cases op with
    | tickAndClean =>
      simp only [List.cons_append, PipeSpec.isEngineMonotoneAux] at h1 ⊢
      exact ih cnt₁ h1 (fun r => by simpa using hcnt r)
    | launch a =>
      simp only [List.cons_append, PipeSpec.isEngineMonotoneAux] at h1 ⊢
      rcases h1 with ⟨ha, hrest⟩
      refine ⟨ha, ih _ hrest (fun r => ?_)⟩
      have hcr := hcnt r
      simp only [List.filter_cons] at hcr
      by_cases hreq : r = P.stageOf a
      · subst hreq
        have hm : (a % P.K == (P.stageOf a).val) = true := beq_iff_eq.mpr rfl
        simp only [↓reduceIte, hm, List.length_cons] at hcr ⊢
        omega
      · have hm : (a % P.K == r.val) = false := beq_false_of_ne (fun he => hreq (Fin.ext he.symm))
        simp only [hreq, ↓reduceIte, hm, Bool.false_eq_true] at hcr ⊢
        exact hcr

private theorem runStageRangeOps_mono_and_count {h : Hardware} (P : PipeSpec h) (r : Fin P.K)
    (start len : Nat) (cnt : Fin P.K → Nat) (hstart : cnt r = start) :
    P.isEngineMonotoneAux cnt (runStageRangeOps P r start len) ∧
    (∀ r' : Fin P.K,
      ((runStageRangeOps P r start len).filter (fun op =>
        match op with | .launch a => a % P.K == r'.val | .tickAndClean => false)).length =
        if r' = r then len else 0) := by
  induction len generalizing start cnt with
  | zero =>
    refine ⟨trivial, fun r' => by simp [runStageRangeOps]⟩
  | succ len ih =>
    let cnt' : Fin P.K → Nat := fun r' => if r' = r then start + 1 else cnt r'
    have hih := ih (start + 1) cnt' (by simp [cnt'])
    have hrep_mono : ∀ (k : Nat) (ops : List MacroOp) (c : Fin P.K → Nat),
        P.isEngineMonotoneAux c ops → P.isEngineMonotoneAux c (List.replicate k .tickAndClean ++ ops) := by
      intro k ops c hm
      induction k with
      | zero => exact hm
      | succ k ihk => exact ihk
    have hrep_cnt : ∀ (k : Nat) (r' : Fin P.K),
        ((List.replicate k MacroOp.tickAndClean).filter (fun op =>
          match op with | .launch a => a % P.K == r'.val | .tickAndClean => false)).length = 0 := by
      intro k r'
      induction k with
      | zero => rfl
      | succ k _ => simp [List.replicate_succ]
    have hst : P.stageOf (P.K * start + r.val) = r := Fin.ext (pipe_mul_add_div_mod P start r).2
    refine ⟨?_, ?_⟩
    · simp only [runStageRangeOps, List.cons_append, PipeSpec.isEngineMonotoneAux, hst, hstart]
      refine ⟨trivial, ?_⟩
      exact hrep_mono (P.dur r) (runStageRangeOps P r (start + 1) len) cnt' hih.1
    · intro r'
      have hmod : (P.K * start + r.val) % P.K = r.val := (pipe_mul_add_div_mod P start r).2
      simp only [runStageRangeOps, List.cons_append, List.filter_cons, hmod]
      by_cases hreq : r' = r
      · subst hreq
        simp only [beq_self_eq_true, ↓reduceIte, List.length_cons, List.filter_append,
          List.length_append, hrep_cnt (P.dur r') r', Nat.zero_add, hih.2 r']
      · have hne : (r.val == r'.val) = false := beq_false_of_ne (fun he => hreq (Fin.ext he.symm))
        simp only [hne, hreq, Bool.false_eq_true, ↓reduceIte, List.filter_append,
          List.length_append, hrep_cnt (P.dur r) r', Nat.zero_add, hih.2 r']

private theorem expandMacroTrace_append {h : Hardware} (P : PipeSpec h)
    (ops₁ ops₂ : List MacroOp) (s₀ s₁ s₂ : State) (c₁ c₂ : List Cmd)
    (h1 : P.expandMacroTrace s₀ ops₁ = some (c₁, s₁))
    (h2 : P.expandMacroTrace s₁ ops₂ = some (c₂, s₂)) :
    P.expandMacroTrace s₀ (ops₁ ++ ops₂) = some (c₁ ++ c₂, s₂) := by
  induction ops₁ generalizing s₀ c₁ with
  | nil =>
    simp only [PipeSpec.expandMacroTrace, Option.some.injEq, Prod.mk.injEq] at h1
    rcases h1 with ⟨rfl, rfl⟩
    exact h2
  | cons op rest ih =>
    simp only [PipeSpec.expandMacroTrace] at h1
    cases hx : exec h P.toVariant s₀ (P.expandMacroOp s₀ op) with
    | none => simp [hx] at h1
    | some sm =>
      simp only [hx] at h1
      cases hr : P.expandMacroTrace sm rest with
      | none => simp [hr] at h1
      | some pr =>
        rcases pr with ⟨cr, sr⟩
        simp only [hr, Option.some.injEq, Prod.mk.injEq] at h1
        rcases h1 with ⟨rfl, rfl⟩
        simp only [List.cons_append, PipeSpec.expandMacroTrace, hx, ih sm cr hr, List.append_assoc]

/-- Execute a single tile `k = doneCntStage P s r` on stage `r` from an idle cleaned monotone state `s`,
    ending in an idle cleaned monotone state `s'` with `doneCntStage r` incremented by 1. -/
private theorem exec_runSingleTile_idle {h : Hardware} (P : PipeSpec h) {s : State} (r : Fin P.K)
    (hsim : RankSim P s s) (hidle : s.inFlight = [])
    (hk_lt : doneCntStage P s r < P.n)
    (hpred : r.val > 0 → doneCntStage P s r < doneCntStage P s ⟨r.val - 1, by omega⟩)
    (hcap : spaceUsed (occupiedRegions s) P.pool.val + P.outSize r ≤ P.poolCap) :
    ∃ (cmds : List Cmd) (s' : State),
      P.expandMacroTrace s (.launch (P.K * doneCntStage P s r + r.val) :: List.replicate (P.dur r) .tickAndClean) =
        some (cmds, s') ∧
      RankSim P s' s' ∧
      s'.inFlight = [] ∧
      (∀ r' : Fin P.K, doneCntStage P s' r' = if r' = r then doneCntStage P s r + 1 else doneCntStage P s r') := by
  let k := doneCntStage P s r
  let a := P.K * k + r.val
  have ha_lt : a < P.K * P.n := pipe_mul_add_lt P hk_lt r
  have haV : a < P.toVariant.numActs := ha_lt
  have hst_a : P.stageOf a = r := Fin.ext (pipe_mul_add_div_mod P k r).2
  have hnotDone : a ∉ s.done := by
    rw [hsim.done_prefix r k hk_lt]; omega
  have hpreds : (P.toVariant.acts ⟨a, haV⟩).ctrlPreds.all (fun p => s.done.contains p) = true := by
    simp only [PipeSpec.toVariant, hst_a]
    cases hz : (r.val == 0) with
    | true => rfl
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, List.all_cons, List.all_nil, Bool.and_true,
        List.contains_eq_mem, decide_eq_true_eq]
      have hrpos : r.val > 0 := by have := ne_of_beq_false hz; omega
      have hltP := hpred hrpos
      have heq : a - 1 = P.K * k + (r.val - 1) := by dsimp only [a]; omega
      rw [heq]
      exact (hsim.done_prefix ⟨r.val - 1, by omega⟩ k hk_lt).mpr hltP
  have hbind : bindingsValidBool s.liveCopies (P.toVariant.acts ⟨a, haV⟩).inputs (P.actInBindings a) = true := by
    simp only [bindingsValidBool, PipeSpec.toVariant, PipeSpec.actInBindings, hst_a]
    have hmodA : a % P.K = r.val := (pipe_mul_add_div_mod P k r).2
    rw [hmodA]
    cases hz : (r.val == 0) with
    | true => rfl
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, List.length_singleton, beq_self_eq_true,
        Bool.true_and, List.zip_cons_cons, List.zip_nil_right, List.all_cons, List.all_nil,
        Bool.and_true, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
      have hrpos : r.val > 0 := by have := ne_of_beq_false hz; omega
      have hltP := hpred hrpos
      have heq : a - 1 = P.K * k + (r.val - 1) := by dsimp only [a]; omega
      have hprevDone : a - 1 ∈ s.done := by
        rw [heq]; exact (hsim.done_prefix ⟨r.val - 1, by omega⟩ k hk_lt).mpr hltP
      have hmodPrev : (a - 1) % P.K = r.val - 1 := by
        rw [heq]; exact (pipe_mul_add_div_mod P k ⟨r.val - 1, by omega⟩).2
      have haSub : a - 1 + 1 = a := by dsimp only [a]; omega
      have hshPrev : P.shouldBeLive s (a - 1) :=
        ⟨by omega, hprevDone, Or.inl ⟨by omega, by rw [haSub]; exact hnotDone⟩⟩
      exact ⟨P.prodCopy (a - 1), (hsim.clNew.live_iff _).mpr ⟨a - 1, hshPrev, rfl⟩, ⟨rfl, rfl⟩, rfl⟩
  have hengLt : inFlightOnEngine P.toVariant s (P.toVariant.acts ⟨a, haV⟩).eng <
      h.cap (P.toVariant.acts ⟨a, haV⟩).eng := by
    have hengEq : (P.toVariant.acts ⟨a, haV⟩).eng = P.eng r := by simp [PipeSpec.toVariant, hst_a]
    rw [hengEq, P.eng_cap1 r]
    simp [inFlightOnEngine, hidle]
  have hout : outRegionsMatchBool (P.toVariant.acts ⟨a, haV⟩).outputs (P.actOutRegs a) = true := by
    simp only [PipeSpec.toVariant, PipeSpec.actOutRegs, hst_a]
    cases P.stageHasOut r <;> simp [outRegionsMatchBool, PipeSpec.stageOutReg]
  have hmem : memAllocValidBool h (occupiedRegions s) (P.actOutRegs a ++ []) = true := by
    simp only [memAllocValidBool, List.append_nil, Bool.and_eq_true, List.all_eq_true]
    have hregs_space : ∀ rg ∈ P.actOutRegs a, rg = P.stageOutReg r ∧ P.outSize r ≤ P.poolCap := by
      intro rg hrg
      simp only [PipeSpec.actOutRegs, hst_a] at hrg
      split at hrg
      · simp only [List.mem_singleton] at hrg; subst hrg
        exact ⟨rfl, by omega⟩
      · cases hrg
    have hnotContig : (P.actOutRegs a).filter (Region.isContiguousBool h) = [] := by
      simp only [List.filter_eq_nil_iff]
      intro rg hrg
      rcases hregs_space rg hrg with ⟨rfl, _⟩
      simp [Region.isContiguousBool, PipeSpec.stageOutReg, P.pool.isLt, P.pool_kind]
    refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
    · intro rg hrg
      rcases hregs_space rg hrg with ⟨rfl, hle⟩
      simp [Region.fitsBool, PipeSpec.stageOutReg, P.pool.isLt, P.pool_kind, hle]
    · rw [hnotContig]; rfl
    · rw [hnotContig]; intro _ h; cases h
    · intro sp _
      cases hmk : h.memKind sp with
      | contiguous _ => rfl
      | paged cap =>
        simp only [decide_eq_true_eq, spaceUsed_append]
        by_cases hspPool : sp = P.pool
        · subst hspPool
          rw [P.pool_kind] at hmk; injection hmk with hcapEq; subst hcapEq
          have haddLe : spaceUsed (P.actOutRegs a) P.pool.val ≤ P.outSize r := by
            simp only [PipeSpec.actOutRegs, hst_a]
            cases P.stageHasOut r <;> simp [PipeSpec.stageOutReg, spaceUsed]
          omega
        · have hspNe : sp.val ≠ P.pool.val := fun he => hspPool (Fin.ext he)
          have hzeroS : spaceUsed (occupiedRegions s) sp.val = 0 := by
            have hgen : ∀ rs : List Region, (∀ rg ∈ rs, rg.space = P.pool.val) →
                spaceUsed rs sp.val = 0 := by
              intro rs; induction rs with
              | nil => intro _; rfl
              | cons rg rgs ih2 =>
                intro hall
                have hrg := hall rg List.mem_cons_self
                have hne : (rg.space == sp.val) = false := beq_false_of_ne (by omega)
                simp [spaceUsed_cons, hne, ih2 (fun x hx => hall x (List.mem_cons_of_mem _ hx))]
            apply hgen
            intro rg hrg
            simp only [occupiedRegions, hidle, List.flatMap_nil, List.append_nil, List.mem_map] at hrg
            rcases hrg with ⟨c, hc, rfl⟩
            rcases (hsim.clNew.live_iff c).mp hc with ⟨x, _, rfl⟩; rfl
          have hzeroA : spaceUsed (P.actOutRegs a) sp.val = 0 := by
            simp only [PipeSpec.actOutRegs, hst_a]
            cases P.stageHasOut r with
            | false => rfl
            | true =>
              have hne : (P.pool.val == sp.val) = false := beq_false_of_ne (by omega)
              simp [PipeSpec.stageOutReg, hne, spaceUsed]
          omega
  let inf0 : InFlight := {
    act := a, rem := P.dur r, pinned := P.actInBindings a,
    outRes := P.actOutRes a, scratch := []
  }
  have houtResEq : ((P.toVariant.acts ⟨a, haV⟩).outputs.map (·.1)).zip (P.actOutRegs a) = P.actOutRes a := by
    simp only [PipeSpec.toVariant, PipeSpec.actOutRegs, PipeSpec.actOutRes, hst_a]
    cases P.stageHasOut r <;> rfl
  have hstepLaunch : step h P.toVariant s (.launch a (P.actInBindings a) (P.actOutRegs a) []) =
      some { s with inFlight := [inf0] } := by
    have hscr : scratchRegionsMatchBool (P.toVariant.acts ⟨a, haV⟩).scratch [] = true := rfl
    have hdurEq : (P.toVariant.acts ⟨a, haV⟩).dur = P.dur r := by simp [PipeSpec.toVariant, hst_a]
    simp only [List.contains_eq_mem] at hpreds
    simp only [step, haV, dite_true, List.contains_eq_mem, decide_eq_false hnotDone, hidle,
      List.any_nil, Bool.not_false, Bool.and_true, hpreds, hbind, hengLt, decide_true, hout,
      hscr, hmem, hdurEq, houtResEq, ↓reduceIte]
    rfl
  let s1 : State := { s with inFlight := [inf0] }
  have hcl1 : IsCleanedPipeState P s1 := by
    refine ⟨step_wf hsim.clNew.wf hstepLaunch, hsim.clNew.done_valid, hsim.clNew.live_iff, ?_⟩
    intro inf hinfm
    simp only [s1, List.mem_singleton] at hinfm; subst hinfm
    exact ⟨rfl, rfl, rfl, by simp [inf0, hst_a]⟩
  -- Execute `rem` ticks while the sole in-flight action counts down from `rem` to `0`
  have htick_countdown : ∀ (rem : Nat) (st : State),
      0 < rem →
      IsCleanedPipeState P st →
      st.done = s.done →
      st.inFlight = [{ inf0 with rem := rem }] →
      ∃ (cmdsT : List Cmd) (sEnd : State),
        P.expandMacroTrace st (List.replicate rem .tickAndClean) = some (cmdsT, sEnd) ∧
        IsCleanedPipeState P sEnd ∧
        sEnd.done = a :: s.done ∧
        sEnd.inFlight = [] := by
    intro rem
    induction rem with
    | zero => intro _ hpos; omega
    | succ rem' ih =>
      intro st _ hclSt hdoneSt hinfSt
      rcases macroStep_tickAndClean_cleaned P hclSt with ⟨hmacro, hclNext⟩
      simp only [PipeSpec.macroStep] at hmacro
      cases rem' with
      | zero =>
        simp only [List.replicate_succ, List.replicate_zero, PipeSpec.expandMacroTrace, hmacro]
        refine ⟨P.expandMacroOp st .tickAndClean ++ [], _, rfl, ?_, ?_, ?_⟩
        · exact hclNext
        · simp [hinfSt, hdoneSt, inf0]
        · simp [hinfSt]
      | succ rem'' =>
        let stNext : State := {
          clock := st.clock + 1
          done := ((st.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
            (fun inf => inf.rem == 0)).map (·.act) ++ st.done
          liveCopies := (((st.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
            (fun inf => inf.rem == 0)).flatMap (fun inf => makeProdCopies inf.act inf.outRes) ++ st.liveCopies).filter
            (fun c => !(P.cleanupCidsForFinished ((st.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter
              (fun inf => inf.rem == 0))).contains c.cid)
          inFlight := (st.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).filter (fun inf => inf.rem != 0)
        }
        have hdoneNext : stNext.done = s.done := by simp [stNext, hinfSt, hdoneSt]
        have hinfNext : stNext.inFlight = [{ inf0 with rem := rem'' + 1 }] := by
          simp [stNext, hinfSt]
        rcases ih stNext (by omega) hclNext hdoneNext hinfNext with ⟨cmdsRest, sEnd, hexRest, hclEnd, hdoneEnd, hinfEnd⟩
        refine ⟨P.expandMacroOp st .tickAndClean ++ cmdsRest, sEnd, ?_, hclEnd, hdoneEnd, hinfEnd⟩
        rw [List.replicate_succ]
        simp only [PipeSpec.expandMacroTrace, hmacro]
        dsimp only [stNext] at hexRest ⊢
        rw [hexRest]
  rcases htick_countdown (P.dur r) s1 (P.dur_pos r) hcl1 rfl rfl with
    ⟨cmdsT, sEnd, hexT, hclEnd, hdoneEnd, hinfEnd⟩
  have hdoneCntEnd : ∀ r' : Fin P.K,
      doneCntStage P sEnd r' = if r' = r then k + 1 else doneCntStage P s r' := by
    intro r'
    by_cases hreq : r' = r
    · subst hreq
      simp only [↓reduceIte, doneCntStage]
      apply filter_add_one_length (List.range P.n) List.nodup_range _ _ k (List.mem_range.mpr hk_lt)
      · simp only [List.contains_eq_mem, decide_eq_false_iff_not]; exact hnotDone
      · simp only [List.contains_eq_mem, decide_eq_true_eq, hdoneEnd]; exact List.mem_cons_self
      · intro i _ hne
        have hneA : P.K * i + r'.val ≠ a := by
          intro heq
          have h1 := (pipe_mul_add_div_mod P i r').1
          have h2 := (pipe_mul_add_div_mod P k r').1
          rw [heq] at h1
          exact hne (h1.symm.trans h2)
        simp only [hdoneEnd, List.contains_eq_mem, List.mem_cons, hneA, false_or]
    · simp only [hreq, ↓reduceIte, doneCntStage]
      congr 1
      apply list_filter_congr_bool
      intro i _
      have hneA : P.K * i + r'.val ≠ a := by
        intro heq
        have h1 := (pipe_mul_add_div_mod P i r').2
        have h2 := (pipe_mul_add_div_mod P k r).2
        rw [heq] at h1
        exact hreq (Fin.ext (h1.symm.trans h2))
      simp only [hdoneEnd, List.contains_eq_mem, List.mem_cons, hneA, false_or]
  have hsimEnd : RankSim P sEnd sEnd := by
    refine ⟨hclEnd, hclEnd, rfl, ?_, ?_, ?_⟩
    · intro r' i hi
      rw [hdoneCntEnd r', hdoneEnd]
      simp only [List.mem_cons]
      rw [hsim.done_prefix r' i hi]
      by_cases hreq : r' = r
      · subst hreq
        simp only [↓reduceIte]
        have hiff : P.K * i + r'.val = a ↔ i = k := by
          constructor
          · intro heq
            have h1 := (pipe_mul_add_div_mod P i r').1
            have h2 := (pipe_mul_add_div_mod P k r').1
            rw [heq] at h1; exact h1.symm.trans h2
          · intro heq; subst heq; rfl
        rw [hiff]; omega
      · simp only [hreq, ↓reduceIte]
        have hneA : P.K * i + r'.val ≠ a := by
          intro heq
          have h1 := (pipe_mul_add_div_mod P i r').2
          have h2 := (pipe_mul_add_div_mod P k r).2
          rw [heq] at h1; exact hreq (Fin.ext (h1.symm.trans h2))
        simp [hneA]
    · intro _ _; simp [hinfEnd]
    · intro inf hinfm; simp [hinfEnd] at hinfm
  refine ⟨P.expandMacroOp s (.launch a) ++ cmdsT, sEnd, ?_, hsimEnd, hinfEnd, hdoneCntEnd⟩
  change P.expandMacroTrace s (.launch a :: List.replicate (P.dur r) .tickAndClean) = _
  simp only [PipeSpec.expandMacroTrace, PipeSpec.expandMacroOp, exec, hstepLaunch]
  dsimp only [s1] at hexT
  rw [hexT]

/-- Execute `runStageRangeOps P r start len` on an idle cleaned monotone state `s`. -/
private theorem exec_runStageRange_idle {h : Hardware} (P : PipeSpec h) (r : Fin P.K) :
    ∀ (len start : Nat) (s : State),
      RankSim P s s →
      s.inFlight = [] →
      doneCntStage P s r = start →
      start + len ≤ P.n →
      (r.val > 0 → start + len ≤ doneCntStage P s ⟨r.val - 1, by omega⟩) →
      (∀ (st : State), RankSim P st st → st.inFlight = [] →
        spaceUsed (occupiedRegions st) P.pool.val + P.outSize r ≤ P.poolCap) →
      ∃ (cmds : List Cmd) (s' : State),
        P.expandMacroTrace s (runStageRangeOps P r start len) = some (cmds, s') ∧
        RankSim P s' s' ∧
        s'.inFlight = [] ∧
        (∀ r' : Fin P.K, doneCntStage P s' r' = if r' = r then start + len else doneCntStage P s r') := by
  intro len
  induction len with
  | zero =>
    intro start s hsim hidle hstart _ _ _
    refine ⟨[], s, rfl, hsim, hidle, fun r' => ?_⟩
    by_cases hreq : r' = r
    · subst hreq; simp [hstart]
    · simp [hreq]
  | succ len ih =>
    intro start s hsim hidle hstart hle hpred hcapAll
    have hk_lt : doneCntStage P s r < P.n := by omega
    have hpred1 : r.val > 0 → doneCntStage P s r < doneCntStage P s ⟨r.val - 1, by omega⟩ := by
      intro hp; have := hpred hp; omega
    rcases exec_runSingleTile_idle P r hsim hidle hk_lt hpred1 (hcapAll s hsim hidle) with
      ⟨c1, s1, hex1, hsim1, hidle1, hdc1⟩
    have hstart1 : doneCntStage P s1 r = start + 1 := by
      have := hdc1 r; simp [hstart] at this; exact this
    have hpredNext : r.val > 0 → start + 1 + len ≤ doneCntStage P s1 ⟨r.val - 1, by omega⟩ := by
      intro hp
      have hne : (⟨r.val - 1, by omega⟩ : Fin P.K) ≠ r := by
        intro heq; have := congrArg Fin.val heq; dsimp only at this; omega
      rw [hdc1 ⟨r.val - 1, by omega⟩, ite_eq_right (fun h => absurd h hne)]
      have := hpred hp; omega
    rcases ih (start + 1) s1 hsim1 hidle1 hstart1 (by omega) hpredNext hcapAll with
      ⟨c2, s2, hex2, hsim2, hidle2, hdc2⟩
    refine ⟨c1 ++ c2, s2, ?_, hsim2, hidle2, fun r' => ?_⟩
    · simp only [runStageRangeOps]
      subst hstart
      exact expandMacroTrace_append P _ _ s s1 s2 c1 c2 hex1 hex2
    · rw [hdc2 r', hdc1 r']
      by_cases hreq : r' = r
      · subst hreq; simp; omega
      · simp [hreq]

/-- Triangular index list `{(m, j) | 0 ≤ j ≤ m ≤ n}` of exact cardinality `(n + 1)(n + 2) / 2`. -/
def triPairs (n : Nat) : List (Nat × Nat) :=
  (List.range (n + 1)).flatMap (fun m => (List.range (m + 1)).map (fun j => (m, j)))

theorem triPairs_spec (n : Nat) :
    (triPairs n).Nodup ∧
    (∀ p ∈ triPairs n, p.2 ≤ p.1 ∧ p.1 ≤ n) ∧
    2 * (triPairs n).length = (n + 1) * (n + 2) := by
  induction n with
  | zero =>
    refine ⟨by decide, fun p hp => by simp [triPairs] at hp; subst hp; omega, by decide⟩
  | succ n ih =>
    have hsplit : triPairs (n + 1) = triPairs n ++ (List.range (n + 2)).map (fun j => (n + 1, j)) := by
      simp [triPairs, List.range_succ, List.flatMap_append]
    rw [hsplit]
    refine ⟨?_, ?_, ?_⟩
    · rw [List.nodup_append]
      refine ⟨ih.1, ?_, ?_⟩
      · exact List.Pairwise.map (fun j => (n + 1, j)) (fun a b hne heq => hne (Prod.mk.inj heq).2)
          List.nodup_range
      · intro p hp q hq heq
        subst heq
        rcases List.mem_map.mp hq with ⟨j, _, rfl⟩
        have := (ih.2.1 _ hp).2
        omega
    · intro p hp
      rcases List.mem_append.mp hp with h1 | h2
      · have := ih.2.1 p h1; omega
      · rcases List.mem_map.mp h2 with ⟨j, hj, rfl⟩
        have := List.mem_range.mp hj
        omega
    · rw [List.length_append, List.length_map, List.length_range]
      have hlen := ih.2.2
      have hmul1 : (n + 1 + 1) * (n + 1 + 2) = (n + 1) * (n + 2) + 2 * (n + 2) := by
        simp only [Nat.mul_add, Nat.add_mul, Nat.one_mul]; omega
      omega

/-- Tightness witness (`unbounded_pool_quadratic_frontiers`):
    When the paged pool capacity grows with `n` (`M = 4 * n`, `n ≥ 1`), the 3-stage pipeline
    `pipelinedPipeSpec n d (4 * n) hd` admits at least `(n + 1) * (n + 2) / 2` pairwise distinct
    reachable, completable, cleaned, engine-monotone idle frontiers `(doneCnt = (m, j, 0), inFlight = none)`
    for every `0 ≤ j ≤ m ≤ n`. Thus the `O(n)` frontier bound genuinely requires fixed `M` (not `M = Θ(n)`). -/
theorem unbounded_pool_quadratic_frontiers (n d : Nat) (hn : 1 ≤ n) (hd : 0 < d) :
    let P := pipelinedPipeSpec n d (4 * n) hd
    (∀ p ∈ triPairs n,
      ∃ (opsPre opsSuf : List MacroOp) (cmdsPre cmdsSuf : List Cmd) (sMid sEnd : State),
        P.isEngineMonotone (opsPre ++ opsSuf) ∧
        P.expandMacroTrace (initState P.toVariant) opsPre = some (cmdsPre, sMid) ∧
        P.expandMacroTrace sMid opsSuf = some (cmdsSuf, sEnd) ∧
        IsCleanedPipeState P sMid ∧
        IsGoal P.toVariant sEnd ∧
        (extractFrontier P sMid).doneCnt pipeStage0 = p.1 ∧
        (extractFrontier P sMid).doneCnt pipeStage1 = p.2 ∧
        (extractFrontier P sMid).doneCnt pipeStage2 = 0 ∧
        (∀ r : Fin P.K, (extractFrontier P sMid).inFlightRem r = none)) ∧
    (triPairs n).Nodup ∧
    2 * (triPairs n).length = (n + 1) * (n + 2) := by
  intro P
  let r0 : Fin P.K := pipeStage0
  let r1 : Fin P.K := pipeStage1
  let r2 : Fin P.K := pipeStage2
  have hr01 : r0 ≠ r1 := fun h => by have := congrArg Fin.val h; cases this
  have hr02 : r0 ≠ r2 := fun h => by have := congrArg Fin.val h; cases this
  have hr12 : r1 ≠ r2 := fun h => by have := congrArg Fin.val h; cases this
  have hr10 : r1 ≠ r0 := hr01.symm
  have hr20 : r2 ≠ r0 := hr02.symm
  have hr21 : r2 ≠ r1 := hr12.symm
  refine ⟨?_, (triPairs_spec n).1, (triPairs_spec n).2.2⟩
  intro p hp
  rcases p with ⟨m, j⟩
  have hjm : j ≤ m ∧ m ≤ n := (triPairs_spec n).2.1 (m, j) hp
  have hsimInit : RankSim P (initState P.toVariant) (initState P.toVariant) := by
    refine ⟨isCleaned_initState P, isCleaned_initState P, rfl, ?_, ?_, ?_⟩
    · intro r i _
      have h0 : doneCntStage P (initState P.toVariant) r = 0 := by simp [doneCntStage, initState]
      rw [h0]; simp [initState]
    · intro r rem; simp [initState]
    · intro inf hinfm; simp [initState] at hinfm
  have hcapIdle : ∀ (r : Fin P.K) (st : State), RankSim P st st → st.inFlight = [] →
      spaceUsed (occupiedRegions st) P.pool.val + P.outSize r ≤ P.poolCap := by
    intro r st hsimSt hidleSt
    have hc0 : doneCntStage P st r0 ≤ n := doneCntStage_le_n P st r0
    have hc1 : doneCntStage P st r1 ≤ n := doneCntStage_le_n P st r1
    have hc2 : doneCntStage P st r2 ≤ n := doneCntStage_le_n P st r2
    have houtLe : P.outSize r ≤ 1 := by
      rcases r with ⟨v, hv⟩
      match v, hv with
      | 0, _ => exact show 1 ≤ 1 by decide
      | 1, _ => exact show 1 ≤ 1 by decide
      | 2, _ => exact show 0 ≤ 1 by decide
    have hfin3 : List.finRange 3 = [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩] := by decide
    have hsp : spaceUsed (occupiedRegions st) P.pool.val =
        (doneCntStage P st r0 - doneCntStage P st r1) * 1 +
        (doneCntStage P st r1 - doneCntStage P st r2) * 1 := by
      rw [cleaned_spaceUsed_eq_formula P hsimSt.clNew]
      simp only [P, pipelinedPipeSpec, hidleSt, List.any_nil, Bool.false_eq_true, ↓reduceIte,
        hfin3, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
      rfl
    change spaceUsed (occupiedRegions st) P.pool.val + P.outSize r ≤ 4 * n
    rw [hsp]; omega
  have hinit0 : doneCntStage P (initState P.toVariant) r0 = 0 := by simp [doneCntStage, initState]
  have hinit1 : doneCntStage P (initState P.toVariant) r1 = 0 := by simp [doneCntStage, initState]
  have hinit2 : doneCntStage P (initState P.toVariant) r2 = 0 := by simp [doneCntStage, initState]
  -- Phase A: stage 0 for `m` tiles
  rcases exec_runStageRange_idle P r0 m 0 (initState P.toVariant) hsimInit rfl hinit0
      (by change 0 + m ≤ n; omega) (fun hp => by change 0 > 0 at hp; omega) (hcapIdle r0) with
    ⟨cA, sA, hexA, hsimA, hidleA, hdcA⟩
  have hA0 : doneCntStage P sA r0 = m := by simpa using hdcA r0
  have hA1 : doneCntStage P sA r1 = 0 := by
    have := hdcA r1; rw [ite_eq_right (fun h => absurd h hr10), hinit1] at this; exact this
  have hA2 : doneCntStage P sA r2 = 0 := by
    have := hdcA r2; rw [ite_eq_right (fun h => absurd h hr20), hinit2] at this; exact this
  -- Phase B: stage 1 for `j` tiles -> reaches `sMid` with frontier `(m, j, 0)`!
  rcases exec_runStageRange_idle P r1 j 0 sA hsimA hidleA hA1
      (by change 0 + j ≤ n; omega) (fun _ => by change 0 + j ≤ doneCntStage P sA r0; omega)
      (hcapIdle r1) with
    ⟨cB, sMid, hexB, hsimMid, hidleMid, hdcMid⟩
  have hM0 : doneCntStage P sMid r0 = m := by
    have := hdcMid r0; rw [ite_eq_right (fun h => absurd h hr01), hA0] at this; exact this
  have hM1 : doneCntStage P sMid r1 = j := by simpa using hdcMid r1
  have hM2 : doneCntStage P sMid r2 = 0 := by
    have := hdcMid r2; rw [ite_eq_right (fun h => absurd h hr21), hA2] at this; exact this
  -- Phase C: stage 0 remaining `n - m` tiles
  rcases exec_runStageRange_idle P r0 (n - m) m sMid hsimMid hidleMid hM0
      (by change m + (n - m) ≤ n; omega) (fun hp => by change 0 > 0 at hp; omega) (hcapIdle r0) with
    ⟨cC, sC, hexC, hsimC, hidleC, hdcC⟩
  have hC0 : doneCntStage P sC r0 = n := by
    have := hdcC r0; simp at this; omega
  have hC1 : doneCntStage P sC r1 = j := by
    have := hdcC r1; rw [ite_eq_right (fun h => absurd h hr10), hM1] at this; exact this
  have hC2 : doneCntStage P sC r2 = 0 := by
    have := hdcC r2; rw [ite_eq_right (fun h => absurd h hr20), hM2] at this; exact this
  -- Phase D: stage 1 remaining `n - j` tiles
  rcases exec_runStageRange_idle P r1 (n - j) j sC hsimC hidleC hC1
      (by change j + (n - j) ≤ n; omega)
      (fun _ => by change j + (n - j) ≤ doneCntStage P sC r0; omega)
      (hcapIdle r1) with
    ⟨cD, sD, hexD, hsimD, hidleD, hdcD⟩
  have hD0 : doneCntStage P sD r0 = n := by
    have := hdcD r0; rw [ite_eq_right (fun h => absurd h hr01), hC0] at this; exact this
  have hD1 : doneCntStage P sD r1 = n := by
    have := hdcD r1; simp at this; omega
  have hD2 : doneCntStage P sD r2 = 0 := by
    have := hdcD r2; rw [ite_eq_right (fun h => absurd h hr21), hC2] at this; exact this
  -- Phase E: stage 2 all `n` tiles -> reaches goal `sEnd`!
  rcases exec_runStageRange_idle P r2 n 0 sD hsimD hidleD hD2
      (by change 0 + n ≤ n; omega)
      (fun _ => by change 0 + n ≤ doneCntStage P sD r1; omega)
      (hcapIdle r2) with
    ⟨cE, sEnd, hexE, hsimEnd, hidleEnd, hdcE⟩
  have hE0 : doneCntStage P sEnd r0 = n := by
    have := hdcE r0; rw [ite_eq_right (fun h => absurd h hr02), hD0] at this; exact this
  have hE1 : doneCntStage P sEnd r1 = n := by
    have := hdcE r1; rw [ite_eq_right (fun h => absurd h hr12), hD1] at this; exact this
  have hE2 : doneCntStage P sEnd r2 = n := by
    have := hdcE r2; simpa using this
  let opsPre := runStageRangeOps P r0 0 m ++ runStageRangeOps P r1 0 j
  let opsSuf := runStageRangeOps P r0 m (n - m) ++
                runStageRangeOps P r1 j (n - j) ++
                runStageRangeOps P r2 0 n
  have hexPre : P.expandMacroTrace (initState P.toVariant) opsPre = some (cA ++ cB, sMid) :=
    expandMacroTrace_append P _ _ _ sA sMid cA cB hexA hexB
  have hexSuf : P.expandMacroTrace sMid opsSuf = some ((cC ++ cD) ++ cE, sEnd) :=
    expandMacroTrace_append P _ _ sMid sD sEnd (cC ++ cD) cE
      (expandMacroTrace_append P _ _ sMid sC sD cC cD hexC hexD) hexE
  have hmonoAll : P.isEngineMonotone (opsPre ++ opsSuf) := by
    let cnt1 : Fin P.K → Nat := fun r => if r = r0 then m else 0
    let cnt2 : Fin P.K → Nat := fun r => if r = r0 then m else if r = r1 then j else 0
    let cnt3 : Fin P.K → Nat := fun r => if r = r0 then n else if r = r1 then j else 0
    let cnt4 : Fin P.K → Nat := fun r => if r = r0 then n else if r = r1 then n else 0
    have hmA := runStageRangeOps_mono_and_count P r0 0 m (fun _ => 0) rfl
    have hmB := runStageRangeOps_mono_and_count P r1 0 j cnt1 (by simp [cnt1, hr10])
    have hmC := runStageRangeOps_mono_and_count P r0 m (n - m) cnt2 (by simp [cnt2])
    have hmD := runStageRangeOps_mono_and_count P r1 j (n - j) cnt3 (by simp [cnt3, hr10])
    have hmE := runStageRangeOps_mono_and_count P r2 0 n cnt4 (by simp [cnt4, hr20, hr21])
    have hfinCases : ∀ (r : Fin P.K), r = r0 ∨ r = r1 ∨ r = r2 := by
      intro r; rcases r with ⟨v, hv⟩
      match v, hv with
      | 0, _ => exact Or.inl rfl
      | 1, _ => exact Or.inr (Or.inl rfl)
      | 2, _ => exact Or.inr (Or.inr rfl)
    have hmDE : P.isEngineMonotoneAux cnt3
        (runStageRangeOps P r1 j (n - j) ++ runStageRangeOps P r2 0 n) :=
      isEngineMonotoneAux_append P _ _ cnt3 cnt4 hmD.1 (fun r => by
        rw [hmD.2 r]
        rcases hfinCases r with rfl | rfl | rfl
        · simp [cnt3, cnt4, hr01]
        · simp [cnt3, cnt4, hr10]; omega
        · simp [cnt3, cnt4, hr20, hr21]) hmE.1
    have hmCDE : P.isEngineMonotoneAux cnt2
        (runStageRangeOps P r0 m (n - m) ++
          (runStageRangeOps P r1 j (n - j) ++ runStageRangeOps P r2 0 n)) :=
      isEngineMonotoneAux_append P _ _ cnt2 cnt3 hmC.1 (fun r => by
        rw [hmC.2 r]
        rcases hfinCases r with rfl | rfl | rfl
        · simp [cnt2, cnt3]; omega
        · simp [cnt2, cnt3, hr10]
        · simp [cnt2, cnt3, hr20, hr21]) hmDE
    have hmBCDE : P.isEngineMonotoneAux cnt1
        (runStageRangeOps P r1 0 j ++
          (runStageRangeOps P r0 m (n - m) ++
            (runStageRangeOps P r1 j (n - j) ++ runStageRangeOps P r2 0 n))) :=
      isEngineMonotoneAux_append P _ _ cnt1 cnt2 hmB.1 (fun r => by
        rw [hmB.2 r]
        rcases hfinCases r with rfl | rfl | rfl
        · simp [cnt1, cnt2, hr01]
        · simp [cnt1, cnt2, hr10]
        · simp [cnt1, cnt2, hr20, hr21]) hmCDE
    have hmABCDE : P.isEngineMonotoneAux (fun _ => 0)
        (runStageRangeOps P r0 0 m ++
          (runStageRangeOps P r1 0 j ++
            (runStageRangeOps P r0 m (n - m) ++
              (runStageRangeOps P r1 j (n - j) ++ runStageRangeOps P r2 0 n)))) :=
      isEngineMonotoneAux_append P _ _ (fun _ => 0) cnt1 hmA.1 (fun r => by
        rw [hmA.2 r]
        rcases hfinCases r with rfl | rfl | rfl
        · simp [cnt1]
        · simp [cnt1, hr10]
        · simp [cnt1, hr20]) hmBCDE
    simpa only [PipeSpec.isEngineMonotone, opsPre, opsSuf, List.append_assoc] using hmABCDE
  have hgoalEnd : IsGoal P.toVariant sEnd := by
    simp only [IsGoal, isGoalBool, PipeSpec.toVariant, P, pipelinedPipeSpec, Bool.false_eq_true,
      ↓reduceIte, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff, List.contains_eq_mem,
      decide_eq_true_eq, List.all_nil, and_true]
    refine ⟨?_, hidleEnd⟩
    intro a ha
    have halt : a < P.K * P.n := List.mem_range.mp ha
    rcases pipe_act_decomp P halt with ⟨hi, hdm⟩
    have hdoneAll : doneCntStage P sEnd (P.stageOf a) = n := by
      have hmod : a % 3 = 0 ∨ a % 3 = 1 ∨ a % 3 = 2 := by omega
      rcases hmod with hm | hm | hm
      · have hreq : P.stageOf a = r0 := Fin.ext hm; rw [hreq]; exact hE0
      · have hreq : P.stageOf a = r1 := Fin.ext hm; rw [hreq]; exact hE1
      · have hreq : P.stageOf a = r2 := Fin.ext hm; rw [hreq]; exact hE2
    rw [← hdm]
    exact (hsimEnd.done_prefix (P.stageOf a) (a / P.K) hi).mpr (by rw [hdoneAll]; exact hi)
  refine ⟨opsPre, opsSuf, cA ++ cB, (cC ++ cD) ++ cE, sMid, sEnd, hmonoAll, hexPre, hexSuf,
    hsimMid.clNew, hgoalEnd, hM0, hM1, hM2, fun r => by simp [extractFrontier, hidleMid]⟩

end Bridge1B

/-! ### 3. Exact Boundary Witnesses and Counterexamples (Astra Microstates, B1, B2) -/

section BoundaryWitnesses

/-! #### 3.1 Astra's Eager-Free Microstate and Terminal-Policy Witnesses -/

private def witnessPage : Region := ⟨1, 0, 1⟩

/-- Single tile, 2 stages on 2 engines; terminal output is either mandatory (`keepFinal = true`)
    or optional (`keepFinal = false`). -/
def twoStages (keepFinal : Bool) : Variant (H0 0 2) where
  numActs := 2
  acts := fun
    | ⟨0, _⟩ => {
      eng := .mat, dur := 1, dur_pos := by decide, ctrlPreds := []
      inputs := [], outputs := [(7, 1, 1)], scratch := [] }
    | ⟨1, _⟩ => {
      eng := .vec, dur := 1, dur_pos := by decide, ctrlPreds := [0]
      inputs := [(7, 1)], outputs := [(8, 1, 1)], scratch := [] }
  initCopies := []
  requiredOutputs := if keepFinal then [(8, 1)] else []

private def untilCompletion : List Cmd :=
  [.launch 0 [] [witnessPage] [], .tick1, .launch 1 [.prod 0 0] [witnessPage] [], .tick1]
private def releaseInput : Cmd := Cmd.free (.prod 0 0)
private def releaseFinal : Cmd := Cmd.free (.prod 1 0)
private def finishedTwoStage (copies : List LiveCopy) : State := ⟨2, [1, 0], copies, []⟩
private def twoStageInputCopy : LiveCopy := ⟨.prod 0 0, 7, witnessPage⟩
private def twoStageFinalCopy : LiveCopy := ⟨.prod 1 0, 8, witnessPage⟩

/-- Astra microstate witness: before and after the eager `free`, `clock`, `done`, and `inFlight`
    are identical, yet `spaceUsed` differs (`2` vs `1`) and `[releaseInput]` is legal only before.
    Hence Bridge 1B frontier recovery requires macro-step sampling (`MacroOp.tickAndClean`). -/
theorem eager_free_has_two_distinct_microstates :
    let h := H0 0 2
    let v := twoStages true
    let before := finishedTwoStage [twoStageFinalCopy, twoStageInputCopy]
    let after := finishedTwoStage [twoStageFinalCopy]
    ValidVariant v ∧ LegalPlan h v (untilCompletion ++ [releaseInput]) ∧
    exec h v (initState v) untilCompletion = some before ∧
    step h v before releaseInput = some after ∧
    before.clock = after.clock ∧ before.done = after.done ∧ before.inFlight = after.inFlight ∧
    spaceUsed (occupiedRegions before) 1 = 2 ∧ spaceUsed (occupiedRegions after) 1 = 1 ∧
    (observe h v before [releaseInput]).legal = true ∧
    (observe h v after [releaseInput]).legal = false :=
  ⟨validVariant_of_check (by decide), legalPlan_of_check (by decide), by decide,
    by decide, rfl, rfl, rfl, by decide, by decide, by decide, by decide⟩

/-- Astra terminal-policy witness: when the final output has no delivery obligation
    (`keepFinal = false`), fixing only intermediate cleanup still permits two behaviorally distinct
    terminal states (`[finalCopy]` vs `[]`). Hence `PipeSpec` fixes an explicit terminal retention
    policy `keepFinal`. -/
theorem optional_terminal_needs_a_policy :
    let h := H0 0 2
    let v := twoStages false
    let clean := untilCompletion ++ [releaseInput]
    ValidVariant v ∧ LegalPlan h v clean ∧ LegalPlan h v (clean ++ [releaseFinal]) ∧
    exec h v (initState v) clean = some (finishedTwoStage [twoStageFinalCopy]) ∧
    exec h v (initState v) (clean ++ [releaseFinal]) = some (finishedTwoStage []) ∧
    (observe h v (finishedTwoStage [twoStageFinalCopy]) [releaseFinal]).legal = true ∧
    (observe h v (finishedTwoStage []) [releaseFinal]).legal = false :=
  ⟨validVariant_of_check (by decide), legalPlan_of_check (by decide),
    legalPlan_of_check (by decide), by decide, by decide, by decide, by decide⟩

/-! #### 3.2 Counterexample B1: Standalone 4-Machine Non-Permutation Flow-Shop -/

/-- Standalone 4-machine flow-shop processing times: Job 0 (A) = `(4, 1, 1, 4)`,
    Job 1 (B) = `(1, 4, 4, 1)`. (Standalone since Phase-1 `ExecModel.Engine` has 3 engines.) -/
def proc4 : Fin 2 → Fin 4 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 4
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨0, _⟩, ⟨2, _⟩ => 1
  | ⟨0, _⟩, ⟨3, _⟩ => 4
  | ⟨1, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 4
  | ⟨1, _⟩, ⟨2, _⟩ => 4
  | ⟨1, _⟩, ⟨3, _⟩ => 1

/-- Valid start-time assignment for the 2-job 4-machine flow-shop: intra-job precedence and
    per-machine mutual exclusion. -/
def ValidFlowShop4 (st : Fin 2 → Fin 4 → Nat) : Prop :=
  (∀ j : Fin 2,
    st j ⟨0, by decide⟩ + proc4 j ⟨0, by decide⟩ ≤ st j ⟨1, by decide⟩ ∧
    st j ⟨1, by decide⟩ + proc4 j ⟨1, by decide⟩ ≤ st j ⟨2, by decide⟩ ∧
    st j ⟨2, by decide⟩ + proc4 j ⟨2, by decide⟩ ≤ st j ⟨3, by decide⟩) ∧
  (∀ m : Fin 4,
    st ⟨0, by decide⟩ m + proc4 ⟨0, by decide⟩ m ≤ st ⟨1, by decide⟩ m ∨
    st ⟨1, by decide⟩ m + proc4 ⟨1, by decide⟩ m ≤ st ⟨0, by decide⟩ m)

/-- Makespan of a 2-job 4-machine flow-shop schedule. -/
def makespan4 (st : Fin 2 → Fin 4 → Nat) : Nat :=
  max (st ⟨0, by decide⟩ ⟨3, by decide⟩ + proc4 ⟨0, by decide⟩ ⟨3, by decide⟩)
      (st ⟨1, by decide⟩ ⟨3, by decide⟩ + proc4 ⟨1, by decide⟩ ⟨3, by decide⟩)

/-- A schedule is a permutation schedule iff all 4 machines process the two jobs in the same order. -/
def IsPermSchedule4 (st : Fin 2 → Fin 4 → Nat) : Prop :=
  (∀ m : Fin 4, st ⟨0, by decide⟩ m + proc4 ⟨0, by decide⟩ m ≤ st ⟨1, by decide⟩ m) ∨
  (∀ m : Fin 4, st ⟨1, by decide⟩ m + proc4 ⟨1, by decide⟩ m ≤ st ⟨0, by decide⟩ m)

/-- Concrete non-permutation schedule (BA on M0, M1; AB on M2, M3) with makespan 12. -/
def nonPermSt4 : Fin 2 → Fin 4 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 5
  | ⟨0, _⟩, ⟨2, _⟩ => 6
  | ⟨0, _⟩, ⟨3, _⟩ => 7
  | ⟨1, _⟩, ⟨0, _⟩ => 0
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨2, _⟩ => 7
  | ⟨1, _⟩, ⟨3, _⟩ => 11

/-- Counterexample B1 (`counterexample_4machine_nonperm`):
    For 4 machines with heterogeneous Job A = `(4,1,1,4)` and Job B = `(1,4,4,1)`,
    EVERY valid permutation schedule has makespan `≥ 14`, while the concrete non-permutation
    schedule `nonPermSt4` is valid and achieves makespan `12 < 14`. -/
theorem counterexample_4machine_nonperm :
    (∀ st, ValidFlowShop4 st → IsPermSchedule4 st → 14 ≤ makespan4 st) ∧
    ValidFlowShop4 nonPermSt4 ∧
    makespan4 nonPermSt4 = 12 := by
  refine ⟨?_, ?_, by decide⟩
  · intro st hval hperm
    rcases hval with ⟨hprec, _⟩
    have h0 := hprec ⟨0, by decide⟩
    have h1 := hprec ⟨1, by decide⟩
    dsimp only [proc4] at h0 h1
    simp only [makespan4, proc4]
    rcases hperm with hAB | hBA
    · have hm0 := hAB ⟨0, by decide⟩
      dsimp only [proc4] at hm0
      omega
    · have hm3 := hBA ⟨3, by decide⟩
      dsimp only [proc4] at hm3
      omega
  · refine ⟨?_, ?_⟩
    · intro j
      rcases j with ⟨v, hv⟩
      match v, hv with
      | 0, _ => dsimp only [nonPermSt4, proc4]; decide
      | 1, _ => dsimp only [nonPermSt4, proc4]; decide
    · intro m
      rcases m with ⟨v, hv⟩
      match v, hv with
      | 0, _ => right; dsimp only [nonPermSt4, proc4]; decide
      | 1, _ => right; dsimp only [nonPermSt4, proc4]; decide
      | 2, _ => left; dsimp only [nonPermSt4, proc4]; decide
      | 3, _ => left; dsimp only [nonPermSt4, proc4]; decide

/-! #### 3.3 Counterexample B2: Cleaned Streaming Pipeline vs. Tile-Barriered Execution -/

private def mapValState (f : Nat → Nat) (s : State) : State where
  clock := s.clock
  done := s.done
  liveCopies := s.liveCopies.map (fun c => { c with val := f c.val })
  inFlight := s.inFlight.map (fun inf => { inf with outRes := inf.outRes.map (fun p => (f p.1, p.2)) })

private structure ValRenameSim {h : Hardware} (f : Nat → Nat) (v₁ v₂ : Variant h) : Prop where
  inj : ∀ x y, f x = f y → x = y
  num_eq : v₁.numActs = v₂.numActs
  act_eq : ∀ (a : Nat) (h1 : a < v₁.numActs) (h2 : a < v₂.numActs),
    (v₂.acts ⟨a, h2⟩).eng = (v₁.acts ⟨a, h1⟩).eng ∧
    (v₂.acts ⟨a, h2⟩).dur = (v₁.acts ⟨a, h1⟩).dur ∧
    (v₂.acts ⟨a, h2⟩).ctrlPreds = (v₁.acts ⟨a, h1⟩).ctrlPreds ∧
    (v₂.acts ⟨a, h2⟩).inputs = (v₁.acts ⟨a, h1⟩).inputs.map (fun p => (f p.1, p.2)) ∧
    (v₂.acts ⟨a, h2⟩).outputs = (v₁.acts ⟨a, h1⟩).outputs.map (fun p => (f p.1, p.2.1, p.2.2)) ∧
    (v₂.acts ⟨a, h2⟩).scratch = (v₁.acts ⟨a, h1⟩).scratch
  init_eq : v₂.initCopies = v₁.initCopies.map (fun c => { c with val := f c.val })
  req_eq : v₂.requiredOutputs = v₁.requiredOutputs.map (fun p => (f p.1, p.2))

private theorem occupiedRegions_mapValState (f : Nat → Nat) (s : State) :
    occupiedRegions (mapValState f s) = occupiedRegions s := by
  simp only [occupiedRegions, mapValState, List.map_map]
  congr 1
  induction s.inFlight with
  | nil => rfl
  | cons inf rest ih =>
    simp only [List.map_cons, List.flatMap_cons, List.map_map, ih]
    rfl

private theorem outRegionsMatchBool_mapVal (f : Nat → Nat)
    (outs : List (Nat × Nat × Nat)) (regs : List Region) :
    outRegionsMatchBool (outs.map (fun p => (f p.1, p.2.1, p.2.2))) regs =
    outRegionsMatchBool outs regs := by
  simp only [outRegionsMatchBool, List.length_map]
  congr 1
  induction outs generalizing regs with
  | nil => simp
  | cons o os ih =>
    cases regs with
    | nil => simp
    | cons r rs =>
      simp only [List.map_cons, List.zip_cons_cons, List.all_cons, ih]

private theorem bindingsValidBool_mapVal (f : Nat → Nat) (hf : ∀ x y, f x = f y → x = y)
    (live : List LiveCopy) (ins : List (Nat × Nat)) (inB : List CopyId) :
    bindingsValidBool (live.map (fun c => { c with val := f c.val }))
      (ins.map (fun p => (f p.1, p.2))) inB =
    bindingsValidBool live ins inB := by
  simp only [bindingsValidBool, List.length_map]
  congr 1
  have hany : ∀ (v sp : Nat) (cid : CopyId),
      (live.map (fun c => { c with val := f c.val })).any
        (fun c => c.cid == cid && c.val == f v && c.reg.space == sp) =
      live.any (fun c => c.cid == cid && c.val == v && c.reg.space == sp) := by
    intro v sp cid
    induction live with
    | nil => rfl
    | cons c cs ih =>
      simp only [List.map_cons, List.any_cons, ih]
      have hfeq : (f c.val == f v) = (c.val == v) := by
        cases h1 : (c.val == v) with
        | true => rw [eq_of_beq h1]; simp
        | false => exact beq_false_of_ne (fun he => ne_of_beq_false h1 (hf _ _ he))
      rw [hfeq]
  induction ins generalizing inB with
  | nil => simp
  | cons p ps ih =>
    cases inB with
    | nil => simp
    | cons cid cids =>
      simp only [List.map_cons, List.zip_cons_cons, List.all_cons, hany, ih]

private theorem makeProdCopies_mapVal (f : Nat → Nat) (a : Nat) (outRes : List (Nat × Region)) :
    makeProdCopies a (outRes.map (fun p => (f p.1, p.2))) =
    (makeProdCopies a outRes).map (fun c => { c with val := f c.val }) := by
  simp only [makeProdCopies, List.length_map]
  have hgen : ∀ (idxs : List Nat) (l : List (Nat × Region)),
      (idxs.zip (l.map (fun p => (f p.1, p.2)))).map
        (fun x => ({ cid := .prod a x.1, val := x.2.1, reg := x.2.2 } : LiveCopy)) =
      ((idxs.zip l).map
        (fun x => ({ cid := .prod a x.1, val := x.2.1, reg := x.2.2 } : LiveCopy))).map
        (fun c => { c with val := f c.val }) := by
    intro idxs
    induction idxs with
    | nil => intro l; cases l <;> rfl
    | cons idx idxs ih =>
      intro l
      cases l with
      | nil => rfl
      | cons p ps => simp [ih ps]
  exact hgen (List.range outRes.length) outRes

private theorem step_valRename {h : Hardware} {f : Nat → Nat} {v₁ v₂ : Variant h}
    (hsim : ValRenameSim f v₁ v₂) {s s' : State} {c : Cmd}
    (hst : step h v₁ s c = some s') :
    step h v₂ (mapValState f s) c = some (mapValState f s') := by
  cases c with
  | launch a inB outR scrR =>
    simp only [step] at hst ⊢
    split at hst
    · rename_i ha1
      have ha2 : a < v₂.numActs := hsim.num_eq ▸ ha1
      rcases hsim.act_eq a ha1 ha2 with ⟨heng, hdur, hpreds, hins, houts, hscr⟩
      have hinfEng : inFlightOnEngine v₂ (mapValState f s) (v₁.acts ⟨a, ha1⟩).eng =
          inFlightOnEngine v₁ s (v₁.acts ⟨a, ha1⟩).eng := by
        simp only [inFlightOnEngine, mapValState]
        have hgen : ∀ l : List InFlight,
            ((l.map (fun inf => { inf with outRes := inf.outRes.map (fun p : Nat × Region => (f p.1, p.2)) })).filter
              (fun inf => if ha : inf.act < v₂.numActs then (v₂.acts ⟨inf.act, ha⟩).eng == (v₁.acts ⟨a, ha1⟩).eng else false)).length =
            (l.filter (fun inf => if ha : inf.act < v₁.numActs then (v₁.acts ⟨inf.act, ha⟩).eng == (v₁.acts ⟨a, ha1⟩).eng else false)).length := by
          intro l
          induction l with
          | nil => rfl
          | cons inf rest ih =>
            simp only [List.map_cons, List.filter_cons]
            by_cases hlt1 : inf.act < v₁.numActs
            · have hlt2 : inf.act < v₂.numActs := hsim.num_eq ▸ hlt1
              have he := (hsim.act_eq inf.act hlt1 hlt2).1
              simp only [hlt1, hlt2, dite_true, he]
              cases ((v₁.acts ⟨inf.act, hlt1⟩).eng == (v₁.acts ⟨a, ha1⟩).eng) <;> simp [ih]
            · have hlt2 : ¬(inf.act < v₂.numActs) := by rw [← hsim.num_eq]; exact hlt1
              simp only [hlt1, hlt2, dite_false, Bool.false_eq_true, ↓reduceIte, ih]
        exact hgen s.inFlight
      have hanyInf : (mapValState f s).inFlight.any (fun inf => inf.act == a) =
          s.inFlight.any (fun inf => inf.act == a) := by
        simp only [mapValState]
        induction s.inFlight with
        | nil => rfl
        | cons inf rest ih => simp only [List.map_cons, List.any_cons, ih]
      have hzipOut : ((v₂.acts ⟨a, ha2⟩).outputs.map (·.1)).zip outR =
          (((v₁.acts ⟨a, ha1⟩).outputs.map (·.1)).zip outR).map (fun p => (f p.1, p.2)) := by
        rw [houts]
        have hgen : ∀ (os : List (Nat × Nat × Nat)) (rs : List Region),
            ((os.map (fun p => (f p.1, p.2.1, p.2.2))).map (·.1)).zip rs =
            ((os.map (·.1)).zip rs).map (fun p => (f p.1, p.2)) := by
          intro os; induction os with
          | nil => intro rs; cases rs <;> rfl
          | cons o os ih =>
            intro rs; cases rs with
            | nil => rfl
            | cons r rs => simp only [List.map_cons, List.zip_cons_cons, ih rs]
        exact hgen _ outR
      rw [dite_eq_left ha2]
      rw [heng, hdur, hpreds, hins, houts, hscr, hinfEng, hanyInf, occupiedRegions_mapValState f]
      have hdoneEq : (mapValState f s).done = s.done := rfl
      have hliveEq : (mapValState f s).liveCopies = s.liveCopies.map (fun c => { c with val := f c.val }) := rfl
      rw [hdoneEq, hliveEq, bindingsValidBool_mapVal f hsim.inj, outRegionsMatchBool_mapVal f]
      split at hst
      · rename_i hcond
        cases hst
        simp only [hcond, ↓reduceIte, Option.some.injEq]
        simp only [mapValState, List.map_cons]
        congr 1
        congr 1
        rw [← houts, hzipOut]
      · cases hst
    · cases hst
  | free cid =>
    simp only [step] at hst ⊢
    have hanyLive : (mapValState f s).liveCopies.any (fun c => c.cid == cid) =
        s.liveCopies.any (fun c => c.cid == cid) := by
      simp only [mapValState]
      induction s.liveCopies with
      | nil => rfl
      | cons c cs ih => simp only [List.map_cons, List.any_cons, ih]
    have hanyPin : (mapValState f s).inFlight.any (fun inf => inf.pinned.contains cid) =
        s.inFlight.any (fun inf => inf.pinned.contains cid) := by
      simp only [mapValState]
      induction s.inFlight with
      | nil => rfl
      | cons inf rest ih => simp only [List.map_cons, List.any_cons, ih]
    have hfilt : (mapValState f s).liveCopies.filter (fun c => c.cid != cid) =
        (s.liveCopies.filter (fun c => c.cid != cid)).map (fun c => { c with val := f c.val }) := by
      simp only [mapValState]
      induction s.liveCopies with
      | nil => rfl
      | cons c cs ih =>
        simp only [List.map_cons, List.filter_cons]
        cases (c.cid != cid)
        · simp only [Bool.false_eq_true, ↓reduceIte, ih]
        · simp only [↓reduceIte, List.map_cons, ih]
    rw [hanyLive, hanyPin]
    split at hst
    · rename_i hcond
      cases hst
      simp only [hcond, ↓reduceIte, Option.some.injEq]
      rw [hfilt]; rfl
    · cases hst
  | tick1 =>
    simp only [step, Option.some.injEq] at hst; subst hst
    simp only [step, Option.some.injEq, mapValState]
    have hdec : (s.inFlight.map (fun inf => { inf with outRes := inf.outRes.map (fun p : Nat × Region => (f p.1, p.2)) })).map
        (fun inf => { inf with rem := inf.rem - 1 }) =
      (s.inFlight.map (fun inf => { inf with rem := inf.rem - 1 })).map
        (fun inf => { inf with outRes := inf.outRes.map (fun p : Nat × Region => (f p.1, p.2)) }) := by
      induction s.inFlight with
      | nil => rfl
      | cons x xs ih => simp only [List.map_cons, ih]
    have hfin : ∀ (p : InFlight → Bool) (hp : ∀ inf, p { inf with outRes := inf.outRes.map (fun q : Nat × Region => (f q.1, q.2)) } = p inf)
        (l : List InFlight),
        (l.map (fun inf => { inf with outRes := inf.outRes.map (fun q : Nat × Region => (f q.1, q.2)) })).filter p =
        (l.filter p).map (fun inf => { inf with outRes := inf.outRes.map (fun q : Nat × Region => (f q.1, q.2)) }) := by
      intro p hp l
      induction l with
      | nil => rfl
      | cons x xs ih =>
        simp only [List.map_cons, List.filter_cons, hp x]
        cases p x <;> simp [ih]
    rw [hdec, hfin (fun inf => inf.rem == 0) (fun _ => rfl), hfin (fun inf => inf.rem != 0) (fun _ => rfl)]
    have hmapAct : ∀ l : List InFlight,
        (l.map (fun inf => { inf with outRes := inf.outRes.map (fun p : Nat × Region => (f p.1, p.2)) })).map (·.act) =
        l.map (·.act) := by
      intro l; induction l <;> simp [*]
    have hflatProd : ∀ l : List InFlight,
        (l.map (fun inf => { inf with outRes := inf.outRes.map (fun p : Nat × Region => (f p.1, p.2)) })).flatMap
          (fun inf => makeProdCopies inf.act inf.outRes) =
        (l.flatMap (fun inf => makeProdCopies inf.act inf.outRes)).map (fun c => { c with val := f c.val }) := by
      intro l
      induction l with
      | nil => rfl
      | cons x xs ih =>
        simp only [List.map_cons, List.flatMap_cons, makeProdCopies_mapVal, List.map_append, ih]
    simp [hmapAct, hflatProd, List.map_append]

private theorem legalPlan_valRename {h : Hardware} {f : Nat → Nat} {v₁ v₂ : Variant h}
    (hsim : ValRenameSim f v₁ v₂) {t : List Cmd} (hleg : LegalPlan h v₁ t) :
    LegalPlan h v₂ t := by
  rcases hleg with ⟨sEnd, hex, hgoal⟩
  have hex2 : ∀ (cs : List Cmd) (s s' : State),
      exec h v₁ s cs = some s' → exec h v₂ (mapValState f s) cs = some (mapValState f s') := by
    intro cs
    induction cs with
    | nil => intro s s' hx; simp only [exec, Option.some.injEq] at hx; subst hx; rfl
    | cons c cs ih =>
      intro s s' hx
      simp only [exec] at hx ⊢
      cases hst : step h v₁ s c with
      | none => simp [hst] at hx
      | some s1 =>
        simp only [hst] at hx
        rw [step_valRename hsim hst]
        exact ih s1 s' hx
  have hinitEq : initState v₂ = mapValState f (initState v₁) := by
    simp [initState, mapValState, hsim.init_eq]
  refine ⟨mapValState f sEnd, hinitEq ▸ hex2 t (initState v₁) sEnd hex, ?_⟩
  simp only [IsGoal, isGoalBool, hsim.num_eq, hsim.req_eq, mapValState, Bool.and_eq_true,
    List.all_eq_true, List.isEmpty_iff, List.any_eq_true, beq_iff_eq] at hgoal ⊢
  refine ⟨⟨hgoal.1.1, by simp [hgoal.1.2]⟩, ?_⟩
  intro p hp
  rcases List.mem_map.mp hp with ⟨⟨v, sp⟩, hvp, rfl⟩
  rcases hgoal.2 (v, sp) hvp with ⟨c, hc, hval, hsp⟩
  exact ⟨{ c with val := f c.val }, List.mem_map.mpr ⟨c, hc, rfl⟩, by simp [hval], hsp⟩

private def pipeValMap (v : Nat) : Nat := 3 * (v / 2) + v % 2

private theorem pipelinedVariant_to_pipeSpec_legal (n d : Nat) (hn : 1 ≤ n) (hd : 0 < d) :
    LegalPlan (H0 0 (4 * n)) (pipelinedPipeSpec n d (4 * n) hd).toVariant (pipelinedTrace n d) := by
  apply legalPlan_valRename (f := pipeValMap) (v₁ := pipelinedVariant n d hd)
  · refine ⟨?_, rfl, ?_, rfl, rfl⟩
    · intro x y heq
      simp only [pipeValMap] at heq
      omega
    · intro a h1 h2
      have hmod : a % 3 = 0 ∨ a % 3 = 1 ∨ a % 3 = 2 := by omega
      rcases hmod with hm | hm | hm
      · have hst : (pipelinedPipeSpec n d (4 * n) hd).stageOf a = pipeStage0 := Fin.ext hm
        have hvm : pipeValMap (2 * (a / 3)) = a := by simp only [pipeValMap]; omega
        simp only [pipelinedVariant, PipeSpec.toVariant, hst, hm]
        simp [pipelinedPipeSpec, PipeSpec.stageHasOut, pipeStage0, hvm]
      · have hst : (pipelinedPipeSpec n d (4 * n) hd).stageOf a = pipeStage1 := Fin.ext hm
        have hvm0 : pipeValMap (2 * (a / 3)) = a - 1 := by simp only [pipeValMap]; omega
        have hvm1 : pipeValMap (2 * (a / 3) + 1) = a := by simp only [pipeValMap]; omega
        simp only [pipelinedVariant, PipeSpec.toVariant, hst, hm]
        simp [pipelinedPipeSpec, PipeSpec.stageHasOut, pipeStage1, hvm0, hvm1]
      · have hst : (pipelinedPipeSpec n d (4 * n) hd).stageOf a = pipeStage2 := Fin.ext hm
        have hvm1 : pipeValMap (2 * (a / 3) + 1) = a - 1 := by simp only [pipeValMap]; omega
        simp only [pipelinedVariant, PipeSpec.toVariant, hst, hm]
        simp [pipelinedPipeSpec, PipeSpec.stageHasOut, pipeStage2, hvm1]
  · exact pipelinedTrace_legal n d hn hd

/-- Cleaned eager-free streaming witness (`pipelinedCleanTrace_legal`):
    For ALL `n ≥ 1` and `d > 0`, `pipelinedPipeSpec n d (4 * n) hd` admits an engine-monotone,
    eager-free macro-step schedule expanding to a concrete `LegalPlan` with:
    - exact makespan `6 + d + (n - 1) * max 3 d` (`3 * n + 5` when `d = 2`);
    - ZERO leaked intermediate copies at termination (`spaceUsed (occupiedRegions sEnd) 1 = 0`). -/
theorem pipelinedCleanTrace_legal (n d : Nat) (hn : 1 ≤ n) (hd : 0 < d) :
    let P := pipelinedPipeSpec n d (4 * n) hd
    ∃ (opsClean : List MacroOp) (tClean : List Cmd) (sEnd : State),
      P.isEngineMonotone opsClean ∧
      P.expandMacroTrace (initState P.toVariant) opsClean = some (tClean, sEnd) ∧
      LegalPlan (H0 0 (4 * n)) P.toVariant tClean ∧
      IsCleanedPipeState P sEnd ∧
      spaceUsed (occupiedRegions sEnd) 1 = 0 ∧
      deltaTime tClean = pipelinedMakespan n d := by
  intro P
  have hleg := pipelinedVariant_to_pipeSpec_legal n d hn hd
  rcases monotone_pipeline_normalization P (pipelinedTrace n d) hleg with
    ⟨opsClean, tClean, sEnd, hmono, hexMacro, hlegClean, hclEnd, hdtEq⟩
  have hdt : deltaTime tClean = pipelinedMakespan n d := hdtEq.trans (deltaTime_pipelinedTrace n d)
  have hgoalEnd : IsGoal P.toVariant sEnd := by
    rcases expandMacroTrace_exec P opsClean (initState P.toVariant) sEnd tClean hexMacro with ⟨hex1, _⟩
    rcases hlegClean with ⟨s', hex', hg'⟩
    rw [hex1] at hex'; injection hex' with hs; subst hs; exact hg'
  have hsp0 : spaceUsed (occupiedRegions sEnd) 1 = 0 := by
    change spaceUsed (occupiedRegions sEnd) P.pool.val = 0
    rw [cleaned_spaceUsed_eq_formula P hclEnd]
    simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff,
      List.contains_eq_mem, decide_eq_true_eq] at hgoalEnd
    have hdoneAll : ∀ r : Fin P.K, doneCntStage P sEnd r = n := by
      intro r
      simp only [doneCntStage]
      apply filter_prefix_length n n _ (Nat.le_refl n)
      intro i hi
      simp only [List.contains_eq_mem, decide_eq_true_eq, hi, iff_true]
      exact hgoalEnd.1.1 (P.K * i + r.val) (List.mem_range.mpr (pipe_mul_add_lt P hi r))
    have hfin3 : List.finRange 3 = [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩] := by decide
    simp only [hgoalEnd.1.2, List.any_nil, Bool.false_eq_true, ↓reduceIte]
    have h1 : ((List.finRange P.K).map (fun r =>
        if hr : r.val + 1 < P.K then
          (doneCntStage P sEnd r - doneCntStage P sEnd ⟨r.val + 1, hr⟩) * P.outSize r
        else 0)).sum = 0 := by
      have hzero : ∀ r : Fin P.K,
          (if hr : r.val + 1 < P.K then
            (doneCntStage P sEnd r - doneCntStage P sEnd ⟨r.val + 1, hr⟩) * P.outSize r
          else 0) = 0 := by
        intro r; split
        · rw [hdoneAll, hdoneAll]; simp
        · rfl
      rw [List.map_congr_left (fun r _ => hzero r)]
      simp [P, pipelinedPipeSpec, hfin3]
    have h2 : ((List.finRange P.K).map (fun _ => (0 : Nat))).sum = 0 := by
      simp [P, pipelinedPipeSpec, hfin3]
    rw [h1, h2]
    simp [P, pipelinedPipeSpec]
  exact ⟨opsClean, tClean, sEnd, hmono, hexMacro, hlegClean, hclEnd, hsp0, hdt⟩

/-- Tile-barriered version of `pipelinedPipeSpec`: adds a full barrier `3*i - 1 ∈ ctrlPreds (3*i)`
    between tile `i - 1` and tile `i` (`i ≥ 1`), forcing sequential tile-by-tile execution. -/
def barrieredPipeVariant (n d : Nat) (hd : 0 < d) : Variant (H0 0 (4 * n)) where
  numActs := 3 * n
  acts := fun ⟨idx, hlt⟩ =>
    let base := (pipelinedPipeSpec n d (4 * n) hd).toVariant.acts ⟨idx, hlt⟩
    if idx == 0 then base else { base with ctrlPreds := [idx - 1] }
  initCopies := []
  requiredOutputs := []

private theorem validVariant_barrieredPipeVariant (n d : Nat) (hd : 0 < d) :
    ValidVariant (barrieredPipeVariant n d hd) :=
  validVariant_of_nil_init (barrieredPipeVariant n d hd) rfl

private theorem range_succ_eq_cons (m : Nat) :
    List.range (m + 1) = 0 :: (List.range m).map (· + 1) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    calc List.range (m + 2)
        = List.range (m + 1) ++ [m + 1] := List.range_succ
      _ = (0 :: (List.range m).map (· + 1)) ++ [m + 1] := by rw [ih]
      _ = 0 :: ((List.range m).map (· + 1) ++ [m + 1]) := rfl
      _ = 0 :: (List.range m ++ [m]).map (· + 1) := by simp
      _ = 0 :: (List.range (m + 1)).map (· + 1) := by rw [← List.range_succ]

private theorem barrieredPipeVariant_lower_bound (n d : Nat) (hn : 1 ≤ n) (hd : 0 < d)
    (tBar : List Cmd) (hleg : LegalPlan (H0 0 (4 * n)) (barrieredPipeVariant n d hd) tBar) :
    (6 + d) * n ≤ deltaTime tBar := by
  let v := barrieredPipeVariant n d hd
  have hchainGen : ∀ (k m : Nat), 1 ≤ k → m + k ≤ 3 * n →
      IsChain v ((List.range k).map (fun j => m + j)) := by
    intro k
    induction k with
    | zero => intro _ h; omega
    | succ k ih =>
      intro m _ hle
      cases k with
      | zero =>
        simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons, List.map_nil, Nat.add_zero]
        exact .single m (by change m < 3 * n; omega)
      | succ k' =>
        have hrange : (List.range (k' + 2)).map (fun j => m + j) =
            m :: (List.range (k' + 1)).map (fun j => (m + 1) + j) := by
          rw [range_succ_eq_cons (k' + 1), List.map_cons, List.map_map, Nat.add_zero]
          congr 1
          apply List.map_congr_left
          intro j _; simp only [Function.comp_apply]; omega
        rw [hrange]
        have hsub := ih (m + 1) (by omega) (by omega)
        have hrange2 : (List.range (k' + 1)).map (fun j => (m + 1) + j) =
            (m + 1) :: (List.range k').map (fun j => (m + 2) + j) := by
          rw [range_succ_eq_cons k', List.map_cons, List.map_map, Nat.add_zero]
          congr 1
          apply List.map_congr_left
          intro j _; simp only [Function.comp_apply]; omega
        rw [hrange2] at hsub ⊢
        have hpred : m ∈ (v.acts ⟨m + 1, by change m + 1 < 3 * n; omega⟩).ctrlPreds := by
          simp [v, barrieredPipeVariant]
        exact .cons m (m + 1) _ (by change m < 3 * n; omega) (by change m + 1 < 3 * n; omega) hpred hsub
  have hchain : IsChain v (List.range (3 * n)) := by
    have h1 := hchainGen (3 * n) 0 (by omega) (by omega)
    have hmap : (List.range (3 * n)).map (fun j => 0 + j) = List.range (3 * n) := by
      have : (fun j => 0 + j) = id := funext (fun j => Nat.zero_add j)
      rw [this, List.map_id]
    rw [hmap] at h1
    exact h1
  have hbound := chain_bound (validVariant_barrieredPipeVariant n d hd) hchain tBar hleg
  have htot : totalDur v (List.range (3 * n)) = (6 + d) * n := by
    have hgen : ∀ m ≤ n, totalDur v (List.range (3 * m)) = (6 + d) * m := by
      intro m
      induction m with
      | zero => intro _; simp [totalDur]
      | succ m ih =>
        intro hm
        have hrange3 : List.range (3 * (m + 1)) = List.range (3 * m) ++ [3 * m, 3 * m + 1, 3 * m + 2] := by
          have h1 : 3 * (m + 1) = 3 * m + 3 := by omega
          rw [h1, List.range_succ, List.range_succ, List.range_succ]
          simp [List.append_assoc]
        rw [hrange3]
        simp only [totalDur, List.map_append, List.sum_append]
        have hih := ih (by omega)
        simp only [totalDur] at hih
        rw [hih]
        have hlt0 : 3 * m < v.numActs := by change 3 * m < 3 * n; omega
        have hlt1 : 3 * m + 1 < v.numActs := by change 3 * m + 1 < 3 * n; omega
        have hlt2 : 3 * m + 2 < v.numActs := by change 3 * m + 2 < 3 * n; omega
        have hd0 : (v.acts ⟨3 * m, hlt0⟩).dur = 3 := by
          have hst : (pipelinedPipeSpec n d (4 * n) hd).stageOf (3 * m) = pipeStage0 :=
            Fin.ext (by change (3 * m) % 3 = 0; omega)
          simp only [v, barrieredPipeVariant]
          split <;> (simp only [PipeSpec.toVariant, hst]; rfl)
        have hd1 : (v.acts ⟨3 * m + 1, hlt1⟩).dur = d := by
          have hst : (pipelinedPipeSpec n d (4 * n) hd).stageOf (3 * m + 1) = pipeStage1 :=
            Fin.ext (by change (3 * m + 1) % 3 = 1; omega)
          simp only [v, barrieredPipeVariant]
          split <;> (simp only [PipeSpec.toVariant, hst]; rfl)
        have hd2 : (v.acts ⟨3 * m + 2, hlt2⟩).dur = 3 := by
          have hst : (pipelinedPipeSpec n d (4 * n) hd).stageOf (3 * m + 2) = pipeStage2 :=
            Fin.ext (by change (3 * m + 2) % 3 = 2; omega)
          simp only [v, barrieredPipeVariant]
          split <;> (simp only [PipeSpec.toVariant, hst]; rfl)
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
          hlt0, hlt1, hlt2, dite_true, hd0, hd1, hd2]
        rw [Nat.mul_succ]; omega
    exact hgen n (Nat.le_refl n)
  rw [htot] at hbound
  exact hbound

/-- Counterexample B2 (`counterexample_barrier_loses_pipelining`):
    For EVERY `n ≥ 2` and EVERY `d > 0`, the cleaned eager-free streaming pipeline admits an
    engine-monotone `LegalPlan` with ZERO leaked intermediates (`spaceUsed = 0`) and makespan
    `6 + d + (n - 1) * max 3 d` (`3 * n + 5` for `d = 2`), strictly beating EVERY legal schedule
    of the tile-barriered variant (`≥ (6 + d) * n`, i.e., `≥ 8 * n` for `d = 2`).
    This proves that Bridge 1A (full-barrier cut) cannot replace Bridge 1B (streaming pipeline). -/
theorem counterexample_barrier_loses_pipelining (n d : Nat) (hn : 2 ≤ n) (hd : 0 < d) :
    let P := pipelinedPipeSpec n d (4 * n) hd
    ∃ (opsClean : List MacroOp) (tClean : List Cmd) (sEnd : State),
      P.isEngineMonotone opsClean ∧
      P.expandMacroTrace (initState P.toVariant) opsClean = some (tClean, sEnd) ∧
      LegalPlan (H0 0 (4 * n)) P.toVariant tClean ∧
      IsCleanedPipeState P sEnd ∧
      spaceUsed (occupiedRegions sEnd) 1 = 0 ∧
      deltaTime tClean = 6 + d + (n - 1) * max 3 d ∧
      (∀ tBar, LegalPlan (H0 0 (4 * n)) (barrieredPipeVariant n d hd) tBar →
        deltaTime tClean < deltaTime tBar) := by
  intro P
  rcases pipelinedCleanTrace_legal n d (by omega) hd with
    ⟨opsClean, tClean, sEnd, hmono, hexMacro, hlegClean, hclEnd, hsp0, hdt⟩
  refine ⟨opsClean, tClean, sEnd, hmono, hexMacro, hlegClean, hclEnd, hsp0, hdt, ?_⟩
  intro tBar hlegBar
  have hlb := barrieredPipeVariant_lower_bound n d (by omega) hd tBar hlegBar
  have hmaxLt : max 3 d < 6 + d := by omega
  have hmulLt : (n - 1) * max 3 d < (n - 1) * (6 + d) :=
    Nat.mul_lt_mul_of_pos_left hmaxLt (by omega)
  have hsplit : (6 + d) * n = (6 + d) + (n - 1) * (6 + d) := by
    have : n = (n - 1) + 1 := by omega
    conv => lhs; rw [this]
    rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm (6 + d) (n - 1)]; omega
  rw [hdt]; simp only [pipelinedMakespan]; omega

/-- Explicit `d = 2` specialization of B2: cleaned streaming (`3 * n + 5`, 0 leaked intermediates)
    strictly beats every tile-barriered schedule (`≥ 8 * n`) for all `n ≥ 2`. -/
theorem counterexample_barrier_loses_pipelining_d2 (n : Nat) (hn : 2 ≤ n) :
    let P := pipelinedPipeSpec n 2 (4 * n) (by decide)
    ∃ (opsClean : List MacroOp) (tClean : List Cmd) (sEnd : State),
      P.isEngineMonotone opsClean ∧
      P.expandMacroTrace (initState P.toVariant) opsClean = some (tClean, sEnd) ∧
      LegalPlan (H0 0 (4 * n)) P.toVariant tClean ∧
      IsCleanedPipeState P sEnd ∧
      spaceUsed (occupiedRegions sEnd) 1 = 0 ∧
      deltaTime tClean = 3 * n + 5 ∧
      (∀ tBar, LegalPlan (H0 0 (4 * n)) (barrieredPipeVariant n 2 (by decide)) tBar →
        8 * n ≤ deltaTime tBar ∧ deltaTime tClean < deltaTime tBar) := by
  intro P
  rcases counterexample_barrier_loses_pipelining n 2 hn (by decide) with
    ⟨opsClean, tClean, sEnd, hmono, hexMacro, hlegClean, hclEnd, hsp0, hdt, hbeat⟩
  have hm : max 3 2 = 3 := by decide
  rw [hm] at hdt
  have hdt3 : deltaTime tClean = 3 * n + 5 := by omega
  refine ⟨opsClean, tClean, sEnd, hmono, hexMacro, hlegClean, hclEnd, hsp0, hdt3, ?_⟩
  intro tBar hlegBar
  have hlb := barrieredPipeVariant_lower_bound n 2 (by omega) (by decide) tBar hlegBar
  exact ⟨by omega, hbeat tBar hlegBar⟩

end BoundaryWitnesses

end RecursiveFuser



