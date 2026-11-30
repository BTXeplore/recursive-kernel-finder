/-
  RecursiveFuser/SoundPruning.lean

  Phase-1 formalization of:
  1. Universal lower-bound certificates proved directly from `ExecModel` traces via
     potential-function induction (ZERO axioms, requiring `ValidVariant v`):
     - `remWorkSubset_bound` & `work_bound`           (Σ dur ≤ cap u * T, plus valid `remWorkLB`)
     - `remChain_bound`      & `chain_bound`          (Σ dur along dependency chain ≤ T)
     - `remHeadBodyTail_bound` & `head_body_tail_bound` (with mandatory S ≠ []; plus S = [] counterexample)
  2. Astra's 4-action tightness benchmark (`four_action_tight`):
     - `work_bound = 2`, `chain_bound = 3` (safe, not tight)
     - `head_body_tail_bound = 1 + 2 + 1 = 4` meeting feasible trace `makespan = 4` (LB = UB = 4)
  3. Complete finite child enumeration (`enumNextCmds_complete`), lexicographic termination
     measure `μ(s) = (U0 - s.clock, unstartedCount v s, s.liveCopies.length)` (Astra §2),
     and executable sound & complete Branch-and-Bound (`searchVariant`, `searchAllVariants`,
     `searchAllVariants_origin`, `searchAllVariants_optimal`, `searchAllVariants_optimal_in_family`),
     plus kernel-checked execution on `fourActVar`.
  4. Astra's 2×2 matrix `(10, 12, 13, 6)` counterexample (`counterexample_coord_descent_2x2`).
  5. All-schedule boundary dominance theorems (`pipeline_dma_work`, `local_mat_work`,
     `slow_dma_no_reversal`, `fast_dma_crossover`) combining `pipelinedTrace_legal` with
     universal work/chain lower bounds across all legal schedules.
-/

import RecursiveFuser.ExecModel
import RecursiveFuser.CutSummary

namespace RecursiveFuser

/-! ### 1. Potential-function universal lower bounds (proved directly from `exec`) -/

/-- Remaining duration of action `a` in state `s`:
    `0` if already in `done`, `inf.rem` if in-flight, or `dur a` if unstarted. -/
def actRem {h : Hardware} (v : Variant h) (s : State) (a : Nat) : Nat :=
  if s.done.contains a then 0
  else match s.inFlight.find? (fun inf => inf.act == a) with
       | some inf => inf.rem
       | none => if ha : a < v.numActs then (v.acts ⟨a, ha⟩).dur else 0

/-- Total remaining duration across a list `S` of action IDs. -/
def remWorkSubset {h : Hardware} (v : Variant h) (s : State) (S : List Nat) : Nat :=
  (S.map (actRem v s)).sum

/-- Total static duration of a list `S` of action IDs. -/
def totalDur {h : Hardware} (v : Variant h) (S : List Nat) : Nat :=
  (S.map (fun a => if ha : a < v.numActs then (v.acts ⟨a, ha⟩).dur else 0)).sum

private theorem find?_eq_some_of_mem_nodup (l : List InFlight) (hnd : (l.map (·.act)).Nodup)
    {inf : InFlight} (hmem : inf ∈ l) :
    l.find? (fun x => x.act == inf.act) = some inf := by
  induction l with
  | nil => cases hmem
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.mem_cons] at hmem
    simp only [List.find?_cons]
    rcases hmem with rfl | hmem
    · simp
    · have hne : (x.act == inf.act) = false := by
        apply beq_false_of_ne
        intro heq
        exact hnd.1 (List.mem_map.mpr ⟨inf, hmem, heq.symm⟩)
      simp [hne, ih hnd.2 hmem]

private theorem find?_eq_none_of_forall (l : List InFlight) (a : Nat)
    (hnone : ∀ inf ∈ l, inf.act ≠ a) :
    l.find? (fun x => x.act == a) = none := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    have hne : (x.act == a) = false := beq_false_of_ne (hnone x List.mem_cons_self)
    simp [hne, ih (fun y hy => hnone y (List.mem_cons_of_mem _ hy))]

private theorem actRem_init {h : Hardware} (v : Variant h) (a : Nat) :
    actRem v (initState v) a = if ha : a < v.numActs then (v.acts ⟨a, ha⟩).dur else 0 := by
  simp [actRem, initState]

theorem remWorkSubset_init {h : Hardware} (v : Variant h) (S : List Nat) :
    remWorkSubset v (initState v) S = totalDur v S := rfl

private theorem actRem_goal {h : Hardware} (v : Variant h) (s : State) (a : Nat)
    (hgoal : IsGoal v s) (ha : a < v.numActs) :
    actRem v s a = 0 := by
  simp only [IsGoal, isGoalBool, Bool.and_eq_true, List.all_eq_true] at hgoal
  have hd : s.done.contains a = true := hgoal.1.1 a (List.mem_range.mpr ha)
  simp only [actRem, hd, ↓reduceIte]

theorem remWorkSubset_goal {h : Hardware} (v : Variant h) (s : State) (S : List Nat)
    (hgoal : IsGoal v s) (hS : ∀ a ∈ S, a < v.numActs) :
    remWorkSubset v s S = 0 := by
  induction S with
  | nil => rfl
  | cons a as ih =>
    simp only [remWorkSubset, List.map_cons, List.sum_cons]
    rw [actRem_goal v s a hgoal (hS a List.mem_cons_self)]
    simpa [remWorkSubset] using ih (fun x hx => hS x (List.mem_cons_of_mem _ hx))

/-- Master single-step identity for `actRem`:
    - `launch` and `free` leave `actRem` completely invariant;
    - `tick1` reduces `actRem` by exactly `1` if `a` is active in `s.inFlight`, and `0` otherwise. -/
theorem actRem_step {h : Hardware} {v : Variant h} {s s' : State} {c : Cmd}
    (hwf : WFState v s) (hstep : step h v s c = some s') (a : Nat) :
    actRem v s a = actRem v s' a +
      (if c == .tick1 && s.inFlight.any (fun inf => inf.act == a) then 1 else 0) := by
  cases c with
  | launch actIdx inB outR scrR =>
    simp only [step] at hstep
    split at hstep
    · rename_i ha
      split at hstep
      · rename_i hcond
        cases hstep
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq,
          List.contains_eq_mem] at hcond
        rcases hcond with ⟨⟨⟨⟨⟨⟨⟨hnotDone, hnotInf⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
        have hnotDone' : actIdx ∉ s.done := decide_eq_false_iff_not.mp hnotDone
        simp only [show (Cmd.launch actIdx inB outR scrR == Cmd.tick1) = false from rfl,
          Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        by_cases heq : actIdx = a
        · subst heq
          have hnf : s.inFlight.find? (fun inf => inf.act == actIdx) = none :=
            find?_eq_none_of_forall s.inFlight actIdx hnotInf
          simp [actRem, hnotDone', hnf, ha]
        · have hne : (actIdx == a) = false := beq_false_of_ne heq
          simp [actRem, hne]
      · cases hstep
    · cases hstep
  | free cid =>
    simp only [step] at hstep
    split at hstep
    · cases hstep
      simp [actRem]
    · cases hstep
  | tick1 =>
    simp only [step] at hstep
    cases hstep
    simp only [beq_self_eq_true, Bool.true_and]
    by_cases hdone : s.done.contains a = true
    · have hmem_done : a ∈ s.done := List.contains_iff_mem.mp hdone
      have hnot_inf : s.inFlight.any (fun inf => inf.act == a) = false := by
        simp only [List.any_eq_false, beq_iff_eq]
        intro inf hinf heq
        exact hwf.done_disjoint_inFlight inf hinf (heq ▸ hmem_done)
      have hdone' : ((List.map (fun (x : InFlight) => x.act)
          (List.filter (fun (inf : InFlight) => inf.rem == 0)
            (List.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 }) s.inFlight)) ++ s.done).contains a) = true := by
        simp [List.contains_eq_mem, hmem_done]
      simp only [actRem, hdone, hdone', hnot_inf, ↓reduceIte, Bool.false_eq_true, Nat.add_zero]
    · simp only [Bool.not_eq_true] at hdone
      have hnot_done : a ∉ s.done := fun hm => by
        have ht : s.done.contains a = true := List.contains_iff_mem.mpr hm
        rw [ht] at hdone; cases hdone
      cases hfind : s.inFlight.find? (fun inf => inf.act == a) with
      | none =>
        have hforall : ∀ inf ∈ s.inFlight, inf.act ≠ a := by
          intro inf hinf heq
          have hsome := find?_eq_some_of_mem_nodup s.inFlight hwf.inFlight_nodup hinf
          rw [heq] at hsome
          rw [hsome] at hfind
          cases hfind
        have hnot_any : s.inFlight.any (fun inf => inf.act == a) = false := by
          simp only [List.any_eq_false, beq_iff_eq]
          exact hforall
        have hnot_done' : ((List.map (fun (x : InFlight) => x.act)
            (List.filter (fun (inf : InFlight) => inf.rem == 0)
              (List.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 }) s.inFlight)) ++ s.done).contains a) = false := by
          simp only [List.contains_eq_mem, decide_eq_false_iff_not, List.mem_append, List.mem_map,
            List.mem_filter, not_or]
          refine ⟨?_, hnot_done⟩
          rintro ⟨_, ⟨⟨orig, horig, rfl⟩, _⟩, heq⟩
          exact hforall orig horig heq
        have hnot_inf' : ((s.inFlight.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 })).filter
            (fun (inf : InFlight) => inf.rem != 0)).find? (fun inf => inf.act == a) = none := by
          apply find?_eq_none_of_forall
          intro inf hinf
          rcases List.mem_filter.mp hinf with ⟨hmap, _⟩
          rcases List.mem_map.mp hmap with ⟨orig, horig, rfl⟩
          exact hforall orig horig
        simp only [actRem, hdone, hfind, hnot_any, hnot_done', hnot_inf',
          Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      | some inf =>
        have hmem_inf : inf ∈ s.inFlight := List.mem_of_find?_eq_some hfind
        have hact_eq : inf.act = a := by
          have hb : (fun x : InFlight => x.act == a) inf = true :=
            List.find?_some (p := fun x : InFlight => x.act == a) hfind
          exact eq_of_beq hb
        have hpos : 0 < inf.rem := hwf.inFlight_pos inf hmem_inf
        have hany : s.inFlight.any (fun x => x.act == a) = true :=
          List.any_eq_true.mpr ⟨inf, hmem_inf, by simp [hact_eq]⟩
        simp only [hany, ↓reduceIte]
        by_cases hrem1 : inf.rem = 1
        · have hdone' : ((List.map (fun (x : InFlight) => x.act)
              (List.filter (fun (inf : InFlight) => inf.rem == 0)
                (List.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 }) s.inFlight)) ++ s.done).contains a) = true := by
            simp only [List.contains_eq_mem, decide_eq_true_eq, List.mem_append, List.mem_map, List.mem_filter]
            left
            exact ⟨{ inf with rem := inf.rem - 1 }, ⟨⟨inf, hmem_inf, rfl⟩, by simp [hrem1]⟩, hact_eq⟩
          simp only [actRem, hdone, hfind, hdone', hrem1, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        · have hgt1 : 1 < inf.rem := by omega
          have hnot_done' : ((List.map (fun (x : InFlight) => x.act)
              (List.filter (fun (inf : InFlight) => inf.rem == 0)
                (List.map (fun (inf : InFlight) => { inf with rem := inf.rem - 1 }) s.inFlight)) ++ s.done).contains a) = false := by
            simp only [List.contains_eq_mem, decide_eq_false_iff_not, List.mem_append, List.mem_map,
              List.mem_filter, not_or]
            refine ⟨?_, hnot_done⟩
            rintro ⟨_, ⟨⟨orig, horig, rfl⟩, hrem0⟩, heq⟩
            have huniq : ∀ (l : List InFlight), (l.map (·.act)).Nodup →
                ∀ {x y : InFlight}, x ∈ l → y ∈ l → x.act = y.act → x = y := by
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
            have hsame : orig = inf :=
              huniq s.inFlight hwf.inFlight_nodup horig hmem_inf (heq.trans hact_eq.symm)
            subst hsame
            simp only [beq_iff_eq] at hrem0
            omega
          have hnd' : (((s.inFlight.map (fun x => { x with rem := x.rem - 1 })).filter
              (fun x => x.rem != 0)).map (·.act)).Nodup := by
            have hmap_eq :
                ((s.inFlight.map (fun x => { x with rem := x.rem - 1 })).filter
                  (fun x => x.rem != 0)).map (·.act) =
                (s.inFlight.filter (fun x => x.rem - 1 != 0)).map (·.act) := by
              induction s.inFlight with
              | nil => simp
              | cons x xs ih =>
                simp only [List.map_cons, List.filter_cons]
                cases (x.rem - 1 != 0) <;> simp [ih]
            rw [hmap_eq]
            exact nodup_map_filter_act s.inFlight _ hwf.inFlight_nodup
          have hmem' : { inf with rem := inf.rem - 1 } ∈
              (s.inFlight.map (fun x => { x with rem := x.rem - 1 })).filter (fun x => x.rem != 0) :=
            List.mem_filter.mpr ⟨List.mem_map.mpr ⟨inf, hmem_inf, rfl⟩, by simp; omega⟩
          have hfind' := find?_eq_some_of_mem_nodup _ hnd' hmem'
          have hfind'' : ((s.inFlight.map (fun x => { x with rem := x.rem - 1 })).filter
              (fun x => x.rem != 0)).find? (fun x => x.act == a) = some { inf with rem := inf.rem - 1 } := by
            simpa [hact_eq] using hfind'
          simp only [actRem, hdone, Bool.false_eq_true, ↓reduceIte, hfind, hnot_done', hfind'']
          omega

/-- Helper: summing `actRem` over any subset `S` obeys `remWorkSubset s S = remWorkSubset s' S + activeInS`. -/
theorem remWorkSubset_step {h : Hardware} {v : Variant h} {s s' : State} {c : Cmd}
    (hwf : WFState v s) (hstep : step h v s c = some s') (S : List Nat) :
    remWorkSubset v s S = remWorkSubset v s' S +
      if c == .tick1 then (S.filter (fun a => s.inFlight.any (fun inf => inf.act == a))).length else 0 := by
  induction S with
  | nil => simp [remWorkSubset]
  | cons a as ih =>
    have ha := actRem_step hwf hstep a
    simp only [remWorkSubset, List.map_cons, List.sum_cons, List.filter_cons] at ih ⊢
    cases hc : (c == .tick1)
    · simp only [hc, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at ha ih ⊢
      omega
    · simp only [hc, Bool.true_and, ↓reduceIte] at ha ih ⊢
      cases hany : s.inFlight.any (fun inf => inf.act == a) <;> simp [hany] at ha ⊢ <;> omega

private theorem nodup_subset_count_le (S : List Nat) (l : List InFlight)
    (hnd : S.Nodup) (hsub : ∀ a ∈ S, ∃ inf ∈ l, inf.act = a) :
    S.length ≤ l.length := by
  induction S generalizing l with
  | nil => simp
  | cons a as ih =>
    simp only [List.nodup_cons] at hnd
    rcases hsub a List.mem_cons_self with ⟨inf, hinf, hact⟩
    rcases List.append_of_mem hinf with ⟨pre, suf, rfl⟩
    have hsub' : ∀ x ∈ as, ∃ y ∈ pre ++ suf, y.act = x := by
      intro x hx
      rcases hsub x (List.mem_cons_of_mem _ hx) with ⟨y, hy, hyact⟩
      simp only [List.mem_append, List.mem_cons] at hy
      rcases hy with hp | rfl | hs
      · exact ⟨y, List.mem_append_left _ hp, hyact⟩
      · have hxa : x = a := by omega
        exact absurd (hxa ▸ hx) hnd.1
      · exact ⟨y, List.mem_append_right _ hs, hyact⟩
    have hih := ih (pre ++ suf) hnd.2 hsub'
    simp only [List.length_cons, List.length_append] at hih ⊢
    omega

/-- Active count in a nodup subset `S` of actions on engine `u` is bounded by `h.cap u`. -/
theorem active_subset_le_cap {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    (u : Engine) (S : List Nat) (hnd : S.Nodup)
    (hS : ∀ a ∈ S, ∃ ha : a < v.numActs, (v.acts ⟨a, ha⟩).eng = u) :
    (S.filter (fun a => s.inFlight.any (fun inf => inf.act == a))).length ≤ h.cap u := by
  have hle_eng :
      (S.filter (fun a => s.inFlight.any (fun inf => inf.act == a))).length ≤
      inFlightOnEngine v s u := by
    simp only [inFlightOnEngine]
    apply nodup_subset_count_le _ _ (hnd.filter _)
    intro a ha
    have ⟨haS, hany⟩ := List.mem_filter.mp ha
    rcases List.any_eq_true.mp hany with ⟨inf, hinf, heq⟩
    have hact : inf.act = a := eq_of_beq heq
    rcases hS a haS with ⟨halt, heng⟩
    refine ⟨inf, List.mem_filter.mpr ⟨hinf, ?_⟩, hact⟩
    have hlt' : inf.act < v.numActs := hact ▸ halt
    simp only [hlt', dite_true, beq_iff_eq]
    have hfin : (⟨inf.act, hlt'⟩ : Fin v.numActs) = ⟨a, halt⟩ := Fin.ext hact
    rw [hfin]
    exact heng
  exact Nat.le_trans hle_eng (hwf.engine_cap u)

/-- Remaining-work universal lower bound across any completing suffix `suf` from `WFState v s`. -/
theorem remWorkSubset_bound {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    (u : Engine) (S : List Nat) (hnd : S.Nodup)
    (hS : ∀ a ∈ S, ∃ ha : a < v.numActs, (v.acts ⟨a, ha⟩).eng = u)
    (suf : List Cmd) (hcomp : CompletesFrom h v s suf) :
    remWorkSubset v s S ≤ h.cap u * deltaTime suf := by
  rcases hcomp with ⟨s', hex, hgoal⟩
  have hwalk : ∀ (cmds : List Cmd) (st st' : State), WFState v st → exec h v st cmds = some st' →
      remWorkSubset v st S ≤ remWorkSubset v st' S + h.cap u * deltaTime cmds := by
    intro cmds
    induction cmds with
    | nil =>
      intro st st' _ hx
      simp [exec] at hx; subst hx; simp [deltaTime]
    | cons c cs ih =>
      intro st st' wf hx
      simp only [exec] at hx
      cases hst : step h v st c with
      | none => simp [hst] at hx
      | some st1 =>
        simp only [hst] at hx
        have hstep_rw := remWorkSubset_step wf hst S
        have hih := ih st1 st' (step_wf wf hst) hx
        cases c with
        | launch _ _ _ _ =>
          simp only [show (Cmd.launch _ _ _ _ == Cmd.tick1) = false from rfl,
            Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hstep_rw
          simp only [deltaTime]
          omega
        | free _ =>
          simp only [show (Cmd.free _ == Cmd.tick1) = false from rfl,
            Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hstep_rw
          simp only [deltaTime]
          omega
        | tick1 =>
          simp only [beq_self_eq_true, ↓reduceIte] at hstep_rw
          have hcap := active_subset_le_cap wf u S hnd hS
          simp only [deltaTime, Nat.mul_add, Nat.mul_one]
          omega
  have h1 := hwalk suf s s' hwf hex
  have h0 : remWorkSubset v s' S = 0 :=
    remWorkSubset_goal v s' S hgoal (fun a ha => (hS a ha).1)
  omega

/-- Certificate 1 (`work_bound`): for any admitted variant (`ValidVariant v`), engine `u`,
    and nodup action subset `S` on `u`, `totalDur v S ≤ h.cap u * deltaTime cmds` for EVERY
    legal completing plan `cmds`. -/
theorem work_bound {h : Hardware} {v : Variant h} (hv : ValidVariant v)
    (u : Engine) (S : List Nat) (hnd : S.Nodup)
    (hS : ∀ a ∈ S, ∃ ha : a < v.numActs, (v.acts ⟨a, ha⟩).eng = u)
    (cmds : List Cmd) (hleg : LegalPlan h v cmds) :
    totalDur v S ≤ h.cap u * deltaTime cmds := by
  rw [← remWorkSubset_init v S]
  exact remWorkSubset_bound (wf_initState hv) u S hnd hS cmds hleg

/-- Valid remaining-cost lower bound contract (Astra §2):
    `remLB s ≤ deltaTime suf` for every completing suffix `suf` from reachable `s`. -/
def ValidRemLB (h : Hardware) (v : Variant h) (remLB : State → Nat) : Prop :=
  ∀ s suf, WFState v s → CompletesFrom h v s suf → remLB s ≤ deltaTime suf

/-- Executable remaining-work lower bound on state `s` (never double-counts completed actions!). -/
def engineActs {h : Hardware} (v : Variant h) (e : Engine) : List Nat :=
  (List.range v.numActs).filter (fun a =>
    if ha : a < v.numActs then (v.acts ⟨a, ha⟩).eng == e else false)

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

def remWorkOnEngine {h : Hardware} (v : Variant h) (s : State) (e : Engine) : Nat :=
  remWorkSubset v s (engineActs v e)

def remWorkLB (h : Hardware) (v : Variant h) (s : State) : Nat :=
  max (ceilDiv (remWorkOnEngine v s .mat) (h.cap .mat))
    (max (ceilDiv (remWorkOnEngine v s .vec) (h.cap .vec))
         (ceilDiv (remWorkOnEngine v s .dma) (h.cap .dma)))

private theorem ceilDiv_le_of_le_mul {a b k : Nat} (hb : 0 < b) (h : a ≤ b * k) :
    ceilDiv a b ≤ k := by
  simp only [ceilDiv]
  have hlt : a + b - 1 < b * (k + 1) := by
    rw [Nat.mul_add, Nat.mul_one]
    omega
  exact Nat.le_of_lt_succ (Nat.div_lt_of_lt_mul hlt)

theorem remWorkLB_valid (h : Hardware) (v : Variant h) :
    ValidRemLB h v (remWorkLB h v) := by
  intro s suf hwf hcomp
  have hbound : ∀ e : Engine, ceilDiv (remWorkOnEngine v s e) (h.cap e) ≤ deltaTime suf := by
    intro e
    apply ceilDiv_le_of_le_mul (h.cap_pos e)
    apply remWorkSubset_bound hwf e (engineActs v e) (List.nodup_range.filter _) _ suf hcomp
    intro a ha
    have ⟨hr, hf⟩ := List.mem_filter.mp ha
    have hlt : a < v.numActs := List.mem_range.mp hr
    simp only [hlt, dite_true, beq_iff_eq] at hf
    exact ⟨hlt, hf⟩
  simp only [remWorkLB]
  have h1 := hbound .mat
  have h2 := hbound .vec
  have h3 := hbound .dma
  omega

/-! ### 2. Dependency chain bound and Head-Body-Tail bound (with mandatory S ≠ []) -/

/-- A control-dependency chain in variant `v`: adjacent elements satisfy `a ∈ (v.acts b).ctrlPreds`. -/
inductive IsChain {h : Hardware} (v : Variant h) : List Nat → Prop where
  | nil : IsChain v []
  | single (a : Nat) (ha : a < v.numActs) : IsChain v [a]
  | cons (a b : Nat) (rest : List Nat)
      (ha : a < v.numActs) (hb : b < v.numActs)
      (hpred : a ∈ (v.acts ⟨b, hb⟩).ctrlPreds)
      (htail : IsChain v (b :: rest)) :
      IsChain v (a :: b :: rest)

theorem isChain_valid {h : Hardware} {v : Variant h} {C : List Nat} (hc : IsChain v C) :
    ∀ a ∈ C, a < v.numActs := by
  induction hc with
  | nil => intro _ hm; cases hm
  | single a ha =>
    intro x hx; simp at hx; subst hx; exact ha
  | cons a b rest ha _ _ _ ih =>
    intro x hx
    simp only [List.mem_cons] at hx
    rcases hx with rfl | hxb
    · exact ha
    · exact ih x (List.mem_cons.mpr hxb)

/-- If any element of a chain `C` is in `done` or `inFlight`, every strictly earlier element is in `done`. -/
private theorem chain_earlier_done {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    {C : List Nat} (hc : IsChain v C) :
    ∀ x rest, C = x :: rest →
      (∃ y ∈ rest, y ∈ s.done ∨ ∃ inf ∈ s.inFlight, inf.act = y) →
      x ∈ s.done := by
  induction hc with
  | nil => intro _ _ heq; cases heq
  | single a _ =>
    intro x rest heq ⟨y, hy, _⟩
    injection heq with _ hr
    subst hr; cases hy
  | cons a b rest ha hb hpred htail ih =>
    intro x r heq ⟨y, hy, hyact⟩
    injection heq with hx hr
    subst hx; subst hr
    simp only [List.mem_cons] at hy
    rcases hy with hyb | hmem_rest
    · subst hyb
      rcases hyact with hbdone | ⟨inf, hinf, hact⟩
      · exact hwf.preds_done y hbdone hb a hpred
      · have hlt : inf.act < v.numActs := hact ▸ hb
        have hpred' : a ∈ (v.acts ⟨inf.act, hlt⟩).ctrlPreds := by
          have hfin : (⟨inf.act, hlt⟩ : Fin v.numActs) = ⟨y, hb⟩ := Fin.ext hact
          rw [hfin]; exact hpred
        exact hwf.preds_started inf hinf hlt a hpred'
    · have hbdone : b ∈ s.done := ih b rest rfl ⟨y, hmem_rest, hyact⟩
      exact hwf.preds_done b hbdone hb a hpred

/-- In any reachable state, at most ONE action of a chain `C` can be simultaneously active in `s.inFlight`. -/
theorem active_chain_le_one {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    {C : List Nat} (hc : IsChain v C) :
    (C.filter (fun a => s.inFlight.any (fun inf => inf.act == a))).length ≤ 1 := by
  induction hc with
  | nil => simp
  | single a _ =>
    simp only [List.filter_cons, List.filter_nil]
    cases s.inFlight.any (fun inf => inf.act == a) <;> simp
  | cons a b rest ha hb hpred htail ih =>
    rw [List.filter_cons]
    cases ha_act : s.inFlight.any (fun inf => inf.act == a) with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ih
    | true =>
      have hrest_empty : ((b :: rest).filter (fun x => s.inFlight.any (fun inf => inf.act == x))) = [] := by
        rw [List.filter_eq_nil_iff]
        intro y hy
        simp only [Bool.not_eq_true, List.any_eq_false, beq_iff_eq]
        intro infy hinfy heqy
        have hadone : a ∈ s.done :=
          chain_earlier_done hwf (IsChain.cons a b rest ha hb hpred htail) a (b :: rest) rfl
            ⟨y, hy, Or.inr ⟨infy, hinfy, heqy⟩⟩
        rcases List.any_eq_true.mp ha_act with ⟨infa, hinfa, heqa⟩
        exact hwf.done_disjoint_inFlight infa hinfa (eq_of_beq heqa ▸ hadone)
      simp [hrest_empty]

theorem remChain_bound {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    {C : List Nat} (hc : IsChain v C) (suf : List Cmd) (hcomp : CompletesFrom h v s suf) :
    remWorkSubset v s C ≤ deltaTime suf := by
  rcases hcomp with ⟨s', hex, hgoal⟩
  have hwalk : ∀ (cmds : List Cmd) (st st' : State), WFState v st → exec h v st cmds = some st' →
      remWorkSubset v st C ≤ remWorkSubset v st' C + deltaTime cmds := by
    intro cmds
    induction cmds with
    | nil =>
      intro st st' _ hx; simp [exec] at hx; subst hx; simp [deltaTime]
    | cons c cs ih =>
      intro st st' wf hx
      simp only [exec] at hx
      cases hst : step h v st c with
      | none => simp [hst] at hx
      | some st1 =>
        simp only [hst] at hx
        have hstep_rw := remWorkSubset_step wf hst C
        have hih := ih st1 st' (step_wf wf hst) hx
        cases c with
        | launch _ _ _ _ =>
          simp only [show (Cmd.launch _ _ _ _ == Cmd.tick1) = false from rfl,
            Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hstep_rw
          simp only [deltaTime]; omega
        | free _ =>
          simp only [show (Cmd.free _ == Cmd.tick1) = false from rfl,
            Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hstep_rw
          simp only [deltaTime]; omega
        | tick1 =>
          simp only [beq_self_eq_true, ↓reduceIte] at hstep_rw
          have h1 := active_chain_le_one wf hc
          simp only [deltaTime]; omega
  have h1 := hwalk suf s s' hwf hex
  have h0 : remWorkSubset v s' C = 0 := remWorkSubset_goal v s' C hgoal (isChain_valid hc)
  omega

/-- Certificate 2 (`chain_bound`): for any admitted variant and control-dependency chain `C`,
    `totalDur v C ≤ deltaTime cmds` for EVERY legal completing plan `cmds`. -/
theorem chain_bound {h : Hardware} {v : Variant h} (hv : ValidVariant v) {C : List Nat}
    (hc : IsChain v C) (cmds : List Cmd) (hleg : LegalPlan h v cmds) :
    totalDur v C ≤ deltaTime cmds := by
  rw [← remWorkSubset_init v C]
  exact remChain_bound (wf_initState hv) hc cmds hleg

private theorem chain_last_done_of_mem {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    {C : List Nat} (hc : IsChain v C) (last : Nat) (hlast : C.getLast? = some last)
    (hlast_done : last ∈ s.done) :
    ∀ a ∈ C, a ∈ s.done := by
  induction hc with
  | nil => intro _ hm; cases hm
  | single a _ =>
    simp at hlast; subst hlast
    intro x hx; simp at hx; subst hx; exact hlast_done
  | cons a b rest ha hb hpred htail ih =>
    have hlast' : (b :: rest).getLast? = some last := by
      simpa using hlast
    have hrest := ih hlast'
    intro x hx
    simp only [List.mem_cons] at hx
    rcases hx with hxa | hxb
    · subst hxa
      exact hwf.preds_done b (hrest b List.mem_cons_self) hb x hpred
    · exact hrest x (List.mem_cons.mpr hxb)

private theorem chain_no_active_if_first_blocked {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    {L : List Nat} (hc : IsChain v L) (first : Nat) (hfirst : L.head? = some first)
    (hnot_done : first ∉ s.done) (hnot_inf : ∀ inf ∈ s.inFlight, inf.act ≠ first) :
    (L.filter (fun a => s.inFlight.any (fun inf => inf.act == a))).length = 0 := by
  rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
  intro y hy
  simp only [Bool.not_eq_true, List.any_eq_false, beq_iff_eq]
  intro infy hinfy heqy
  cases L with
  | nil => cases hy
  | cons hd tl =>
    simp at hfirst; subst hfirst
    simp only [List.mem_cons] at hy
    rcases hy with rfl | hytl
    · exact hnot_inf infy hinfy heqy
    · have hd_done := chain_earlier_done hwf hc hd tl rfl ⟨y, hytl, Or.inr ⟨infy, hinfy, heqy⟩⟩
      exact hnot_done hd_done

/-- Certificate 3 (`remHeadBodyTail_bound` and `head_body_tail_bound`) with mandatory `S ≠ []` (Astra §3.2):
    For a non-empty nodup subset `S` on engine `u`, a head chain `H` whose last element precedes every `b ∈ S`,
    and a tail chain `L` whose first element depends on every `b ∈ S`:
    `cap u * remWork(H) + remWork(S) + cap u * remWork(L) ≤ cap u * deltaTime suf`. -/
theorem remHeadBodyTail_bound {h : Hardware} {v : Variant h} {s : State} (hwf : WFState v s)
    (u : Engine) (H S L : List Nat)
    (hH : IsChain v H)
    (hS_ne : S ≠ [])
    (hS_nd : S.Nodup)
    (hS_eng : ∀ a ∈ S, ∃ ha : a < v.numActs, (v.acts ⟨a, ha⟩).eng = u)
    (hL : IsChain v L)
    (hHS : ∀ hLast, H.getLast? = some hLast → ∀ b ∈ S, ∀ hb : b < v.numActs, hLast ∈ (v.acts ⟨b, hb⟩).ctrlPreds)
    (hSL : ∀ lFirst, L.head? = some lFirst → ∀ hl : lFirst < v.numActs, ∀ b ∈ S, b ∈ (v.acts ⟨lFirst, hl⟩).ctrlPreds)
    (suf : List Cmd) (hcomp : CompletesFrom h v s suf) :
    h.cap u * remWorkSubset v s H + remWorkSubset v s S + h.cap u * remWorkSubset v s L ≤
      h.cap u * deltaTime suf := by
  rcases hcomp with ⟨s', hex, hgoal⟩
  let pot (st : State) : Nat :=
    h.cap u * remWorkSubset v st H + remWorkSubset v st S + h.cap u * remWorkSubset v st L
  have hstep_pot : ∀ st st' c, WFState v st → step h v st c = some st' →
      pot st ≤ pot st' + (if c == .tick1 then h.cap u else 0) := by
    intro st st' c wf hst
    have rH := remWorkSubset_step wf hst H
    have rS := remWorkSubset_step wf hst S
    have rL := remWorkSubset_step wf hst L
    cases c with
    | launch _ _ _ _ =>
      simp only [show (Cmd.launch _ _ _ _ == Cmd.tick1) = false from rfl,
        Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at rH rS rL ⊢
      simp only [pot, rH, rS, rL]; exact Nat.le_refl _
    | free _ =>
      simp only [show (Cmd.free _ == Cmd.tick1) = false from rfl,
        Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at rH rS rL ⊢
      simp only [pot, rH, rS, rL]; exact Nat.le_refl _
    | tick1 =>
      simp only [beq_self_eq_true, ↓reduceIte] at rH rS rL ⊢
      let aH := (H.filter (fun a => st.inFlight.any (fun inf => inf.act == a))).length
      let aS := (S.filter (fun a => st.inFlight.any (fun inf => inf.act == a))).length
      let aL := (L.filter (fun a => st.inFlight.any (fun inf => inf.act == a))).length
      have hdrop : h.cap u * aH + aS + h.cap u * aL ≤ h.cap u := by
        by_cases hallH : ∀ a ∈ H, a ∈ st.done
        · have haH0 : aH = 0 := by
            simp only [aH, List.length_eq_zero_iff, List.filter_eq_nil_iff]
            intro a ha
            simp only [Bool.not_eq_true, List.any_eq_false, beq_iff_eq]
            intro inf hinf heq
            exact wf.done_disjoint_inFlight inf hinf (heq ▸ hallH a ha)
          by_cases hallS : ∀ b ∈ S, b ∈ st.done
          · have haS0 : aS = 0 := by
              simp only [aS, List.length_eq_zero_iff, List.filter_eq_nil_iff]
              intro b hb
              simp only [Bool.not_eq_true, List.any_eq_false, beq_iff_eq]
              intro inf hinf heq
              exact wf.done_disjoint_inFlight inf hinf (heq ▸ hallS b hb)
            have haL1 : aL ≤ 1 := active_chain_le_one wf hL
            rw [haH0, haS0]
            have : h.cap u * aL ≤ h.cap u * 1 := Nat.mul_le_mul_left (h.cap u) haL1
            omega
          · have hexS : ∃ b0 ∈ S, b0 ∉ st.done :=
              Classical.byContradiction fun hno => hallS fun b hb =>
                Classical.byContradiction fun hnd => hno ⟨b, hb, hnd⟩
            rcases hexS with ⟨b0, hb0, hb0_nd⟩
            have haL0 : aL = 0 := by
              cases hLh : L.head? with
              | none =>
                cases L with
                | nil => rfl
                | cons _ _ => simp at hLh
              | some lFirst =>
                have hlFirst_lt : lFirst < v.numActs := by
                  cases L with
                  | nil => simp at hLh
                  | cons hd tl =>
                    simp only [List.head?_cons, Option.some.injEq] at hLh
                    rw [← hLh]
                    exact isChain_valid hL hd List.mem_cons_self
                have hpred_b0 := hSL lFirst hLh hlFirst_lt b0 hb0
                apply chain_no_active_if_first_blocked wf hL lFirst hLh
                · intro hld; exact hb0_nd (wf.preds_done lFirst hld hlFirst_lt b0 hpred_b0)
                · intro inf hinf heq
                  have hlt' : inf.act < v.numActs := heq ▸ hlFirst_lt
                  have hpr' : b0 ∈ (v.acts ⟨inf.act, hlt'⟩).ctrlPreds := by
                    have hfin : (⟨inf.act, hlt'⟩ : Fin v.numActs) = ⟨lFirst, hlFirst_lt⟩ := Fin.ext heq
                    rw [hfin]; exact hpred_b0
                  exact hb0_nd (wf.preds_started inf hinf hlt' b0 hpr')
            have haScap : aS ≤ h.cap u := active_subset_le_cap wf u S hS_nd hS_eng
            rw [haH0, haL0]
            omega
        · have hHne : H ≠ [] := by
            intro hnil; subst hnil; exact hallH (fun _ hm => by cases hm)
          cases hHlast : H.getLast? with
          | none =>
            exfalso
            exact hHne (List.getLast?_eq_none_iff.mp hHlast)
          | some hLast =>
            have hhLast_nd : hLast ∉ st.done := fun hdone =>
              hallH (chain_last_done_of_mem wf hH hLast hHlast hdone)
            have hS_none_done : ∀ b ∈ S, b ∉ st.done := by
              intro b hb hbd
              have hblt := (hS_eng b hb).1
              exact hhLast_nd (wf.preds_done b hbd hblt hLast (hHS hLast hHlast b hb hblt))
            have haS0 : aS = 0 := by
              simp only [aS, List.length_eq_zero_iff, List.filter_eq_nil_iff]
              intro b hb
              simp only [Bool.not_eq_true, List.any_eq_false, beq_iff_eq]
              intro inf hinf heq
              have hblt := (hS_eng b hb).1
              have hlt' : inf.act < v.numActs := heq ▸ hblt
              have hpr' : hLast ∈ (v.acts ⟨inf.act, hlt'⟩).ctrlPreds := by
                have hfin : (⟨inf.act, hlt'⟩ : Fin v.numActs) = ⟨b, hblt⟩ := Fin.ext heq
                rw [hfin]; exact hHS hLast hHlast b hb hblt
              exact hhLast_nd (wf.preds_started inf hinf hlt' hLast hpr')
            have ⟨b0, hb0⟩ : ∃ b0, b0 ∈ S := by
              cases S with
              | nil => exact absurd rfl hS_ne
              | cons b bs => exact ⟨b, List.mem_cons_self⟩
            have hb0_nd : b0 ∉ st.done := hS_none_done b0 hb0
            have haL0 : aL = 0 := by
              cases hLh : L.head? with
              | none =>
                cases L with
                | nil => rfl
                | cons _ _ => simp at hLh
              | some lFirst =>
                have hlFirst_lt : lFirst < v.numActs := by
                  cases L with
                  | nil => simp at hLh
                  | cons hd tl =>
                    simp only [List.head?_cons, Option.some.injEq] at hLh
                    rw [← hLh]
                    exact isChain_valid hL hd List.mem_cons_self
                have hpred_b0 := hSL lFirst hLh hlFirst_lt b0 hb0
                apply chain_no_active_if_first_blocked wf hL lFirst hLh
                · intro hld; exact hb0_nd (wf.preds_done lFirst hld hlFirst_lt b0 hpred_b0)
                · intro inf hinf heq
                  have hlt' : inf.act < v.numActs := heq ▸ hlFirst_lt
                  have hpr' : b0 ∈ (v.acts ⟨inf.act, hlt'⟩).ctrlPreds := by
                    have hfin : (⟨inf.act, hlt'⟩ : Fin v.numActs) = ⟨lFirst, hlFirst_lt⟩ := Fin.ext heq
                    rw [hfin]; exact hpred_b0
                  exact hb0_nd (wf.preds_started inf hinf hlt' b0 hpr')
            have haH1 : aH ≤ 1 := active_chain_le_one wf hH
            rw [haS0, haL0]
            have : h.cap u * aH ≤ h.cap u * 1 := Nat.mul_le_mul_left (h.cap u) haH1
            omega
      simp only [pot]
      have hmulH : h.cap u * remWorkSubset v st H = h.cap u * remWorkSubset v st' H + h.cap u * aH := by
        rw [rH, Nat.mul_add]
      have hmulL : h.cap u * remWorkSubset v st L = h.cap u * remWorkSubset v st' L + h.cap u * aL := by
        rw [rL, Nat.mul_add]
      omega
  have hwalk : ∀ (cmds : List Cmd) (st st' : State), WFState v st → exec h v st cmds = some st' →
      pot st ≤ pot st' + h.cap u * deltaTime cmds := by
    intro cmds
    induction cmds with
    | nil =>
      intro st st' _ hx; simp [exec] at hx; subst hx; simp [deltaTime]
    | cons c cs ih =>
      intro st st' wf hx
      simp only [exec] at hx
      cases hst : step h v st c with
      | none => simp [hst] at hx
      | some st1 =>
        simp only [hst] at hx
        have hp := hstep_pot st st1 c wf hst
        have hih := ih st1 st' (step_wf wf hst) hx
        cases c with
        | launch _ _ _ _ =>
          simp only [show (Cmd.launch _ _ _ _ == Cmd.tick1) = false from rfl,
            Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hp
          simp only [deltaTime]; omega
        | free _ =>
          simp only [show (Cmd.free _ == Cmd.tick1) = false from rfl,
            Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hp
          simp only [deltaTime]; omega
        | tick1 =>
          simp only [beq_self_eq_true, ↓reduceIte] at hp
          simp only [deltaTime, Nat.mul_add, Nat.mul_one]; omega
  have h1 := hwalk suf s s' hwf hex
  have h0H : remWorkSubset v s' H = 0 := remWorkSubset_goal v s' H hgoal (isChain_valid hH)
  have h0S : remWorkSubset v s' S = 0 := remWorkSubset_goal v s' S hgoal (fun a ha => (hS_eng a ha).1)
  have h0L : remWorkSubset v s' L = 0 := remWorkSubset_goal v s' L hgoal (isChain_valid hL)
  have h0 : pot s' = 0 := by simp [pot, h0H, h0S, h0L]
  simpa [pot, h0] using h1

/-- Certificate 3 at `initState v`: `cap u * dur(H) + dur(S) + cap u * dur(L) ≤ cap u * T` (for `S ≠ []`). -/
theorem head_body_tail_bound {h : Hardware} {v : Variant h} (hv : ValidVariant v)
    (u : Engine) (H S L : List Nat)
    (hH : IsChain v H) (hS_ne : S ≠ []) (hS_nd : S.Nodup)
    (hS_eng : ∀ a ∈ S, ∃ ha : a < v.numActs, (v.acts ⟨a, ha⟩).eng = u)
    (hL : IsChain v L)
    (hHS : ∀ hLast, H.getLast? = some hLast → ∀ b ∈ S, ∀ hb : b < v.numActs, hLast ∈ (v.acts ⟨b, hb⟩).ctrlPreds)
    (hSL : ∀ lFirst, L.head? = some lFirst → ∀ hl : lFirst < v.numActs, ∀ b ∈ S, b ∈ (v.acts ⟨lFirst, hl⟩).ctrlPreds)
    (cmds : List Cmd) (hleg : LegalPlan h v cmds) :
    h.cap u * totalDur v H + totalDur v S + h.cap u * totalDur v L ≤ h.cap u * deltaTime cmds := by
  rw [← remWorkSubset_init v H, ← remWorkSubset_init v S, ← remWorkSubset_init v L]
  exact remHeadBodyTail_bound (wf_initState hv) u H S L hH hS_ne hS_nd hS_eng hL hHS hSL cmds hleg

/-- Counterexample verifying Astra §3.2: dropping `S ≠ []` makes `head_body_tail_bound` FALSE!
    With `H = [0]` (vec, dur 1), `S = []`, `L = [1]` (mat, dur 1), both run in parallel in `T = 1`,
    violating `1 * 1 + 0 + 1 * 1 = 2 ≤ 1`. -/
def emptyBodyVar : Variant (H0 0 0) where
  numActs := 2
  acts := fun
    | ⟨0, _⟩ => { eng := .vec, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [], inputs := [], outputs := [], scratch := [] }
    | ⟨1, _⟩ => { eng := .mat, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [], inputs := [], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

theorem counterexample_empty_body_hbt :
    let cmds : List Cmd := [.launch 0 [] [] [], .launch 1 [] [] [], .tick1]
    LegalPlan (H0 0 0) emptyBodyVar cmds ∧
    deltaTime cmds = 1 ∧
    (H0 0 0).cap .mat * totalDur emptyBodyVar [0] +
      totalDur emptyBodyVar [] +
      (H0 0 0).cap .mat * totalDur emptyBodyVar [1] >
    (H0 0 0).cap .mat * deltaTime cmds := by
  refine ⟨legalPlan_of_check (by decide), rfl, by decide⟩

/-! ### 3. Astra's 4-action tightness benchmark (`four_action_tight`) -/

/-- Astra's 4-action graph on H0:
    `a = 0` (vec, 1) → `{b = 1 (mat, 1), c = 2 (mat, 1)}` → `d = 3` (vec, 1). -/
def fourActVar : Variant (H0 0 0) where
  numActs := 4
  acts := fun
    | ⟨0, _⟩ => { eng := .vec, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [], inputs := [], outputs := [], scratch := [] }
    | ⟨1, _⟩ => { eng := .mat, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [0], inputs := [], outputs := [], scratch := [] }
    | ⟨2, _⟩ => { eng := .mat, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [0], inputs := [], outputs := [], scratch := [] }
    | ⟨3, _⟩ => { eng := .vec, dur := 1, dur_pos := Nat.zero_lt_one, ctrlPreds := [1, 2], inputs := [], outputs := [], scratch := [] }
  initCopies := []
  requiredOutputs := []

def fourActOptTrace : List Cmd :=
  [.launch 0 [] [] [], .tick1,
   .launch 1 [] [] [], .tick1,
   .launch 2 [] [] [], .tick1,
   .launch 3 [] [] [], .tick1]

theorem validVariant_fourActVar : ValidVariant fourActVar :=
  validVariant_of_nil_init fourActVar rfl

/-- Complete verification of Astra's 4-action example:
    1. Work bounds on `vec` and `mat` both give `2 ≤ T` (safe, strictly < 4);
    2. Critical path `0 → 1 → 3` gives `3 ≤ T` (safe, strictly < 4);
    3. 3-phase `head_body_tail_bound` gives `1 + 2 + 1 = 4 ≤ T` for EVERY legal plan;
    4. `fourActOptTrace` is a legal plan with `deltaTime = 4` (tight: LB = UB = 4!). -/
theorem four_action_tight :
    LegalPlan (H0 0 0) fourActVar fourActOptTrace ∧
    deltaTime fourActOptTrace = 4 ∧
    (∀ cmds, LegalPlan (H0 0 0) fourActVar cmds →
      2 ≤ deltaTime cmds ∧ 3 ≤ deltaTime cmds ∧ 4 ≤ deltaTime cmds) := by
  refine ⟨legalPlan_of_check (by decide), rfl, ?_⟩
  intro cmds hleg
  have hwork : 2 ≤ deltaTime cmds := by
    have hw := work_bound (h := H0 0 0) (v := fourActVar) validVariant_fourActVar .mat [1, 2] (by decide)
      (by
        intro a ha
        simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
        rcases ha with rfl | rfl
        · exact ⟨by decide, rfl⟩
        · exact ⟨by decide, rfl⟩)
      cmds hleg
    simpa [H0, totalDur, fourActVar] using hw
  have hchain : 3 ≤ deltaTime cmds := by
    have hc : IsChain fourActVar [0, 1, 3] :=
      IsChain.cons 0 1 [3] (by decide) (by decide) (by decide)
        (IsChain.cons 1 3 [] (by decide) (by decide) (by decide)
          (IsChain.single 3 (by decide)))
    have hcb := chain_bound validVariant_fourActVar hc cmds hleg
    simpa [totalDur, fourActVar] using hcb
  have htight : 4 ≤ deltaTime cmds := by
    have hH : IsChain fourActVar [0] := IsChain.single 0 (by decide)
    have hL : IsChain fourActVar [3] := IsChain.single 3 (by decide)
    have hbt := head_body_tail_bound (h := H0 0 0) (v := fourActVar) validVariant_fourActVar .mat [0] [1, 2] [3]
      hH (by decide) (by decide)
      (by
        intro a ha
        simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
        rcases ha with rfl | rfl
        · exact ⟨by decide, rfl⟩
        · exact ⟨by decide, rfl⟩)
      hL
      (by
        intro hLast hgl b hb hblt
        simp at hgl; subst hgl
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hb
        rcases hb with rfl | rfl
        · exact List.mem_cons_self
        · exact List.mem_cons_self)
      (by
        intro lFirst hhd hllt b hb
        simp at hhd; subst hhd
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hb
        rcases hb with rfl | rfl
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ List.mem_cons_self)
      cmds hleg
    simpa [H0, totalDur, fourActVar] using hbt
  exact ⟨hwork, hchain, htight⟩

/-! ### 4. Complete finite child enumeration + well-founded lexicographic Branch-and-Bound -/

/-- Cartesian product of a list of candidate lists. -/
def cartesian {α : Type} : List (List α) → List (List α)
  | [] => [[]]
  | xs :: xss =>
    let rest := cartesian xss
    xs.flatMap (fun x => rest.map (fun r => x :: r))

theorem mem_cartesian {α : Type} : ∀ (ls : List (List α)) (xs : List α),
    xs.length = ls.length →
    (∀ p ∈ ls.zip xs, p.2 ∈ p.1) →
    xs ∈ cartesian ls := by
  intro ls
  induction ls with
  | nil =>
    intro xs hlen _
    cases xs with
    | nil => simp [cartesian]
    | cons _ _ => simp at hlen
  | cons l ls ih =>
    intro xs hlen hmem
    cases xs with
    | nil => simp at hlen
    | cons x xs =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      simp only [cartesian, List.mem_flatMap, List.mem_map]
      refine ⟨x, hmem (l, x) (by simp), xs, ?_, rfl⟩
      apply ih xs hlen
      intro p hp
      exact hmem p (List.mem_cons_of_mem _ hp)

/-- Enumerate all candidate input `CopyId` binding lists matching `reqs` from `live`. -/
def enumBindings (live : List LiveCopy) (reqs : List (Nat × Nat)) : List (List CopyId) :=
  cartesian (reqs.map (fun (valId, sp) =>
    (live.filter (fun c => c.val == valId && c.reg.space == sp)).map (·.cid)))

theorem enumBindings_complete (live : List LiveCopy) (reqs : List (Nat × Nat)) (bindings : List CopyId)
    (hok : bindingsValidBool live reqs bindings = true) :
    bindings ∈ enumBindings live reqs := by
  simp only [bindingsValidBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
    List.any_eq_true] at hok
  apply mem_cartesian
  · simp [hok.1]
  · intro p hp
    -- Convert zip with map into zip over reqs and bindings
    have hzip : ∀ (rs : List (Nat × Nat)) (bs : List CopyId),
        rs.length = bs.length →
        (∀ q ∈ rs.zip bs, ∃ c ∈ live, c.cid = q.2 ∧ c.val = q.1.1 ∧ c.reg.space = q.1.2) →
        ∀ p ∈ (rs.map (fun (valId, sp) =>
          (live.filter (fun (c : LiveCopy) => c.val == valId && c.reg.space == sp)).map LiveCopy.cid)).zip bs,
          p.2 ∈ p.1 := by
      intro rs
      induction rs with
      | nil => intro bs _ _ _ hp'; simp at hp'
      | cons r rs ih =>
        intro bs hl hall p' hp'
        cases bs with
        | nil => simp at hl
        | cons b bs =>
          simp only [List.length_cons, Nat.succ.injEq] at hl
          simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp'
          rcases hp' with rfl | hp'
          · rcases hall (r, b) List.mem_cons_self with ⟨c, hcl, hcid, hval, hsp⟩
            refine List.mem_map.mpr ⟨c, List.mem_filter.mpr ⟨hcl, ?_⟩, hcid⟩
            simp [hval, hsp]
          · exact ih bs hl (fun q hq => hall q (List.mem_cons_of_mem _ hq)) p' hp'
    apply hzip reqs bindings hok.1 _ p hp
    intro q hq
    rcases hok.2 q hq with ⟨c, hcl, hcond⟩
    exact ⟨c, hcl, hcond.1.1, hcond.1.2, hcond.2⟩

/-- Enumerate all candidate regions fitting in hardware `h` for `(sp, sz)`. -/
def enumRegion (h : Hardware) (sp sz : Nat) : List Region :=
  if hr : sp < h.numSpaces then
    match h.memKind ⟨sp, hr⟩ with
    | .paged cap => if sz <= cap then [{ space := sp, base := 0, len := sz }] else []
    | .contiguous size =>
      (List.range (size + 1)).filter (fun b => b + sz <= size) |>.map (fun b => { space := sp, base := b, len := sz })
  else
    []

theorem enumRegion_complete (h : Hardware) (r : Region)
    (hfit : r.fitsBool h = true) :
    r ∈ enumRegion h r.space r.len := by
  simp only [Region.fitsBool] at hfit
  simp only [enumRegion]
  split at hfit
  · rename_i hr
    simp only [hr, dite_true]
    cases hmk : h.memKind ⟨r.space, hr⟩ with
    | paged cap =>
      simp only [hmk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hfit
      simp only [hfit.2, ↓reduceIte, List.mem_singleton]
      cases r; simp_all
    | contiguous size =>
      simp only [hmk, decide_eq_true_eq] at hfit
      simp only [List.mem_map, List.mem_filter, List.mem_range, decide_eq_true_eq]
      refine ⟨r.base, ⟨by omega, hfit⟩, ?_⟩
      cases r; rfl
  · cases hfit

def enumRegions (h : Hardware) (specs : List (Nat × Nat)) : List (List Region) :=
  cartesian (specs.map (fun (sp, sz) => enumRegion h sp sz))

theorem enumRegions_complete (h : Hardware) (specs : List (Nat × Nat)) (regs : List Region)
    (hlen : specs.length = regs.length)
    (hmatch : ∀ p ∈ specs.zip regs, p.2.space = p.1.1 ∧ p.2.len = p.1.2)
    (hfits : ∀ r ∈ regs, r.fitsBool h = true) :
    regs ∈ enumRegions h specs := by
  apply mem_cartesian
  · simp [hlen]
  · intro p hp
    have hzip : ∀ (ss : List (Nat × Nat)) (rs : List Region),
        ss.length = rs.length →
        (∀ q ∈ ss.zip rs, q.2.space = q.1.1 ∧ q.2.len = q.1.2) →
        (∀ r ∈ rs, r.fitsBool h = true) →
        ∀ p ∈ (ss.map (fun (sp, sz) => enumRegion h sp sz)).zip rs, p.2 ∈ p.1 := by
      intro ss
      induction ss with
      | nil => intro rs _ _ _ _ hp'; simp at hp'
      | cons s ss ih =>
        intro rs hl hm hf p' hp'
        cases rs with
        | nil => simp at hl
        | cons r rs =>
          simp only [List.length_cons, Nat.succ.injEq] at hl
          simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp'
          rcases hp' with rfl | hp'
          · have ⟨hsp, hsz⟩ := hm (s, r) List.mem_cons_self
            dsimp only
            rw [← hsp, ← hsz]
            exact enumRegion_complete h r (hf r List.mem_cons_self)
          · exact ih rs hl
              (fun q hq => hm q (List.mem_cons_of_mem _ hq))
              (fun x hx => hf x (List.mem_cons_of_mem _ hx)) p' hp'
    exact hzip specs regs hlen hmatch hfits p hp

/-- Finite child command enumerator at state `s` under horizon `U0` (Astra §2). -/
def enumNextCmds (h : Hardware) (v : Variant h) (U0 : Nat) (s : State) : List Cmd :=
  let launches := (List.range v.numActs).flatMap (fun actIdx =>
    if ha : actIdx < v.numActs then
      let spec := v.acts ⟨actIdx, ha⟩
      let bs := enumBindings s.liveCopies spec.inputs
      let outs := enumRegions h (spec.outputs.map (fun (_, sp, sz) => (sp, sz)))
      let scrs := enumRegions h spec.scratch
      bs.flatMap (fun inB =>
        outs.flatMap (fun outR =>
          scrs.map (fun scrR => Cmd.launch actIdx inB outR scrR)))
    else [])
  let frees := s.liveCopies.map (fun c => Cmd.free c.cid)
  let ticks := if s.clock < U0 then [Cmd.tick1] else []
  launches ++ frees ++ ticks

/-- Completeness of `enumNextCmds`: EVERY legal command from `s` (with `s.clock < U0` if `tick1`)
    is guaranteed to be enumerated. -/
theorem enumNextCmds_complete (h : Hardware) (v : Variant h) (U0 : Nat) (s s' : State) (c : Cmd)
    (hstep : step h v s c = some s')
    (htick : c = .tick1 → s.clock < U0) :
    c ∈ enumNextCmds h v U0 s := by
  cases c with
  | launch actIdx inB outR scrR =>
    simp only [step] at hstep
    split at hstep
    · rename_i ha
      split at hstep
      · rename_i hcond
        simp only [Bool.and_eq_true] at hcond
        rcases hcond with ⟨⟨⟨⟨⟨_, hinp⟩, _⟩, hout⟩, hscr⟩, hmem⟩
        simp only [memAllocValidBool, Bool.and_eq_true, List.all_eq_true] at hmem
        have hfits_all := hmem.1.1
        have hfits_out : ∀ r ∈ outR, r.fitsBool h = true :=
          fun r hr => hfits_all r (List.mem_append_left _ hr)
        have hfits_scr : ∀ r ∈ scrR, r.fitsBool h = true :=
          fun r hr => hfits_all r (List.mem_append_right _ hr)
        have hinB_mem : inB ∈ enumBindings s.liveCopies (v.acts ⟨actIdx, ha⟩).inputs :=
          enumBindings_complete s.liveCopies _ inB hinp
        have hout_mem : outR ∈ enumRegions h ((v.acts ⟨actIdx, ha⟩).outputs.map (fun (_, sp, sz) => (sp, sz))) := by
          simp only [outRegionsMatchBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hout
          apply enumRegions_complete h _ outR (by simp [hout.1]) _ hfits_out
          have hzip : ∀ (os : List (Nat × Nat × Nat)) (rs : List Region),
              os.length = rs.length →
              (∀ p ∈ os.zip rs, p.2.space = p.1.2.1 ∧ p.2.len = p.1.2.2) →
              ∀ p ∈ (os.map (fun (_, sp, sz) => (sp, sz))).zip rs, p.2.space = p.1.1 ∧ p.2.len = p.1.2 := by
            intro os
            induction os with
            | nil => intro rs _ _ _ hp; simp at hp
            | cons o os ih =>
              intro rs hl hm p hp
              cases rs with
              | nil => simp at hl
              | cons r rs =>
                simp only [List.length_cons, Nat.succ.injEq] at hl
                simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp
                rcases hp with rfl | hp
                · exact hm (o, r) List.mem_cons_self
                · exact ih rs hl (fun q hq => hm q (List.mem_cons_of_mem _ hq)) p hp
          apply hzip _ outR hout.1
          intro p hp
          exact hout.2 p hp
        have hscr_mem : scrR ∈ enumRegions h (v.acts ⟨actIdx, ha⟩).scratch := by
          simp only [scratchRegionsMatchBool, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hscr
          apply enumRegions_complete h _ scrR hscr.1 _ hfits_scr
          intro p hp
          exact hscr.2 p hp
        simp only [enumNextCmds, List.mem_append]
        left; left
        refine List.mem_flatMap.mpr ⟨actIdx, List.mem_range.mpr ha, ?_⟩
        simp only [ha, dite_true]
        refine List.mem_flatMap.mpr ⟨inB, hinB_mem, ?_⟩
        refine List.mem_flatMap.mpr ⟨outR, hout_mem, ?_⟩
        exact List.mem_map.mpr ⟨scrR, hscr_mem, rfl⟩
      · cases hstep
    · cases hstep
  | free cid =>
    simp only [step] at hstep
    split at hstep
    · rename_i hcond
      simp only [Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hcond
      rcases hcond.1 with ⟨c, hc, hcid⟩
      simp only [enumNextCmds, List.mem_append]
      left; right
      exact List.mem_map.mpr ⟨c, hc, by rw [hcid]⟩
    · cases hstep
  | tick1 =>
    have hlt := htick rfl
    simp [enumNextCmds, hlt]

/-- Number of unstarted action instances in state `s` (second component of Astra's measure μ). -/
def unstartedCount {h : Hardware} (v : Variant h) (s : State) : Nat :=
  ((List.range v.numActs).filter (fun a =>
    !(s.done.contains a) && !(s.inFlight.any (fun inf => inf.act == a)))).length

private theorem filter_le_of_imp {α : Type} (l : List α) (p q : α → Bool)
    (himp : ∀ x ∈ l, q x = true → p x = true) :
    (l.filter q).length ≤ (l.filter p).length := by
  induction l with
  | nil => simp
  | cons y ys ih =>
    simp only [List.filter_cons]
    have hsub : ∀ z ∈ ys, q z = true → p z = true :=
      fun z hz => himp z (List.mem_cons_of_mem _ hz)
    have hih := ih hsub
    cases hqy : q y with
    | false =>
      cases p y <;> simp <;> omega
    | true =>
      have hpy := himp y List.mem_cons_self hqy
      simp [hpy]
      omega

private theorem filter_strict_lt_of_drop {α : Type} (l : List α) (p q : α → Bool)
    (himp : ∀ x ∈ l, q x = true → p x = true)
    (hwit : ∃ x ∈ l, p x = true ∧ q x = false) :
    (l.filter q).length < (l.filter p).length := by
  induction l with
  | nil => rcases hwit with ⟨_, hm, _⟩; cases hm
  | cons x xs ih =>
    simp only [List.filter_cons]
    rcases hwit with ⟨w, hw, hpw, hqw⟩
    simp only [List.mem_cons] at hw
    rcases hw with rfl | hws
    · simp only [hpw, hqw, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      have hle := filter_le_of_imp xs p q (fun y hy => himp y (List.mem_cons_of_mem _ hy))
      omega
    · have hih := ih (fun y hy => himp y (List.mem_cons_of_mem _ hy)) ⟨w, hws, hpw, hqw⟩
      cases hqx : q x with
      | false =>
        cases p x <;> simp <;> omega
      | true =>
        have hpx := himp x List.mem_cons_self hqx
        simp [hpx]
        omega

/-- Lexicographic termination measure `μ(s) = (U0 - s.clock, unstartedCount v s, s.liveCopies.length)`
    strictly decreases on every enumerated legal step (Astra §2). -/
theorem step_measure_decreases {h : Hardware} {v : Variant h} {U0 : Nat} {s s' : State} {c : Cmd}
    (hstep : step h v s c = some s') (htick : c = .tick1 → s.clock < U0) :
    Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))
      (U0 - s'.clock, unstartedCount v s', s'.liveCopies.length)
      (U0 - s.clock, unstartedCount v s, s.liveCopies.length) := by
  cases c with
  | launch actIdx inB outR scrR =>
    simp only [step] at hstep
    split at hstep
    · rename_i ha
      split at hstep
      · rename_i hcond
        cases hstep
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq,
          List.contains_eq_mem] at hcond
        rcases hcond with ⟨⟨⟨⟨⟨⟨⟨hnotDone, hnotInf⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩
        apply Prod.Lex.right
        apply Prod.Lex.left
        simp only [unstartedCount]
        apply filter_strict_lt_of_drop
        · intro x _ hq
          simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, List.mem_cons,
            beq_iff_eq] at hq ⊢
          exact ⟨hq.1, fun inf hinf => hq.2 inf (Or.inr hinf)⟩
        · refine ⟨actIdx, List.mem_range.mpr ha, ?_, ?_⟩
          · simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq,
              List.contains_eq_mem]
            exact ⟨hnotDone, hnotInf⟩
          · simp
      · cases hstep
    · cases hstep
  | free cid =>
    simp only [step] at hstep
    split at hstep
    · rename_i hcond
      cases hstep
      simp only [Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hcond
      rcases hcond.1 with ⟨cp, hcp, hcid⟩
      apply Prod.Lex.right
      apply Prod.Lex.right
      -- Filtering out existing `cp` strictly decreases `s.liveCopies.length`
      have hlt : (s.liveCopies.filter (fun c => c.cid != cid)).length < s.liveCopies.length := by
        have hlen := filter_strict_lt_of_drop s.liveCopies (fun _ => true) (fun c => c.cid != cid)
          (fun _ _ _ => rfl)
          ⟨cp, hcp, rfl, by simp [hcid]⟩
        have htr : s.liveCopies.filter (fun _ => true) = s.liveCopies := by
          induction s.liveCopies <;> simp [*]
        rw [htr] at hlen
        exact hlen
      exact hlt
    · cases hstep
  | tick1 =>
    have hlt := htick rfl
    simp only [step] at hstep
    cases hstep
    apply Prod.Lex.left
    dsimp only
    omega

/-- A candidate plan paired with its variant and cost. -/
structure PlanResult (h : Hardware) where
  variant : Variant h
  trace : List Cmd
  cost : Nat

def ValidResult (h : Hardware) (r : PlanResult h) : Prop :=
  LegalPlan h r.variant r.trace ∧ r.cost = deltaTime r.trace

/-- Recursive Branch-and-Bound over a single variant `v` from state `s`,
    using Astra's exact lexicographic measure `(U0 - s.clock, unstartedCount v s, s.liveCopies.length)`
    for termination and the updated `best.cost` + `remLB s` for sound pruning. -/
def searchVariant (h : Hardware) (v : Variant h) (U0 : Nat) (remLB : State → Nat)
    (s : State) (prefixRev : List Cmd) (best : PlanResult h) : PlanResult h :=
  if s.clock + remLB s >= best.cost then
    best
  else
    let best1 :=
      if isGoalBool v s && s.clock < best.cost then
        { variant := v, trace := prefixRev.reverse, cost := s.clock }
      else
        best
    let cmds := enumNextCmds h v U0 s
    cmds.attach.foldl (fun acc x =>
      match hstep : step h v s x.val with
      | none => acc
      | some s' =>
        if _hok : (x.val = .tick1 → s.clock < U0) then
          searchVariant h v U0 remLB s' (x.val :: prefixRev) acc
        else
          acc) best1
termination_by (U0 - s.clock, unstartedCount v s, s.liveCopies.length)
decreasing_by
  exact step_measure_decreases hstep _hok

/-- Soundness invariant: `searchVariant` always returns a valid plan with `cost ≤ best.cost`
    and variant equal to either `v` or `best.variant`. -/
theorem searchVariant_valid (h : Hardware) (v : Variant h) (U0 : Nat) (remLB : State → Nat)
    (s : State) (prefixRev : List Cmd) (best : PlanResult h)
    (hpre : exec h v (initState v) prefixRev.reverse = some s)
    (hbest : ValidResult h best) :
    ValidResult h (searchVariant h v U0 remLB s prefixRev best) ∧
    (searchVariant h v U0 remLB s prefixRev best).cost ≤ best.cost ∧
    ((searchVariant h v U0 remLB s prefixRev best).variant = v ∨
     (searchVariant h v U0 remLB s prefixRev best).variant = best.variant) := by
  unfold searchVariant
  split
  · exact ⟨hbest, Nat.le_refl _, Or.inr rfl⟩
  · let best1 :=
      if isGoalBool v s && s.clock < best.cost then
        { variant := v, trace := prefixRev.reverse, cost := s.clock }
      else
        best
    have hbest1 : ValidResult h best1 ∧ best1.cost ≤ best.cost ∧
        (best1.variant = v ∨ best1.variant = best.variant) := by
      simp only [best1]
      split
      · rename_i hg
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hg
        have hclk : s.clock = deltaTime prefixRev.reverse := by
          have := exec_clock h v (initState v) s prefixRev.reverse hpre
          simpa [initState] using this
        exact ⟨⟨⟨s, hpre, hg.1⟩, hclk⟩, Nat.le_of_lt hg.2, Or.inl rfl⟩
      · exact ⟨hbest, Nat.le_refl _, Or.inr rfl⟩
    let stepFn : PlanResult h → { x : Cmd // x ∈ enumNextCmds h v U0 s } → PlanResult h :=
      fun acc x =>
        match hstep : step h v s x.val with
        | none => acc
        | some s' =>
          if hok : (x.val = .tick1 → s.clock < U0) then
            searchVariant h v U0 remLB s' (x.val :: prefixRev) acc
          else
            acc
    have hfold : ∀ (l : List { x : Cmd // x ∈ enumNextCmds h v U0 s }) (acc : PlanResult h),
        ValidResult h acc →
        ValidResult h (l.foldl stepFn acc) ∧
        (l.foldl stepFn acc).cost ≤ acc.cost ∧
        ((l.foldl stepFn acc).variant = v ∨ (l.foldl stepFn acc).variant = acc.variant) := by
      intro l
      induction l with
      | nil => intro acc ha; exact ⟨ha, Nat.le_refl _, Or.inr rfl⟩
      | cons x xs ih =>
        intro acc ha
        simp only [List.foldl_cons]
        have hstep1 : ValidResult h (stepFn acc x) ∧ (stepFn acc x).cost ≤ acc.cost ∧
            ((stepFn acc x).variant = v ∨ (stepFn acc x).variant = acc.variant) := by
          dsimp only [stepFn]
          split
          · exact ⟨ha, Nat.le_refl _, Or.inr rfl⟩
          · rename_i s' hst
            split
            · rename_i hok
              have hpre' : exec h v (initState v) (x.val :: prefixRev).reverse = some s' := by
                rw [List.reverse_cons, exec_append, hpre]
                simp [exec, hst]
              exact searchVariant_valid h v U0 remLB s' (x.val :: prefixRev) acc hpre' ha
            · exact ⟨ha, Nat.le_refl _, Or.inr rfl⟩
        have hrest := ih (stepFn acc x) hstep1.1
        refine ⟨hrest.1, Nat.le_trans hrest.2.1 hstep1.2.1, ?_⟩
        rcases hrest.2.2 with hv | hacc'
        · exact Or.inl hv
        · rw [hacc']; exact hstep1.2.2
    have hres := hfold (enumNextCmds h v U0 s).attach best1 hbest1.1
    refine ⟨hres.1, Nat.le_trans hres.2.1 hbest1.2.1, ?_⟩
    rcases hres.2.2 with hv | hb1
    · exact Or.inl hv
    · rw [hb1]; exact hbest1.2.2
termination_by (U0 - s.clock, unstartedCount v s, s.liveCopies.length)
decreasing_by
  exact step_measure_decreases (by assumption) (by assumption)

/-- Completeness / Global Optimality of `searchVariant`:
    Under a valid `remLB`, for EVERY completing suffix `suf` from `s`, the returned plan has
    `cost ≤ s.clock + deltaTime suf` (provided `best.cost ≤ U0`). -/
theorem searchVariant_optimal (h : Hardware) (v : Variant h) (U0 : Nat) (remLB : State → Nat)
    (hrem : ValidRemLB h v remLB)
    (s : State) (prefixRev : List Cmd) (best : PlanResult h)
    (hwf : WFState v s)
    (hpre : exec h v (initState v) prefixRev.reverse = some s)
    (hbest : ValidResult h best)
    (hbestU : best.cost ≤ U0) :
    ∀ suf : List Cmd, CompletesFrom h v s suf →
      (searchVariant h v U0 remLB s prefixRev best).cost ≤ s.clock + deltaTime suf := by
  intro suf hcomp
  have hval := searchVariant_valid h v U0 remLB s prefixRev best hpre hbest
  by_cases hge : best.cost ≤ s.clock + deltaTime suf
  · exact Nat.le_trans hval.2.1 hge
  · have hlt_best : s.clock + deltaTime suf < best.cost := by omega
    have hlb : remLB s ≤ deltaTime suf := hrem s suf hwf hcomp
    have hnot_pruned : ¬(s.clock + remLB s ≥ best.cost) := by omega
    unfold searchVariant
    simp only [hnot_pruned, ↓reduceIte]
    let best1 :=
      if isGoalBool v s && s.clock < best.cost then
        { variant := v, trace := prefixRev.reverse, cost := s.clock }
      else
        best
    have hbest1_val : ValidResult h best1 ∧ best1.cost ≤ best.cost := by
      simp only [best1]
      split
      · rename_i hg
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hg
        have hclk : s.clock = deltaTime prefixRev.reverse := by
          have := exec_clock h v (initState v) s prefixRev.reverse hpre
          simpa [initState] using this
        exact ⟨⟨⟨s, hpre, hg.1⟩, hclk⟩, Nat.le_of_lt hg.2⟩
      · exact ⟨hbest, Nat.le_refl _⟩
    let stepFn : PlanResult h → { x : Cmd // x ∈ enumNextCmds h v U0 s } → PlanResult h :=
      fun acc x =>
        match hstep : step h v s x.val with
        | none => acc
        | some s' =>
          if hok : (x.val = .tick1 → s.clock < U0) then
            searchVariant h v U0 remLB s' (x.val :: prefixRev) acc
          else
            acc
    have hfold_mono : ∀ (l : List { x : Cmd // x ∈ enumNextCmds h v U0 s }) (acc : PlanResult h),
        ValidResult h acc →
        ValidResult h (l.foldl stepFn acc) ∧ (l.foldl stepFn acc).cost ≤ acc.cost := by
      intro l
      induction l with
      | nil => intro acc ha; exact ⟨ha, Nat.le_refl _⟩
      | cons x xs ih =>
        intro acc ha
        simp only [List.foldl_cons]
        have hstep1 : ValidResult h (stepFn acc x) ∧ (stepFn acc x).cost ≤ acc.cost := by
          dsimp only [stepFn]
          split
          · exact ⟨ha, Nat.le_refl _⟩
          · rename_i s' hst
            split
            · rename_i hok
              have hpre' : exec h v (initState v) (x.val :: prefixRev).reverse = some s' := by
                rw [List.reverse_cons, exec_append, hpre]; simp [exec, hst]
              have hr := searchVariant_valid h v U0 remLB s' (x.val :: prefixRev) acc hpre' ha
              exact ⟨hr.1, hr.2.1⟩
            · exact ⟨ha, Nat.le_refl _⟩
        have hrest := ih (stepFn acc x) hstep1.1
        exact ⟨hrest.1, Nat.le_trans hrest.2 hstep1.2⟩
    change ((enumNextCmds h v U0 s).attach.foldl stepFn best1).cost ≤ s.clock + deltaTime suf
    cases suf with
    | nil =>
      rcases hcomp with ⟨s', hex, hgoal⟩
      simp [exec] at hex; subst hex
      have hclk_lt : s.clock < best.cost := by simpa [deltaTime] using hlt_best
      have hg : isGoalBool v s = true := hgoal
      have hb1_eq : best1.cost = s.clock := by
        simp [best1, hg, hclk_lt]
      have hfm := (hfold_mono (enumNextCmds h v U0 s).attach best1 hbest1_val.1).2
      simp only [deltaTime, Nat.add_zero]
      omega
    | cons c cs =>
      rcases hcomp with ⟨s_end, hex, hgoal⟩
      simp only [exec] at hex
      cases hst : step h v s c with
      | none => simp [hst] at hex
      | some s' =>
        simp only [hst] at hex
        have htick_ok : c = .tick1 → s.clock < U0 := by
          intro hc; subst hc
          simp only [deltaTime] at hlt_best
          omega
        have hc_mem : c ∈ enumNextCmds h v U0 s := enumNextCmds_complete h v U0 s s' c hst htick_ok
        have hpre' : exec h v (initState v) (c :: prefixRev).reverse = some s' := by
          rw [List.reverse_cons, exec_append, hpre]; simp [exec, hst]
        have hfold_hit : ∀ (l : List { x : Cmd // x ∈ enumNextCmds h v U0 s }) (acc : PlanResult h),
            ValidResult h acc → acc.cost ≤ U0 →
            ⟨c, hc_mem⟩ ∈ l →
            (l.foldl stepFn acc).cost ≤ s'.clock + deltaTime cs := by
          intro l
          induction l with
          | nil => intro _ _ _ hm; cases hm
          | cons y ys ih =>
            intro acc ha haU hm
            simp only [List.foldl_cons]
            simp only [List.mem_cons] at hm
            rcases hm with rfl | hmys
            · have hsf : stepFn acc ⟨c, hc_mem⟩ = searchVariant h v U0 remLB s' (c :: prefixRev) acc := by
                dsimp only [stepFn]
                split
                · rename_i hn; rw [hst] at hn; cases hn
                · rename_i s'' hs''
                  rw [hst] at hs''; injection hs'' with heqs; subst heqs
                  exact dite_eq_left htick_ok
              rw [hsf]
              have hrec_val := searchVariant_valid h v U0 remLB s' (c :: prefixRev) acc hpre' ha
              have hrec_opt := searchVariant_optimal h v U0 remLB hrem s' (c :: prefixRev) acc
                (step_wf hwf hst) hpre' ha haU cs ⟨s_end, hex, hgoal⟩
              have hrest := (hfold_mono ys _ hrec_val.1).2
              exact Nat.le_trans hrest hrec_opt
            · have hstepy : ValidResult h (stepFn acc y) ∧ (stepFn acc y).cost ≤ acc.cost := by
                dsimp only [stepFn]
                split
                · exact ⟨ha, Nat.le_refl _⟩
                · rename_i sy hsty
                  split
                  · rename_i hoky
                    have hprey : exec h v (initState v) (y.val :: prefixRev).reverse = some sy := by
                      rw [List.reverse_cons, exec_append, hpre]; simp [exec, hsty]
                    have hr := searchVariant_valid h v U0 remLB sy (y.val :: prefixRev) acc hprey ha
                    exact ⟨hr.1, hr.2.1⟩
                  · exact ⟨ha, Nat.le_refl _⟩
              exact ih (stepFn acc y) hstepy.1 (Nat.le_trans hstepy.2 haU) hmys
        have hhit := hfold_hit (enumNextCmds h v U0 s).attach best1 hbest1_val.1
          (Nat.le_trans hbest1_val.2 hbestU) (List.mem_attach _ ⟨c, hc_mem⟩)
        have hclk' := step_clock h v s s' c hst
        have hdt : deltaTime (c :: cs) = deltaTime [c] + deltaTime cs := by
          cases c <;> simp [deltaTime]
        omega
termination_by (U0 - s.clock, unstartedCount v s, s.liveCopies.length)
decreasing_by
  exact step_measure_decreases hst htick_ok

/-- Variant-level universal lower bound predicate. -/
def ValidVarLB (h : Hardware) (v : Variant h) (lb : Nat) : Prop :=
  ∀ t : List Cmd, LegalPlan h v t → lb ≤ deltaTime t

/-- Outer Branch-and-Bound over a finite list of implementation variants. -/
def searchAllVariants (h : Hardware) (varLB : Variant h → Nat) (remLB : (v : Variant h) → State → Nat)
    (variants : List (Variant h)) (initBest : PlanResult h) : PlanResult h :=
  variants.foldl (fun acc v =>
    if varLB v >= acc.cost then
      acc
    else
      searchVariant h v acc.cost (remLB v) (initState v) [] acc) initBest

/-- Result-origin invariant (Astra Phase-1 review §1): the returned variant comes either from
    `initBest` or from the candidate list `variants` (holds regardless of lower-bound validity). -/
theorem searchAllVariants_origin (h : Hardware)
    (varLB : Variant h → Nat) (remLB : (v : Variant h) → State → Nat)
    (variants : List (Variant h)) (initBest : PlanResult h)
    (hinit : ValidResult h initBest) :
    (searchAllVariants h varLB remLB variants initBest).variant = initBest.variant ∨
    (searchAllVariants h varLB remLB variants initBest).variant ∈ variants := by
  induction variants generalizing initBest with
  | nil => exact Or.inl rfl
  | cons v vs ih =>
    simp only [searchAllVariants, List.foldl_cons]
    let next :=
      if varLB v >= initBest.cost then initBest
      else searchVariant h v initBest.cost (remLB v) (initState v) [] initBest
    have hnext : ValidResult h next ∧ (next.variant = v ∨ next.variant = initBest.variant) := by
      dsimp only [next]
      split
      · exact ⟨hinit, Or.inr rfl⟩
      · have hv := searchVariant_valid h v initBest.cost (remLB v) (initState v) [] initBest rfl hinit
        exact ⟨hv.1, hv.2.2⟩
    change (searchAllVariants h varLB remLB vs next).variant = initBest.variant ∨
      (searchAllVariants h varLB remLB vs next).variant ∈ v :: vs
    rcases ih next hnext.1 with he | hm
    · rcases hnext.2 with hnv | hni
      · exact Or.inr (List.mem_cons.mpr (Or.inl (he.trans hnv)))
      · exact Or.inl (he.trans hni)
    · exact Or.inr (List.mem_cons_of_mem v hm)

/-- Global Optimality & Completeness of `searchAllVariants` across all admitted variants and schedules. -/
theorem searchAllVariants_optimal (h : Hardware)
    (varLB : Variant h → Nat) (remLB : (v : Variant h) → State → Nat)
    (variants : List (Variant h)) (initBest : PlanResult h)
    (hinit : ValidResult h initBest)
    (hvalid : ∀ v ∈ variants, ValidVariant v)
    (hvarLB : ∀ v ∈ variants, ValidVarLB h v (varLB v))
    (hremLB : ∀ v ∈ variants, ValidRemLB h v (remLB v)) :
    ValidResult h (searchAllVariants h varLB remLB variants initBest) ∧
    (searchAllVariants h varLB remLB variants initBest).cost ≤ initBest.cost ∧
    (∀ v ∈ variants, ∀ t : List Cmd, LegalPlan h v t →
      (searchAllVariants h varLB remLB variants initBest).cost ≤ deltaTime t) := by
  induction variants generalizing initBest with
  | nil =>
    exact ⟨hinit, Nat.le_refl _, fun _ hm => by cases hm⟩
  | cons v vs ih =>
    simp only [searchAllVariants, List.foldl_cons]
    have hvValid := hvalid v List.mem_cons_self
    have hvLB := hvarLB v List.mem_cons_self
    have hvRem := hremLB v List.mem_cons_self
    have hvsValid : ∀ w ∈ vs, ValidVariant w :=
      fun w hw => hvalid w (List.mem_cons_of_mem _ hw)
    have hvsLB : ∀ w ∈ vs, ValidVarLB h w (varLB w) :=
      fun w hw => hvarLB w (List.mem_cons_of_mem _ hw)
    have hvsRem : ∀ w ∈ vs, ValidRemLB h w (remLB w) :=
      fun w hw => hremLB w (List.mem_cons_of_mem _ hw)
    by_cases hprune : varLB v >= initBest.cost
    · simp only [hprune, ↓reduceIte]
      have hrest := ih initBest hinit hvsValid hvsLB hvsRem
      simp only [searchAllVariants] at hrest
      refine ⟨hrest.1, hrest.2.1, ?_⟩
      intro w hw t ht
      simp only [List.mem_cons] at hw
      rcases hw with rfl | hws
      · have hlb := hvLB t ht
        have hle := hrest.2.1
        omega
      · exact hrest.2.2 w hws t ht
    · simp only [hprune, ↓reduceIte]
      have hval1 := searchVariant_valid h v initBest.cost (remLB v) (initState v) [] initBest rfl hinit
      have hopt1 := searchVariant_optimal h v initBest.cost (remLB v) hvRem (initState v) [] initBest
        (wf_initState hvValid) rfl hinit (Nat.le_refl _)
      have hrest := ih _ hval1.1 hvsValid hvsLB hvsRem
      simp only [searchAllVariants] at hrest
      refine ⟨hrest.1, Nat.le_trans hrest.2.1 hval1.2.1, ?_⟩
      intro w hw t ht
      simp only [List.mem_cons] at hw
      rcases hw with hweq | hws
      · subst hweq
        have hle1 : (searchVariant h w initBest.cost (remLB w) (initState w) [] initBest).cost ≤ deltaTime t := by
          simpa [initState] using hopt1 t ht
        exact Nat.le_trans hrest.2.1 hle1
      · exact hrest.2.2 w hws t ht

/-- Candidate-family global optimality (closes Astra Phase-1 review blocker #1):
    when `initBest.variant ∈ variants`, the returned plan is guaranteed to belong to `variants`
    and achieve the exact minimum makespan across all legal schedules of all variants in `variants`. -/
theorem searchAllVariants_optimal_in_family (h : Hardware)
    (varLB : Variant h → Nat) (remLB : (v : Variant h) → State → Nat)
    (variants : List (Variant h)) (initBest : PlanResult h)
    (hinit : ValidResult h initBest)
    (hin : initBest.variant ∈ variants)
    (hvalid : ∀ v ∈ variants, ValidVariant v)
    (hvarLB : ∀ v ∈ variants, ValidVarLB h v (varLB v))
    (hremLB : ∀ v ∈ variants, ValidRemLB h v (remLB v)) :
    let res := searchAllVariants h varLB remLB variants initBest
    res.variant ∈ variants ∧ ValidResult h res ∧ res.cost ≤ initBest.cost ∧
    (∀ v ∈ variants, ∀ t : List Cmd, LegalPlan h v t → res.cost ≤ deltaTime t) := by
  dsimp only
  have hopt := searchAllVariants_optimal h varLB remLB variants initBest hinit hvalid hvarLB hremLB
  refine ⟨?_, hopt.1, hopt.2.1, hopt.2.2⟩
  rcases searchAllVariants_origin h varLB remLB variants initBest hinit with he | hm
  · exact he ▸ hin
  · exact hm

/-- Kernel-checked optimality of `searchVariant` on `fourActVar` starting from a suboptimal
    incumbent of cost 6: proves exact returned cost = 4 via `searchVariant_valid`,
    `searchVariant_optimal`, and `four_action_tight` (ZERO `native_decide`, ZERO axioms). -/
def fourActSuboptTrace : List Cmd :=
  [.tick1, .tick1] ++ fourActOptTrace

theorem searchVariant_fourAct_finds_4 :
    let initRes : PlanResult (H0 0 0) := { variant := fourActVar, trace := fourActSuboptTrace, cost := 6 }
    (searchVariant (H0 0 0) fourActVar 6 (remWorkLB (H0 0 0) fourActVar)
      (initState fourActVar) [] initRes).cost = 4 := by
  intro initRes
  have hinitVal : ValidResult (H0 0 0) initRes := ⟨legalPlan_of_check (by decide), rfl⟩
  have hval := searchVariant_valid (H0 0 0) fourActVar 6 (remWorkLB (H0 0 0) fourActVar)
    (initState fourActVar) [] initRes rfl hinitVal
  have hopt := searchVariant_optimal (H0 0 0) fourActVar 6 (remWorkLB (H0 0 0) fourActVar)
    (remWorkLB_valid (H0 0 0) fourActVar) (initState fourActVar) [] initRes
    (wf_initState validVariant_fourActVar) rfl hinitVal (Nat.le_refl 6)
  have h4 := four_action_tight
  -- Upper bound: res.cost ≤ 4 (since fourActOptTrace is a legal plan with deltaTime = 4)
  have hle4 : (searchVariant (H0 0 0) fourActVar 6 (remWorkLB (H0 0 0) fourActVar)
      (initState fourActVar) [] initRes).cost ≤ 4 := by
    have := hopt fourActOptTrace h4.1
    simpa [initState, h4.2.1] using this
  -- Lower bound: 4 ≤ res.cost (since res is a valid legal plan for fourActVar)
  have hvar_eq : (searchVariant (H0 0 0) fourActVar 6 (remWorkLB (H0 0 0) fourActVar)
      (initState fourActVar) [] initRes).variant = fourActVar := by
    rcases hval.2.2 with h1 | h2
    · exact h1
    · exact h2
  have hge4 : 4 ≤ (searchVariant (H0 0 0) fourActVar 6 (remWorkLB (H0 0 0) fourActVar)
      (initState fourActVar) [] initRes).cost := by
    rcases hval.1 with ⟨hleg, hcost⟩
    rw [hvar_eq] at hleg
    have hlb := (h4.2.2 _ hleg).2.2
    omega
  omega

/-! ### 5. Astra's 2×2 matrix `(10, 12, 13, 6)` coordinate-descent counterexample -/

section CoordDescent2x2

def cost2x2 : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 10
  | ⟨0, _⟩, ⟨1, _⟩ => 12
  | ⟨1, _⟩, ⟨0, _⟩ => 13
  | ⟨1, _⟩, ⟨1, _⟩ => 6

/-- Single-coordinate strictly improving step from `(r, c)`. -/
def coordStep (r c : Fin 2) : Fin 2 × Fin 2 :=
  let r' : Fin 2 := ⟨1 - r.val, by omega⟩
  let c' : Fin 2 := ⟨1 - c.val, by omega⟩
  if cost2x2 r' c < cost2x2 r c then (r', c)
  else if cost2x2 r c' < cost2x2 r c then (r, c')
  else (r, c)

/-- Row-family Branch-and-Bound given any row lower bound `lb : Fin 2 → Nat`. -/
def bnb2x2 (lb : Fin 2 → Nat) : Nat :=
  let inc0 := cost2x2 0 0
  let inc1 := if lb 0 ≥ inc0 then inc0
              else min inc0 (min (cost2x2 0 0) (cost2x2 0 1))
  if lb 1 ≥ inc1 then inc1
  else min inc1 (min (cost2x2 1 0) (cost2x2 1 1))

/-- Counterexample (Astra §3):
    1. Coordinate-wise improving search from `(0, 0)` is a fixed point at cost `10 > 6`;
    2. For EVERY valid family lower bound `lb` (`∀ r c, lb r ≤ cost2x2 r c`),
       row 1 satisfies `lb 1 ≤ 6 < 10`, cannot be pruned, and B&B returns the global optimum `6`. -/
theorem counterexample_coord_descent_2x2 :
    coordStep 0 0 = (0, 0) ∧
    cost2x2 0 0 = 10 ∧
    cost2x2 1 1 = 6 ∧
    (∀ lb : Fin 2 → Nat, (∀ r c, lb r ≤ cost2x2 r c) → bnb2x2 lb = 6) := by
  refine ⟨by decide, rfl, rfl, ?_⟩
  intro lb hvalid
  have hlb1 : lb 1 ≤ 6 := hvalid 1 1
  have hc00 : cost2x2 0 0 = 10 := rfl
  have hc01 : cost2x2 0 1 = 12 := rfl
  have hc10 : cost2x2 1 0 = 13 := rfl
  have hc11 : cost2x2 1 1 = 6 := rfl
  simp only [bnb2x2, hc00, hc01, hc10, hc11]
  by_cases h0 : lb 0 ≥ 10
  · simp only [h0, ↓reduceIte]
    have hnot1 : ¬(lb 1 ≥ 10) := by omega
    simp only [hnot1, ↓reduceIte]
    decide
  · simp only [h0, ↓reduceIte]
    have hmin0 : min 10 (min 10 12) = 10 := by decide
    rw [hmin0]
    have hnot1 : ¬(lb 1 ≥ 10) := by omega
    simp only [hnot1, ↓reduceIte]
    decide

end CoordDescent2x2

/-! ### 6. All-schedule boundary dominance (Astra Phase-1 review + parametric pipelinedTrace_legal) -/

section AllScheduleBoundaryDominance

/-- Universal DMA work lower bound for `pipelinedVariant n d hd`:
    EVERY legal schedule requires at least `n * d` ticks. -/
theorem pipeline_dma_work (n d : Nat) (hd : 0 < d) (t : List Cmd)
    (ht : LegalPlan (H0 0 (4 * n)) (pipelinedVariant n d hd) t) :
    n * d ≤ deltaTime t := by
  let v := pipelinedVariant n d hd
  let ids := (List.range n).map (fun i => 3 * i + 1)
  have hnd : ids.Nodup :=
    List.Pairwise.map (fun i : Nat => 3 * i + 1) (fun a b hn he => hn (by omega)) List.nodup_range
  have hdma : ∀ a ∈ ids, ∃ ha : a < v.numActs,
      (v.acts ⟨a, ha⟩).eng = .dma ∧ (v.acts ⟨a, ha⟩).dur = d := by
    intro a ha
    rcases List.mem_map.mp ha with ⟨i, hi, rfl⟩
    have hi' := List.mem_range.mp hi
    have hm : (3 * i + 1) % 3 = 1 := by omega
    have hlt : 3 * i + 1 < v.numActs := by change 3 * i + 1 < 3 * n; omega
    exact ⟨hlt, by simp [v, pipelinedVariant, hm]⟩
  have hwork := work_bound (v := v) (validVariant_pipelinedVariant n d hd) .dma ids hnd
    (fun a ha => by rcases hdma a ha with ⟨hlt, heng, _⟩; exact ⟨hlt, heng⟩) t ht
  have heq : totalDur v ids = n * d := by
    unfold totalDur
    have hmap : ids.map (fun a => if ha : a < v.numActs then (v.acts ⟨a, ha⟩).dur else 0) =
        List.replicate ids.length d := by
      apply List.map_eq_replicate_iff.mpr
      intro a ha
      rcases hdma a ha with ⟨hlt, _, hdur⟩
      simpa [hlt] using hdur
    rw [hmap, List.sum_replicate_nat]
    simp [ids]
  rw [← heq]
  change totalDur v ids ≤ 1 * deltaTime t at hwork
  simpa only [Nat.one_mul] using hwork

/-- Universal MAT work lower bound for `localVariant n`:
    EVERY legal schedule requires at least `6 * n` ticks. -/
theorem local_mat_work (n : Nat) (t : List Cmd)
    (ht : LegalPlan (H0 0 (4 * n)) (localVariant n) t) :
    6 * n ≤ deltaTime t := by
  let v := localVariant n
  let ids := List.range (2 * n)
  have hmat : ∀ a ∈ ids, ∃ ha : a < v.numActs,
      (v.acts ⟨a, ha⟩).eng = .mat ∧ (v.acts ⟨a, ha⟩).dur = 3 := by
    intro a ha
    have hlt : a < v.numActs := List.mem_range.mp ha
    refine ⟨hlt, ?_⟩
    by_cases he : a % 2 = 0
    · simp [v, localVariant, he]
    · simp [v, localVariant, he]
  have hwork := work_bound (v := v) (validVariant_localVariant n) .mat ids List.nodup_range
    (fun a ha => by rcases hmat a ha with ⟨hlt, heng, _⟩; exact ⟨hlt, heng⟩) t ht
  have heq : totalDur v ids = 6 * n := by
    unfold totalDur
    have hmap : ids.map (fun a => if ha : a < v.numActs then (v.acts ⟨a, ha⟩).dur else 0) =
        List.replicate ids.length 3 := by
      apply List.map_eq_replicate_iff.mpr
      intro a ha
      rcases hmat a ha with ⟨hlt, _, hdur⟩
      simpa [hlt] using hdur
    rw [hmap, List.sum_replicate_nat]
    simp only [ids, List.length_range]
    omega
  rw [← heq]
  change totalDur v ids ≤ 1 * deltaTime t at hwork
  simpa only [Nat.one_mul] using hwork

/-- Slow-DMA regime (`d ≥ 7`, all `n ≥ 1`): `localTrace n` strictly beats EVERY legal schedule
    of `pipelinedVariant n d`. -/
theorem slow_dma_no_reversal (n d : Nat) (hn : 1 ≤ n) (hd7 : 7 ≤ d) :
    LegalPlan (H0 0 (4 * n)) (localVariant n) (localTrace n) ∧
    ∀ t, LegalPlan (H0 0 (4 * n)) (pipelinedVariant n d (by omega)) t →
      deltaTime (localTrace n) < deltaTime t := by
  refine ⟨localTrace_legal n, ?_⟩
  intro t ht
  have hwork := pipeline_dma_work n d (by omega) t ht
  have hmul : n * 7 ≤ n * d := Nat.mul_le_mul_left n hd7
  rw [deltaTime_localTrace]
  omega

/-- Fast-DMA (`d = 2`) full parametric crossover across ALL schedules:
    - For `n = 1`: `localTrace 1` (6 ticks) strictly beats EVERY legal schedule of `pipelinedVariant 1 2` (≥ 8);
    - For EVERY `n ≥ 2`: `pipelinedTrace n 2` (`3*n + 5` ticks) is legal and strictly beats EVERY legal
      schedule of `localVariant n` (`≥ 6*n`). -/
theorem fast_dma_crossover :
    (LegalPlan (H0 0 4) (localVariant 1) (localTrace 1) ∧
      ∀ t, LegalPlan (H0 0 4) (pipelinedVariant 1 2 (by decide)) t →
        deltaTime (localTrace 1) < deltaTime t) ∧
    (∀ n ≥ 2,
      LegalPlan (H0 0 (4 * n)) (pipelinedVariant n 2 (by decide)) (pipelinedTrace n 2) ∧
      ∀ t, LegalPlan (H0 0 (4 * n)) (localVariant n) t →
        deltaTime (pipelinedTrace n 2) < deltaTime t) := by
  refine ⟨⟨localTrace_legal 1, ?_⟩, ?_⟩
  · intro t ht
    have hc : IsChain (pipelinedVariant 1 2 (by decide)) [0, 1, 2] :=
      .cons 0 1 [2] (by decide) (by decide) (by decide)
        (.cons 1 2 [] (by decide) (by decide) (by decide) (.single 2 (by decide)))
    have hbound := chain_bound (validVariant_pipelinedVariant 1 2 (by decide)) hc t ht
    change 8 ≤ deltaTime t at hbound
    change 6 < deltaTime t
    omega
  · intro n hn
    refine ⟨pipelinedTrace_legal n 2 (by omega) (by decide), ?_⟩
    intro t ht
    have hwork := local_mat_work n t ht
    rw [deltaTime_pipelinedTrace]
    simp only [pipelinedMakespan]
    have hm : max 3 2 = 3 := by decide
    rw [hm]
    omega

end AllScheduleBoundaryDominance

end RecursiveFuser
