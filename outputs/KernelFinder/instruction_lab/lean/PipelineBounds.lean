import PrecisionLattice
import ContractionTiling

namespace PipelineBounds
open PrecisionLattice

/-- One choice per stage, with additive byte cost and error proxy. -/
inductive Attains {α : Type} (offers : α → JointScore → Prop) : List α → JointScore → Prop
  | nil : Attains offers [] ⟨0, 0⟩
  | cons {b bs a t} : offers b a → Attains offers bs t → Attains offers (b :: bs) (a.add t)

abbrev Listed (options : List JointScore) (s : JointScore) := s ∈ options

/-- A stagewise reduction that covers each original choice also covers every complete plan. -/
theorem reduce_plan {offers : α → JointScore → Prop} (options : α → List JointScore)
    (cover : ∀ b a, offers b a → ∃ r ∈ options b, ParetoDom r a)
    {bs s} (plan : Attains offers bs s) :
    ∃ r, Attains Listed (bs.map options) r ∧ ParetoDom r s := by
  induction plan with
  | nil => exact ⟨_, .nil, paretoDom_refl _⟩
  | cons ha _ ih =>
    obtain ⟨r, hr, rc, re⟩ := cover _ _ ha
    obtain ⟨t, ht, tc, te⟩ := ih
    exact ⟨r.add t, .cons hr ht, Nat.add_le_add rc tc, Nat.add_le_add re te⟩

/-- Integer scaling for a nonnegative Lagrange multiplier p/q. -/
def weight (p q : Nat) (s : JointScore) := q * s.hwCost + p * s.err

theorem weight_mono (p q : Nat) {a b : JointScore} (h : ParetoDom a b) :
    weight p q a ≤ weight p q b :=
  Nat.add_le_add (Nat.mul_le_mul_left q h.1) (Nat.mul_le_mul_left p h.2)

private theorem weight_add (p q : Nat) (a b : JointScore) :
    weight p q (a.add b) = weight p q a + weight p q b := by
  simp only [weight, JointScore.add, Nat.mul_add]
  omega

theorem min_le_member {xs : List Nat} {x : Nat} (hx : x ∈ xs) :
    ∃ m, xs.min? = some m ∧ m ≤ x := by
  cases h : xs.min? with
  | none => simp [(List.min?_eq_none_iff.mp h)] at hx
  | some m => exact ⟨m, rfl, (List.min?_eq_some_iff.mp h).2 x hx⟩

/-- Each cached bound is the sum of the per-stage minimum weights of this suffix. -/
inductive Suffix where
  | done
  | stage (options : List JointScore) (bound : Nat) (tail : Suffix)

def Suffix.lower : Suffix → Nat
  | .done => 0
  | .stage _ lb _ => lb

def prepare (p q : Nat) : List (List JointScore) → Suffix
  | [] => .done
  | options :: bs =>
    let tail := prepare p q bs
    .stage options (((options.map (weight p q)).min?).getD 0 + tail.lower) tail

theorem suffix_admissible (p q : Nat) {bs s} (plan : Attains Listed bs s) :
    (prepare p q bs).lower ≤ weight p q s := by
  induction plan with
  | nil => exact Nat.zero_le _
  | @cons b bs a t ha _ ih =>
    obtain ⟨m, hm, hle⟩ := min_le_member (List.mem_map.mpr ⟨a, ha, rfl⟩ :
      weight p q a ∈ b.map (weight p q))
    simp only [prepare, Suffix.lower, hm, Option.getD_some, weight_add]
    exact Nat.add_le_add hle ih

/-- Project the suffix weight onto bytes at the remaining error budget. This is the
    integer ceiling used by A*. Nat subtraction also clips a negative lower bound to zero. -/
theorem suffix_bytes_admissible (p q budget : Nat) (hq : 0 < q) {bs s}
    (plan : Attains Listed bs s) (feasible : s.err ≤ budget) :
    ContractionTiling.ceilDiv ((prepare p q bs).lower - p * budget) q ≤ s.hwCost := by
  have hw := suffix_admissible p q plan
  have he := Nat.mul_le_mul_left p feasible
  unfold weight at hw
  have h : (prepare p q bs).lower - p * budget ≤ q * s.hwCost := by omega
  simp only [ContractionTiling.ceilDiv, Nat.ne_of_gt hq, ↓reduceIte]
  rw [Nat.div_le_iff_le_mul_add_pred hq]
  omega

/-- An integer lower bound excludes the rectangle ending one byte below it. -/
def checkDual (p q budget lower : Nat) (bs : List (List JointScore)) : Bool :=
  decide (0 < q) && (decide (lower = 0) ||
    decide (weight p q ⟨lower - 1, budget⟩ < (prepare p q bs).lower))

theorem checkDual_sound {p q budget lower bs} (checked : checkDual p q budget lower bs = true)
    {s} (plan : Attains Listed bs s) (feasible : s.err ≤ budget) : lower ≤ s.hwCost := by
  simp only [checkDual, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at checked
  rcases checked.2 with h | h
  · omega
  · apply Nat.le_of_not_gt
    intro cheaper
    have dom : ParetoDom s ⟨lower - 1, budget⟩ := ⟨by dsimp; omega, feasible⟩
    exact (Nat.not_lt_of_ge (Nat.le_trans (suffix_admissible p q plan) (weight_mono p q dom))) h

/-- Can a completion fit in the remaining byte/error rectangle? The weighted test
    excludes a whole subtree before splitting on the next stage. -/
def Suffix.canReach (p q : Nat) : Suffix → JointScore → Bool
  | .done, _ => true
  | .stage options lb tail, cap =>
    decide (lb ≤ weight p q cap) && options.any fun a =>
      paretoDomBool a cap && tail.canReach p q ⟨cap.hwCost - a.hwCost, cap.err - a.err⟩

theorem canReach_complete (p q : Nat) {bs s} (plan : Attains Listed bs s)
    {cap : JointScore} (fits : ParetoDom s cap) : (prepare p q bs).canReach p q cap = true := by
  induction plan generalizing cap with
  | nil => rfl
  | @cons b bs a t ha ht ih =>
    have lb := Nat.le_trans (suffix_admissible p q (.cons ha ht)) (weight_mono p q fits)
    obtain ⟨hc, he⟩ := fits
    simp only [JointScore.add] at hc he
    have haFit : ParetoDom a cap := ⟨by omega, by omega⟩
    have htFit : ParetoDom t ⟨cap.hwCost - a.hwCost, cap.err - a.err⟩ := ⟨by dsimp; omega, by dsimp; omega⟩
    simp only [prepare, Suffix.canReach, Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true]
    exact ⟨lb, a, ha, (paretoDomBool_iff _ _).mpr haFit, ih htFit⟩

def noCheaper (p q budget cost : Nat) (bs : List (List JointScore)) : Bool :=
  decide (cost = 0) || !(prepare p q bs).canReach p q ⟨cost - 1, budget⟩

theorem noCheaper_sound {p q budget cost bs} (checked : noCheaper p q budget cost bs = true)
    {s} (plan : Attains Listed bs s) (feasible : s.err ≤ budget) : cost ≤ s.hwCost := by
  apply Nat.le_of_not_gt
  intro cheaper
  have dom : ParetoDom s ⟨cost - 1, budget⟩ := ⟨by dsimp; omega, feasible⟩
  have h := canReach_complete p q plan dom
  simp [noCheaper, h, show cost ≠ 0 by omega] at checked

end PipelineBounds
