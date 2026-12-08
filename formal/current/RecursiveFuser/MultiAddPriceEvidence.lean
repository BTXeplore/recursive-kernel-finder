import RecursiveFuser.BudgetPrice
import RecursiveFuser.MultiAddBudgetEvidence

/-! Linear and overflow prices on the certified 5×17 MultiAdd root. A path
includes the layout and residency decisions in the original transition graph. -/
namespace MultiAddPriceEvidence

open RecursiveFuser.FusionBudget MultiAddBudgetEvidence BudgetPrice

abbrev Reach (v : Score) := Runs graph 0 root v
abbrev smallPeak : Score := ⟨2012, 352⟩
abbrev middle544 : Score := ⟨1842, 544⟩
abbrev middle608 : Score := ⟨1672, 608⟩
abbrev lowTraffic : Score := ⟨1332, 734⟩

private theorem root_table : points root = [smallPeak, middle544, middle608, lowTraffic] := rfl

private theorem frontier_real :
    Reach smallPeak ∧ Reach middle544 ∧ Reach middle608 ∧ Reach lowTraffic := by
  refine ⟨(cover root).real _ ?_, (cover root).real _ ?_, (cover root).real _ ?_,
    (cover root).real _ ?_⟩ <;> rw [root_table] <;> decide

private theorem bounds {v : Score} (hv : Reach v) :
    Dom smallPeak v ∨ Dom middle544 v ∨ Dom middle608 v ∨ Dom lowTraffic v := by
  obtain ⟨w, hw, h⟩ := (cover root).cover v hv
  rw [root_table] at hw
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
  rcases hw with rfl | rfl | rfl | rfl <;> simp [h]

/-- The value is used only for capacities at least 352. -/
private def value (b : Nat) : Nat :=
  if 734 ≤ b then 1332 else if 608 ≤ b then 1672 else if 544 ≤ b then 1842 else 2012

private theorem lower (b : Nat) (_ : 352 ≤ b) (v : Score) (hv : Reach v) (fits : v.peak ≤ b) :
    value b ≤ v.traffic := by
  have h := bounds hv
  simp only [Dom] at h
  unfold value
  split <;> (try split) <;> (try split) <;> omega

private theorem attained (b : Nat) (hb : 352 ≤ b) :
    ∃ w, Reach w ∧ w.peak ≤ b ∧ w.traffic = value b := by
  obtain ⟨s, m, n, l⟩ := frontier_real
  unfold value
  split
  · exact ⟨_, l, by assumption, rfl⟩
  split
  · exact ⟨_, n, by assumption, rfl⟩
  split
  · exact ⟨_, m, by assumption, rfl⟩
  · exact ⟨_, s, hb, rfl⟩

private theorem step (b : Nat) (_ : 352 ≤ b) : value b ≤ value (b + 1) + 340 := by
  simp only [value]
  split <;> (repeat' split) <;> omega

theorem feasible_iff (b : Nat) : (∃ v, Reach v ∧ v.peak ≤ b) ↔ 352 ≤ b := by
  constructor
  · rintro ⟨v, hv, fits⟩
    have h := bounds hv
    simp only [Dom] at h
    omega
  · intro hb
    exact ⟨_, frontier_real.1, hb⟩

/-- At each middle frontier point its traffic is optimal under its own hard cap. -/
theorem hard_middle_optima : BudgetOpt Reach 544 middle544 ∧ BudgetOpt Reach 608 middle608 :=
  ⟨⟨frontier_real.2.1, by decide, lower 544 (by decide)⟩,
   ⟨frontier_real.2.2.1, by decide, lower 608 (by decide)⟩⟩

/-- For a positive denominator, minimizing this integer expression minimizes
traffic plus the nonnegative rational rate num / den times peak bytes. -/
def price (den num : Nat) (v : Score) := den * v.traffic + num * v.peak

/-- The smaller-peak endpoint becomes cheaper at rate 340/191. -/
theorem endpoint_switch (den num : Nat) :
    (price den num smallPeak ≤ price den num lowTraffic ↔ 340 * den ≤ 191 * num) ∧
    (price den num smallPeak = price den num lowTraffic ↔ 340 * den = 191 * num) := by
  simp only [price]
  constructor <;> omega

/-- The two middle points never minimize any nonnegative linear price. -/
theorem middles_never_win {den : Nat} (positive : 0 < den) (num : Nat) :
    min (price den num smallPeak) (price den num lowTraffic) < price den num middle544 ∧
    min (price den num smallPeak) (price den num lowTraffic) < price den num middle608 := by
  simp only [price, Nat.min_def]
  split <;> constructor <;> omega

/-- The endpoint minimum is attained and bounds every complete path, including
paths whose scores are dominated and absent from the frontier. -/
theorem linear_minimum {den : Nat} (positive : 0 < den) (num : Nat) :
    (∃ v, Reach v ∧ price den num v = min (price den num smallPeak) (price den num lowTraffic)) ∧
    ∀ v, Reach v → min (price den num smallPeak) (price den num lowTraffic) ≤ price den num v := by
  constructor
  · rw [Nat.min_def]
    split
    · exact ⟨_, frontier_real.1, rfl⟩
    · exact ⟨_, frontier_real.2.2.2, rfl⟩
  · intro v hv
    have mono (w : Score) (h : Dom w v) : price den num w ≤ price den num v :=
      Nat.add_le_add (Nat.mul_le_mul_left den h.1) (Nat.mul_le_mul_left num h.2)
    rcases bounds hv with h | h | h | h
    · exact Nat.le_trans (Nat.min_le_left _ _) (mono _ h)
    · exact Nat.le_trans (Nat.le_of_lt (middles_never_win positive num).1) (mono _ h)
    · exact Nat.le_trans (Nat.le_of_lt (middles_never_win positive num).2) (mono _ h)
    · exact Nat.le_trans (Nat.min_le_right _ _) (mono _ h)

/-- Upper bounds on the best Lagrangian lower bound at 544 and 608 bytes,
expressed without division or truncated subtraction. Rate 340/191 attains both. -/
theorem tight_dual_bounds (den num : Nat) :
    191 * min (price den num smallPeak) (price den num lowTraffic) ≤ 319012 * den + (191 * 544) * num ∧
    191 * min (price den num smallPeak) (price den num lowTraffic) ≤ 297252 * den + (191 * 608) * num := by
  simp only [price, Nat.min_def]
  split <;> constructor <;> omega

theorem dual_attained :
    min (price 191 340 smallPeak) (price 191 340 lowTraffic) = 319012 + 544 * 340 ∧
    min (price 191 340 smallPeak) (price 191 340 lowTraffic) = 297252 + 608 * 340 := by decide

/-- At budget 733 the one-byte overflow is an actual global penalized
minimum for every integer rate at most 340. -/
theorem sharp_witness (rate : Nat) (hr : rate ≤ 340) : PenalizedOpt Reach 733 rate lowTraffic := by
  refine ⟨frontier_real.2.2.2, ?_⟩
  intro w hw
  have h := bounds hw
  simp only [Dom] at h
  simp only [bill, Nat.reduceSub, Nat.mul_one]
  by_cases big : 734 ≤ w.peak
  · have unit : 1 ≤ w.peak - 733 := by omega
    have prodBound := Nat.mul_le_mul_left rate unit
    simp only [Nat.mul_one] at prodBound
    omega
  · omega

theorem boundary_tie :
    PenalizedOpt Reach 733 340 middle608 ∧ PenalizedOpt Reach 733 340 lowTraffic := by
  have bad := sharp_witness 340 (by decide)
  exact ⟨⟨frontier_real.2.2.1, bad.2⟩, bad⟩

/-- 341 is the least uniform integer price preserving the full set of hard-cap
minimizers over all feasible budgets for this certified graph. -/
theorem uniform_exact_iff (rate : Nat) :
    (∀ b, 352 ≤ b → ∀ v, PenalizedOpt Reach b rate v ↔ BudgetOpt Reach b v) ↔ 341 ≤ rate := by
  constructor
  · intro eq
    apply Nat.le_of_not_gt
    intro small
    have bad := (eq 733 (by decide) _).mp (sharp_witness rate (by omega))
    exact (by decide : ¬ 734 ≤ 733) bad.2.1
  · intro hr b hb v
    exact penalizedOpt_iff lower (attained b hb) step hb hr v

#print axioms feasible_iff
#print axioms hard_middle_optima
#print axioms endpoint_switch
#print axioms middles_never_win
#print axioms linear_minimum
#print axioms tight_dual_bounds
#print axioms dual_attained
#print axioms sharp_witness
#print axioms boundary_tie
#print axioms uniform_exact_iff

end MultiAddPriceEvidence
