import RecursiveFuser.FusionBudget

namespace RecursiveFuser.FusionBudget.BudgetPrice

/-- Integer price on a complete score. The peak coordinate is already the
maximum over its stages. Natural subtraction charges only for overflow. -/
def bill (cap rate : Nat) (v : Score) := v.traffic + rate * (v.peak - cap)

def BudgetOpt (reach : Score → Prop) (cap : Nat) (v : Score) : Prop :=
  reach v ∧ v.peak ≤ cap ∧ ∀ w, reach w → w.peak ≤ cap → v.traffic ≤ w.traffic

def PenalizedOpt (reach : Score → Prop) (cap rate : Nat) (v : Score) : Prop :=
  reach v ∧ ∀ w, reach w → bill cap rate v ≤ bill cap rate w

theorem bill_of_fits {cap rate : Nat} {v : Score} (fits : v.peak ≤ cap) :
    bill cap rate v = v.traffic := by simp [bill, Nat.sub_eq_zero_of_le fits]

/-- A bound on each one-unit improvement bounds the improvement over an
arbitrary interval, including gaps between attainable peaks. -/
theorem telescope (V : Nat → Nat) {lo jump cap : Nat}
    (step : ∀ b, lo ≤ b → V b ≤ V (b + 1) + jump) (hcap : lo ≤ cap) (extra : Nat) :
    V cap ≤ V (cap + extra) + jump * extra := by
  induction extra with
  | zero => simp
  | succ n ih =>
    have h := step (cap + n) (by omega)
    rw [Nat.mul_succ]
    change V cap ≤ V (cap + n + 1) + (jump * n + jump)
    omega

/-- Strictly exceeding the maximum one-unit decrease makes every overflowing
score more expensive than the feasible optimum. -/
theorem overflow_loses {reach : Score → Prop} {V : Nat → Nat} {lo jump cap rate : Nat}
    (lower : ∀ b, lo ≤ b → ∀ v, reach v → v.peak ≤ b → V b ≤ v.traffic)
    (step : ∀ b, lo ≤ b → V b ≤ V (b + 1) + jump)
    (hcap : lo ≤ cap) (expensive : jump < rate) {v : Score} (hv : reach v)
    (overflow : cap < v.peak) : V cap < bill cap rate v := by
  have bound := telescope V step hcap (v.peak - cap)
  have cancel : cap + (v.peak - cap) = v.peak := by omega
  rw [cancel] at bound
  have best := lower v.peak (by omega) v hv (by omega)
  have slope := Nat.mul_lt_mul_of_pos_right expensive (show 0 < v.peak - cap by omega)
  unfold bill
  omega

/-- The hard-budget and overflow-priced problems have the same set of optimal
scores, including ties, at each feasible cap covered by the value bound. -/
theorem penalizedOpt_iff {reach : Score → Prop} {V : Nat → Nat} {lo jump cap rate : Nat}
    (lower : ∀ b, lo ≤ b → ∀ v, reach v → v.peak ≤ b → V b ≤ v.traffic)
    (attained : ∃ w, reach w ∧ w.peak ≤ cap ∧ w.traffic = V cap)
    (step : ∀ b, lo ≤ b → V b ≤ V (b + 1) + jump)
    (hcap : lo ≤ cap) (expensive : jump < rate) (v : Score) :
    PenalizedOpt reach cap rate v ↔ BudgetOpt reach cap v := by
  obtain ⟨w, hw, fits, cost⟩ := attained
  constructor
  · rintro ⟨hv, minimal⟩
    have cmp := minimal w hw
    rw [bill_of_fits fits, cost] at cmp
    have good : v.peak ≤ cap := by
      apply Nat.le_of_not_gt
      intro over
      exact (Nat.not_lt_of_ge cmp) (overflow_loses lower step hcap expensive hv over)
    refine ⟨hv, good, ?_⟩
    intro u hu huFits
    simpa only [bill_of_fits good, bill_of_fits huFits] using minimal u hu
  · rintro ⟨hv, good, minimal⟩
    refine ⟨hv, ?_⟩
    intro u hu
    rw [bill_of_fits good]
    by_cases huFits : u.peak ≤ cap
    · rw [bill_of_fits huFits]
      exact minimal u hu huFits
    · have best := minimal w hw fits
      rw [cost] at best
      exact Nat.le_trans best (Nat.le_of_lt (overflow_loses lower step hcap expensive hu (by omega)))

/-- When the next capacity attains a positive drop of size J, any rate at
most J lets a one-unit overflow tie or beat the constrained optimal value. -/
theorem sharp_at_jump {reach : Score → Prop} {V : Nat → Nat} {cap jump rate : Nat}
    (lower : ∀ v, reach v → v.peak ≤ cap → V cap ≤ v.traffic)
    (next : ∃ v, reach v ∧ v.peak ≤ cap + 1 ∧ v.traffic = V (cap + 1))
    (hit : V cap = V (cap + 1) + jump) (drop : 0 < jump) (cheap : rate ≤ jump) :
    ∃ v, reach v ∧ cap < v.peak ∧ bill cap rate v ≤ V cap := by
  obtain ⟨v, hv, fits, cost⟩ := next
  have over : cap < v.peak := by
    by_cases h : v.peak ≤ cap
    · have bound := lower v hv h
      omega
    · omega
  refine ⟨v, hv, over, ?_⟩
  have one : v.peak - cap = 1 := by omega
  simp [bill, one, cost, hit, cheap]

#print axioms telescope
#print axioms overflow_loses
#print axioms penalizedOpt_iff
#print axioms sharp_at_jump

end RecursiveFuser.FusionBudget.BudgetPrice
