/- Accounting on a closed output cohort. A slot is a capacity unit in a
   reported output iteration. There is no claim about GPU/NPU utilization. -/
namespace Delivery

theorem slots (capacity steps cut frontLive tailLive events : Nat)
    (h₁ : frontLive ≤ capacity * cut)
    (h₂ : tailLive ≤ capacity * (steps - cut))
    (h₃ : events ≤ frontLive + tailLive) (hcut : cut ≤ steps) :
    events + (frontLive + tailLive - events) +
      (capacity * cut - frontLive) +
      (capacity * (steps - cut) - tailLive) = capacity * steps := by
  have h : capacity * cut + capacity * (steps - cut) = capacity * steps := by
    rw [← Nat.mul_add, Nat.add_sub_of_le hcut]
  omega

-- The split is unique for fixed counts, even when the number of draft
-- trials does not equal the number of positive request deliveries.
theorem draft_split (w s₁ s₂ d₁ d₂ : Int) :
    w*(s₂-s₁) = (d₂-d₁) + ((w*s₂-d₂) - (w*s₁-d₁)) := by
  rw [Int.mul_sub]
  omega

-- Maximum remaining request divided by the per-step cap, rounded upward.
theorem tail_iff (largest chunk steps : Nat) (h : 0 < chunk) :
    (largest + chunk - 1) / chunk ≤ steps ↔ largest ≤ steps * chunk := by
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul h, Nat.succ_mul]
  omega

theorem live_upper (remaining minRate steps : Nat)
    (h : 0 < minRate) (delivered : steps * minRate ≤ remaining) :
    steps ≤ remaining := by
  exact Nat.le_trans (Nat.le_mul_of_pos_right steps h) delivered

-- The paired difference from the earlier four-round hot32 rematch.
theorem aggregate_witness :
    (4655 - 4533 : Int) * 12 = (46248 - 46499 : Int) + (9612 - 7897 : Int) := by decide

-- Symmetric attribution of a duration change. Scale both step costs by a
-- common denominator first. The terms are algebraic, without causal meaning.
theorem wall_split (s₁ s₂ c₁ c₂ : Int) :
    2 * (c₂*s₂ - c₁*s₁) =
      (c₂ - c₁)*(s₂ + s₁) + (c₂ + c₁)*(s₂ - s₁) := by
  simp only [Int.sub_mul, Int.add_mul, Int.mul_add, Int.mul_sub]
  omega

-- With fixed work, a strict wall limit L and positive cost C in the same
-- integer units, equality loses. Clear rational denominators before using it.
theorem strict_budget (limit cost steps : Nat) (hl : 0 < limit) (hc : 0 < cost) :
    steps ≤ (limit - 1) / cost ↔ steps * cost < limit := by
  rw [Nat.le_div_iff_mul_le hc]
  omega

-- For nonpreemptive independent jobs released at time zero, any makespan T
-- has to fit the total work and the longest job. A witness attaining this
-- bound is optimal even if the search that produced it was restricted.
theorem packing_lower (work largest width time : Nat) (hw : 0 < width)
    (sum_bound : work ≤ time * width) (job_bound : largest ≤ time) :
    max largest ((work + width - 1) / width) ≤ time := by
  have hh := (tail_iff work width time hw).mpr sum_bound
  omega

theorem packing_optimal (work largest width time witness : Nat) (hw : 0 < width)
    (sum_bound : work ≤ time * width) (job_bound : largest ≤ time)
    (tight : witness = max largest ((work + width - 1) / width)) :
    witness ≤ time := by
  rw [tight]
  exact packing_lower work largest width time hw sum_bound job_bound

-- Subset recurrence underlying the integer work bound. A lane's jobs may
-- be listed in their original order when only their total cost matters.
def attainable : List Nat → Nat → Prop
  | [], t => t = 0
  | x :: xs, t => attainable xs t ∨ ∃ y, attainable xs y ∧ t = x + y

theorem sublist_load {lane work : List Nat} (h : lane.Sublist work) :
    attainable work lane.sum := by
  induction h with
  | slnil => rfl
  | cons _ _ ih => exact Or.inl ih
  | cons_cons _ _ ih => exact Or.inr ⟨_, ih, by simp⟩

theorem attainable_lower {lane work : List Nat} (h : lane.Sublist work)
    (lo hi first : Nat) (hl : lo ≤ lane.sum) (hu : lane.sum ≤ hi)
    (least : ∀ k, lo ≤ k → k ≤ hi → attainable work k → first ≤ k) :
    first ≤ lane.sum := least _ hl hu (sublist_load h)

-- Two observed rates scaled to integers. The sum of absolute errors
-- reaches the separation of the observations exactly on the closed interval.
theorem pair_loss (low high p : Int) (h : low ≤ high) :
    (p-low).natAbs + (p-high).natAbs = (high-low).natAbs ↔
      low ≤ p ∧ p ≤ high := by
  omega

end Delivery
