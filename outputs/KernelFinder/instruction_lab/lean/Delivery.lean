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

end Delivery
