/- End-to-end comparisons by cross products. Durations and delivered work
   refer to one measurement boundary. No assumption about a kernel's causal effect. -/
namespace Hot32Delivery

-- A strict throughput win iff delivery ratio exceeds wall-time ratio.
-- Clear the two step denominators; no rounding or division.
theorem win_iff (dg dc tg tc sg sc : Nat) (hg : 0 < sg) (hc : 0 < sc) :
    dg * tc < dc * tg ↔
    (tc * sg) * (dg * sc) < (dc * sg) * (tg * sc) := by
  rw [show tc * sg * (dg * sc) = dg * tc * (sg * sc) by ac_rfl,
      show dc * sg * (tg * sc) = dc * tg * (sg * sc) by ac_rfl]
  exact (Nat.mul_lt_mul_right (Nat.mul_pos hg hc)).symm

-- D/S = ((drafts+accepted)/drafts) * (D*drafts/(S*(drafts+accepted))).
-- Equality after clearing strictly positive denominators.
theorem factor (d s q a : Nat) :
    d * (q * (s * (q + a))) = ((q + a) * (d * q)) * s := by ac_rfl

-- Monotonicity of a comparison inside one joint box. A and O are scaled
-- to common positive denominators on each axis. T is wall time, not saving.
theorem corner (a₀ a o₀ o t₁ t k l : Nat)
    (ha : a₀ ≤ a) (ho : o₀ ≤ o) (ht : t ≤ t₁)
    (h : t₁ * l < a₀ * o₀ * k) : t * l < a * o * k := by
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ ht)
    (Nat.lt_of_lt_of_le h (Nat.mul_le_mul_right _ (Nat.mul_le_mul ha ho)))

theorem all_iff_low (al ah ol oh tl th k l : Nat)
    (ha : al ≤ ah) (ho : ol ≤ oh) (ht : tl ≤ th) :
    (∀ a o t, al ≤ a → a ≤ ah → ol ≤ o → o ≤ oh → tl ≤ t → t ≤ th →
      t * l < a * o * k) ↔ th * l < al * ol * k := by
  constructor
  · intro h
    exact h al ol th (Nat.le_refl _) ha (Nat.le_refl _) ho ht (Nat.le_refl _)
  · intro h a o t h₁ _ h₂ _ _ h₃
    exact corner _ _ _ _ _ _ _ _ h₁ h₂ h₃ h

theorem any_iff_high (al ah ol oh tl th k l : Nat)
    (ha : al ≤ ah) (ho : ol ≤ oh) (ht : tl ≤ th) :
    (∃ a o t, al ≤ a ∧ a ≤ ah ∧ ol ≤ o ∧ o ≤ oh ∧ tl ≤ t ∧ t ≤ th ∧
      t * l < a * o * k) ↔ tl * l < ah * oh * k := by
  constructor
  · rintro ⟨a, o, t, _, h₁, _, h₂, h₃, _, h⟩
    exact corner _ _ _ _ _ _ _ _ h₁ h₂ h₃ h
  · exact fun h => ⟨ah, oh, tl, ha, Nat.le_refl _, ho, Nat.le_refl _, Nat.le_refl _, ht, h⟩

-- A real counterexample from first/evidence, pooled with 196608 tokens each.
theorem first_B :
    327264000 * 4650 < 324152000 * 4766 ∧
    196608 * 324152000 < 196608 * 327264000 := by decide

-- The second B has even higher pooled acceptance AND lower time per step.
-- Its delivered work per step falls further. Equal total work takes longer.
theorem rematch_B :
    (46499 + 150437) * 46248 < (46248 + 150715) * 46499 ∧
    319267000 * 4533 < 317307000 * 4655 ∧
    196608 * 317307000 < 196608 * 319267000 := by decide

-- A wins wall throughput despite spending MORE time per reported step.
theorem rematch_A :
    317307000 * 4506 < 315679000 * 4533 ∧
    196608 * 315679000 < 196608 * 317307000 := by decide

end Hot32Delivery
