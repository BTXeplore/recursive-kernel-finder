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

-- Adapted from Gemini's 8d29c02. A counter factorization only.
-- The finite-window occupancy interpretation requires independent interval evidence.
-- Two-factor decomposition: Y = (T / W) * (W / D) = mu * N_eff,
-- where W is the prefill + decode counter sum and D is wall time.
-- Clearing strictly positive denominators Wg, Wc gives an exact cross-product iff.
theorem counter_factor_win_iff (tg tc wg wc dg dc : Nat) (hwg : 0 < wg) (hwc : 0 < wc) :
    tg * dc < tc * dg ↔
    (tg * wc) * (wg * dc) < (tc * wg) * (wc * dg) := by
  rw [show (tg * wc) * (wg * dc) = (tg * dc) * (wg * wc) by ac_rfl,
      show (tc * wg) * (wc * dg) = (tc * dg) * (wg * wc) by ac_rfl]
  exact (Nat.mul_lt_mul_right (Nat.mul_pos hwg hwc)).symm

-- Under equal total work (tg = tc > 0), higher per-slot throughput (wc < wg)
-- together with a wall loss implies a falling counter ratio.
theorem faster_counter_slower_wall (t wg wc dg dc : Nat) (ht : 0 < t)
    (hmu : wc < wg) (hwall : dg < dc) :
    t * wc < t * wg ∧ wc * dg < wg * dc ∧ t * dg < t * dc :=
  ⟨Nat.mul_lt_mul_of_pos_left hmu ht,
   Nat.mul_lt_mul_of_lt_of_lt hmu hwall,
   Nat.mul_lt_mul_of_pos_left hwall ht⟩

-- Helper algebraic identity for affine two-regime batch stratification.
private theorem two_regime_gap (a b p q : Nat) (hab : b < a) (hpq : p < q) :
    a * p + b * q < a * q + b * p := by
  have h1 : 0 < a - b := Nat.sub_pos_of_lt hab
  have h2 : 0 < q - p := Nat.sub_pos_of_lt hpq
  have hpos : 0 < (a - b) * (q - p) := Nat.mul_pos h1 h2
  have heq : (a * p + b * q) + (a - b) * (q - p) = a * q + b * p := by
    have ha : b + (a - b) = a := Nat.add_sub_of_le (Nat.le_of_lt hab)
    have hq : p + (q - p) = q := Nat.add_sub_of_le (Nat.le_of_lt hpq)
    calc
      (a * p + b * q) + (a - b) * (q - p)
          = (b + (a - b)) * p + b * (p + (q - p)) + (a - b) * (q - p) := by rw [ha, hq]
      _ = b * p + (a - b) * p + (b * p + b * (q - p)) + (a - b) * (q - p) := by
            rw [Nat.add_mul, Nat.mul_add]
      _ = (b * p + b * (q - p)) + ((a - b) * p + (a - b) * (q - p)) + b * p := by ac_rfl
      _ = b * (p + (q - p)) + (a - b) * (p + (q - p)) + b * p := by
            rw [← Nat.mul_add, ← Nat.mul_add]
      _ = (b + (a - b)) * q + b * p := by rw [hq, ← Nat.add_mul]
      _ = a * q + b * p := by rw [ha]
  omega

-- Composition effect with unchanged within-group rates:
-- Under identical hardware step time L(b) = l0 + c * b (l0 > 0, c > 0),
-- adding drain-tail steps (nl < nl') at lower active batch (bl < bh) with nh > 0
-- SIMULTANEOUSLY lowers:
--   (1) mean delivery per step O = B / S,
--   (2) mean wall time per step L = T / S (making step latency look faster!), AND
--   (3) wall throughput Y = B / T (because fixed overhead l0 > 0 amplifies tail loss).
theorem drain_tail_composition
    (nh nl nl' bh bl l0 c : Nat)
    (hnh : 0 < nh) (htail : nl < nl') (hbatch : bl < bh)
    (hl0 : 0 < l0) (hc : 0 < c) :
    let b  := nh * bh + nl  * bl
    let b' := nh * bh + nl' * bl
    let s  := nh + nl
    let s' := nh + nl'
    let t  := nh * (l0 + c * bh) + nl  * (l0 + c * bl)
    let t' := nh * (l0 + c * bh) + nl' * (l0 + c * bl)
    b' * s < b * s' ∧ t' * s < t * s' ∧ b' * t < b * t' := by
  dsimp only
  have hgap : bh * nl + bl * nl' < bh * nl' + bl * nl :=
    two_regime_gap bh bl nl nl' hbatch htail
  have hnh_gap : nh * (bh * nl + bl * nl') < nh * (bh * nl' + bl * nl) :=
    Nat.mul_lt_mul_of_pos_left hgap hnh
  refine ⟨?_, ?_, ?_⟩
  · -- (1) O' < O: b' * s < b * s'
    have h1 : (nh * bh + nl' * bl) * (nh + nl) =
        nh * nh * bh + nl' * nl * bl + nh * (bh * nl + bl * nl') := by
      simp only [Nat.add_mul, Nat.mul_add]; ac_rfl
    have h2 : (nh * bh + nl * bl) * (nh + nl') =
        nh * nh * bh + nl' * nl * bl + nh * (bh * nl' + bl * nl) := by
      simp only [Nat.add_mul, Nat.mul_add]; ac_rfl
    rw [h1, h2]
    exact Nat.add_lt_add_left hnh_gap _
  · -- (2) L' < L: t' * s < t * s'
    have hc_gap : c * (nh * (bh * nl + bl * nl')) < c * (nh * (bh * nl' + bl * nl)) :=
      Nat.mul_lt_mul_of_pos_left hnh_gap hc
    have h1 : (nh * (l0 + c * bh) + nl' * (l0 + c * bl)) * (nh + nl) =
        (nh + nl') * (nh + nl) * l0 + c * (nh * nh * bh + nl' * nl * bl) +
        c * (nh * (bh * nl + bl * nl')) := by
      simp only [Nat.add_mul, Nat.mul_add]; ac_rfl
    have h2 : (nh * (l0 + c * bh) + nl * (l0 + c * bl)) * (nh + nl') =
        (nh + nl') * (nh + nl) * l0 + c * (nh * nh * bh + nl' * nl * bl) +
        c * (nh * (bh * nl' + bl * nl)) := by
      simp only [Nat.add_mul, Nat.mul_add]; ac_rfl
    rw [h1, h2]
    exact Nat.add_lt_add_left hc_gap _
  · -- (3) Y' < Y: b' * t < b * t'
    have hl0_gap : l0 * (nh * (bh * nl + bl * nl')) < l0 * (nh * (bh * nl' + bl * nl)) :=
      Nat.mul_lt_mul_of_pos_left hnh_gap hl0
    have h1 : (nh * bh + nl' * bl) * (nh * (l0 + c * bh) + nl * (l0 + c * bl)) =
        l0 * (nh * nh * bh + nl' * nl * bl) +
        c * ((nh * bh + nl' * bl) * (nh * bh + nl * bl)) +
        l0 * (nh * (bh * nl + bl * nl')) := by
      simp only [Nat.add_mul, Nat.mul_add]; ac_rfl
    have h2 : (nh * bh + nl * bl) * (nh * (l0 + c * bh) + nl' * (l0 + c * bl)) =
        l0 * (nh * nh * bh + nl' * nl * bl) +
        c * ((nh * bh + nl' * bl) * (nh * bh + nl * bl)) +
        l0 * (nh * (bh * nl' + bl * nl)) := by
      simp only [Nat.add_mul, Nat.mul_add]; ac_rfl
    rw [h1, h2]
    exact Nat.add_lt_add_left hl0_gap _

-- Exact rematch counter witness (microseconds pooled across 4 rounds = 196608 tokens):
--   Gold v21 : D_g = 317,307,000 us, W_g = 3,345,790,000 us (mu = 58.76, N_eff = 10.544)
--   Pure A   : D_a = 315,679,000 us, W_a = 3,329,117,000 us (mu = 59.06, N_eff = 10.546)
--   RKF B    : D_b = 319,267,000 us, W_b = 3,298,867,000 us (mu = 59.60, N_eff = 10.333)
-- RKF B has a higher T/W ratio than both v21 and Pure A,
-- yet loses wall throughput to v21. No causal attribution follows.
theorem rematch_B_counter_reversal :
    3298867000 < 3329117000 ∧
    3329117000 < 3345790000 ∧
    3298867000 * 317307000 < 3345790000 * 319267000 ∧
    317307000 < 319267000 := by decide

end Hot32Delivery
