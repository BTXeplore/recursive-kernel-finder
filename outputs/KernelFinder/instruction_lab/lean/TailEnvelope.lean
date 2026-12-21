import Std

/-!
# Least-price choices on moving closed intervals

The price table is shared by all intervals. Its entries may be negative,
nonmonotone or tied. The least feasible index wins a price tie.
-/

namespace TailEnvelope

/-- A price minimum on `[l,u]` with a deterministic tie rule. -/
structure FirstMin (c : Nat → Int) (l u p : Nat) : Prop where
  bounds : l ≤ p ∧ p ≤ u
  cheapest : ∀ i, l ≤ i → i ≤ u → c p ≤ c i
  first : ∀ i, l ≤ i → i ≤ u → c i = c p → p ≤ i

variable {c : Nat → Int} {l u p l' u' p' : Nat}

/-- In the crossed order, both indices are legal replacements. Comparing
both ways forces equal prices. Each tie rule then bounds the other index. -/
theorem crossed_eq (hl : l' ≤ l) (hu : u' ≤ u)
    (hp : FirstMin c l u p) (hp' : FirstMin c l' u' p') (h : p ≤ p') :
    p = p' := by
  have h₁ := hp.bounds
  have h₂ := hp'.bounds
  have swap₁ : l ≤ p' ∧ p' ≤ u := by omega
  have swap₂ : l' ≤ p ∧ p ≤ u' := by omega
  have same : c p = c p' := Int.le_antisymm
    (hp.cheapest p' swap₁.1 swap₁.2) (hp'.cheapest p swap₂.1 swap₂.2)
  exact Nat.le_antisymm (hp.first p' swap₁.1 swap₁.2 same.symm)
    (hp'.first p swap₂.1 swap₂.2 same)

/-- Moving both interval endpoints weakly down cannot increase the choice. -/
theorem firstMin_mono (hl : l' ≤ l) (hu : u' ≤ u)
    (hp : FirstMin c l u p) (hp' : FirstMin c l' u' p') : p' ≤ p := by
  rcases Nat.le_total p' p with h | h
  · exact h
  · exact Nat.le_of_eq (crossed_eq hl hu hp hp' h).symm

theorem firstMin_unique (hp : FirstMin c l u p) (hq : FirstMin c l u p') :
    p = p' :=
  Nat.le_antisymm (firstMin_mono (Nat.le_refl l) (Nat.le_refl u) hq hp)
    (firstMin_mono (Nat.le_refl l) (Nat.le_refl u) hp hq)

theorem firstMin_singleton (c : Nat → Int) (i : Nat) : FirstMin c i i i := by
  refine ⟨⟨Nat.le_refl _, Nat.le_refl _⟩, ?_, ?_⟩
  · intro j h₁ h₂
    rw [Nat.le_antisymm h₁ h₂]
    exact Int.le_refl _
  · exact fun _ h _ _ => h

/-- Scan one additional right endpoint. Only a strict improvement replaces
the old minimizer, so ties preserve the leftmost index. -/
theorem firstMin_exists (c : Nat → Int) (l u : Nat) (hne : l ≤ u) :
    ∃ p, FirstMin c l u p := by
  induction u with
  | zero =>
    have : l = 0 := by omega
    subst l
    exact ⟨0, firstMin_singleton c 0⟩
  | succ u ih =>
    by_cases hs : l = u.succ
    · subst l
      exact ⟨u.succ, firstMin_singleton c _⟩
    obtain ⟨p, hp⟩ := ih (by omega)
    have hb := hp.bounds
    by_cases h : c u.succ < c p
    · refine ⟨u.succ, ⟨hne, Nat.le_refl _⟩, ?_, ?_⟩
      · intro i hi hj
        rcases Nat.eq_or_lt_of_le hj with rfl | hlt
        · exact Int.le_refl _
        · have := hp.cheapest i hi (by omega)
          omega
      · intro i hi hj heq
        by_cases hle : i ≤ u
        · have := hp.cheapest i hi hle
          omega
        · omega
    · refine ⟨p, ⟨hb.1, by omega⟩, ?_, ?_⟩
      · intro i hi hj
        rcases Nat.eq_or_lt_of_le hj with rfl | hlt
        · exact Int.le_of_not_gt h
        · exact hp.cheapest i hi (by omega)
      · intro i hi hj heq
        by_cases hle : i ≤ u
        · exact hp.first i hi hle heq
        · omega

/-- A feasible alternative can be coupled across steps. Pointwise lower
bounds still add, with each occurrence of a repeated step counted. -/
theorem sum_lower_bound {α : Type} (steps : List α) (lo hi best alt : α → Nat)
    (hbest : ∀ t ∈ steps, FirstMin c (lo t) (hi t) (best t))
    (halt : ∀ t ∈ steps, lo t ≤ alt t ∧ alt t ≤ hi t) :
    (steps.map fun t => c (best t)).sum ≤ (steps.map fun t => c (alt t)).sum := by
  induction steps with
  | nil => simp
  | cons t ts ih =>
    rw [List.forall_mem_cons] at hbest halt
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_le_add (hbest.1.cheapest _ halt.1.1 halt.1.2) (ih hbest.2 halt.2)

/-- Exactly n positive deliveries of at most k units each, totalling R. -/
def CanDeliver (k n R : Nat) : Prop :=
  ∃ xs : List Nat, xs.length = n ∧ xs.sum = R ∧ ∀ x ∈ xs, 1 ≤ x ∧ x ≤ k

private theorem delivery_bounds (k : Nat) (xs : List Nat)
    (h : ∀ x ∈ xs, 1 ≤ x ∧ x ≤ k) :
    xs.length ≤ xs.sum ∧ xs.sum ≤ k * xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.forall_mem_cons] at h
    have := ih h.2
    rw [List.length_cons, List.sum_cons, Nat.mul_succ]
    omega

/-- Reserve as much as possible for the remaining n steps, while leaving
at least one unit for the first step. This also covers zero steps or capacity. -/
theorem canDeliver_iff (k n R : Nat) : CanDeliver k n R ↔ n ≤ R ∧ R ≤ k * n := by
  constructor
  · rintro ⟨xs, rfl, rfl, h⟩
    exact delivery_bounds k xs h
  · intro h
    induction n generalizing R with
    | zero =>
      have hR : R = 0 := by simpa using h.2
      exact ⟨[], rfl, hR.symm, by simp⟩
    | succ n ih =>
      rw [Nat.mul_succ] at h
      have hk : 1 ≤ k := by
        by_cases hz : k = 0
        · subst k
          simp only [Nat.zero_mul, Nat.add_zero] at h
          omega
        · omega
      have hcap : n ≤ k * n := by simpa using Nat.mul_le_mul_right n hk
      let tail := min (R - 1) (k * n)
      have ht : n ≤ tail ∧ tail ≤ k * n := by unfold tail; omega
      obtain ⟨xs, hlen, hsum, hlegal⟩ := ih (R := tail) ht
      refine ⟨(R - tail) :: xs, ?_, ?_, ?_⟩
      · rw [List.length_cons, hlen]
      · rw [List.sum_cons, hsum]
        unfold tail
        omega
      · rw [List.forall_mem_cons]
        refine ⟨?_, hlegal⟩
        unfold tail
        omega

/-- Count rounds at a single distinguished width, in an integer sum. -/
def visits {α : Type} (steps : List α) (width : α → Nat) (j : Nat) : Int :=
  (steps.map fun t => if width t = j then (1 : Int) else 0).sum

/-- Charge a penalty at j, subtract the savings at every other width. -/
def delta (credit : Nat → Int) (j : Nat) (penalty : Int) (k : Nat) : Int :=
  (if k = j then penalty else 0) - credit k

theorem delta_sum {α : Type} (steps : List α) (width : α → Nat)
    (credit : Nat → Int) (j : Nat) (penalty : Int) :
    (steps.map fun t => delta credit j penalty (width t)).sum =
      penalty * visits steps width j - (steps.map fun t => credit (width t)).sum := by
  induction steps with
  | nil => simp [visits]
  | cons t ts ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    unfold visits
    simp only [List.map_cons, List.sum_cons, Int.mul_add]
    by_cases h : width t = j
    · simp only [delta, h, ite_true, Int.mul_one]
      omega
    · simp only [delta, h, ite_false, Int.mul_zero]
      omega

/-- All schedules pay at most the observed exposure times the penalty
minus the least possible credit. For one losing width set credit j = 0. -/
theorem single_width_bound {α : Type} (steps : List α) (lo hi best alt : α → Nat)
    (j : Nat) (penalty : Int)
    (hbest : ∀ t ∈ steps, FirstMin c (lo t) (hi t) (best t))
    (halt : ∀ t ∈ steps, lo t ≤ alt t ∧ alt t ≤ hi t) :
    (steps.map fun t => delta c j penalty (alt t)).sum ≤
      penalty * visits steps alt j - (steps.map fun t => c (best t)).sum := by
  rw [delta_sum]
  have h := sum_lower_bound steps lo hi best alt hbest halt
  omega

end TailEnvelope
