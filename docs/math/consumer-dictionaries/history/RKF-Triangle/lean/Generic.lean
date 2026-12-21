import Std

/-!
Simultaneous choice of two parameters for finitely many pairs of
rational linear forms. Only closure under u + t w is needed.
-/
namespace RKFLimit.Pencil

variable {U P : Type}

private theorem fresh (xs : List Rat) : ∃ t : Rat, ∀ x ∈ xs, x < t := by
  induction xs with
  | nil => exact ⟨0, by simp⟩
  | cons a xs ih =>
    obtain ⟨t,h⟩ := ih
    rcases Rat.le_total (a := a) (b := t) with h' | h'
    · refine ⟨t+1, ?_⟩
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · grind
      · have := h x hx
        grind
    · refine ⟨a+1, ?_⟩
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · grind
      · have := h x hx
        grind

/-- A single parameter meets every non-identically-zero constraint. -/
theorem generic (ps : List P) (base : U) (mix : U → Rat → U → U)
    (f : U → P → Rat) (lin : ∀ u t w p, f (mix u t w) p = f u p + t * f w p) :
    ∃ u, ∀ p ∈ ps, f u p = 0 → ∀ w, f w p = 0 := by
  induction ps with
  | nil => exact ⟨base,by simp⟩
  | cons p ps ih =>
    obtain ⟨u,hu⟩ := ih
    by_cases he : ∃ w, f w p ≠ 0
    · obtain ⟨w,hw⟩ := he
      let bad := fun q => -f u q / f w q
      obtain ⟨t,ht⟩ := fresh ((p::ps).map bad)
      refine ⟨mix u t w, ?_⟩
      intro q hq hf z
      rw [lin] at hf
      have zero : f w q = 0 := by
        apply Classical.byContradiction
        intro hn
        have ht' := ht (bad q) (List.mem_map.mpr ⟨q,hq,rfl⟩)
        have eq : t * f w q = -f u q := by grind
        have htq : t = bad q := by
          unfold bad
          rw [← eq, Rat.mul_div_cancel hn]
        exact Rat.lt_irrefl (htq ▸ ht')
      rcases List.mem_cons.mp hq with rfl | hq
      · exact False.elim (hw zero)
      · exact hu q hq (by grind) z
    · refine ⟨u, ?_⟩
      intro q hq hf w
      rcases List.mem_cons.mp hq with rfl | hq
      · exact Classical.byContradiction (fun h => he ⟨w,h⟩)
      · exact hu q hq hf w

#print axioms generic

private theorem cancel {a b c : Rat} (h : a ≠ 0) (he : b * a = c * a) : b = c := by
  have h' := congrArg (fun z => z / a) he
  simpa only [Rat.mul_div_cancel h] using h'

/-- Cramer's rule, including the proportional and all-zero cases. -/
theorem coordinates (x y a b s t : Rat)
    (hx : x = 0 → s = 0) (hy : y = 0 → t = 0)
    (hd : x*b - y*a = 0 → x*t - y*s = 0) :
    ∃ c e : Rat, s = c*x + e*a ∧ t = c*y + e*b := by
  by_cases hn : x*b - y*a = 0
  · have ht := hd hn
    by_cases hz : x = 0
    · have hs := hx hz
      by_cases h : y = 0
      · have ht' := hy h
        exact ⟨0,0,by grind,by grind⟩
      · have eq : t/y*y = t := Rat.div_mul_cancel h
        exact ⟨t/y,0,by grind,by grind⟩
    · have eq : s/x*x = s := Rat.div_mul_cancel hz
      exact ⟨s/x,0,by grind,cancel hz (by grind)⟩
  · let D := x*b-y*a
    let c := (s*b-t*a)/D
    let e := (x*t-y*s)/D
    have ec : c * D = s*b-t*a := Rat.div_mul_cancel hn
    have ee : e * D = x*t-y*s := Rat.div_mul_cancel hn
    refine ⟨c,e,cancel hn ?_,cancel hn ?_⟩ <;> unfold D at ec ee <;> grind

/-- A simultaneous two-parameter expansion at every coordinate. -/
theorem generic_pair (ps : List P) (hc : ∀ p, p ∈ ps)
    (base : U) (mix : U → Rat → U → U) (f g : U → P → Rat)
    (hf : ∀ u t w p, f (mix u t w) p = f u p + t * f w p)
    (hg : ∀ u t w p, g (mix u t w) p = g u p + t * g w p) :
    ∃ (u v : U) (a b : U → P → Rat), ∀ w p,
      f w p = a w p * f u p + b w p * f v p ∧
      g w p = a w p * g u p + b w p * g v p := by
  let qs : List (P ⊕ P) := ps.map Sum.inl ++ ps.map Sum.inr
  let both := fun w => Sum.elim (f w) (g w)
  have hb (u t w q) : both (mix u t w) q = both u q + t * both w q := by
    cases q with
    | inl p => exact hf u t w p
    | inr p => exact hg u t w p
  obtain ⟨u,hu⟩ := generic qs base mix both hb
  let det := fun w p => f u p * g w p - g u p * f w p
  have hl (v t w p) : det (mix v t w) p = det v p + t * det w p := by
    unfold det
    rw [hf,hg]
    grind
  obtain ⟨v,hv⟩ := generic ps base mix det hl
  have localEq (w : U) (p : P) : ∃ z : Rat × Rat,
      f w p = z.1 * f u p + z.2 * f v p ∧
      g w p = z.1 * g u p + z.2 * g v p := by
    have h₁ : Sum.inl p ∈ qs :=
      List.mem_append.mpr (.inl (List.mem_map.mpr ⟨p,hc p,rfl⟩))
    have h₂ : Sum.inr p ∈ qs :=
      List.mem_append.mpr (.inr (List.mem_map.mpr ⟨p,hc p,rfl⟩))
    obtain ⟨c,e,he⟩ := coordinates (f u p) (g u p) (f v p) (g v p) (f w p) (g w p)
      (fun h => hu _ h₁ h w) (fun h => hu _ h₂ h w) (fun h => hv p (hc p) h w)
    exact ⟨(c,e),he⟩
  refine ⟨u,v,fun w p => (localEq w p).choose.1,fun w p => (localEq w p).choose.2,?_⟩
  exact fun w p => (localEq w p).choose_spec

#print axioms coordinates
#print axioms generic_pair
end RKFLimit.Pencil
