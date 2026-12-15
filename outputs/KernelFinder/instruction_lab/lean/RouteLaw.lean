/- Score units are 2^-149. A strict gap preserves membership across the cut.
   Neither order inside the cut nor the routing weights are constrained here. -/
namespace RouteLaw
theorem wins (a b a' b' err : Int)
    (gap : 2*err < a - b) (keep : a - err ≤ a') (out : b' ≤ b + err) :
    b' < a' := by omega

theorem stable {I : Type} (inK : I → Prop) (s t : I → Int)
    (err : Int)
    (bound : ∀ i, s i - err ≤ t i ∧ t i ≤ s i + err)
    (margin : ∀ i j, inK i → ¬ inK j → 2*err < s i - s j) :
    ∀ i j, inK i → ¬ inK j → t j < t i := by
  intro i j hi hj
  exact wins _ _ _ _ err (margin i j hi hj) (bound i).1 (bound j).2

-- The weak inequality cannot certify a winner under unspecified tie breaking.
theorem tie : ∃ a b x y e : Int, a > b ∧ a - b = 2 * e ∧
    a - e ≤ x ∧ x ≤ a + e ∧ b - e ≤ y ∧ y ≤ b + e ∧ x = y := by
  exact ⟨2, 0, 1, 1, 1, by decide⟩
end RouteLaw
